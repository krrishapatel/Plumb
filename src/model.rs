//! The Qwen2 transformer, put together from the pieces in ops.rs.
//!
//! One forward pass, for a list of token ids:
//!
//!   x = embedding rows for each token              [n, hidden]
//!   for each of the 24 layers:
//!       h = RMSNorm(x)
//!       q, k, v = three linear projections of h    (with bias, a Qwen detail)
//!       rotate q and k with RoPE
//!       a = causal attention(q, k, v)
//!       x = x + o_proj(a)                          (residual add)
//!       h = RMSNorm(x)
//!       x = x + down(silu(gate(h)) * up(h))        (the MLP, also residual)
//!   logits = RMSNorm(x) @ embedding^T              [n, vocab]
//!
//! The "residual stream" x is the main road through the network. Each
//! attention block and MLP reads from it and adds a correction back.

use std::path::Path;

use crate::Result;
use crate::config::Config;
use crate::ops;
use crate::safetensors::SafeTensors;

pub struct Layer {
    input_norm: Vec<f32>,
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    o_w: Vec<f32>,
    post_norm: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
}

pub struct Model {
    pub cfg: Config,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    /// None when the output layer shares weights with the embedding
    /// ("tied embeddings"), which Qwen2.5-0.5B does to save 136M params.
    lm_head: Option<Vec<f32>>,
    inv_freq: Vec<f32>,
}

/// Called at every checkpoint inside the forward pass with
/// (name, shape, values). The correctness harness uses this to dump
/// every intermediate tensor; normal runs pass a closure that does nothing.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &[usize], &[f32]);

/// For the correctness harness only. If given, entry i replaces the
/// residual stream right before layer i, and the last entry replaces it
/// right before the final norm. The harness fills these with PyTorch's
/// float64 values, so each layer starts from the exact right input and
/// any error we see inside it was made by that layer alone.
pub type ResidualOverrides<'a> = Option<&'a [Vec<f32>]>;

impl Model {
    /// Load from a Hugging Face model folder (config.json + model.safetensors).
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        let st = SafeTensors::open(&dir.join("model.safetensors"))?;

        let h = cfg.hidden_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim();
        let inter = cfg.intermediate_size;

        // Load a tensor and check its shape against what the config says.
        let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let (got, data) = st.get_f32(name)?;
            if got != shape {
                return Err(format!("{name}: expected shape {shape:?}, file has {got:?}").into());
            }
            Ok(data)
        };

        let embed = get("model.embed_tokens.weight", &[cfg.vocab_size, h])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                input_norm: get(&format!("{p}.input_layernorm.weight"), &[h])?,
                q_w: get(&format!("{p}.self_attn.q_proj.weight"), &[h, h])?,
                q_b: get(&format!("{p}.self_attn.q_proj.bias"), &[h])?,
                k_w: get(&format!("{p}.self_attn.k_proj.weight"), &[kv, h])?,
                k_b: get(&format!("{p}.self_attn.k_proj.bias"), &[kv])?,
                v_w: get(&format!("{p}.self_attn.v_proj.weight"), &[kv, h])?,
                v_b: get(&format!("{p}.self_attn.v_proj.bias"), &[kv])?,
                o_w: get(&format!("{p}.self_attn.o_proj.weight"), &[h, h])?,
                post_norm: get(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
                gate_w: get(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?,
                up_w: get(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
                down_w: get(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?,
            });
        }
        let final_norm = get("model.norm.weight", &[h])?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(get("lm_head.weight", &[cfg.vocab_size, h])?)
        };
        let inv_freq = ops::rope_inv_freq(cfg.head_dim(), cfg.rope_theta);
        Ok(Self {
            cfg,
            embed,
            layers,
            final_norm,
            lm_head,
            inv_freq,
        })
    }

    /// Run the whole prompt through the model at once. Returns logits for
    /// every position, shape [n, vocab]. The last row is the prediction
    /// for the next token.
    pub fn forward(&self, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        self.forward_with(tokens, tap, None)
    }

    pub fn forward_with(&self, tokens: &[u32], tap: Tap, overrides: ResidualOverrides) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let h = cfg.hidden_size;
        let d = cfg.head_dim();
        let (qh, kvh) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let kv = kvh * d;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;

        // Embedding lookup: token id t picks row t of the table.
        let mut x = Vec::with_capacity(n * h);
        for &t in tokens {
            let t = t as usize;
            if t >= cfg.vocab_size {
                return Err(format!("token id {t} is outside the vocabulary").into());
            }
            x.extend_from_slice(&self.embed[t * h..(t + 1) * h]);
        }
        tap("embed", &[n, h], &x);

        if let Some(o) = overrides
            && (o.len() != self.layers.len() + 1 || o.iter().any(|v| v.len() != n * h))
        {
            return Err("residual overrides have the wrong count or size".into());
        }

        for (i, l) in self.layers.iter().enumerate() {
            let name = |s: &str| format!("layers.{i}.{s}");
            if let Some(o) = overrides {
                x.copy_from_slice(&o[i]);
            }

            // Attention block.
            let hn = ops::rms_norm(&x, h, &l.input_norm, eps);
            tap(&name("input_norm"), &[n, h], &hn);

            let mut q = ops::linear(&hn, n, h, &l.q_w, h, Some(&l.q_b));
            let mut k = ops::linear(&hn, n, h, &l.k_w, kv, Some(&l.k_b));
            let v = ops::linear(&hn, n, h, &l.v_w, kv, Some(&l.v_b));
            tap(&name("q_proj"), &[n, h], &q);
            tap(&name("k_proj"), &[n, kv], &k);
            tap(&name("v_proj"), &[n, kv], &v);

            ops::apply_rope(&mut q, n, qh, d, 0, &self.inv_freq);
            ops::apply_rope(&mut k, n, kvh, d, 0, &self.inv_freq);

            let ctx = ops::causal_attention(&q, &k, &v, n, qh, kvh, d);
            tap(&name("attn_context"), &[n, h], &ctx);

            let attn_out = ops::linear(&ctx, n, h, &l.o_w, h, None);
            tap(&name("attn"), &[n, h], &attn_out);
            for (xi, ai) in x.iter_mut().zip(&attn_out) {
                *xi += ai;
            }

            // MLP block. "Gated" MLP: gate decides how much of up gets through.
            let hn = ops::rms_norm(&x, h, &l.post_norm, eps);
            tap(&name("post_norm"), &[n, h], &hn);
            let gate = ops::linear(&hn, n, h, &l.gate_w, inter, None);
            let up = ops::linear(&hn, n, h, &l.up_w, inter, None);
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| ops::silu(*g) * u).collect();
            let mlp_out = ops::linear(&act, n, inter, &l.down_w, h, None);
            tap(&name("mlp"), &[n, h], &mlp_out);
            for (xi, mi) in x.iter_mut().zip(&mlp_out) {
                *xi += mi;
            }
            tap(&name("out"), &[n, h], &x);
        }

        if let Some(o) = overrides {
            x.copy_from_slice(&o[self.layers.len()]);
        }
        let xn = ops::rms_norm(&x, h, &self.final_norm, eps);
        tap("final_norm", &[n, h], &xn);
        let head = self.lm_head.as_deref().unwrap_or(&self.embed);
        let logits = ops::linear(&xn, n, h, head, cfg.vocab_size, None);
        tap("logits", &[n, cfg.vocab_size], &logits);
        Ok(logits)
    }
}
