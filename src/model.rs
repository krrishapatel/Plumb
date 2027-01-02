//! The Qwen2 and Llama transformer, put together from the pieces in ops.rs.
//!
//! One forward pass, for a list of token ids:
//!
//!   x = embedding rows for each token              [n, hidden]
//!   for each layer (24 in Qwen2.5-0.5B, 30 in SmolLM2-135M):
//!       h = RMSNorm(x)
//!       q, k, v = three linear projections of h    (with bias in Qwen, without in Llama)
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
use crate::weights::{Format, Weight};

pub struct Layer {
    pub input_norm: Vec<f32>,
    pub q_w: Weight,
    /// The biases are None for Llama-style models.
    pub q_b: Option<Vec<f32>>,
    pub k_w: Weight,
    pub k_b: Option<Vec<f32>>,
    pub v_w: Weight,
    pub v_b: Option<Vec<f32>>,
    pub o_w: Weight,
    pub post_norm: Vec<f32>,
    pub gate_w: Weight,
    pub up_w: Weight,
    pub down_w: Weight,
}

pub struct Model {
    pub cfg: Config,
    /// The token embedding table, [vocab, hidden]. Qwen2.5-0.5B also uses
    /// it as the output layer ("tied embeddings"), which saves 136M params.
    pub embed: Weight,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
    /// Only for models without tied embeddings.
    pub lm_head: Option<Weight>,
    pub inv_freq: Vec<f32>,
}

/// The keys and values of every token seen so far, for every layer.
///
/// Without a cache, generating token 100 means running all 100 tokens
/// through the model again. But the keys and values of tokens 0..99 do not
/// change when a new token arrives (causal attention means old tokens never
/// look at new ones). So we keep them, and each new token only computes
/// its own row and reads the rest from here.
///
/// Size per token: 24 layers x 2 (k and v) x 128 floats x 4 bytes = 24 KB.
/// GQA is why it is this small: with 14 kv heads instead of 2 it would be
/// 7 times bigger.
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub len: usize,
}

impl KvCache {
    pub fn new(layers: usize) -> Self {
        KvCache {
            k: vec![Vec::new(); layers],
            v: vec![Vec::new(); layers],
            len: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|x| x.len() * 4).sum()
    }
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
    ///
    /// `format` is how the big matrices inside each layer are stored. The
    /// embedding table stays in bf16 for the quantized formats: it is also
    /// the output layer, and every logit depends on it, so it is the last
    /// place to save bytes (llama.cpp makes the same choice by default).
    pub fn load(dir: &Path, format: Format) -> Result<Self> {
        Self::load_with(dir, format, false)
    }

    /// The same, but with `quantize_embedding` the embedding table (and a
    /// separate output layer, if the model has one) is stored in `format`
    /// too, as MLX and llama.cpp do by default for int4.
    pub fn load_with(dir: &Path, format: Format, quantize_embedding: bool) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        let st = SafeTensors::open(&dir.join("model.safetensors"))?;

        let h = cfg.hidden_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim();
        let inter = cfg.intermediate_size;
        let embed_format = if format == Format::F32 || quantize_embedding {
            format
        } else {
            Format::Bf16
        };

        // Load a tensor and check its shape against what the config says.
        let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let (got, data) = st.get_f32(name)?;
            if got != shape {
                return Err(format!("{name}: expected shape {shape:?}, file has {got:?}").into());
            }
            Ok(data)
        };
        let mat = |name: &str, rows: usize, cols: usize, f: Format| -> Result<Weight> {
            // bf16 in the file and bf16 wanted: copy the bits, skip f32.
            if f == Format::Bf16 && st.info(name).is_some_and(|i| i.dtype == "BF16") {
                let (shape, bits) = st.get_bf16_bits(name)?;
                if shape != [rows, cols] {
                    return Err(format!("{name}: expected shape {:?}, file has {shape:?}", [rows, cols]).into());
                }
                return Ok(Weight::from_bf16_bits(bits, rows, cols));
            }
            Ok(Weight::new(get(name, &[rows, cols])?, rows, cols, f))
        };

        // Qwen has a bias on q, k and v and Llama has none, so read it if the
        // family has one. A missing bias in a Qwen file is still an error.
        let bias = |name: &str, len: usize| -> Result<Option<Vec<f32>>> {
            if cfg.model_type != "qwen2" {
                return match st.info(name) {
                    Some(_) => Err(format!("{name}: a Llama model with biases is not supported").into()),
                    None => Ok(None),
                };
            }
            get(name, &[len]).map(Some)
        };

        let embed = mat("model.embed_tokens.weight", cfg.vocab_size, h, embed_format)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                input_norm: get(&format!("{p}.input_layernorm.weight"), &[h])?,
                q_w: mat(&format!("{p}.self_attn.q_proj.weight"), h, h, format)?,
                q_b: bias(&format!("{p}.self_attn.q_proj.bias"), h)?,
                k_w: mat(&format!("{p}.self_attn.k_proj.weight"), kv, h, format)?,
                k_b: bias(&format!("{p}.self_attn.k_proj.bias"), kv)?,
                v_w: mat(&format!("{p}.self_attn.v_proj.weight"), kv, h, format)?,
                v_b: bias(&format!("{p}.self_attn.v_proj.bias"), kv)?,
                o_w: mat(&format!("{p}.self_attn.o_proj.weight"), h, h, format)?,
                post_norm: get(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
                gate_w: mat(&format!("{p}.mlp.gate_proj.weight"), inter, h, format)?,
                up_w: mat(&format!("{p}.mlp.up_proj.weight"), inter, h, format)?,
                down_w: mat(&format!("{p}.mlp.down_proj.weight"), h, inter, format)?,
            });
        }
        let final_norm = get("model.norm.weight", &[h])?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(mat("lm_head.weight", cfg.vocab_size, h, embed_format)?)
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

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.layers.len())
    }

    /// Bytes of weight memory.
    pub fn weight_bytes(&self) -> usize {
        let mats = self.layers.iter().map(|l| {
            [&l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w]
                .iter()
                .map(|w| w.bytes())
                .sum::<usize>()
                + (l.input_norm.len() + l.post_norm.len()) * 4
                + [&l.q_b, &l.k_b, &l.v_b]
                    .iter()
                    .map(|b| b.as_ref().map_or(0, |b| b.len() * 4))
                    .sum::<usize>()
        });
        mats.sum::<usize>() + self.embed.bytes() + self.lm_head.as_ref().map_or(0, |w| w.bytes())
    }

    /// Run a whole prompt from scratch. Returns logits for every position,
    /// shape [n, vocab].
    pub fn forward(&self, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        self.forward_with(tokens, tap, None)
    }

    pub fn forward_with(&self, tokens: &[u32], tap: Tap, overrides: ResidualOverrides) -> Result<Vec<f32>> {
        self.step(tokens, &mut self.new_cache(), true, tap, overrides)
    }

    /// Run `tokens` through the model, continuing after whatever is already
    /// in `cache`, and add their keys and values to it.
    ///
    /// For generation: call once with the whole prompt (the "prefill"),
    /// then once per new token (the "decode" steps).
    ///
    /// Returns logits for every new token if `all_logits`, else only for the
    /// last one. The output layer is the single biggest matrix (151936 x
    /// 896), so skipping it for prompt tokens we will never sample from
    /// saves real time.
    pub fn step(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        all_logits: bool,
        tap: Tap,
        overrides: ResidualOverrides,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let start = cache.len;
        let h = cfg.hidden_size;
        let d = cfg.head_dim();
        let (qh, kvh) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let eps = cfg.rms_norm_eps;

        // Embedding lookup: token id t picks row t of the table.
        let mut x = vec![0.0f32; n * h];
        for (row, &t) in x.chunks_exact_mut(h).zip(tokens) {
            if t as usize >= cfg.vocab_size {
                return Err(format!("token id {t} is outside the vocabulary").into());
            }
            self.embed.row_f32(t as usize, row);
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

            let mut q = ops::linear(&hn, n, &l.q_w, l.q_b.as_deref());
            let mut k = ops::linear(&hn, n, &l.k_w, l.k_b.as_deref());
            let v = ops::linear(&hn, n, &l.v_w, l.v_b.as_deref());
            tap(&name("q_proj"), &[n, h], &q);
            tap(&name("k_proj"), &[n, kvh * d], &k);
            tap(&name("v_proj"), &[n, kvh * d], &v);

            // New tokens sit at positions start..start+n.
            ops::apply_rope(&mut q, n, qh, d, start, &self.inv_freq);
            ops::apply_rope(&mut k, n, kvh, d, start, &self.inv_freq);
            cache.k[i].extend_from_slice(&k);
            cache.v[i].extend_from_slice(&v);

            let ctx = ops::causal_attention(&q, &cache.k[i], &cache.v[i], n, start, qh, kvh, d);
            tap(&name("attn_context"), &[n, h], &ctx);

            let attn_out = ops::linear(&ctx, n, &l.o_w, None);
            tap(&name("attn"), &[n, h], &attn_out);
            for (xi, ai) in x.iter_mut().zip(&attn_out) {
                *xi += ai;
            }

            // MLP block. "Gated" MLP: gate decides how much of up gets through.
            let hn = ops::rms_norm(&x, h, &l.post_norm, eps);
            tap(&name("post_norm"), &[n, h], &hn);
            let gate = ops::linear(&hn, n, &l.gate_w, None);
            let up = ops::linear(&hn, n, &l.up_w, None);
            let act = ops::silu_mul(&gate, &up);
            let mlp_out = ops::linear(&act, n, &l.down_w, None);
            tap(&name("mlp"), &[n, h], &mlp_out);
            for (xi, mi) in x.iter_mut().zip(&mlp_out) {
                *xi += mi;
            }
            tap(&name("out"), &[n, h], &x);
        }
        cache.len += n;

        if let Some(o) = overrides {
            x.copy_from_slice(&o[self.layers.len()]);
        }
        let xn = ops::rms_norm(&x, h, &self.final_norm, eps);
        tap("final_norm", &[n, h], &xn);
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let (rows, xs) = if all_logits {
            (n, &xn[..])
        } else {
            (1, &xn[(n - 1) * h..])
        };
        let logits = ops::linear(xs, rows, head, None);
        tap("logits", &[rows, cfg.vocab_size], &logits);
        Ok(logits)
    }
}
