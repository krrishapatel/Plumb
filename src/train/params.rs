//! All of a model's weights in one flat buffer, with a name and shape for
//! each tensor.
//!
//! One buffer makes the optimizer, gradient clipping and checkpoints simple:
//! they loop over one long slice and never need to know about layers. The
//! gradients live in a second buffer with the same layout, so weight i and
//! its gradient sit at the same offset.

use crate::sampler::Rng;

#[derive(Debug, Clone)]
pub struct Spec {
    /// The Hugging Face name, e.g. "model.layers.0.self_attn.q_proj.weight".
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
    /// Whether AdamW applies weight decay. Matrices yes, norm weights no.
    pub decay: bool,
}

/// Where each tensor of one layer lives, as an index into `Params::specs`.
#[derive(Debug, Clone, Copy)]
pub struct LayerIds {
    pub input_norm: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub o: usize,
    pub post_norm: usize,
    pub gate: usize,
    pub up: usize,
    pub down: usize,
}

#[derive(Debug, Clone)]
pub struct Params {
    pub specs: Vec<Spec>,
    pub data: Vec<f32>,
    pub embed: usize,
    pub final_norm: usize,
    pub layers: Vec<LayerIds>,
}

/// The shape of the model being trained: a Llama with tied embeddings and
/// no biases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub inter: usize,
}

impl Shape {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

impl Params {
    /// Lay out every tensor with zeros. `init` fills in real values.
    pub fn zeros(s: Shape) -> Self {
        let mut specs = Vec::new();
        let mut offset = 0;
        let mut add = |name: String, shape: Vec<usize>, decay: bool| {
            let len = shape.iter().product();
            specs.push(Spec {
                name,
                shape,
                offset,
                len,
                decay,
            });
            offset += len;
            specs.len() - 1
        };
        let (h, kv) = (s.hidden, s.kv_heads * s.head_dim());
        let embed = add("model.embed_tokens.weight".into(), vec![s.vocab, h], true);
        let mut layers = Vec::new();
        for i in 0..s.layers {
            let p = format!("model.layers.{i}");
            layers.push(LayerIds {
                input_norm: add(format!("{p}.input_layernorm.weight"), vec![h], false),
                q: add(format!("{p}.self_attn.q_proj.weight"), vec![h, h], true),
                k: add(format!("{p}.self_attn.k_proj.weight"), vec![kv, h], true),
                v: add(format!("{p}.self_attn.v_proj.weight"), vec![kv, h], true),
                o: add(format!("{p}.self_attn.o_proj.weight"), vec![h, h], true),
                post_norm: add(format!("{p}.post_attention_layernorm.weight"), vec![h], false),
                gate: add(format!("{p}.mlp.gate_proj.weight"), vec![s.inter, h], true),
                up: add(format!("{p}.mlp.up_proj.weight"), vec![s.inter, h], true),
                down: add(format!("{p}.mlp.down_proj.weight"), vec![h, s.inter], true),
            });
        }
        let final_norm = add("model.norm.weight".into(), vec![h], false);
        Params {
            specs,
            data: vec![0.0; offset],
            embed,
            final_norm,
            layers,
        }
    }

    /// GPT-2's initialization: every matrix drawn from a normal distribution
    /// with standard deviation 0.02, norm weights set to 1. The two matrices
    /// that write into the residual stream (o_proj and down_proj) are scaled
    /// down by sqrt(2 * layers), so the stream does not grow with depth: each
    /// layer adds two of them.
    pub fn init(s: Shape, seed: u64) -> Self {
        let mut p = Self::zeros(s);
        let mut rng = Rng::new(seed);
        let small = 0.02 / ((2 * s.layers) as f32).sqrt();
        for i in 0..p.specs.len() {
            let spec = p.specs[i].clone();
            let out = &mut p.data[spec.offset..spec.offset + spec.len];
            if spec.shape.len() == 1 {
                out.fill(1.0);
                continue;
            }
            let std = if spec.name.ends_with("o_proj.weight") || spec.name.ends_with("down_proj.weight") {
                small
            } else {
                0.02
            };
            for v in out.iter_mut() {
                *v = normal(&mut rng) * std;
            }
        }
        p
    }

    pub fn get(&self, i: usize) -> &[f32] {
        let s = &self.specs[i];
        &self.data[s.offset..s.offset + s.len]
    }

    pub fn count(&self) -> usize {
        self.data.len()
    }
}

/// One draw from a standard normal distribution (Box-Muller).
pub fn normal(rng: &mut Rng) -> f32 {
    let u1 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let u2 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    // 1 - u1 is in (0, 1], so the log is finite.
    ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_has_no_gaps_and_counts_match() {
        let s = Shape {
            vocab: 100,
            hidden: 16,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            inter: 40,
        };
        let p = Params::zeros(s);
        let mut at = 0;
        for spec in &p.specs {
            assert_eq!(spec.offset, at);
            at += spec.len;
        }
        // embed + per layer (2 norms + q + k + v + o + 3 mlp) + final norm
        let per_layer = 2 * 16 + 16 * 16 + 2 * (8 * 16) + 16 * 16 + 3 * 40 * 16;
        assert_eq!(p.count(), 100 * 16 + 2 * per_layer + 16);
    }

    #[test]
    fn normal_draws_have_mean_zero_and_unit_variance() {
        let mut rng = Rng::new(7);
        let xs: Vec<f64> = (0..200_000).map(|_| normal(&mut rng) as f64).collect();
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.01, "variance {var}");
    }
}
