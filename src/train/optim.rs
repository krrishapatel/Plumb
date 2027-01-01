//! AdamW, gradient clipping and the learning rate schedule.

use super::params::Params;

/// AdamW, as PyTorch's torch.optim.AdamW computes it.
///
/// Plain gradient descent moves every weight by lr * gradient. Adam keeps
/// two running averages per weight: m, of the gradient (which way it has
/// been going), and v, of the squared gradient (how big its steps have
/// been). It moves each weight by lr * m / sqrt(v). So every weight takes
/// steps of about the same size, whatever the scale of its gradient.
///
/// "W" is decoupled weight decay: each step also shrinks the matrices a
/// little toward zero, separately from the gradient. Norm weights are not
/// decayed, since pulling them toward 0 would fight the normalization.
pub struct AdamW {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// Steps taken so far.
    pub t: u64,
}

impl AdamW {
    pub fn new(count: usize, weight_decay: f32) -> Self {
        AdamW {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay,
            m: vec![0.0; count],
            v: vec![0.0; count],
            t: 0,
        }
    }

    pub fn step(&mut self, params: &mut Params, grads: &[f32], lr: f32) {
        self.t += 1;
        // m and v start at zero, so early on they are too small. Dividing by
        // (1 - beta^t) undoes that bias.
        let c1 = 1.0 - (self.beta1 as f64).powi(self.t as i32);
        let c2 = 1.0 - (self.beta2 as f64).powi(self.t as i32);
        let step = (lr as f64 / c1) as f32;
        let c2_sqrt = c2.sqrt() as f32;
        for spec in &params.specs {
            let range = spec.offset..spec.offset + spec.len;
            let decay = if spec.decay { 1.0 - lr * self.weight_decay } else { 1.0 };
            let p = &mut params.data[range.clone()];
            let (m, v, g) = (&mut self.m[range.clone()], &mut self.v[range.clone()], &grads[range]);
            for i in 0..p.len() {
                p[i] *= decay;
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * g[i];
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * g[i] * g[i];
                p[i] -= step * m[i] / (v[i].sqrt() / c2_sqrt + self.eps);
            }
        }
    }
}

/// Scale the gradients down if their overall length is above `max_norm`.
/// One bad batch can give a huge gradient; this keeps it from throwing the
/// weights far off. Returns the length before clipping.
pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> f32 {
    let norm = grads.iter().map(|g| *g as f64 * *g as f64).sum::<f64>().sqrt() as f32;
    // PyTorch's clip_grad_norm_ uses the same formula, with the same 1e-6.
    let scale = max_norm / (norm + 1e-6);
    if scale < 1.0 {
        grads.iter_mut().for_each(|g| *g *= scale);
    }
    norm
}

/// Learning rate at step `step` (counted from 0): a straight ramp up from
/// near 0 for `warmup` steps, then a cosine curve down to `min_lr` at
/// `total` steps.
///
/// The ramp matters because Adam's v starts out noisy, and full-size steps
/// with a bad v can wreck a fresh model. The slow end lets the weights
/// settle into a low spot instead of bouncing around it.
pub fn lr_at(step: usize, max_lr: f32, min_lr: f32, warmup: usize, total: usize) -> f32 {
    if step < warmup {
        return max_lr * (step + 1) as f32 / warmup as f32;
    }
    if step >= total {
        return min_lr;
    }
    let progress = (step - warmup) as f32 / (total - warmup).max(1) as f32;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_ramps_up_then_decays_to_the_floor() {
        let lr = |s| lr_at(s, 1e-3, 1e-4, 10, 110);
        assert!((lr(0) - 1e-4).abs() < 1e-9);
        assert!((lr(9) - 1e-3).abs() < 1e-9);
        assert!((lr(10) - 1e-3).abs() < 1e-9);
        assert!((lr(60) - 5.5e-4).abs() < 1e-8);
        assert!((lr(110) - 1e-4).abs() < 1e-9);
        assert!((1..120).all(|s| s < 10 || lr(s) <= lr(s - 1)));
    }

    #[test]
    fn clipping_keeps_direction_and_caps_length() {
        let mut g = vec![3.0, 4.0];
        assert_eq!(clip_grad_norm(&mut g, 1.0), 5.0);
        assert!((g[0] - 0.6).abs() < 1e-5 && (g[1] - 0.8).abs() < 1e-5);
        let mut small = vec![0.3, 0.4];
        clip_grad_norm(&mut small, 1.0);
        assert_eq!(small, vec![0.3, 0.4]);
    }

    #[test]
    fn first_adam_step_moves_each_weight_by_about_lr() {
        // With bias correction, step 1 is lr * g / |g| = lr * sign(g).
        use super::super::params::{Params, Shape};
        let s = Shape {
            vocab: 4,
            hidden: 4,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            inter: 4,
        };
        let mut p = Params::zeros(s);
        let grads: Vec<f32> = (0..p.count()).map(|i| if i % 2 == 0 { 5.0 } else { -0.01 }).collect();
        let mut opt = AdamW::new(p.count(), 0.0);
        opt.step(&mut p, &grads, 0.1);
        for (w, g) in p.data.iter().zip(&grads) {
            assert!((w + 0.1 * g.signum()).abs() < 1e-4, "{w} for gradient {g}");
        }
    }
}
