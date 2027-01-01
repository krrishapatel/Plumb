//! The training forward pass, the loss, and the backward pass.
//!
//! The forward pass is the same math as model.rs, for a batch of sequences,
//! and it keeps every intermediate value the backward pass needs. The
//! backward pass walks the same steps in reverse. Each step takes the
//! gradient of the loss with respect to its output and returns the gradient
//! with respect to its inputs (the chain rule), adding weight gradients into
//! the gradient buffer on the way.
//!
//! The gradient of each step, in the notation used in the comments below
//! (dy means "gradient of the loss with respect to y"):
//!
//!   linear      y = x W^T        dx = dy W,   dW += dy^T x
//!   RMSNorm     y = x r w        see `rms_norm_backward`
//!   RoPE        a rotation       rotate dy back by the same angle
//!   attention   softmax(QK^T) V  see `attention_backward`
//!   SiLU gate   y = silu(g) u    dg = dy u silu'(g),  du = dy silu(g)
//!   residual    y = x + f(x)     dx = dy + (gradient through f)
//!   embedding   row lookup       add dy into the rows that were looked up
//!
//! Every matrix multiply goes through ops::linear, the same kernel inference
//! uses, by transposing one side when needed.

use rayon::prelude::*;

use super::params::{Params, Shape};
use crate::ops;
use crate::weights::{Format, Weight};

/// Called with (name, shape, values) at each checkpoint of the backward
/// pass. The gradient harness dumps these and compares them with PyTorch.
pub type GradTap<'a> = &'a mut dyn FnMut(&str, &[usize], &[f32]);

/// Test-only: break one step of the backward pass on purpose, to check that
/// the gradient harness catches it. Set PLUMB_PLANT_BUG to one of the names
/// in `harness/check_grads.py`. Read once; costs nothing when unset.
fn bug(name: &str) -> bool {
    static BUG: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BUG.get_or_init(|| std::env::var("PLUMB_PLANT_BUG").ok()).as_deref() == Some(name)
}

pub struct Net {
    pub shape: Shape,
    pub params: Params,
    pub eps: f32,
    inv_freq: Vec<f32>,
}

/// What one layer's forward pass keeps for the backward pass.
struct LayerCache {
    x_in: Vec<f32>,
    hn1: Vec<f32>,
    q: Vec<f32>, // after RoPE
    k: Vec<f32>, // after RoPE
    v: Vec<f32>,
    probs: Vec<f32>, // [batch, heads, seq, seq]
    ctx: Vec<f32>,
    x_mid: Vec<f32>,
    hn2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
}

pub struct Forward {
    batch: usize,
    seq: usize,
    layers: Vec<LayerCache>,
    x_final: Vec<f32>,
    xn: Vec<f32>,
    /// [batch * seq, vocab]
    pub logits: Vec<f32>,
}

/// a [n, k] times b [m, k] transposed: [n, m].
pub fn matmul_t(a: &[f32], n: usize, b: &[f32], m: usize, k: usize) -> Vec<f32> {
    ops::linear(a, n, &Weight::new(b.to_vec(), m, k, Format::F32), None)
}

/// [rows, cols] to [cols, rows].
///
/// Each task fills 8 output rows, walking down 8 input columns together, so
/// every cache line it reads gives 8 useful values and its 8 writes move
/// forward side by side. (A plain loop that writes one column at a time
/// jumps `rows * 4` bytes per write; with `rows` a power of two, every
/// write lands in the same cache set and they evict each other.)
pub fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(a.len(), rows * cols);
    const BAND: usize = 8;
    let mut out = vec![0.0f32; a.len()];
    out.par_chunks_mut(BAND * rows).enumerate().for_each(|(task, band)| {
        let c0 = task * BAND;
        let width = band.len() / rows;
        for r in 0..rows {
            let src = &a[r * cols + c0..r * cols + c0 + width];
            for (j, v) in src.iter().enumerate() {
                band[j * rows + r] = *v;
            }
        }
    });
    out
}

/// Gradients of y = x W^T, where x is [n, k] and W is [m, k].
/// Returns dx and adds dW into `dw`.
fn linear_backward(dy: &[f32], x: &[f32], w: &[f32], n: usize, m: usize, k: usize, dw: &mut [f32]) -> Vec<f32> {
    // dW = dy^T x: [m, n] times [n, k].
    let g = matmul_t(&transpose(dy, n, m), m, &transpose(x, n, k), k, n);
    add(dw, &g);
    // dx = dy W: [n, m] times [m, k].
    matmul_t(dy, n, &transpose(w, m, k), k, m)
}

fn add(into: &mut [f32], from: &[f32]) {
    into.par_iter_mut().zip(from).for_each(|(a, b)| *a += b);
}

fn add_vecs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// 1 / sqrt(mean(x^2) + eps) for one row, computed as in ops::rms_norm.
fn inv_rms(row: &[f32], eps: f32) -> f32 {
    let sum_sq: f64 = row.iter().map(|&v| v as f64 * v as f64).sum();
    (1.0 / (sum_sq / row.len() as f64 + eps as f64).sqrt()) as f32
}

/// Gradients of y = x * r * w, with r = 1 / sqrt(mean(x^2) + eps), per row.
///
/// Write xh = x * r (the normalized row) and g = dy * w. Then
///
///   dw += sum over rows of dy * xh
///   dx  = r * (g - xh * mean(g * xh))
///
/// The second term is there because r depends on every element of x:
/// pushing one element up makes the whole row's scale smaller.
fn rms_norm_backward(dy: &[f32], x: &[f32], w: &[f32], dim: usize, eps: f32, dw: &mut [f32]) -> Vec<f32> {
    // Blocks of rows in parallel; each block sums its own share of dw.
    const ROWS: usize = 64;
    let mut dx = vec![0.0f32; x.len()];
    let wrong = bug("rms_norm_mean");
    let partial: Vec<Vec<f32>> = dx
        .par_chunks_mut(ROWS * dim)
        .zip(x.par_chunks(ROWS * dim))
        .zip(dy.par_chunks(ROWS * dim))
        .map(|((dx, x), dy)| {
            let mut dw_part = vec![0.0f32; dim];
            let rows = dx
                .chunks_exact_mut(dim)
                .zip(x.chunks_exact(dim))
                .zip(dy.chunks_exact(dim));
            for ((dx, x), dy) in rows {
                let r = inv_rms(x, eps);
                let mut dot = 0.0f64;
                for i in 0..dim {
                    let xh = x[i] * r;
                    dw_part[i] += dy[i] * xh;
                    dot += (dy[i] * w[i]) as f64 * xh as f64;
                }
                let mean = if wrong { 0.0 } else { (dot / dim as f64) as f32 };
                for i in 0..dim {
                    dx[i] = r * (dy[i] * w[i] - x[i] * r * mean);
                }
            }
            dw_part
        })
        .collect();
    for part in partial {
        dw.iter_mut().zip(&part).for_each(|(a, b)| *a += b);
    }
    dx
}

impl Net {
    pub fn new(shape: Shape, params: Params, rope_theta: f32, eps: f32) -> Self {
        Net {
            shape,
            params,
            eps,
            inv_freq: ops::rope_inv_freq(shape.head_dim(), rope_theta),
        }
    }

    /// RoPE for each sequence in the batch, every one starting at position 0.
    fn rope(&self, x: &mut [f32], batch: usize, seq: usize, heads: usize, inv_freq: &[f32]) {
        let width = heads * self.shape.head_dim();
        for b in 0..batch {
            let rows = &mut x[b * seq * width..(b + 1) * seq * width];
            ops::apply_rope(rows, seq, heads, self.shape.head_dim(), 0, inv_freq);
        }
    }

    /// Run `tokens` ([batch, seq], row-major) through the model.
    pub fn forward(&self, tokens: &[u32], batch: usize, seq: usize) -> Forward {
        let s = self.shape;
        let p = &self.params;
        let (n, h, kv) = (batch * seq, s.hidden, s.kv_heads * s.head_dim());
        assert_eq!(tokens.len(), n);

        let embed = p.get(p.embed);
        let mut x = vec![0.0f32; n * h];
        for (row, &t) in x.chunks_exact_mut(h).zip(tokens) {
            row.copy_from_slice(&embed[t as usize * h..(t as usize + 1) * h]);
        }

        let mut layers = Vec::with_capacity(s.layers);
        for l in &p.layers {
            let x_in = x.clone();
            let hn1 = ops::rms_norm(&x, h, p.get(l.input_norm), self.eps);
            let mut q = matmul_t(&hn1, n, p.get(l.q), h, h);
            let mut k = matmul_t(&hn1, n, p.get(l.k), kv, h);
            let v = matmul_t(&hn1, n, p.get(l.v), kv, h);
            self.rope(&mut q, batch, seq, s.heads, &self.inv_freq);
            self.rope(&mut k, batch, seq, s.kv_heads, &self.inv_freq);
            let (ctx, probs) = attention_forward(&q, &k, &v, batch, seq, s.heads, s.kv_heads, s.head_dim());
            let attn = matmul_t(&ctx, n, p.get(l.o), h, h);
            x.iter_mut().zip(&attn).for_each(|(a, b)| *a += b);

            let x_mid = x.clone();
            let hn2 = ops::rms_norm(&x, h, p.get(l.post_norm), self.eps);
            let gate = matmul_t(&hn2, n, p.get(l.gate), s.inter, h);
            let up = matmul_t(&hn2, n, p.get(l.up), s.inter, h);
            let act = ops::silu_mul(&gate, &up);
            let mlp = matmul_t(&act, n, p.get(l.down), h, s.inter);
            x.iter_mut().zip(&mlp).for_each(|(a, b)| *a += b);

            layers.push(LayerCache {
                x_in,
                hn1,
                q,
                k,
                v,
                probs,
                ctx,
                x_mid,
                hn2,
                gate,
                up,
                act,
            });
        }
        let xn = ops::rms_norm(&x, h, p.get(p.final_norm), self.eps);
        let logits = matmul_t(&xn, n, embed, s.vocab, h);
        Forward {
            batch,
            seq,
            layers,
            x_final: x,
            xn,
            logits,
        }
    }

    /// Mean cross-entropy of `targets` under `f.logits`, and its gradient
    /// with respect to the logits, scaled by `scale` (so several batches can
    /// add into one step).
    ///
    /// For one row with probabilities p = softmax(logits) and true token t:
    ///   loss = -log p[t] = logsumexp(logits) - logits[t]
    ///   dlogits = p - onehot(t)
    /// Then both are averaged over the rows.
    pub fn loss(&self, f: &Forward, targets: &[u32], scale: f32) -> (f32, Vec<f32>) {
        let v = self.shape.vocab;
        let n = targets.len();
        let mut d = f.logits.clone();
        let losses: Vec<f64> = d
            .par_chunks_mut(v)
            .zip(targets)
            .map(|(row, &t)| {
                let max = row.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x));
                let sum: f64 = row.iter().map(|x| ((x - max) as f64).exp()).sum();
                let lse = max as f64 + sum.ln();
                let loss = lse - row[t as usize] as f64;
                for x in row.iter_mut() {
                    *x = (((*x as f64) - lse).exp() as f32) * scale / n as f32;
                }
                row[t as usize] -= scale / n as f32;
                loss
            })
            .collect();
        ((losses.iter().sum::<f64>() / n as f64) as f32, d)
    }

    /// Mean loss only, for validation.
    pub fn eval_loss(&self, tokens: &[u32], targets: &[u32], batch: usize, seq: usize) -> f32 {
        let f = self.forward(tokens, batch, seq);
        self.loss(&f, targets, 1.0).0
    }

    /// Backward pass. Adds every weight's gradient into `grads` (same layout
    /// as the parameters). `tap` sees the gradient at each checkpoint.
    pub fn backward(&self, f: Forward, tokens: &[u32], dlogits: Vec<f32>, grads: &mut [f32], tap: GradTap) {
        let s = self.shape;
        let p = &self.params;
        let (batch, seq) = (f.batch, f.seq);
        let (n, h, kv, d) = (batch * seq, s.hidden, s.kv_heads * s.head_dim(), s.head_dim());
        let span = |i: usize| p.specs[i].offset..p.specs[i].offset + p.specs[i].len;
        let bsh = [batch, seq, h];
        tap("logits", &[batch, seq, s.vocab], &dlogits);

        // Output layer: logits = xn E^T, with E the (tied) embedding table.
        let embed = p.get(p.embed);
        let dxn = linear_backward(&dlogits, &f.xn, embed, n, s.vocab, h, &mut grads[span(p.embed)]);
        if bug("tied_head") {
            // Forget the output layer's share of the embedding gradient.
            grads[span(p.embed)].fill(0.0);
        }
        drop(dlogits);
        tap("final_norm", &bsh, &dxn);
        let mut dx = rms_norm_backward(
            &dxn,
            &f.x_final,
            p.get(p.final_norm),
            h,
            self.eps,
            &mut grads[span(p.final_norm)],
        );
        tap("model.norm.weight", &[h], &grads[span(p.final_norm)]);

        for (i, (l, c)) in p.layers.iter().zip(f.layers).enumerate().rev() {
            let name = |x: &str| format!("layers.{i}.{x}");
            let pname = |id: usize| p.specs[id].name.clone();
            tap(&name("out"), &bsh, &dx);

            // MLP: x = x_mid + down(silu(gate(hn2)) * up(hn2)).
            let bsi = [batch, seq, s.inter];
            let dact = linear_backward(&dx, &c.act, p.get(l.down), n, h, s.inter, &mut grads[span(l.down)]);
            tap(&name("act"), &bsi, &dact);
            tap(&pname(l.down), &p.specs[l.down].shape, &grads[span(l.down)]);
            let (dgate, dup) = silu_mul_backward(&dact, &c.gate, &c.up);
            tap(&name("gate"), &bsi, &dgate);
            tap(&name("up"), &bsi, &dup);
            let dhn2_g = linear_backward(&dgate, &c.hn2, p.get(l.gate), n, s.inter, h, &mut grads[span(l.gate)]);
            let dhn2_u = linear_backward(&dup, &c.hn2, p.get(l.up), n, s.inter, h, &mut grads[span(l.up)]);
            tap(&pname(l.gate), &p.specs[l.gate].shape, &grads[span(l.gate)]);
            tap(&pname(l.up), &p.specs[l.up].shape, &grads[span(l.up)]);
            let dhn2 = add_vecs(&dhn2_g, &dhn2_u);
            tap(&name("post_norm"), &bsh, &dhn2);
            let dmid = rms_norm_backward(
                &dhn2,
                &c.x_mid,
                p.get(l.post_norm),
                h,
                self.eps,
                &mut grads[span(l.post_norm)],
            );
            tap(&pname(l.post_norm), &[h], &grads[span(l.post_norm)]);
            // The residual path carries dx straight through, untouched.
            dx = add_vecs(&dx, &dmid);
            tap(&name("mid"), &bsh, &dx);

            // Attention: x_mid = x_in + o(attention(rope(q(hn1)), rope(k(hn1)), v(hn1))).
            let dctx = linear_backward(&dx, &c.ctx, p.get(l.o), n, h, h, &mut grads[span(l.o)]);
            tap(&name("attn_context"), &bsh, &dctx);
            tap(&pname(l.o), &[h, h], &grads[span(l.o)]);
            let (mut dq, mut dk, dv) =
                attention_backward(&dctx, &c.q, &c.k, &c.v, &c.probs, batch, seq, s.heads, s.kv_heads, d);
            // RoPE is a rotation, and the gradient of a rotation is the
            // rotation by the opposite angle. Negating the frequencies does that.
            let back: Vec<f32> = if bug("rope_direction") {
                self.inv_freq.clone()
            } else {
                self.inv_freq.iter().map(|f| -f).collect()
            };
            self.rope(&mut dq, batch, seq, s.heads, &back);
            self.rope(&mut dk, batch, seq, s.kv_heads, &back);
            tap(&name("q_proj"), &bsh, &dq);
            tap(&name("k_proj"), &[batch, seq, kv], &dk);
            tap(&name("v_proj"), &[batch, seq, kv], &dv);
            let dh_q = linear_backward(&dq, &c.hn1, p.get(l.q), n, h, h, &mut grads[span(l.q)]);
            let dh_k = linear_backward(&dk, &c.hn1, p.get(l.k), n, kv, h, &mut grads[span(l.k)]);
            let dh_v = linear_backward(&dv, &c.hn1, p.get(l.v), n, kv, h, &mut grads[span(l.v)]);
            tap(&pname(l.q), &[h, h], &grads[span(l.q)]);
            tap(&pname(l.k), &[kv, h], &grads[span(l.k)]);
            tap(&pname(l.v), &[kv, h], &grads[span(l.v)]);
            let dhn1: Vec<f32> = (0..n * h).map(|j| dh_q[j] + dh_k[j] + dh_v[j]).collect();
            tap(&name("input_norm"), &bsh, &dhn1);
            let din = rms_norm_backward(
                &dhn1,
                &c.x_in,
                p.get(l.input_norm),
                h,
                self.eps,
                &mut grads[span(l.input_norm)],
            );
            tap(&pname(l.input_norm), &[h], &grads[span(l.input_norm)]);
            dx = add_vecs(&dx, &din);
        }
        tap("embed", &bsh, &dx);

        // Each token's row of the table gets the gradient of its position.
        // A token that appears twice gets both.
        let de = &mut grads[span(p.embed)];
        for (row, &t) in dx.chunks_exact(h).zip(tokens) {
            let t = t as usize;
            de[t * h..(t + 1) * h].iter_mut().zip(row).for_each(|(a, b)| *a += b);
        }
        tap(&p.specs[p.embed].name, &[s.vocab, h], &grads[span(p.embed)]);
    }
}

/// silu(g) = g * sigmoid(g). Its derivative is
///   sigmoid(g) * (1 + g * (1 - sigmoid(g))).
fn silu_mul_backward(dy: &[f32], gate: &[f32], up: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut dg = vec![0.0f32; dy.len()];
    let mut du = vec![0.0f32; dy.len()];
    let wrong = bug("silu_derivative");
    dg.par_iter_mut()
        .zip(du.par_iter_mut())
        .zip(dy.par_iter().zip(gate).zip(up))
        .for_each(|((dg, du), ((dy, g), u))| {
            let sig = 1.0 / (1.0 + (-g).exp());
            *du = dy * g * sig;
            *dg = if wrong {
                dy * u * sig
            } else {
                dy * u * sig * (1.0 + g * (1.0 - sig))
            };
        });
    (dg, du)
}

/// Causal attention over a batch, keeping the softmax weights.
///
/// q is [batch * seq, heads * d], k and v are [batch * seq, kv_heads * d].
/// Returns the output [batch * seq, heads * d] and the weights
/// [batch, heads, seq, seq] (zero above the diagonal).
#[allow(clippy::too_many_arguments)]
fn attention_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (qs, ks) = (heads * d, kv_heads * d);
    let group = heads / kv_heads;
    let scale = 1.0 / (d as f32).sqrt();
    let mut probs = vec![0.0f32; batch * heads * seq * seq];
    let outs: Vec<Vec<f32>> = probs
        .par_chunks_mut(seq * seq)
        .enumerate()
        .map(|(bh, p)| {
            let (b, hd) = (bh / heads, bh % heads);
            let kh = hd / group;
            let mut out = vec![0.0f32; seq * d];
            for t in 0..seq {
                let qv = &q[(b * seq + t) * qs + hd * d..][..d];
                let row = &mut p[t * seq..t * seq + t + 1];
                for (s, r) in row.iter_mut().enumerate() {
                    *r = ops::dot(qv, &k[(b * seq + s) * ks + kh * d..][..d]) * scale;
                }
                ops::softmax(row);
                let o = &mut out[t * d..(t + 1) * d];
                for (s, &w) in row.iter().enumerate() {
                    let vv = &v[(b * seq + s) * ks + kh * d..][..d];
                    o.iter_mut().zip(vv).for_each(|(o, v)| *o += w * v);
                }
            }
            out
        })
        .collect();
    let mut ctx = vec![0.0f32; batch * seq * qs];
    for (bh, out) in outs.iter().enumerate() {
        let (b, hd) = (bh / heads, bh % heads);
        for t in 0..seq {
            ctx[(b * seq + t) * qs + hd * d..][..d].copy_from_slice(&out[t * d..(t + 1) * d]);
        }
    }
    (ctx, probs)
}

/// Gradients of causal attention, for one batch of sequences.
///
/// Per head, with S = Q K^T * scale, P = softmax(S) row by row, O = P V:
///
///   dV = P^T dO
///   dP = dO V^T
///   dS = P * (dP - rowsum(P * dP))      (the softmax's gradient)
///   dQ = dS K * scale
///   dK = dS^T Q * scale
///
/// Several query heads share one key/value head (grouped-query attention),
/// so dK and dV add up over every query head in the group. Each task takes
/// one key/value head, so no two tasks write the same memory.
#[allow(clippy::too_many_arguments)]
fn attention_backward(
    d_out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (qs, ks) = (heads * d, kv_heads * d);
    let group = heads / kv_heads;
    let scale = 1.0 / (d as f32).sqrt();
    let softmax_bug = bug("softmax_rowsum");
    let gqa_bug = bug("gqa_sum");

    // For each (batch, kv head): dQ for its query heads, and its dK, dV.
    let blocks: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..batch * kv_heads)
        .into_par_iter()
        .map(|bk| {
            let (b, kh) = (bk / kv_heads, bk % kv_heads);
            let mut dq = vec![0.0f32; group * seq * d];
            let mut dk = vec![0.0f32; seq * d];
            let mut dv = vec![0.0f32; seq * d];
            let mut ds = vec![0.0f32; seq];
            for g in 0..group {
                let hd = kh * group + g;
                let p = &probs[(b * heads + hd) * seq * seq..][..seq * seq];
                let mut dk_head = vec![0.0f32; seq * d];
                for t in 0..seq {
                    let dov = &d_out[(b * seq + t) * qs + hd * d..][..d];
                    let qv = &q[(b * seq + t) * qs + hd * d..][..d];
                    let pr = &p[t * seq..t * seq + t + 1];
                    let ds = &mut ds[..t + 1];
                    // dP[t, s] = dO[t] . V[s], and dV[s] += P[t, s] dO[t].
                    let mut rowsum = 0.0f32;
                    for s in 0..=t {
                        let vv = &v[(b * seq + s) * ks + kh * d..][..d];
                        ds[s] = ops::dot(dov, vv);
                        rowsum += pr[s] * ds[s];
                        dv[s * d..(s + 1) * d]
                            .iter_mut()
                            .zip(dov)
                            .for_each(|(a, x)| *a += pr[s] * x);
                    }
                    if softmax_bug {
                        rowsum = 0.0;
                    }
                    let dqt = &mut dq[(g * seq + t) * d..][..d];
                    for s in 0..=t {
                        let dsc = pr[s] * (ds[s] - rowsum) * scale;
                        let kv_ = &k[(b * seq + s) * ks + kh * d..][..d];
                        dqt.iter_mut().zip(kv_).for_each(|(a, x)| *a += dsc * x);
                        dk_head[s * d..(s + 1) * d]
                            .iter_mut()
                            .zip(qv)
                            .for_each(|(a, x)| *a += dsc * x);
                    }
                }
                if gqa_bug {
                    // Keep only the last query head's share instead of the sum.
                    dk = dk_head;
                } else {
                    add(&mut dk, &dk_head);
                }
            }
            (dq, dk, dv)
        })
        .collect();

    let mut dq = vec![0.0f32; batch * seq * qs];
    let mut dk = vec![0.0f32; batch * seq * ks];
    let mut dv = vec![0.0f32; batch * seq * ks];
    for (bk, (bq, bkk, bv)) in blocks.iter().enumerate() {
        let (b, kh) = (bk / kv_heads, bk % kv_heads);
        for t in 0..seq {
            let row = b * seq + t;
            for g in 0..group {
                let hd = kh * group + g;
                dq[row * qs + hd * d..][..d].copy_from_slice(&bq[(g * seq + t) * d..][..d]);
            }
            dk[row * ks + kh * d..][..d].copy_from_slice(&bkk[t * d..(t + 1) * d]);
            dv[row * ks + kh * d..][..d].copy_from_slice(&bv[t * d..(t + 1) * d]);
        }
    }
    (dq, dk, dv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::params::Params;

    fn tiny() -> Net {
        let shape = Shape {
            vocab: 37,
            hidden: 16,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            inter: 24,
        };
        let mut params = Params::init(shape, 1);
        // Norm weights of exactly 1 would hide a missing norm-weight term.
        let mut rng = crate::sampler::Rng::new(9);
        for v in params.data.iter_mut() {
            *v += 0.05 * super::super::params::normal(&mut rng);
        }
        Net::new(shape, params, 10000.0, 1e-5)
    }

    /// Finite differences: nudge a weight up and down and see how the loss
    /// moves. Slow and only roughly accurate in f32, so this only checks a
    /// few weights; harness/check_grads.py checks every one against PyTorch.
    #[test]
    fn gradients_match_finite_differences() {
        let mut net = tiny();
        let (batch, seq) = (2, 5);
        let tokens: Vec<u32> = (0..batch * seq).map(|i| (i * 7 % 37) as u32).collect();
        let targets: Vec<u32> = (0..batch * seq).map(|i| (i * 11 % 37) as u32).collect();
        let f = net.forward(&tokens, batch, seq);
        let (_, dl) = net.loss(&f, &targets, 1.0);
        let mut grads = vec![0.0f32; net.params.count()];
        net.backward(f, &tokens, dl, &mut grads, &mut |_, _, _| {});

        let mut rng = crate::sampler::Rng::new(3);
        for spec in net.params.specs.clone() {
            for _ in 0..3 {
                let i = spec.offset + (rng.next_u64() as usize % spec.len);
                let orig = net.params.data[i];
                let e = 1e-2;
                net.params.data[i] = orig + e;
                let up = net.eval_loss(&tokens, &targets, batch, seq) as f64;
                net.params.data[i] = orig - e;
                let down = net.eval_loss(&tokens, &targets, batch, seq) as f64;
                net.params.data[i] = orig;
                let numeric = (up - down) / (2.0 * e as f64);
                let got = grads[i] as f64;
                assert!(
                    (numeric - got).abs() <= 2e-3 + 0.05 * got.abs(),
                    "{}: backward {got:.6}, finite difference {numeric:.6}",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn transpose_round_trips() {
        let a: Vec<f32> = (0..35 * 70).map(|i| i as f32).collect();
        let t = transpose(&a, 35, 70);
        assert_eq!(t[3 * 35 + 2], a[2 * 70 + 3]);
        assert_eq!(transpose(&t, 70, 35), a);
    }
}
