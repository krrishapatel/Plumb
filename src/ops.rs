//! The math. Every function here works on plain f32 slices in row-major
//! order: a matrix with `rows` rows and `cols` columns stores element
//! (r, c) at index r * cols + c.
//!
//! Nothing here is clever yet. The goal for milestone 1 is to be correct
//! and easy to read. Speed comes later (milestones 3 and 5).

use rayon::prelude::*;

use crate::weights::Weight;

/// Dot product with 8 separate running sums.
///
/// A single running sum forces the CPU to wait for each add to finish
/// before starting the next. Eight independent sums let the compiler use
/// SIMD (NEON on Apple Silicon) and keep several adds in flight. It also
/// changes the order of the additions compared to PyTorch, which is one
/// reason our numbers differ from PyTorch in the last few bits.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let tail: f32 = chunks_a
        .remainder()
        .iter()
        .zip(chunks_b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// A linear layer: y = x @ W^T + b.
///
/// x is [n, k] (n tokens, k input features).
/// W is [m, k], stored the way PyTorch's nn.Linear stores it: one row per
///   output feature. That layout means each output is a dot product of two
///   contiguous rows, which is friendly to the cache. W can be in any
///   storage format (see weights.rs); each row is widened to f32 once into
///   a small buffer, then dotted with all n input rows.
/// b is [m] or absent.
/// Returns y as [n, m].
///
/// The work is split across CPU cores by output feature, in blocks of 16
/// rows, using rayon's thread pool (threads are started once, not per
/// call). Each block fills its own contiguous slice of y transposed
/// ([m, n]), so no two threads write the same memory. Then we transpose back.
pub fn linear(x: &[f32], n: usize, w: &Weight, b: Option<&[f32]>) -> Vec<f32> {
    let (m, k) = (w.rows, w.cols);
    assert_eq!(x.len(), n * k, "x has wrong size");
    if let Some(b) = b {
        assert_eq!(b.len(), m, "bias has wrong size");
    }

    const ROWS_PER_TASK: usize = 16;
    // With few input rows, read each weight straight from its stored
    // format. With many, widen each weight row once and reuse it.
    const FUSED_MAX_ROWS: usize = 4;
    let mut yt = vec![0.0f32; m * n];
    yt.par_chunks_mut(ROWS_PER_TASK * n)
        .enumerate()
        .for_each(|(task, chunk)| {
            let mut w_row = if n > FUSED_MAX_ROWS {
                vec![0.0f32; k]
            } else {
                Vec::new()
            };
            for (local, out_row) in chunk.chunks_mut(n).enumerate() {
                let j = task * ROWS_PER_TASK + local;
                let bias = b.map_or(0.0, |b| b[j]);
                if n <= FUSED_MAX_ROWS {
                    for (r, out) in out_row.iter_mut().enumerate() {
                        *out = w.dot_row(j, &x[r * k..(r + 1) * k]) + bias;
                    }
                } else {
                    w.row_f32(j, &mut w_row);
                    for (r, out) in out_row.iter_mut().enumerate() {
                        *out = dot(&x[r * k..(r + 1) * k], &w_row) + bias;
                    }
                }
            }
        });

    if n == 1 {
        return yt;
    }
    let mut y = vec![0.0f32; n * m];
    for j in 0..m {
        for r in 0..n {
            y[r * m + j] = yt[j * n + r];
        }
    }
    y
}

/// RMSNorm, applied to each row of x (each token) independently:
///
///   y = x / sqrt(mean(x^2) + eps) * weight
///
/// It rescales every token's vector to a standard size, then lets the
/// model re-weight each feature. Unlike LayerNorm there is no mean
/// subtraction and no bias.
///
/// The sum of squares is added up in f64. Qwen's residual stream has a
/// few huge values (one is about 1657, so its square is about 2.7 million).
/// In a plain f32 running sum, every small square added after that loses
/// its low bits. The correctness harness caught this: our first version,
/// summing in f32, was up to 14x less accurate than PyTorch at this step.
/// llama.cpp also sums in f64 here. It costs nothing that matters: 896
/// adds per token.
pub fn rms_norm(x: &[f32], dim: usize, weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(weight.len(), dim);
    let mut out = vec![0.0f32; x.len()];
    for (row, out_row) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let sum_sq: f64 = row.iter().map(|&v| v as f64 * v as f64).sum();
        // The scale is also computed in f64 and rounded once at the end.
        // In f32, sqrt and then divide would round twice.
        let scale = (1.0 / (sum_sq / dim as f64 + eps as f64).sqrt()) as f32;
        for i in 0..dim {
            out_row[i] = row[i] * scale * weight[i];
        }
    }
    out
}

/// The rotation frequencies used by RoPE, one per pair of dimensions.
///
///   inv_freq[i] = 1 / theta^(2i / head_dim)
///
/// Low i rotates fast, high i rotates slowly. We compute this in f32 the
/// same way Hugging Face does, so our angles match theirs bit for bit.
pub fn rope_inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect()
}

/// Rotary position embedding (RoPE), applied in place.
///
/// x is [n, heads * head_dim]. For the token at position p, each head's
/// vector is split into two halves, and dimension i is paired with
/// dimension i + head_dim/2. Each pair is rotated by angle p * inv_freq[i]:
///
///   a' = a * cos - b * sin
///   b' = b * cos + a * sin
///
/// After this, the dot product of a query at position p with a key at
/// position q depends only on p - q. That is how attention learns about
/// relative order without any separate position vector.
///
/// Note: some implementations pair neighbors (0,1), (2,3), ... instead of
/// halves. Qwen and Llama in Hugging Face use halves. Getting this wrong
/// still produces plausible-looking text, which is exactly the kind of bug
/// the layer-by-layer harness exists to catch.
pub fn apply_rope(x: &mut [f32], n: usize, heads: usize, head_dim: usize, start_pos: usize, inv_freq: &[f32]) {
    assert_eq!(x.len(), n * heads * head_dim);
    let half = head_dim / 2;
    for t in 0..n {
        let pos = (start_pos + t) as f32;
        for h in 0..heads {
            let base = t * heads * head_dim + h * head_dim;
            for i in 0..half {
                let angle = pos * inv_freq[i];
                let (sin, cos) = angle.sin_cos();
                let a = x[base + i];
                let b = x[base + i + half];
                x[base + i] = a * cos - b * sin;
                x[base + i + half] = b * cos + a * sin;
            }
        }
    }
}

/// Softmax over a slice, in place. Subtracting the max first keeps exp()
/// from overflowing; it does not change the result.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Causal self-attention with grouped-query attention (GQA).
///
/// q is [n, q_heads * d]: queries for n new tokens at positions
///   start, start+1, ..., start+n-1.
/// k and v are [start + n, kv_heads * d]: keys and values for every
///   position so far (the KV cache plus the new tokens).
/// Returns [n, q_heads * d].
///
/// For each query head and each new token at position p:
///   1. score every position s <= p: (q . k_s) / sqrt(d)
///   2. softmax the scores into weights that sum to 1
///   3. output = weighted sum of the v_s vectors
///
/// "Causal" means a token never looks at positions after it.
/// GQA means several query heads share one key/value head. Qwen2.5-0.5B
/// has 14 query heads and 2 kv heads, so heads 0..6 read kv head 0 and
/// heads 7..13 read kv head 1. This makes the KV cache 7x smaller.
///
/// Heads are independent, so they run in parallel.
#[allow(clippy::too_many_arguments)]
pub fn causal_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    start: usize,
    q_heads: usize,
    kv_heads: usize,
    d: usize,
) -> Vec<f32> {
    let total = start + n;
    assert_eq!(q.len(), n * q_heads * d);
    assert_eq!(k.len(), total * kv_heads * d);
    assert_eq!(v.len(), total * kv_heads * d);
    let group = q_heads / kv_heads;
    let scale = 1.0 / (d as f32).sqrt();
    let q_stride = q_heads * d;
    let kv_stride = kv_heads * d;

    // One [n, d] block per head, computed in parallel, then interleaved.
    let per_head: Vec<Vec<f32>> = (0..q_heads)
        .into_par_iter()
        .map(|h| {
            let kvh = h / group;
            let mut out = vec![0.0f32; n * d];
            let mut scores = vec![0.0f32; total];
            for t in 0..n {
                let p = start + t;
                let q_vec = &q[t * q_stride + h * d..t * q_stride + (h + 1) * d];
                for s in 0..=p {
                    let k_vec = &k[s * kv_stride + kvh * d..s * kv_stride + (kvh + 1) * d];
                    scores[s] = dot(q_vec, k_vec) * scale;
                }
                softmax(&mut scores[..=p]);
                let o = &mut out[t * d..(t + 1) * d];
                for s in 0..=p {
                    let w = scores[s];
                    let v_vec = &v[s * kv_stride + kvh * d..s * kv_stride + (kvh + 1) * d];
                    for i in 0..d {
                        o[i] += w * v_vec[i];
                    }
                }
            }
            out
        })
        .collect();

    let mut out = vec![0.0f32; n * q_stride];
    for (h, block) in per_head.iter().enumerate() {
        for t in 0..n {
            out[t * q_stride + h * d..t * q_stride + (h + 1) * d].copy_from_slice(&block[t * d..(t + 1) * d]);
        }
    }
    out
}

/// SiLU (also called swish): x * sigmoid(x). A smooth version of ReLU.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Format;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + b.abs())
    }

    #[test]
    fn dot_matches_simple_loop_for_odd_lengths() {
        for len in [0, 1, 7, 8, 9, 31, 64, 897] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32 * 0.11).cos()).collect();
            let expect: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            assert!(close(dot(&a, &b), expect as f32, 1e-5), "len {len}");
        }
    }

    #[test]
    fn linear_matches_naive_triple_loop() {
        // Big enough to take the multi-threaded path.
        let (n, k, m) = (5, 130, 600);
        let x: Vec<f32> = (0..n * k).map(|i| ((i * 7 % 13) as f32 - 6.0) / 10.0).collect();
        let w: Vec<f32> = (0..m * k).map(|i| ((i * 5 % 11) as f32 - 5.0) / 10.0).collect();
        let b: Vec<f32> = (0..m).map(|i| i as f32 / 100.0).collect();
        let y = linear(&x, n, &Weight::new(w.clone(), m, k, Format::F32), Some(&b));
        for r in 0..n {
            for j in 0..m {
                let mut s = b[j] as f64;
                for c in 0..k {
                    s += x[r * k + c] as f64 * w[j * k + c] as f64;
                }
                assert!(close(y[r * m + j], s as f32, 1e-5), "({r},{j})");
            }
        }
    }

    #[test]
    fn rms_norm_gives_unit_rms_with_unit_weight() {
        let x = vec![3.0, 4.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let y = rms_norm(&x, 4, &[1.0; 4], 0.0);
        // Row 1: rms = sqrt((9+16)/4) = 2.5, so y = x / 2.5.
        assert_eq!(&y[..4], &[1.2, 1.6, 0.0, 0.0]);
        assert_eq!(&y[4..], &[1.0; 4]);
    }

    #[test]
    fn rope_is_identity_at_position_zero_and_preserves_length() {
        let d = 8;
        let inv = rope_inv_freq(d, 10000.0);
        let orig: Vec<f32> = (0..2 * d).map(|i| i as f32 - 3.0).collect();

        let mut x = orig.clone();
        apply_rope(&mut x, 1, 2, d, 0, &inv);
        assert_eq!(x, orig);

        let mut x = orig.clone();
        apply_rope(&mut x, 1, 2, d, 17, &inv);
        let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
        assert!(close(norm(&x[..d]), norm(&orig[..d]), 1e-5));
        assert!(close(norm(&x[d..]), norm(&orig[d..]), 1e-5));
        assert_ne!(x, orig);
    }

    #[test]
    fn rope_scores_depend_only_on_relative_position() {
        let d = 16;
        let inv = rope_inv_freq(d, 10000.0);
        let q: Vec<f32> = (0..d).map(|i| (i as f32).sin()).collect();
        let k: Vec<f32> = (0..d).map(|i| (i as f32).cos()).collect();
        let score = |pq: usize, pk: usize| {
            let (mut q2, mut k2) = (q.clone(), k.clone());
            apply_rope(&mut q2, 1, 1, d, pq, &inv);
            apply_rope(&mut k2, 1, 1, d, pk, &inv);
            dot(&q2, &k2)
        };
        assert!(close(score(5, 2), score(13, 10), 1e-4));
        assert!(close(score(9, 9), score(0, 0), 1e-4));
    }

    #[test]
    fn softmax_sums_to_one_and_survives_large_inputs() {
        let mut x = vec![1000.0, 1001.0, 1002.0];
        softmax(&mut x);
        assert!(close(x.iter().sum(), 1.0, 1e-6));
        assert!(x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn attention_first_token_returns_its_own_value() {
        // Token 0 can only attend to itself, so its output equals v_0.
        let (n, d) = (3, 4);
        let q: Vec<f32> = (0..n * 2 * d).map(|i| i as f32 * 0.1).collect();
        let k: Vec<f32> = (0..n * d).map(|i| (i as f32).sin()).collect();
        let v: Vec<f32> = (0..n * d).map(|i| i as f32).collect();
        let out = causal_attention(&q, &k, &v, n, 0, 2, 1, d);
        // Both query heads share the single kv head.
        assert_eq!(&out[0..d], &v[0..d]);
        assert_eq!(&out[d..2 * d], &v[0..d]);
    }

    #[test]
    fn attention_with_equal_scores_averages_values() {
        // All-zero queries give every key the same score, so token t's
        // output is the plain average of v_0..v_t.
        let (n, d) = (4, 2);
        let q = vec![0.0; n * d];
        let k: Vec<f32> = (0..n * d).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..n * d).map(|i| i as f32).collect();
        let out = causal_attention(&q, &k, &v, n, 0, 1, 1, d);
        // v rows: [0,1], [2,3], [4,5], [6,7]. Average of first 3 = [2,3].
        assert!(close(out[2 * d], 2.0, 1e-6) && close(out[2 * d + 1], 3.0, 1e-6));
    }

    #[test]
    fn attention_with_cache_matches_attention_without() {
        // Processing 5 tokens at once must equal processing 3, then 2 more
        // with the first 3 already in the cache. This is the KV cache's
        // whole promise.
        let (n, qh, kvh, d) = (5, 4, 2, 8);
        let q: Vec<f32> = (0..n * qh * d).map(|i| (i as f32 * 0.31).sin()).collect();
        let k: Vec<f32> = (0..n * kvh * d).map(|i| (i as f32 * 0.17).cos()).collect();
        let v: Vec<f32> = (0..n * kvh * d).map(|i| (i as f32 * 0.07).sin()).collect();
        let full = causal_attention(&q, &k, &v, n, 0, qh, kvh, d);
        let tail = causal_attention(&q[3 * qh * d..], &k, &v, 2, 3, qh, kvh, d);
        assert_eq!(&full[3 * qh * d..], &tail[..]);
    }

    #[test]
    fn silu_known_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!(close(silu(1.0), 0.731_058_6, 1e-6));
        assert!(silu(-20.0).abs() < 1e-7);
    }
}
