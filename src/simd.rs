//! NEON kernels for the CPU matmuls (Arm only; other CPUs use the plain loops
//! in ops.rs and weights.rs).
//!
//! One dot product keeps 8 running sums, which is 2 vector registers. Each add
//! has to wait for the one before it, so a single dot product leaves most of
//! the core's 4 vector units idle. The kernels here run several dot products
//! side by side to fill them. Inside each dot product the additions are the
//! same ones in the same order as `ops::dot`, and multiply and add stay
//! separate instructions, so every result is identical to the last bit.

use std::arch::aarch64::*;

use crate::weights::Q4_GROUP;

/// Weight rows handled together when there is one input row.
pub const ROWS: usize = 4;

/// The sum `ops::dot` computes: 8 running sums in order, then the tail.
#[inline(always)]
unsafe fn finish(lo: float32x4_t, hi: float32x4_t, tail: f32) -> f32 {
    let mut acc = [0.0f32; 8];
    unsafe {
        vst1q_f32(acc.as_mut_ptr(), lo);
        vst1q_f32(acc.as_mut_ptr().add(4), hi);
    }
    acc.iter().sum::<f32>() + tail
}

/// out[c][r] = dot(x row r, w row c) for R input rows and C weight rows.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // r also picks the row of x
unsafe fn tile<const R: usize, const C: usize>(x: *const f32, w: *const f32, k: usize) -> [[f32; R]; C] {
    unsafe {
        let mut lo = [[vdupq_n_f32(0.0); R]; C];
        let mut hi = [[vdupq_n_f32(0.0); R]; C];
        let mut i = 0;
        while i + 8 <= k {
            let wl: [float32x4_t; C] = std::array::from_fn(|c| vld1q_f32(w.add(c * k + i)));
            for r in 0..R {
                let xl = vld1q_f32(x.add(r * k + i));
                for c in 0..C {
                    lo[c][r] = vaddq_f32(lo[c][r], vmulq_f32(xl, wl[c]));
                }
            }
            let wh: [float32x4_t; C] = std::array::from_fn(|c| vld1q_f32(w.add(c * k + i + 4)));
            for r in 0..R {
                let xh = vld1q_f32(x.add(r * k + i + 4));
                for c in 0..C {
                    hi[c][r] = vaddq_f32(hi[c][r], vmulq_f32(xh, wh[c]));
                }
            }
            i += 8;
        }
        std::array::from_fn(|c| {
            std::array::from_fn(|r| {
                let tail: f32 = (i..k).map(|j| *x.add(r * k + j) * *w.add(c * k + j)).sum();
                finish(lo[c][r], hi[c][r], tail)
            })
        })
    }
}

/// out[c * n + r] = dot(x row r, w row c), for all n rows of x ([n, k]) and
/// all rows of w ([_, k]).
pub fn dot_many(x: &[f32], n: usize, w: &[f32], k: usize, out: &mut [f32]) {
    // Enough input rows to fill part of the L2 cache, reused for every
    // weight row before moving on.
    const BLOCK: usize = 32;
    let m = w.len() / k;
    assert!(x.len() == n * k && w.len() == m * k && out.len() == m * n);
    for from in (0..n).step_by(BLOCK) {
        let to = (from + BLOCK).min(n);
        let mut c = 0;
        while c < m {
            let cols = (m - c).min(2);
            let mut r = from;
            while r < to {
                let rows = if to - r >= 4 { 4 } else { 1 };
                // Safety: the assert above keeps every row in bounds.
                unsafe {
                    let (xp, wp) = (x.as_ptr().add(r * k), w.as_ptr().add(c * k));
                    let mut put = |j: usize, vals: &[f32]| {
                        out[(c + j) * n + r..(c + j) * n + r + vals.len()].copy_from_slice(vals)
                    };
                    match (rows, cols) {
                        (4, 2) => tile::<4, 2>(xp, wp, k).iter().enumerate().for_each(|(j, v)| put(j, v)),
                        (4, _) => tile::<4, 1>(xp, wp, k).iter().enumerate().for_each(|(j, v)| put(j, v)),
                        (_, 2) => tile::<1, 2>(xp, wp, k).iter().enumerate().for_each(|(j, v)| put(j, v)),
                        (_, _) => tile::<1, 1>(xp, wp, k).iter().enumerate().for_each(|(j, v)| put(j, v)),
                    }
                }
                r += rows;
            }
            c += cols;
        }
    }
}

/// `ROWS` rows of weights dotted with one x. `load(row, i)` returns weights
/// i..i + 8 of a row as f32.
#[inline(always)]
unsafe fn rows_dot(
    x: &[f32],
    load: impl Fn(usize, usize) -> (float32x4_t, float32x4_t),
    tail: impl Fn(usize, usize) -> f32,
) -> [f32; ROWS] {
    let k = x.len();
    unsafe {
        let mut lo = [vdupq_n_f32(0.0); ROWS];
        let mut hi = [vdupq_n_f32(0.0); ROWS];
        let mut i = 0;
        while i + 8 <= k {
            let xl = vld1q_f32(x.as_ptr().add(i));
            let xh = vld1q_f32(x.as_ptr().add(i + 4));
            for r in 0..ROWS {
                let (wl, wh) = load(r, i);
                lo[r] = vaddq_f32(lo[r], vmulq_f32(xl, wl));
                hi[r] = vaddq_f32(hi[r], vmulq_f32(xh, wh));
            }
            i += 8;
        }
        std::array::from_fn(|r| finish(lo[r], hi[r], (i..k).map(|j| x[j] * tail(r, j)).sum()))
    }
}

/// Row r starts at w[r * stride].
pub fn dot_rows_f32(w: &[f32], stride: usize, x: &[f32]) -> [f32; ROWS] {
    let k = x.len();
    assert!(w.len() >= (ROWS - 1) * stride + k);
    let p = w.as_ptr();
    // Safety: rows_dot only asks for i + 8 <= k.
    unsafe {
        rows_dot(
            x,
            |r, i| (vld1q_f32(p.add(r * stride + i)), vld1q_f32(p.add(r * stride + i + 4))),
            |r, j| w[r * stride + j],
        )
    }
}

pub fn dot_rows_bf16(w: &[u16], x: &[f32]) -> [f32; ROWS] {
    let k = x.len();
    assert_eq!(w.len(), ROWS * k);
    let p = w.as_ptr();
    // Safety: rows_dot only asks for i + 8 <= k.
    unsafe {
        rows_dot(
            x,
            |r, i| {
                let b = vld1q_u16(p.add(r * k + i));
                (
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b))),
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(b)),
                )
            },
            |r, j| f32::from_bits((w[r * k + j] as u32) << 16),
        )
    }
}

/// The caller multiplies each result by its row's scale.
pub fn dot_rows_q8(w: &[i8], x: &[f32]) -> [f32; ROWS] {
    let k = x.len();
    assert_eq!(w.len(), ROWS * k);
    let p = w.as_ptr();
    // Safety: rows_dot only asks for i + 8 <= k.
    unsafe {
        rows_dot(
            x,
            |r, i| widen_i8(vld1_s8(p.add(r * k + i))),
            |r, j| w[r * k + j] as f32,
        )
    }
}

#[inline(always)]
unsafe fn widen_i8(b: int8x8_t) -> (float32x4_t, float32x4_t) {
    unsafe {
        let s = vmovl_s8(b);
        (
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))),
            vcvtq_f32_s32(vmovl_high_s16(s)),
        )
    }
}

/// The int4 version. Each group of 32 weights is its own dot product, scaled
/// and added to the row's total. The 4 rows' running sums are transposed so
/// that the final additions also run 4 rows at a time.
pub fn dot_rows_q4(packed: &[u8], scales: &[f32], x: &[f32]) -> [f32; ROWS] {
    let groups = x.len() / Q4_GROUP;
    let row_bytes = groups * Q4_GROUP / 2;
    assert!(packed.len() == ROWS * row_bytes && scales.len() == ROWS * groups);
    // Safety: the assert above keeps every group in bounds.
    unsafe {
        let mut total = vdupq_n_f32(0.0);
        for g in 0..groups {
            let xp = x.as_ptr().add(g * Q4_GROUP);
            let xs: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(xp.add(4 * i)));
            let mut lo = [vdupq_n_f32(0.0); ROWS];
            let mut hi = [vdupq_n_f32(0.0); ROWS];
            for r in 0..ROWS {
                let b = vld1q_u8(packed.as_ptr().add(r * row_bytes + g * Q4_GROUP / 2));
                let eight = vdupq_n_s8(8);
                let first = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, vdupq_n_u8(15))), eight);
                let second = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(b)), eight);
                let parts = [
                    vget_low_s8(first),
                    vget_high_s8(first),
                    vget_low_s8(second),
                    vget_high_s8(second),
                ];
                for (j, part) in parts.into_iter().enumerate() {
                    let (wl, wh) = widen_i8(part);
                    lo[r] = vaddq_f32(lo[r], vmulq_f32(wl, xs[2 * j]));
                    hi[r] = vaddq_f32(hi[r], vmulq_f32(wh, xs[2 * j + 1]));
                }
            }
            let mut sum = vdupq_n_f32(-0.0);
            for part in transpose(lo).into_iter().chain(transpose(hi)) {
                sum = vaddq_f32(sum, part);
            }
            let s = [0, 1, 2, 3].map(|r| *scales.get_unchecked(r * groups + g));
            total = vaddq_f32(total, vmulq_f32(sum, vld1q_f32(s.as_ptr())));
        }
        let mut out = [0.0; ROWS];
        vst1q_f32(out.as_mut_ptr(), total);
        out
    }
}

#[inline(always)]
unsafe fn transpose(a: [float32x4_t; 4]) -> [float32x4_t; 4] {
    unsafe {
        let f = |v| vreinterpretq_f64_f32(v);
        let t = |v| vreinterpretq_f32_f64(v);
        let (p, q) = (vtrn1q_f32(a[0], a[1]), vtrn2q_f32(a[0], a[1]));
        let (r, s) = (vtrn1q_f32(a[2], a[3]), vtrn2q_f32(a[2], a[3]));
        [
            t(vtrn1q_f64(f(p), f(r))),
            t(vtrn1q_f64(f(q), f(s))),
            t(vtrn2q_f64(f(p), f(r))),
            t(vtrn2q_f64(f(q), f(s))),
        ]
    }
}

pub fn transpose4(rows: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    // Safety: every load and store is one [f32; 4].
    unsafe {
        let cols = transpose(rows.map(|r| vld1q_f32(r.as_ptr())));
        cols.map(|c| {
            let mut out = [0.0; 4];
            vst1q_f32(out.as_mut_ptr(), c);
            out
        })
    }
}
