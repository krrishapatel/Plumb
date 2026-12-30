//! How a weight matrix is stored in memory.
//!
//! Every matrix is [rows, cols] in row-major order, one row per output
//! feature (the nn.Linear layout). The formats trade memory for accuracy:
//!
//!   F32   4 bytes per weight. What milestone 1 used.
//!   Bf16  2 bytes. The file's own format. Widening bf16 to f32 is exact,
//!         so this gives bit-identical results to F32 with half the memory.
//!   Q8    1 byte + one f32 scale per row.
//!   Q4    half a byte + one f32 scale per group of 32 weights.
//!
//! When generating one token at a time, the CPU spends most of its time
//! reading weights from memory, not multiplying. So fewer bytes per weight
//! means more tokens per second, as long as accuracy holds up.
//!
//! The math code never sees these formats. It asks for one row at a time
//! as f32 (`row_f32`), into a small buffer that stays in the L1 cache, and
//! then does an ordinary f32 dot product.

use rayon::prelude::*;

/// Weights per quantization group in Q4. Same as llama.cpp's Q4_0.
pub const Q4_GROUP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    F32,
    Bf16,
    Q8,
    Q4,
}

impl Format {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "f32" => Format::F32,
            "bf16" => Format::Bf16,
            "q8" | "int8" => Format::Q8,
            "q4" | "int4" => Format::Q4,
            _ => return None,
        })
    }
}

pub enum Data {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    /// One signed byte per weight, one scale per row: w = q * scale.
    Q8 {
        q: Vec<i8>,
        scales: Vec<f32>,
    },
    /// Two weights per byte, stored as q + 8 so each nibble is 0..15. One
    /// scale per group of 32: w = (nibble - 8) * scale. Within a group,
    /// byte i holds weight i in its low nibble and weight i + 16 in its high
    /// nibble (the same layout as llama.cpp's Q4_0). That way all 16 low
    /// nibbles unpack to one contiguous run of weights and all 16 high
    /// nibbles to another, which the CPU can do with vector instructions.
    Q4 {
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
}

pub struct Weight {
    pub rows: usize,
    pub cols: usize,
    pub data: Data,
}

impl Weight {
    pub fn new(values: Vec<f32>, rows: usize, cols: usize, format: Format) -> Self {
        assert_eq!(values.len(), rows * cols);
        let data = match format {
            Format::F32 => Data::F32(values),
            Format::Bf16 => Data::Bf16(values.iter().map(|v| f32_to_bf16(*v)).collect()),
            Format::Q8 => quantize_q8(&values, rows, cols),
            Format::Q4 => quantize_q4(&values, cols),
        };
        Weight { rows, cols, data }
    }

    /// Wrap bf16 bits as they come from the file.
    pub fn from_bf16_bits(bits: Vec<u16>, rows: usize, cols: usize) -> Self {
        assert_eq!(bits.len(), rows * cols);
        Weight {
            rows,
            cols,
            data: Data::Bf16(bits),
        }
    }

    pub fn format(&self) -> Format {
        match self.data {
            Data::F32(_) => Format::F32,
            Data::Bf16(_) => Format::Bf16,
            Data::Q8 { .. } => Format::Q8,
            Data::Q4 { .. } => Format::Q4,
        }
    }

    /// Write row `r` into `out` as f32.
    #[inline]
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        debug_assert_eq!(out.len(), c);
        match &self.data {
            Data::F32(v) => out.copy_from_slice(&v[r * c..(r + 1) * c]),
            Data::Bf16(v) => {
                for (o, b) in out.iter_mut().zip(&v[r * c..(r + 1) * c]) {
                    *o = f32::from_bits((*b as u32) << 16);
                }
            }
            Data::Q8 { q, scales } => {
                let s = scales[r];
                for (o, qi) in out.iter_mut().zip(&q[r * c..(r + 1) * c]) {
                    *o = *qi as f32 * s;
                }
            }
            Data::Q4 { packed, scales } => {
                let groups_per_row = c / Q4_GROUP;
                for g in 0..groups_per_row {
                    let gi = r * groups_per_row + g;
                    let s = scales[gi];
                    let bytes = &packed[gi * Q4_GROUP / 2..(gi + 1) * Q4_GROUP / 2];
                    let o = &mut out[g * Q4_GROUP..(g + 1) * Q4_GROUP];
                    for (i, b) in bytes.iter().enumerate() {
                        o[i] = ((b & 0x0f) as i32 - 8) as f32 * s;
                        o[i + Q4_GROUP / 2] = ((b >> 4) as i32 - 8) as f32 * s;
                    }
                }
            }
        }
    }

    /// Dot product of row `r` with `x`, reading the stored format directly.
    ///
    /// This is the decode path. With one input row, each weight is used
    /// once, so widening a whole row into a buffer first (`row_f32`) means
    /// writing and reading it again for nothing. Here each weight is
    /// widened in a register and used right away. Same 8-accumulator
    /// pattern as ops::dot, so the compiler can vectorize it.
    #[inline]
    pub fn dot_row(&self, r: usize, x: &[f32]) -> f32 {
        let c = self.cols;
        debug_assert_eq!(x.len(), c);
        match &self.data {
            Data::F32(v) => crate::ops::dot(&v[r * c..(r + 1) * c], x),
            Data::Bf16(v) => {
                let w = &v[r * c..(r + 1) * c];
                let mut acc = [0.0f32; 8];
                for (xc, wc) in x.chunks_exact(8).zip(w.chunks_exact(8)) {
                    for i in 0..8 {
                        acc[i] += xc[i] * f32::from_bits((wc[i] as u32) << 16);
                    }
                }
                let tail = c - c % 8;
                let rest: f32 = (tail..c).map(|i| x[i] * f32::from_bits((w[i] as u32) << 16)).sum();
                acc.iter().sum::<f32>() + rest
            }
            Data::Q8 { q, scales } => {
                let w = &q[r * c..(r + 1) * c];
                let mut acc = [0.0f32; 8];
                for (xc, wc) in x.chunks_exact(8).zip(w.chunks_exact(8)) {
                    for i in 0..8 {
                        acc[i] += xc[i] * wc[i] as f32;
                    }
                }
                let tail = c - c % 8;
                let rest: f32 = (tail..c).map(|i| x[i] * w[i] as f32).sum();
                (acc.iter().sum::<f32>() + rest) * scales[r]
            }
            Data::Q4 { packed, scales } => {
                // Per group: unpack 32 nibbles into a small f32 array, then
                // an ordinary dot product with the matching 32 inputs, then
                // one multiply by the group's scale. Two simple loops
                // vectorize; one loop doing both does not.
                let groups = c / Q4_GROUP;
                let mut total = 0.0f32;
                let mut w = [0.0f32; Q4_GROUP];
                for g in 0..groups {
                    let gi = r * groups + g;
                    let bytes = &packed[gi * Q4_GROUP / 2..(gi + 1) * Q4_GROUP / 2];
                    let (lo, hi) = w.split_at_mut(Q4_GROUP / 2);
                    for ((l, h), b) in lo.iter_mut().zip(hi.iter_mut()).zip(bytes) {
                        *l = (b & 0x0f) as f32 - 8.0;
                        *h = (b >> 4) as f32 - 8.0;
                    }
                    total += crate::ops::dot(&w, &x[g * Q4_GROUP..(g + 1) * Q4_GROUP]) * scales[gi];
                }
                total
            }
        }
    }

    /// `dot_row` for out.len() rows starting at `first`. On Arm, 4 rows run
    /// side by side (see simd.rs); the results are the same bits either way.
    pub fn dot_rows(&self, first: usize, x: &[f32], out: &mut [f32]) {
        #[allow(unused_mut)]
        let mut done = 0;
        #[cfg(target_arch = "aarch64")]
        {
            use crate::simd;
            let c = self.cols;
            assert_eq!(x.len(), c);
            for four in out.chunks_exact_mut(simd::ROWS) {
                let r = first + done;
                let span = r * c..(r + simd::ROWS) * c;
                let vals = match &self.data {
                    Data::F32(v) => simd::dot_rows_f32(&v[span], c, x),
                    Data::Bf16(v) => simd::dot_rows_bf16(&v[span], x),
                    Data::Q8 { q, scales } => {
                        let raw = simd::dot_rows_q8(&q[span], x);
                        std::array::from_fn(|i| raw[i] * scales[r + i])
                    }
                    Data::Q4 { packed, scales } => simd::dot_rows_q4(
                        &packed[span.start / 2..span.end / 2],
                        &scales[span.start / Q4_GROUP..span.end / Q4_GROUP],
                        x,
                    ),
                };
                four.copy_from_slice(&vals);
                done += simd::ROWS;
            }
        }
        for (i, o) in out.iter_mut().enumerate().skip(done) {
            *o = self.dot_row(first + i, x);
        }
    }

    /// Memory used by the weights, in bytes.
    pub fn bytes(&self) -> usize {
        match &self.data {
            Data::F32(v) => v.len() * 4,
            Data::Bf16(v) => v.len() * 2,
            Data::Q8 { q, scales } => q.len() + scales.len() * 4,
            Data::Q4 { packed, scales } => packed.len() + scales.len() * 4,
        }
    }

    /// The full matrix as f32. Used by tests and the GPU upload.
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        for (r, row) in out.chunks_exact_mut(self.cols).enumerate() {
            self.row_f32(r, row);
        }
        out
    }
}

/// Round to nearest even, the same rounding PyTorch uses for .to(bfloat16).
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits + round) >> 16) as u16
}

/// Symmetric int8, one scale per row. The scale maps the largest |w| in
/// the row to 127, so no value is clipped. Rounding error per weight is at
/// most half a step: scale / 2.
fn quantize_q8(values: &[f32], rows: usize, cols: usize) -> Data {
    let mut q = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(rows);
    for row in values.chunks_exact(cols) {
        let max = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
        scales.push(scale);
        q.extend(row.iter().map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8));
    }
    Data::Q8 { q, scales }
}

/// int4, one scale per group of 32, values -8..7.
///
/// With only 16 levels, one big outlier in a row would waste most levels
/// on every other weight. Small groups keep that damage local, which is why
/// int4 needs groups and int8 can get away with one scale per row.
///
/// Choosing the scale: the simple choice maps the largest |w| to 7 and
/// rounds everything else (`naive_q4_scale`). That wastes level -8, and
/// it is tuned for the one biggest weight instead of the other 31. So we
/// try a range of scales (both signs, so the biggest weight can land on
/// -8) and keep the one with the least squared error. The naive scale is
/// one of the candidates, so this is never worse. Then, with the integers
/// fixed, we refit the scale by least squares, which also can only lower
/// the error. llama.cpp's quantizers use the same search idea.
fn quantize_q4(values: &[f32], cols: usize) -> Data {
    assert!(
        cols.is_multiple_of(Q4_GROUP),
        "Q4 needs cols to be a multiple of {Q4_GROUP}"
    );
    // Groups do not depend on each other, so the cores share them out.
    const GROUPS_PER_TASK: usize = 1024;
    let mut packed = vec![0u8; values.len() / 2];
    let mut scales = vec![0.0f32; values.len() / Q4_GROUP];
    values
        .par_chunks(GROUPS_PER_TASK * Q4_GROUP)
        .zip(packed.par_chunks_mut(GROUPS_PER_TASK * Q4_GROUP / 2))
        .zip(scales.par_chunks_mut(GROUPS_PER_TASK))
        .for_each(|((values, packed), scales)| {
            let groups = values.chunks_exact(Q4_GROUP).zip(packed.chunks_exact_mut(Q4_GROUP / 2));
            for ((group, bytes), out) in groups.zip(scales) {
                let (scale, q) = best_q4_group(group);
                *out = scale;
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = ((q[i] + 8) as u8) | (((q[i + Q4_GROUP / 2] + 8) as u8) << 4);
                }
            }
        });
    Data::Q4 { packed, scales }
}

fn naive_q4_scale(group: &[f32]) -> f32 {
    let max = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if max == 0.0 { 1.0 } else { max / 7.0 }
}

fn q4_round(group: &[f32], scale: f32) -> ([i8; Q4_GROUP], f32) {
    let mut q = [0i8; Q4_GROUP];
    let mut err = 0.0;
    for (qi, &v) in q.iter_mut().zip(group) {
        *qi = (v / scale).round().clamp(-8.0, 7.0) as i8;
        let e = v - *qi as f32 * scale;
        err += e * e;
    }
    (q, err)
}

/// The error `q4_round` would report for 8 scales, side by side. Each scale
/// has its own running sum, so the numbers are the same ones, in the same
/// order, as 8 separate calls.
fn q4_errors(group: &[f32], scales: &[f32; 8]) -> [f32; 8] {
    let mut err = [0.0f32; 8];
    for &v in group {
        for i in 0..8 {
            let e = v - (v / scales[i]).round().clamp(-8.0, 7.0) * scales[i];
            err[i] += e * e;
        }
    }
    err
}

fn best_q4_group(group: &[f32]) -> (f32, [i8; Q4_GROUP]) {
    let naive = naive_q4_scale(group);
    let max = naive * 7.0;
    if max == 0.0 {
        return (naive, q4_round(group, naive).0);
    }
    // The naive scale, then max / L for L from 5.0 to 9.0 in steps of 0.1,
    // both signs. The first of the best wins.
    let mut scales = [naive; 88];
    for i in 0..=40 {
        for (j, sign) in [1.0, -1.0].into_iter().enumerate() {
            scales[1 + 2 * i + j] = sign * max / (5.0 + 0.1 * i as f32);
        }
    }
    let (mut best_scale, mut best_err) = (naive, f32::INFINITY);
    for eight in scales.as_chunks::<8>().0 {
        for (scale, err) in eight.iter().zip(q4_errors(group, eight)) {
            if err < best_err {
                (best_scale, best_err) = (*scale, err);
            }
        }
    }
    let (best_q, _) = q4_round(group, best_scale);
    // Least-squares scale for these integers: minimizes sum (v - s*q)^2.
    let (num, den) = group.iter().zip(&best_q).fold((0.0, 0.0), |(n, d), (&v, &q)| {
        (n + v * q as f32, d + (q as f32).powi(2))
    });
    if den > 0.0 {
        let refit = num / den;
        let err: f32 = group
            .iter()
            .zip(&best_q)
            .map(|(&v, &q)| (v - q as f32 * refit).powi(2))
            .sum();
        if err < best_err {
            best_scale = refit;
        }
    }
    (best_scale, best_q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i as f32 * 0.7).sin() * 0.05) + if i % 97 == 0 { 0.4 } else { 0.0 })
            .collect()
    }

    #[test]
    fn bf16_rounds_like_pytorch() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        // 1 + 2^-8 is exactly halfway between two bf16 values; ties go to even.
        assert_eq!(f32_to_bf16(1.0 + 1.0 / 256.0), 0x3F80);
        assert_eq!(f32_to_bf16(1.0 + 3.0 / 256.0), 0x3F82);
        assert_eq!(f32_to_bf16(-2.5), 0xC020);
    }

    #[test]
    fn f32_and_bf16_round_trip_exactly_when_values_fit() {
        // Values that are already bf16 survive bf16 storage unchanged.
        let vals: Vec<f32> = sample(4, 64)
            .iter()
            .map(|v| f32::from_bits((f32_to_bf16(*v) as u32) << 16))
            .collect();
        assert_eq!(Weight::new(vals.clone(), 4, 64, Format::Bf16).to_f32(), vals);
        assert_eq!(Weight::new(vals.clone(), 4, 64, Format::F32).to_f32(), vals);
    }

    #[test]
    fn q8_error_stays_within_half_a_step() {
        let (rows, cols) = (8, 128);
        let vals = sample(rows, cols);
        let back = Weight::new(vals.clone(), rows, cols, Format::Q8).to_f32();
        for (orig, deq) in vals.chunks(cols).zip(back.chunks(cols)) {
            let step = orig.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            for (a, b) in orig.iter().zip(deq) {
                assert!((a - b).abs() <= step / 2.0 + 1e-7, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn q4_search_never_loses_to_naive_rounding() {
        let (rows, cols) = (8, 128);
        let vals = sample(rows, cols);
        let back = Weight::new(vals.clone(), rows, cols, Format::Q4).to_f32();
        let (mut ours, mut naive) = (0.0f32, 0.0f32);
        for (orig, deq) in vals.chunks(Q4_GROUP).zip(back.chunks(Q4_GROUP)) {
            let e: f32 = orig.iter().zip(deq).map(|(a, b)| (a - b).powi(2)).sum();
            let n = q4_round(orig, naive_q4_scale(orig)).1;
            assert!(e <= n * (1.0 + 1e-5) + 1e-12, "group error {e} worse than naive {n}");
            ours += e;
            naive += n;
        }
        // On this data the search should help noticeably, not just tie.
        assert!(ours < 0.9 * naive, "search error {ours} vs naive {naive}");
    }

    #[test]
    fn fused_dot_matches_widen_then_dot() {
        let (rows, cols) = (5, 96);
        let vals = sample(rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.3).cos()).collect();
        for format in [Format::F32, Format::Bf16, Format::Q8, Format::Q4] {
            let w = Weight::new(vals.clone(), rows, cols, format);
            let mut row = vec![0.0; cols];
            for r in 0..rows {
                w.row_f32(r, &mut row);
                let want: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                let got = w.dot_row(r, &x);
                assert!(
                    (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "{format:?} row {r}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn dot_rows_is_bit_identical_to_dot_row() {
        // 7 rows: one block of 4 and 3 left over. 100 columns leave a tail.
        for (format, cols) in [
            (Format::F32, 100),
            (Format::Bf16, 100),
            (Format::Q8, 100),
            (Format::Q4, 96),
        ] {
            let w = Weight::new(sample(7, cols), 7, cols, format);
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.3).cos() * 3.0).collect();
            let mut got = vec![0.0; 7];
            w.dot_rows(0, &x, &mut got);
            for (r, g) in got.iter().enumerate() {
                assert_eq!(g.to_bits(), w.dot_row(r, &x).to_bits(), "{format:?} row {r}");
            }
        }
    }

    #[test]
    fn memory_per_weight() {
        let vals = sample(16, 256);
        let n = vals.len();
        assert_eq!(Weight::new(vals.clone(), 16, 256, Format::Bf16).bytes(), n * 2);
        assert_eq!(Weight::new(vals.clone(), 16, 256, Format::Q8).bytes(), n + 16 * 4);
        assert_eq!(Weight::new(vals, 16, 256, Format::Q4).bytes(), n / 2 + n / Q4_GROUP * 4);
    }
}
