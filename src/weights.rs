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
    /// Two weights per byte (low nibble first), stored as q + 8 so the
    /// nibble is 0..15. One scale per group of 32: w = (nibble - 8) * scale.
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
                        o[2 * i] = ((b & 0x0f) as i32 - 8) as f32 * s;
                        o[2 * i + 1] = ((b >> 4) as i32 - 8) as f32 * s;
                    }
                }
            }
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

/// Symmetric int4, one scale per group of 32. With only 15 levels, one big
/// outlier in a row would waste most levels on every other weight. Small
/// groups keep that damage local, which is why int4 needs groups and int8
/// can get away with one scale per row.
fn quantize_q4(values: &[f32], cols: usize) -> Data {
    assert!(
        cols.is_multiple_of(Q4_GROUP),
        "Q4 needs cols to be a multiple of {Q4_GROUP}"
    );
    let mut packed = Vec::with_capacity(values.len() / 2);
    let mut scales = Vec::with_capacity(values.len() / Q4_GROUP);
    for group in values.chunks_exact(Q4_GROUP) {
        let max = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max == 0.0 { 1.0 } else { max / 7.0 };
        scales.push(scale);
        let nib = |v: f32| ((v / scale).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
        for pair in group.chunks_exact(2) {
            packed.push(nib(pair[0]) | (nib(pair[1]) << 4));
        }
    }
    Data::Q4 { packed, scales }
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
    fn quantization_error_stays_within_half_a_step() {
        let (rows, cols) = (8, 128);
        let vals = sample(rows, cols);
        for format in [Format::Q8, Format::Q4] {
            let w = Weight::new(vals.clone(), rows, cols, format);
            let back = w.to_f32();
            let (group, levels) = if format == Format::Q8 {
                (cols, 127.0)
            } else {
                (Q4_GROUP, 7.0)
            };
            for (g, (orig, deq)) in vals.chunks(group).zip(back.chunks(group)).enumerate() {
                let step = orig.iter().fold(0.0f32, |m, v| m.max(v.abs())) / levels;
                for (a, b) in orig.iter().zip(deq) {
                    assert!((a - b).abs() <= step / 2.0 + 1e-7, "{format:?} group {g}: {a} vs {b}");
                }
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
