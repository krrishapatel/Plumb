//! Reading weights from a .safetensors file.
//!
//! The format is simple on purpose:
//!
//!   [8 bytes: header length N, little-endian u64]
//!   [N bytes: JSON header]
//!   [the rest: raw tensor bytes, back to back]
//!
//! The JSON header maps each tensor name to its dtype, shape, and the byte
//! range where its data lives (relative to the end of the header). So
//! loading a tensor is: look up the name, slice the bytes, convert to f32.
//!
//! We memory-map the file instead of reading it all into RAM. The OS then
//! pages in only the bytes we touch.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::Result;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

enum Bytes {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl Bytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Bytes::Mapped(m) => m,
            Bytes::Owned(v) => v,
        }
    }
}

pub struct SafeTensors {
    bytes: Bytes,
    data_offset: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // Safety: we only read the map, and we assume nobody rewrites the
        // weights file while the engine is running.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(Bytes::Mapped(mmap))
    }

    /// Parse from bytes already in memory. Used by the tests.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Bytes::Owned(bytes))
    }

    fn parse(bytes: Bytes) -> Result<Self> {
        let raw = bytes.as_slice();
        if raw.len() < 8 {
            return Err("file too small to be safetensors".into());
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into()?) as usize;
        let data_offset = 8 + header_len;
        if data_offset > raw.len() {
            return Err("header length points past end of file".into());
        }
        let header: serde_json::Value = serde_json::from_slice(&raw[8..data_offset])?;
        let obj = header.as_object().ok_or("header is not a JSON object")?;

        let data_len = raw.len() - data_offset;
        let mut tensors = HashMap::new();
        for (name, entry) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = entry["dtype"].as_str().ok_or("missing dtype")?.to_string();
            let shape = entry["shape"]
                .as_array()
                .ok_or("missing shape")?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize).ok_or("bad shape"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let offsets = entry["data_offsets"].as_array().ok_or("missing data_offsets")?;
            let start = offsets[0].as_u64().ok_or("bad offset")? as usize;
            let end = offsets[1].as_u64().ok_or("bad offset")? as usize;

            let numel: usize = shape.iter().product();
            let expected = numel * dtype_size(&dtype)?;
            if end < start || end - start != expected || end > data_len {
                return Err(format!("tensor {name}: byte range does not match its shape").into());
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            bytes,
            data_offset,
            tensors,
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// The raw bits of a bf16 tensor, with no conversion. Lets bf16 weights
    /// go straight from the file into memory.
    pub fn get_bf16_bits(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        if info.dtype != "BF16" {
            return Err(format!("{name} is {}, not BF16", info.dtype).into());
        }
        let raw = &self.bytes.as_slice()[self.data_offset + info.start..self.data_offset + info.end];
        Ok((
            info.shape.clone(),
            raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(),
        ))
    }

    /// Load a tensor and convert every element to f32.
    pub fn get_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        let raw = &self.bytes.as_slice()[self.data_offset + info.start..self.data_offset + info.end];
        let values = match info.dtype.as_str() {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            other => return Err(format!("unsupported dtype {other} for {name}").into()),
        };
        Ok((info.shape.clone(), values))
    }
}

fn dtype_size(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "F32" | "I32" | "U32" => 4,
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F64" | "I64" | "U64" => 8,
        "I8" | "U8" | "BOOL" => 1,
        other => return Err(format!("unknown dtype {other}").into()),
    })
}

/// bfloat16 is just the top 16 bits of an f32 (same sign and exponent,
/// shorter mantissa). So widening it is a shift: put the 16 bits back on
/// top and fill the low mantissa bits with zeros. This is exact.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE half precision: 1 sign bit, 5 exponent bits, 10 mantissa bits.
/// Widening is exact but needs care for zero, subnormals, and inf/NaN.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal: value is mant * 2^-24. Compute it directly.
            let v = mant as f32 * (1.0 / 16_777_216.0);
            return if sign == 1 { -v } else { v };
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        // Re-bias the exponent from 15 (f16) to 127 (f32).
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn reads_f32_and_bf16_tensors() {
        let mut data = Vec::new();
        for v in [1.0f32, -2.5, 3.25] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        // bf16 of 1.0 is 0x3F80, of -0.5 is 0xBF00.
        data.extend_from_slice(&0x3F80u16.to_le_bytes());
        data.extend_from_slice(&0xBF00u16.to_le_bytes());
        let header = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},
                         "b":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]},
                         "__metadata__":{"format":"pt"}}"#;
        let st = SafeTensors::from_bytes(build_file(header, &data)).unwrap();

        let (shape, a) = st.get_f32("a").unwrap();
        assert_eq!(shape, vec![3]);
        assert_eq!(a, vec![1.0, -2.5, 3.25]);

        let (shape, b) = st.get_f32("b").unwrap();
        assert_eq!(shape, vec![1, 2]);
        assert_eq!(b, vec![1.0, -0.5]);
        assert_eq!(st.names().count(), 2);
    }

    #[test]
    fn rejects_shape_that_does_not_match_bytes() {
        let header = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}}"#;
        assert!(SafeTensors::from_bytes(build_file(header, &[0u8; 12])).is_err());
    }

    #[test]
    fn f16_conversion_matches_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }
}
