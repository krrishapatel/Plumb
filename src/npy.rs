//! Write f32 arrays as .npy files so NumPy can read them with np.load.
//!
//! A .npy file is a magic string, a small Python-dict header that says the
//! dtype and shape, padding to a 64-byte boundary, then the raw data.

use std::io::Write;
use std::path::Path;

use crate::Result;

pub fn write_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape_str = if dims.len() == 1 {
        format!("({},)", dims[0])
    } else {
        format!("({})", dims.join(", "))
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    // magic (6) + version (2) + header length (2) + header + '\n' must be a multiple of 64.
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat(total.next_multiple_of(64) - total));
    header.push('\n');

    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::File::create(path)?.write_all(&out)?;
    Ok(())
}

/// Read a little-endian f32 .npy file (version 1.0). Returns (shape, data).
pub fn read_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let raw = std::fs::read(path)?;
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" || raw[6] != 1 {
        return Err(format!("{}: not a version 1 .npy file", path.display()).into());
    }
    let header_len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
    let header = std::str::from_utf8(&raw[10..10 + header_len])?;
    if !header.contains("'descr': '<f4'") || !header.contains("'fortran_order': False") {
        return Err(format!("{}: expected little-endian float32 in C order", path.display()).into());
    }
    let shape_txt = header
        .split("'shape': (")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .ok_or("no shape in .npy header")?;
    let shape = shape_txt
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let body = &raw[10 + header_len..];
    if body.len() != shape.iter().product::<usize>() * 4 {
        return Err(format!("{}: data size does not match shape", path.display()).into());
    }
    let data = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((shape, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_then_read_round_trips() {
        let dir = std::env::temp_dir().join(format!("plumb-npy-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for shape in [vec![5], vec![2, 3], vec![1, 2, 2]] {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|i| i as f32 * -1.5).collect();
            let path = dir.join("a.npy");
            write_f32(&path, &shape, &data).unwrap();
            let raw = std::fs::read(&path).unwrap();
            assert_eq!((raw.len() - data.len() * 4) % 64, 0, "header must pad to 64 bytes");
            assert_eq!(read_f32(&path).unwrap(), (shape, data));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
