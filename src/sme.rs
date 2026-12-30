//! A matmul kernel for the matrix unit in newer Apple chips (SME2, M4 and
//! later). The unit's basic instruction, FMOPA, multiplies every element of
//! one 16-float vector with every element of another and adds the 256 products
//! to a 16 x 16 tile of running sums. So 16 weight rows times 16 input rows
//! costs one instruction per input feature.
//!
//! Feature i goes to tile i mod 4. That keeps the unit busy (an FMOPA into the
//! same tile has to wait for the one before it) and also means each result is
//! 4 shorter sums added at the end, which rounds less than one long sum.
//!
//! FMOPA rounds once per multiply-add and the order differs from `ops::dot`,
//! so results differ from it in the last bits. The harness checks them against
//! float64 like every other kernel.

use std::arch::global_asm;
use std::sync::OnceLock;

/// Rows of weights, and rows of input, that one tile covers.
pub const LANES: usize = 16;

unsafe extern "C" {
    /// For each of `panels` input panels: out = w panel times input panel.
    /// w is [4 * quads, 16], x is [panels, 4 * quads, 16] and out is
    /// [panels, 16 weight rows, 16 input rows].
    fn plumb_sme_kernel(quads: usize, w: *const f32, x: *const f32, out: *mut f32, panels: usize);
}

// Entering streaming mode clears the vector registers, so the 8 that the C
// calling convention protects (d8 to d15) are saved around it.
global_asm!(
    ".arch_extension sme2",
    ".globl _plumb_sme_kernel",
    ".p2align 4",
    "_plumb_sme_kernel:",
    "stp d8, d9, [sp, #-64]!",
    "stp d10, d11, [sp, #16]",
    "stp d12, d13, [sp, #32]",
    "stp d14, d15, [sp, #48]",
    "smstart",
    "ptrue p0.s",
    "ptrue pn8.s",
    "1:", // one input panel
    "zero {{za}}",
    "mov x8, x0",
    "mov x9, x1",
    "2:", // 4 features
    "ld1w {{z0.s-z3.s}}, pn8/z, [x9]",
    "ld1w {{z4.s-z7.s}}, pn8/z, [x2]",
    "add x9, x9, #256",
    "add x2, x2, #256",
    "subs x8, x8, #1",
    "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
    "fmopa za1.s, p0/m, p0/m, z1.s, z5.s",
    "fmopa za2.s, p0/m, p0/m, z2.s, z6.s",
    "fmopa za3.s, p0/m, p0/m, z3.s, z7.s",
    "b.ne 2b",
    "mov w12, #0",
    "3:", // add the tiles, 4 rows at a time
    "mova {{z0.s-z3.s}}, za0h.s[w12, 0:3]",
    "mova {{z4.s-z7.s}}, za1h.s[w12, 0:3]",
    "mova {{z16.s-z19.s}}, za2h.s[w12, 0:3]",
    "mova {{z20.s-z23.s}}, za3h.s[w12, 0:3]",
    "fadd z0.s, z0.s, z4.s",
    "fadd z1.s, z1.s, z5.s",
    "fadd z2.s, z2.s, z6.s",
    "fadd z3.s, z3.s, z7.s",
    "fadd z16.s, z16.s, z20.s",
    "fadd z17.s, z17.s, z21.s",
    "fadd z18.s, z18.s, z22.s",
    "fadd z19.s, z19.s, z23.s",
    "fadd z0.s, z0.s, z16.s",
    "fadd z1.s, z1.s, z17.s",
    "fadd z2.s, z2.s, z18.s",
    "fadd z3.s, z3.s, z19.s",
    "st1w {{z0.s-z3.s}}, pn8, [x3]",
    "add x3, x3, #256",
    "add w12, w12, #4",
    "cmp w12, #16",
    "b.lt 3b",
    "subs x4, x4, #1",
    "b.ne 1b",
    "smstop",
    "ldp d10, d11, [sp, #16]",
    "ldp d12, d13, [sp, #32]",
    "ldp d14, d15, [sp, #48]",
    "ldp d8, d9, [sp], #64",
    "ret",
);

/// True on chips with SME2 and 16-float vectors. PLUMB_NO_SME=1 turns the
/// kernel off, to test the NEON path on the same machine.
pub fn available() -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    *FOUND.get_or_init(|| {
        let read = |name: &std::ffi::CStr| {
            let (mut value, mut size) = (0i32, size_of::<i32>());
            // Safety: value and size match, and the name is a C string.
            let status = unsafe {
                let out = (&raw mut value).cast();
                libc::sysctlbyname(name.as_ptr(), out, &mut size, std::ptr::null_mut(), 0)
            };
            if status == 0 { value } else { 0 }
        };
        std::env::var_os("PLUMB_NO_SME").is_none()
            && read(c"hw.optional.arm.FEAT_SME2") == 1
            && read(c"hw.optional.arm.sme_max_svl_b") == 64
    })
}

/// Floats in one packed panel with k features, rounded up to 4.
pub fn panel_len(k: usize) -> usize {
    k.next_multiple_of(4) * LANES
}

/// Copy up to 16 rows of length k into a panel: feature 0 of every row, then
/// feature 1 of every row, and so on. Missing rows and features are zero.
pub fn pack(rows: &[f32], k: usize, panel: &mut [f32]) {
    let count = rows.len() / k;
    assert!(count <= LANES && rows.len() == count * k && panel.len() == panel_len(k));
    if count < LANES || !k.is_multiple_of(4) {
        panel.fill(0.0);
        for (r, row) in rows.chunks_exact(k).enumerate() {
            for (i, v) in row.iter().enumerate() {
                panel[i * LANES + r] = *v;
            }
        }
        return;
    }
    // Four 4 x 4 transposes for every 4 features.
    for (i, block) in panel.chunks_exact_mut(4 * LANES).enumerate() {
        for r in (0..LANES).step_by(4) {
            let four = std::array::from_fn(|j| rows[(r + j) * k + 4 * i..][..4].try_into().unwrap());
            for (j, col) in crate::simd::transpose4(four).into_iter().enumerate() {
                block[j * LANES + r..][..4].copy_from_slice(&col);
            }
        }
    }
}

/// One packed weight panel times every packed input panel. Writes the first
/// out.len() / n weight rows as out[row * n + token].
pub fn multiply(w: &[f32], x: &[f32], k: usize, n: usize, scratch: &mut Vec<f32>, out: &mut [f32]) {
    let panels = n.div_ceil(LANES);
    assert!(k > 0 && n > 0 && w.len() == panel_len(k) && x.len() == panels * panel_len(k));
    assert!(out.len() <= LANES * n && out.len().is_multiple_of(n));
    scratch.resize(panels * LANES * LANES, 0.0);
    // Safety: the sizes are checked above, and callers check `available`.
    assert!(available());
    unsafe { plumb_sme_kernel(k.div_ceil(4), w.as_ptr(), x.as_ptr(), scratch.as_mut_ptr(), panels) };
    for (row, out_row) in out.chunks_exact_mut(n).enumerate() {
        for (tile, part) in scratch.chunks_exact(LANES * LANES).zip(out_row.chunks_mut(LANES)) {
            part.copy_from_slice(&tile[row * LANES..][..part.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_plain_dot_products_for_uneven_sizes() {
        if !available() {
            return;
        }
        for (n, m, k) in [(16, 16, 64), (33, 16, 896), (5, 3, 7), (17, 9, 130)] {
            let x: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.37).sin()).collect();
            let w: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.11).cos()).collect();
            let mut wp = vec![f32::NAN; panel_len(k)];
            pack(&w, k, &mut wp);
            let mut xp = vec![f32::NAN; n.div_ceil(LANES) * panel_len(k)];
            for (rows, panel) in x.chunks(LANES * k).zip(xp.chunks_exact_mut(panel_len(k))) {
                pack(rows, k, panel);
            }
            let mut out = vec![0.0; m * n];
            multiply(&wp, &xp, k, n, &mut Vec::new(), &mut out);
            for j in 0..m {
                for r in 0..n {
                    let (a, b) = (&x[r * k..][..k], &w[j * k..][..k]);
                    let want: f64 = a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let got = out[j * n + r] as f64;
                    assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "n {n} m {m} k {k}");
                }
            }
        }
    }
}
