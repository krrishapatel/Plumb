//! Where a 512-token CPU prefill of Qwen2.5-0.5B spends its time, one op at
//! a time (milliseconds for all 24 layers).
//!
//!   cargo run --release --example bench_prefill [f32|bf16|q8|q4]

use std::hint::black_box;
use std::time::Instant;

use plumb::ops;
use plumb::weights::{Format, Weight};

fn time(name: &str, calls: usize, mut f: impl FnMut()) -> f64 {
    let mut runs: Vec<f64> = (0..5)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1e3 * calls as f64
        })
        .collect();
    runs.sort_by(f64::total_cmp);
    println!("{name:<20} {:>9.1} ms", runs[2]);
    runs[2]
}

fn main() {
    let format = Format::parse(&std::env::args().nth(1).unwrap_or("bf16".into())).expect("format");
    let n = 512;
    let mut total = 0.0;
    for (name, m, k, calls) in [
        ("q/o 896x896", 896, 896, 48),
        ("k/v 128x896", 128, 896, 48),
        ("gate/up 4864x896", 4864, 896, 48),
        ("down 896x4864", 896, 4864, 24),
    ] {
        let vals = (0..m * k).map(|i| ((i % 1013) as f32 - 506.0) * 1e-3).collect();
        let w = Weight::new(vals, m, k, format);
        let x: Vec<f32> = (0..n * k).map(|i| (i as f32).sin()).collect();
        total += time(name, calls, || drop(black_box(ops::linear(&x, n, &w, None))));
    }
    let inv = ops::rope_inv_freq(64, 1e6);
    let q: Vec<f32> = (0..n * 896).map(|i| (i as f32).sin()).collect();
    let kv: Vec<f32> = (0..n * 128).map(|i| (i as f32).cos()).collect();
    let mut y = q.clone();
    total += time("rope q", 24, || ops::apply_rope(&mut y, n, 14, 64, 0, &inv));
    let mut y = kv.clone();
    total += time("rope k", 24, || ops::apply_rope(&mut y, n, 2, 64, 0, &inv));
    total += time("attention", 24, || {
        drop(black_box(ops::causal_attention(&q, &kv, &kv, n, 0, 14, 2, 64)))
    });
    let w = vec![1.0; 896];
    total += time("rms_norm", 48, || drop(black_box(ops::rms_norm(&q, 896, &w, 1e-6))));
    let g: Vec<f32> = (0..n * 4864).map(|i| (i as f32).sin()).collect();
    total += time("silu * up", 24, || drop(black_box(ops::silu_mul(&g, &g))));
    println!("{:<20} {total:>9.1} ms", "sum");
}
