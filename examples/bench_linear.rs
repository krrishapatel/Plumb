//! Time one decode-step matmul (n = 1) for each shape in Qwen2.5-0.5B, and
//! report the memory bandwidth it reaches. Decode is bandwidth bound, so
//! GB/s is the number to watch.
//!
//!   cargo run --release --example bench_linear [f32|bf16|q8|q4]

use std::time::Instant;

use plumb::ops::linear;
use plumb::weights::{Format, Weight};

fn main() {
    let format = Format::parse(&std::env::args().nth(1).unwrap_or("bf16".into())).expect("format");
    let shapes = [
        ("q/o 896x896", 896, 896),
        ("k/v 128x896", 128, 896),
        ("gate/up 4864x896", 4864, 896),
        ("down 896x4864", 896, 4864),
        ("lm_head 151936x896", 151936, 896),
    ];
    for (name, m, k) in shapes {
        let w = Weight::new(
            (0..m * k).map(|i| ((i % 1013) as f32 - 506.0) * 1e-3).collect(),
            m,
            k,
            format,
        );
        let x: Vec<f32> = (0..k).map(|i| (i as f32).sin()).collect();
        let _ = linear(&x, 1, &w, None);
        let iters = (2e9 / w.bytes() as f64).clamp(5.0, 2000.0) as usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(linear(&x, 1, &w, None));
        }
        let per = t0.elapsed().as_secs_f64() / iters as f64;
        println!(
            "{name:<20} {:>9.1} us  {:>6.1} GB/s",
            per * 1e6,
            w.bytes() as f64 / per / 1e9
        );
    }
}
