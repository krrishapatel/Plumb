//! Time a 512-token prompt on Metal, several passes in a row, so the first
//! pass (which also pays for bringing the weights into GPU memory) can be
//! told apart from the later ones.
//!
//!   cargo run --release --example bench_metal_prefill MODEL_DIR TOKENS_FILE [bf16|q8|q4] [passes]
//!
//! With PLUMB_GPU_PROFILE=1 every pass also prints the GPU time of each
//! kernel, summed by kernel and matrix shape.

use std::time::Instant;

use plumb::generate::Engine;
use plumb::metal::MetalEngine;
use plumb::model::Model;
use plumb::weights::Format;

fn main() -> plumb::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&args[0]);
    let ids: Vec<u32> = std::fs::read_to_string(&args[1])?
        .split_whitespace()
        .take(512)
        .map(|t| t.parse().unwrap())
        .collect();
    let format = Format::parse(args.get(2).map_or("bf16", String::as_str)).expect("format");
    let passes: usize = args.get(3).map_or(5, |p| p.parse().unwrap());
    let model = Model::load(&dir, format)?;
    let mut engine = MetalEngine::new(&model, ids.len())?;
    drop(model);
    for pass in 0..passes {
        engine.reset();
        let t0 = Instant::now();
        engine.next_logits(&ids)?;
        let s = t0.elapsed().as_secs_f64();
        println!("pass {pass}: {:.1} ms, {:.0} tok/s", s * 1e3, ids.len() as f64 / s);
    }
    Ok(())
}
