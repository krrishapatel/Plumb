//! Cost of one forward pass over n new tokens (n = 1..8) on the GPU, after a
//! 512-token prompt is cached. Speculative decoding checks k guesses with a
//! pass of k + 1 tokens, so this ratio decides whether guessing can pay off.
//!
//!   cargo run --release --example bench_verify -- <model dir> [bf16|q8|q4]

use std::time::Instant;

use plumb::generate::Engine;
use plumb::metal::MetalEngine;
use plumb::model::Model;
use plumb::weights::Format;

fn main() -> plumb::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().expect("model dir"));
    let format = Format::parse(&args.next().unwrap_or("q4".into())).expect("format");
    let model = Model::load(&dir, format)?;
    let mut gpu = MetalEngine::new(&model, 600)?;
    let prompt: Vec<u32> = (0..512).map(|i| 1000 + (i * 7919) % 50000).collect();
    gpu.next_logits(&prompt)?;
    let base = gpu.cached_len();
    let mut one = 0.0;
    for n in 1..=8usize {
        let tokens: Vec<u32> = (0..n as u32).map(|i| 785 + i).collect();
        let mut times = Vec::new();
        for i in 0..63 {
            let t0 = Instant::now();
            gpu.all_logits(&tokens)?;
            if i >= 3 {
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            gpu.truncate(base);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // The minimum is the cost with nothing else competing for the GPU; the
        // median shows how much a busy machine adds.
        let (min, median) = (times[0], times[times.len() / 2]);
        if n == 1 {
            one = min;
        }
        println!(
            "n={n}  min {min:6.2} ms ({:.2}x a one-token step)  median {median:6.2} ms",
            min / one
        );
    }
    Ok(())
}
