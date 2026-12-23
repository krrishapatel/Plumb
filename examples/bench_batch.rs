//! Cost of one GPU pass that carries one token for each of n conversations, each
//! with 256 tokens cached. If a pass for 8 costs twice a pass for 1, serving 8
//! people together is 4 times faster than taking turns.
//!
//!   cargo run --release --example bench_batch -- <model dir> [bf16|q8|q4]

use std::time::Instant;

use plumb::batch::{BatchEngine, Row};
use plumb::metal::MetalEngine;
use plumb::model::Model;
use plumb::weights::Format;

fn main() -> plumb::Result<()> {
    const CACHED: usize = 256;
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().expect("model dir"));
    let format = Format::parse(&args.next().unwrap_or("q4".into())).expect("format");
    let model = Model::load(&dir, format)?;
    let mut gpu = MetalEngine::with_slots(&model, CACHED + 8, 32)?;
    let vocab = model.cfg.vocab_size as u32;
    let token = |slot: usize, pos: usize| 1000 + (slot * 131 + pos * 7919) as u32 % (vocab - 2000);
    for slot in 0..32 {
        let rows: Vec<Row> = (0..CACHED)
            .map(|pos| Row {
                token: token(slot, pos),
                slot,
                pos,
            })
            .collect();
        gpu.run_batch(&rows, CACHED - 1)?;
    }
    let mut one = 0.0;
    for n in [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 20, 24, 28, 32] {
        let rows: Vec<Row> = (0..n)
            .map(|slot| Row {
                token: token(slot, CACHED),
                slot,
                pos: CACHED,
            })
            .collect();
        let mut times = Vec::new();
        for i in 0..23 {
            let t0 = Instant::now();
            gpu.run_batch(&rows, 0)?;
            if i >= 3 {
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        times.sort_by(f64::total_cmp);
        let (min, median) = (times[0], times[times.len() / 2]);
        if n == 1 {
            one = min;
        }
        println!(
            "n={n:<2}  min {min:6.2} ms  median {median:6.2} ms  {:4.2}x the tokens per second of n=1",
            n as f64 * one / min
        );
    }
    Ok(())
}
