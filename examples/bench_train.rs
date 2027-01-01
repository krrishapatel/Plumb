//! Training speed for a few model sizes: tokens per second through one
//! forward pass, the loss, backward and an AdamW step, on random tokens.
//!
//!   cargo run --release --example bench_train [steps]

use std::time::Instant;

use plumb::sampler::Rng;
use plumb::train::model::Net;
use plumb::train::optim::{AdamW, clip_grad_norm};
use plumb::train::params::{Params, Shape};

fn main() {
    let steps: usize = std::env::args().nth(1).map_or(3, |s| s.parse().unwrap());
    let (batch, seq) = (16, 256);
    let sizes = [
        (192, 4, 6, 3, 512),
        (256, 6, 8, 4, 688),
        (288, 6, 6, 3, 768),
        (384, 6, 6, 3, 1024),
    ];
    for (hidden, layers, heads, kv_heads, inter) in sizes {
        let shape = Shape {
            vocab: 4096,
            hidden,
            layers,
            heads,
            kv_heads,
            inter,
        };
        let params = Params::init(shape, 0);
        let count = params.count();
        let mut net = Net::new(shape, params, 10000.0, 1e-5);
        let mut opt = AdamW::new(count, 0.1);
        let mut rng = Rng::new(1);
        let mut grads = vec![0.0f32; count];
        let mut best = f64::MAX;
        for _ in 0..steps {
            let x: Vec<u32> = (0..batch * seq).map(|_| (rng.next_u64() % 4096) as u32).collect();
            let t = Instant::now();
            grads.fill(0.0);
            let f = net.forward(&x, batch, seq);
            let (_, dl) = net.loss(&f, &x, 1.0);
            net.backward(f, &x, dl, &mut grads, &mut |_, _, _| {});
            clip_grad_norm(&mut grads, 1.0);
            opt.step(&mut net.params, &grads, 1e-3);
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "hidden {hidden}, {layers} layers, {heads}/{kv_heads} heads, inter {inter}: {:.2}M params, {:.0} tok/s ({:.2} s per step of {} tokens)",
            count as f64 / 1e6,
            (batch * seq) as f64 / best,
            best,
            batch * seq
        );
    }
}
