//! The Metal backend must agree with the CPU backend, and its KV cache must
//! agree with a full recompute. (The harness checks both against PyTorch;
//! these tests are the quick version that runs with `cargo test`.)
#![cfg(target_os = "macos")]

mod common;

use plumb::metal::MetalEngine;
use plumb::model::Model;
use plumb::weights::Format;

/// GitHub's macOS runners are VMs with no GPU, so there is no Metal device to
/// test on. Skip with a note there instead of failing; on a real Mac this is true.
fn have_metal() -> bool {
    let ok = metal::Device::system_default().is_some();
    if !ok {
        eprintln!("skipping: no Metal device on this machine");
    }
    ok
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
}

#[test]
fn gpu_matches_cpu_for_every_format() {
    if !have_metal() {
        return;
    }
    for dir in common::models() {
        let tokens = common::sentence(&dir);
        for format in [Format::Bf16, Format::Q8, Format::Q4] {
            let model = Model::load(&dir, format).unwrap();
            let cpu = model.forward(&tokens, &mut |_, _, _| {}).unwrap();
            // 15 tokens uses the small-batch kernel; 16+ would use the tiled one.
            let gpu = MetalEngine::new(&model, 64).unwrap().forward_all(&tokens).unwrap();
            let diff = max_rel_diff(&cpu, &gpu);
            assert!(diff < 1e-4, "{format:?}: GPU logits differ from CPU by {diff}");

            let long: Vec<u32> = tokens.iter().cycle().take(40).copied().collect();
            let cpu = model.forward(&long, &mut |_, _, _| {}).unwrap();
            let gpu = MetalEngine::new(&model, 64).unwrap().forward_all(&long).unwrap();
            let diff = max_rel_diff(&cpu, &gpu);
            assert!(diff < 1e-4, "{format:?} tiled: GPU logits differ from CPU by {diff}");
        }
    }
}

#[test]
fn gpu_cached_decoding_matches_full_recompute() {
    if !have_metal() {
        return;
    }
    for dir in common::models() {
        let tokens = common::sentence(&dir);
        let model = Model::load(&dir, Format::Bf16).unwrap();
        let vocab = model.cfg.vocab_size;
        let mut gpu = MetalEngine::new(&model, 64).unwrap();
        let full = gpu.forward_all(&tokens).unwrap();

        gpu.reset();
        let mut got = gpu.step(&tokens[..5], true, &mut |_, _, _| {}, None).unwrap();
        for &t in &tokens[5..] {
            got.extend(gpu.step(&[t], true, &mut |_, _, _| {}, None).unwrap());
        }
        for pos in 0..tokens.len() {
            let d = max_rel_diff(
                &full[pos * vocab..(pos + 1) * vocab],
                &got[pos * vocab..(pos + 1) * vocab],
            );
            assert!(d < 1e-4, "position {pos}: cached logits differ by {d}");
        }
    }
}

/// One-token attention splits each head's keys across 16 simdgroups of 32
/// keys (see `attention_decode`). Past 512 cached tokens every simdgroup
/// handles several blocks and their partial softmaxes are merged, so check
/// cached decoding there against a full recompute.
#[test]
fn gpu_long_context_decoding_matches_full_recompute() {
    if !have_metal() {
        return;
    }
    for dir in common::models() {
        let tokens = common::sentence(&dir);
        let model = Model::load(&dir, Format::Bf16).unwrap();
        let vocab = model.cfg.vocab_size;
        let tokens: Vec<u32> = tokens.iter().cycle().take(608).copied().collect();
        let mut gpu = MetalEngine::new(&model, 640).unwrap();
        let full = gpu.forward_all(&tokens).unwrap();

        gpu.reset();
        gpu.step(&tokens[..600], false, &mut |_, _, _| {}, None).unwrap();
        for (i, &t) in tokens[600..].iter().enumerate() {
            let pos = 600 + i;
            let got = gpu.step(&[t], true, &mut |_, _, _| {}, None).unwrap();
            let d = max_rel_diff(&full[pos * vocab..(pos + 1) * vocab], &got);
            assert!(d < 1e-4, "position {pos}: cached logits differ by {d}");
        }
    }
}

/// Speculative decoding checks several guessed tokens in one pass, which uses
/// the matvecn_ kernels for 2..=8 tokens. Those logits must match feeding the
/// same tokens one at a time.
#[test]
fn gpu_multi_token_pass_matches_single_steps() {
    if !have_metal() {
        return;
    }
    for dir in common::models() {
        let tokens = common::sentence(&dir);
        for format in [Format::Bf16, Format::Q8, Format::Q4] {
            let model = Model::load(&dir, format).unwrap();
            let vocab = model.cfg.vocab_size;
            let mut gpu = MetalEngine::new(&model, 64).unwrap();
            for n in [2usize, 4, 5, 8] {
                gpu.reset();
                gpu.step(&tokens[..6], false, &mut |_, _, _| {}, None).unwrap();
                let together = gpu.step(&tokens[6..6 + n], true, &mut |_, _, _| {}, None).unwrap();

                gpu.reset();
                gpu.step(&tokens[..6], false, &mut |_, _, _| {}, None).unwrap();
                for (i, &t) in tokens[6..6 + n].iter().enumerate() {
                    let one = gpu.step(&[t], true, &mut |_, _, _| {}, None).unwrap();
                    let d = max_rel_diff(&one, &together[i * vocab..(i + 1) * vocab]);
                    assert!(d < 1e-4, "{format:?} n={n} token {i}: multi-token pass differs by {d}");
                }
            }
        }
    }
}
