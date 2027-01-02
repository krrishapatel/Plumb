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

            // 100 tokens: three full 32-token tiles and a partial one.
            let long: Vec<u32> = tokens.iter().cycle().take(100).copied().collect();
            let cpu = model.forward(&long, &mut |_, _, _| {}).unwrap();
            let gpu = MetalEngine::new(&model, 128).unwrap().forward_all(&long).unwrap();
            let diff = max_rel_diff(&cpu, &gpu);
            assert!(diff < 1e-4, "{format:?} tiled: GPU logits differ from CPU by {diff}");
        }
    }
}

/// With --quantize-embedding the embedding lookup and the output layer read
/// int8 or int4 rows on the GPU too.
#[test]
fn gpu_matches_cpu_with_quantized_embedding() {
    if !have_metal() {
        return;
    }
    for dir in common::models() {
        let tokens: Vec<u32> = common::sentence(&dir).iter().cycle().take(40).copied().collect();
        for format in [Format::Q8, Format::Q4] {
            let model = Model::load_with(&dir, format, true).unwrap();
            assert_eq!(model.embed.format(), format);
            let cpu = model.forward(&tokens, &mut |_, _, _| {}).unwrap();
            let gpu = MetalEngine::new(&model, 64).unwrap().forward_all(&tokens).unwrap();
            let diff = max_rel_diff(&cpu, &gpu);
            assert!(diff < 1e-4, "{format:?}: GPU logits differ from CPU by {diff}");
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

/// Matrix widths that are not multiples of 32. An MLP 80 wide must give the
/// CPU's answer on every matmul path: 3 tokens (matmul_), 6 (matvecn_), 12
/// (matmul_) and 40 (matmul_ again, since the tiled kernel needs 32). One 100
/// wide must be refused, since the kernels read rows 16 values at a time.
#[test]
fn gpu_handles_widths_that_are_not_multiples_of_32() {
    use plumb::train::{self, Settings};
    if !have_metal() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("plumb-metal-odd-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string("tests/fixtures/stories.txt").unwrap();
    let bpe = train::bpe::train(&train::bpe::count_chunks(&text).unwrap(), 300);
    let tok = dir.join("tokenizer.json");
    std::fs::write(&tok, train::bpe::tokenizer_json(&bpe).to_string()).unwrap();
    for inter in [80, 100] {
        let out = dir.join(format!("m{inter}"));
        let s = Settings {
            hidden: 128,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            inter,
            ..Settings::default()
        };
        train::init_model(&out, &tok, &s).unwrap();
        for format in [Format::F32, Format::Bf16, Format::Q8] {
            let model = Model::load(&out, format).unwrap();
            if inter == 100 {
                let err = MetalEngine::new(&model, 64)
                    .err()
                    .expect("a 100-wide MLP must be refused");
                assert!(err.to_string().contains("intermediate_size"), "{err}");
                continue;
            }
            for n in [3usize, 6, 12, 40] {
                let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 37 + 11) % 300).collect();
                let cpu = model.forward(&tokens, &mut |_, _, _| {}).unwrap();
                let gpu = MetalEngine::new(&model, 64).unwrap().forward_all(&tokens).unwrap();
                let d = max_rel_diff(&cpu, &gpu);
                assert!(d < 1e-4, "{format:?}, {n} tokens: GPU logits differ from CPU by {d}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A prompt read in two passes (as `plumb serve` does, 128 tokens at a time)
/// must give the same logits as one pass. The second pass starts partway
/// into the cache and ends partway through a block of queries, so the
/// prompt attention kernel has to mask by each token's real position.
#[test]
fn gpu_prompt_in_two_passes_matches_one() {
    if !have_metal() {
        return;
    }
    for dir in common::models() {
        let tokens: Vec<u32> = common::sentence(&dir).iter().cycle().take(100).copied().collect();
        let model = Model::load(&dir, Format::Bf16).unwrap();
        let mut gpu = MetalEngine::new(&model, 128).unwrap();
        let whole = gpu.forward_all(&tokens).unwrap();
        let vocab = model.cfg.vocab_size;
        gpu.reset();
        gpu.step(&tokens[..37], false, &mut |_, _, _| {}, None).unwrap();
        let rest = gpu.step(&tokens[37..], true, &mut |_, _, _| {}, None).unwrap();
        let d = max_rel_diff(&whole[37 * vocab..], &rest);
        assert!(d < 1e-4, "second pass differs from one pass by {d}");
    }
}

/// The attention kernels are built for head sizes 32, 64, 96 and 128. The real
/// models only have 64, so check each size on a small random model: the GPU
/// must match the CPU for a whole prompt at once (`attention_prefill`) and when
/// decoding one token at a time from the cache (`attention_decode`).
#[test]
fn gpu_matches_cpu_for_every_head_size() {
    use plumb::train::{self, Settings};
    if !have_metal() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("plumb-metal-heads-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string("tests/fixtures/stories.txt").unwrap();
    let bpe = train::bpe::train(&train::bpe::count_chunks(&text).unwrap(), 300);
    let tok = dir.join("tokenizer.json");
    std::fs::write(&tok, train::bpe::tokenizer_json(&bpe).to_string()).unwrap();
    let tokens: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % 300).collect();

    for head_dim in [32, 64, 96, 128] {
        let out = dir.join(format!("h{head_dim}"));
        let s = Settings {
            hidden: 4 * head_dim,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            inter: 128,
            ..Settings::default()
        };
        train::init_model(&out, &tok, &s).unwrap();
        let model = Model::load(&out, Format::F32).unwrap();
        let vocab = model.cfg.vocab_size;
        let cpu = model.forward(&tokens, &mut |_, _, _| {}).unwrap();

        let mut gpu = MetalEngine::new(&model, 64).unwrap();
        let full = gpu.forward_all(&tokens).unwrap();
        let d = max_rel_diff(&cpu, &full);
        assert!(
            d < 1e-4,
            "head_dim {head_dim}: GPU prompt logits differ from CPU by {d}"
        );

        gpu.reset();
        let mut got = gpu.step(&tokens[..5], true, &mut |_, _, _| {}, None).unwrap();
        for &t in &tokens[5..] {
            got.extend(gpu.step(&[t], true, &mut |_, _, _| {}, None).unwrap());
        }
        for pos in 0..tokens.len() {
            let d = max_rel_diff(
                &cpu[pos * vocab..(pos + 1) * vocab],
                &got[pos * vocab..(pos + 1) * vocab],
            );
            assert!(
                d < 1e-4,
                "head_dim {head_dim}, position {pos}: cached GPU logits differ from CPU by {d}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
