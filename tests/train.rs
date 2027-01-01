//! Training end to end, on the small sample in tests/fixtures/stories.txt.

use std::path::{Path, PathBuf};

use plumb::train::{self, Settings, optim};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("plumb-train-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A tokenizer learned from the sample, and the sample copied next to it.
fn setup(dir: &Path) -> (PathBuf, PathBuf) {
    let text_path = dir.join("stories.txt");
    std::fs::copy("tests/fixtures/stories.txt", &text_path).unwrap();
    let text = std::fs::read_to_string(&text_path).unwrap();
    let t = train::bpe::train(&train::bpe::count_chunks(&text).unwrap(), 512);
    let tok = dir.join("tokenizer.json");
    std::fs::write(&tok, train::bpe::tokenizer_json(&t).to_string()).unwrap();
    (tok, text_path)
}

fn small() -> Settings {
    Settings {
        hidden: 64,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        inter: 128,
        seq: 32,
        batch: 4,
        steps: 4,
        warmup: 2,
        eval_every: 2,
        eval_windows: 8,
        save_every: 2,
        ..Settings::default()
    }
}

/// The first test of any training code: a model this size can memorize one
/// batch. If the loss does not go to almost zero, something is broken.
#[test]
fn overfits_one_batch() {
    let dir = temp_dir("overfit");
    let (tok_path, text_path) = setup(&dir);
    let s = small();
    let mut net = train::init_model(&dir.join("model"), &tok_path, &s).unwrap();
    let tok = plumb::tokenizer::Tokenizer::load(&tok_path).unwrap();
    let ids = train::data::tokenize(&tok, &std::fs::read_to_string(&text_path).unwrap()).unwrap();
    let mut batches = train::data::Batches {
        tokens: ids,
        rng: plumb::sampler::Rng::new(5),
    };
    let (x, y) = batches.next(s.batch, s.seq);

    let mut opt = optim::AdamW::new(net.params.count(), 0.0);
    let mut grads = vec![0.0f32; net.params.count()];
    let mut losses = Vec::new();
    for _ in 0..150 {
        grads.fill(0.0);
        let f = net.forward(&x, s.batch, s.seq);
        let (loss, dl) = net.loss(&f, &y, 1.0);
        net.backward(f, &x, dl, &mut grads, &mut |_, _, _| {});
        optim::clip_grad_norm(&mut grads, 1.0);
        opt.step(&mut net.params, &grads, 3e-3);
        losses.push(loss);
    }
    // A random guess over 512 tokens costs ln(512) = 6.2.
    assert!((losses[0] - 512f32.ln()).abs() < 0.3, "first loss {}", losses[0]);
    assert!(
        *losses.last().unwrap() < 0.05,
        "loss after 150 steps: {:?}",
        &losses[140..]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Stopping after 2 steps and resuming must give exactly the weights of an
/// unbroken 4-step run: same data, same optimizer state, same schedule.
#[test]
fn resuming_matches_an_unbroken_run() {
    let dir = temp_dir("resume");
    let (tok, text) = setup(&dir);

    let straight = dir.join("straight");
    train::train(&straight, small(), &tok, &text, &text).unwrap();

    let split = dir.join("split");
    train::train(&split, Settings { steps: 2, ..small() }, &tok, &text, &text).unwrap();
    // Carry on to step 4. The saved settings say 2 steps, so raise the target
    // the way a user would: edit state.json.
    let state = split.join("state.json");
    let raised = std::fs::read_to_string(&state)
        .unwrap()
        .replace("\"steps\": 2", "\"steps\": 4");
    std::fs::write(&state, raised).unwrap();
    train::train(&split, small(), &tok, &text, &text).unwrap();

    let a = std::fs::read(straight.join("model.safetensors")).unwrap();
    let b = std::fs::read(split.join("model.safetensors")).unwrap();
    assert!(a == b, "weights differ after resuming");
    let log = std::fs::read_to_string(split.join("log.jsonl")).unwrap();
    let steps: Vec<u64> = log
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|v| v.get("loss").is_some())
        .map(|v| v["step"].as_u64().unwrap())
        .collect();
    assert_eq!(steps, [1, 2, 3, 4]);
    std::fs::remove_dir_all(&dir).unwrap();
}
