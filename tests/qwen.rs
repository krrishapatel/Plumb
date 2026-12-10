//! End-to-end test on the real Qwen2.5-0.5B-Instruct weights.
//!
//! This is a quick smoke test that needs no Python. The full proof of
//! correctness is the harness (harness/compare.py); this test just makes
//! sure `cargo test` notices if the engine breaks badly.
//!
//! It looks for the model in PLUMB_MODEL, or else in the Hugging Face
//! cache. If neither has it, the test prints a note and passes.

use std::path::PathBuf;

use plumb::model::Model;

fn find_model() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("PLUMB_MODEL") {
        return Some(PathBuf::from(dir));
    }
    let home = std::env::var("HOME").ok()?;
    let snapshots = PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots");
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.join("model.safetensors").exists())
}

#[test]
fn qwen_predicts_tokyo() {
    let Some(dir) = find_model() else {
        eprintln!("skipping: Qwen2.5-0.5B-Instruct not found (set PLUMB_MODEL)");
        return;
    };
    let model = Model::load(&dir).expect("load model");

    // "The capital of France is Paris, and the capital of Japan is"
    let tokens = [785, 6722, 315, 9625, 374, 12095, 11, 323, 279, 6722, 315, 6323, 374];
    let mut names = Vec::new();
    let logits = model
        .forward(&tokens, &mut |name, _, data| {
            assert!(data.iter().all(|v| v.is_finite()), "{name} has NaN or inf");
            names.push(name.to_string());
        })
        .expect("forward");

    // 1 embed + 9 checkpoints in each of 24 layers + final norm + logits.
    assert_eq!(names.len(), 1 + 9 * 24 + 2);

    let vocab = model.cfg.vocab_size;
    let last = &logits[(tokens.len() - 1) * vocab..];
    let best = last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(best, 26194, "expected token 26194 (\" Tokyo\")");
}
