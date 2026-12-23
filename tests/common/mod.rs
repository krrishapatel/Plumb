//! Shared by the integration tests: find the model weights.
#![allow(dead_code)] // each test file uses only some of these

use std::path::{Path, PathBuf};

use plumb::tokenizer::Tokenizer;

/// The folder in `var` if set, else `repo` in the Hugging Face cache. Returns
/// None (and the test passes with a note) if neither exists.
fn find(var: &str, repo: &str) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var(var) {
        return Some(PathBuf::from(dir));
    }
    let home = std::env::var("HOME").ok()?;
    let folder = format!(".cache/huggingface/hub/models--{}/snapshots", repo.replace('/', "--"));
    let found = std::fs::read_dir(PathBuf::from(home).join(folder))
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.join("model.safetensors").exists());
    if found.is_none() {
        eprintln!("skipping: {repo} not found (set {var})");
    }
    found
}

/// Qwen2.5-0.5B-Instruct.
pub fn find_model() -> Option<PathBuf> {
    find("PLUMB_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
}

/// SmolLM2-135M-Instruct, a Llama-style model.
pub fn find_smollm2() -> Option<PathBuf> {
    find("PLUMB_MODEL_SMOLLM2", "HuggingFaceTB/SmolLM2-135M-Instruct")
}

/// One of each family, whichever are here.
pub fn models() -> Vec<PathBuf> {
    [find_model(), find_smollm2()].into_iter().flatten().collect()
}

/// A real sentence in this model's own token ids.
pub fn sentence(dir: &Path) -> Vec<u32> {
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).unwrap();
    let ids = tok
        .encode("The capital of France is Paris, and the capital of Japan is Tokyo.")
        .unwrap();
    assert!((14..=15).contains(&ids.len()), "the small-batch kernel takes up to 15");
    ids
}
