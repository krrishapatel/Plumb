//! Shared by the integration tests: find the model weights.

use std::path::PathBuf;

/// PLUMB_MODEL if set, else Qwen2.5-0.5B-Instruct in the Hugging Face
/// cache. Returns None (and the test passes with a note) if neither exists.
pub fn find_model() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("PLUMB_MODEL") {
        return Some(PathBuf::from(dir));
    }
    let home = std::env::var("HOME").ok()?;
    let snapshots = PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots");
    let found = std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.join("model.safetensors").exists());
    if found.is_none() {
        eprintln!("skipping: Qwen2.5-0.5B-Instruct not found (set PLUMB_MODEL)");
    }
    found
}
