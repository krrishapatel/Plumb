//! The model's shape, read from the config.json that ships with the weights.

use std::path::Path;

use serde::Deserialize;

use crate::Result;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Which family this is: "qwen2" or "llama". The math is the same apart from
    /// Qwen's bias on q, k and v; the default system prompt differs too.
    pub model_type: String,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cfg: Config = serde_json::from_str(&text)?;
        if !matches!(cfg.model_type.as_str(), "qwen2" | "llama") {
            return Err(format!("unsupported model type {}", cfg.model_type).into());
        }
        // Llama 3 stretches RoPE for long contexts. Running it without that would
        // give text that is only slightly wrong, so refuse instead.
        let raw: serde_json::Value = serde_json::from_str(&text)?;
        if !raw["rope_scaling"].is_null() {
            return Err("rope_scaling is not supported".into());
        }
        if !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads) {
            return Err("hidden_size must divide evenly into heads".into());
        }
        if !cfg.num_attention_heads.is_multiple_of(cfg.num_key_value_heads) {
            return Err("query heads must be a multiple of key/value heads".into());
        }
        Ok(cfg)
    }

    /// Size of one attention head (64 for Qwen2.5-0.5B).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}
