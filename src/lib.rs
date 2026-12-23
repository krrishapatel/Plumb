//! plumb: a small LLM inference engine, written from scratch.

pub mod batch;
pub mod config;
pub mod generate;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;
pub mod npy;
pub mod ops;
pub mod safetensors;
pub mod sampler;
pub mod serve;
pub mod tokenizer;
pub mod weights;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
