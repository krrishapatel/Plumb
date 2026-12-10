//! plumb: a small LLM inference engine, written from scratch.

pub mod config;
pub mod generate;
pub mod model;
pub mod npy;
pub mod ops;
pub mod safetensors;
pub mod sampler;
pub mod tokenizer;
pub mod weights;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
