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
#[cfg(target_arch = "aarch64")]
pub mod simd;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod sme;
pub mod tokenizer;
pub mod train;
pub mod weights;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
