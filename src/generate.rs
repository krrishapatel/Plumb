//! The generation loop: prefill the prompt, then sample one token at a time.

use std::time::{Duration, Instant};

use crate::Result;
use crate::model::{KvCache, Model};
use crate::sampler::Sampler;

/// Qwen2.5-Instruct's chat format (ChatML), with the default system prompt
/// its chat template adds when none is given.
pub fn chat_prompt(user: &str) -> String {
    format!(
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n\
         <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )
}

#[derive(Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub prefill_time: Duration,
    pub generated: usize,
    pub decode_time: Duration,
}

impl Stats {
    pub fn prefill_tok_per_s(&self) -> f64 {
        self.prompt_tokens as f64 / self.prefill_time.as_secs_f64()
    }

    /// Decode speed counts only the steps after the first token, which
    /// comes out of the prefill.
    pub fn decode_tok_per_s(&self) -> f64 {
        self.generated.saturating_sub(1) as f64 / self.decode_time.as_secs_f64()
    }
}

/// Anything that can run the model one step at a time. The CPU model does,
/// and so will the Metal one.
pub trait Engine {
    /// Process `tokens` after what is already cached; return the logits of
    /// the last one.
    fn next_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>>;
}

/// The CPU engine: the model plus its KV cache.
pub struct CpuEngine<'a> {
    pub model: &'a Model,
    pub cache: KvCache,
    /// If false, every step reruns the whole sequence with no cache. Only
    /// for benchmarking what the cache buys.
    pub use_cache: bool,
    history: Vec<u32>,
}

impl<'a> CpuEngine<'a> {
    pub fn new(model: &'a Model, use_cache: bool) -> Self {
        CpuEngine {
            model,
            cache: model.new_cache(),
            use_cache,
            history: Vec::new(),
        }
    }
}

impl Engine for CpuEngine<'_> {
    fn next_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if self.use_cache {
            return self.model.step(tokens, &mut self.cache, false, &mut |_, _, _| {}, None);
        }
        self.history.extend_from_slice(tokens);
        let mut fresh = self.model.new_cache();
        self.model
            .step(&self.history, &mut fresh, false, &mut |_, _, _| {}, None)
    }
}

/// Generate up to `max_new` tokens after `prompt`, stopping early at any
/// id in `stop`. `on_token` sees each new token as it is chosen.
pub fn generate(
    engine: &mut dyn Engine,
    prompt: &[u32],
    max_new: usize,
    sampler: &mut Sampler,
    stop: &[u32],
    on_token: &mut dyn FnMut(u32),
) -> Result<(Vec<u32>, Stats)> {
    let mut stats = Stats {
        prompt_tokens: prompt.len(),
        ..Default::default()
    };
    let mut out = Vec::new();
    if max_new == 0 {
        return Ok((out, stats));
    }

    let t0 = Instant::now();
    let mut logits = engine.next_logits(prompt)?;
    stats.prefill_time = t0.elapsed();

    let t0 = Instant::now();
    let mut history = prompt.to_vec();
    loop {
        let next = sampler.sample(&logits, &history);
        history.push(next);
        out.push(next);
        on_token(next);
        if stop.contains(&next) || out.len() >= max_new {
            break;
        }
        logits = engine.next_logits(&[next])?;
    }
    stats.decode_time = t0.elapsed();
    stats.generated = out.len();
    Ok((out, stats))
}

/// Peak memory (resident set size) of this process so far, in bytes.
pub fn peak_rss_bytes() -> usize {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    // macOS reports bytes; Linux reports kilobytes.
    if cfg!(target_os = "macos") {
        usage.ru_maxrss as usize
    } else {
        usage.ru_maxrss as usize * 1024
    }
}
