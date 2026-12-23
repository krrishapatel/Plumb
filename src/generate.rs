//! The generation loop: prefill the prompt, then sample one token at a time.

use std::time::{Duration, Instant};

use crate::Result;
use crate::model::{KvCache, Model};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

/// The ChatML chat format, which Qwen2.5-Instruct and SmolLM2-Instruct share.
/// `messages` are (role, text) pairs. If the first is not a system message, the
/// family's default one is added, as its chat template does.
pub fn chat_prompt(model_type: &str, messages: &[(&str, &str)]) -> String {
    let default = match model_type {
        "qwen2" => "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        _ => "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
    };
    let mut out = String::new();
    if messages.first().is_none_or(|(role, _)| *role != "system") {
        out.push_str(&format!("<|im_start|>system\n{default}<|im_end|>\n"));
    }
    for (role, text) in messages {
        out.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// The tokens that end an answer.
pub fn stop_tokens(tok: &Tokenizer) -> Vec<u32> {
    ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|s| tok.token_id(s))
        .collect()
}

#[derive(Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub prefill_time: Duration,
    pub generated: usize,
    pub decode_time: Duration,
    /// Speculative decoding only: tokens guessed, tokens the model agreed
    /// with, and forward passes run after the prefill.
    pub drafted: usize,
    pub accepted: usize,
    pub decode_steps: usize,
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

    /// Process `tokens` after what is already cached; return the logits of
    /// every one of them, one vocab-sized row per token. Used to check
    /// several guessed tokens in one forward pass.
    fn all_logits(&mut self, _tokens: &[u32]) -> Result<Vec<f32>> {
        Err("this engine cannot return logits for every token".into())
    }

    /// How many tokens the KV cache holds.
    fn cached_len(&self) -> usize;

    /// Forget every cached token after the first `len`. Rows past `len` are
    /// simply overwritten by the next step.
    fn truncate(&mut self, len: usize);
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
    fn all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if !self.use_cache {
            return Err("--no-cache cannot be combined with speculative decoding".into());
        }
        self.model.step(tokens, &mut self.cache, true, &mut |_, _, _| {}, None)
    }

    fn cached_len(&self) -> usize {
        self.cache.len
    }

    fn truncate(&mut self, len: usize) {
        if len >= self.cache.len {
            return;
        }
        let kv = self.model.cfg.num_key_value_heads * self.model.cfg.head_dim();
        for layer in self.cache.k.iter_mut().chain(self.cache.v.iter_mut()) {
            layer.truncate(len * kv);
        }
        self.cache.len = len;
    }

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

/// Guess the next tokens by prompt lookup: find the most recent earlier
/// place where the last `n` tokens of `history` appeared (trying n = 3, then
/// 2) that is followed by at least 2 more tokens, and return up to `k` of
/// them. Empty if nothing matches.
///
/// The most recent match is often right next to the end, where only 1 token
/// follows it; a 1-token guess saves little, so such matches are skipped.
/// This works when the output repeats its input: code edits, quoting,
/// summaries, structured text.
pub fn lookup_draft(history: &[u32], k: usize) -> Vec<u32> {
    const MIN_GUESS: usize = 2;
    if k < MIN_GUESS {
        return Vec::new();
    }
    for n in [3usize, 2] {
        if history.len() <= n {
            continue;
        }
        let tail = &history[history.len() - n..];
        // Search backwards, skipping the tail itself.
        for start in (0..history.len() - n).rev() {
            if &history[start..start + n] == tail {
                let from = start + n;
                let to = (from + k).min(history.len());
                if to - from >= MIN_GUESS {
                    return history[from..to].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Greedy generation with speculative decoding by prompt lookup.
///
/// Each step feeds the last chosen token plus up to `k` guessed ones in a
/// single forward pass, which reads the weights once for all of them. The
/// sampler then picks a token from each row of logits in order; every guess
/// that matches what the sampler would have picked anyway is kept, the first
/// mismatch is replaced by the sampler's choice, and the KV cache is rolled
/// back past the rejected guesses. The output is the same as `generate`'s
/// whenever the sampler is deterministic (temperature 0), which is required.
pub fn generate_lookup(
    engine: &mut dyn Engine,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    sampler: &mut Sampler,
    stop: &[u32],
    on_token: &mut dyn FnMut(u32),
) -> Result<(Vec<u32>, Stats)> {
    if !sampler.is_greedy() {
        return Err("speculative decoding needs --temperature 0".into());
    }
    let mut stats = Stats {
        prompt_tokens: prompt.len(),
        ..Default::default()
    };
    let mut out = Vec::new();
    if max_new == 0 {
        return Ok((out, stats));
    }

    let t0 = Instant::now();
    let logits = engine.next_logits(prompt)?;
    stats.prefill_time = t0.elapsed();

    let t0 = Instant::now();
    let mut history = prompt.to_vec();
    // `next` is chosen but not yet in the KV cache.
    let mut next = sampler.sample(&logits, &history);
    let mut done = false;
    let mut emit = |t: u32, history: &mut Vec<u32>, out: &mut Vec<u32>| -> bool {
        history.push(t);
        out.push(t);
        on_token(t);
        stop.contains(&t) || out.len() >= max_new
    };
    done |= emit(next, &mut history, &mut out);

    while !done {
        let room = max_new - out.len();
        let draft = lookup_draft(&history, k.min(room));
        let base = engine.cached_len();
        let mut feed = vec![next];
        feed.extend_from_slice(&draft);
        let rows = if draft.is_empty() {
            engine.next_logits(&feed)?
        } else {
            engine.all_logits(&feed)?
        };
        stats.decode_steps += 1;
        stats.drafted += draft.len();
        let vocab = rows.len() / if draft.is_empty() { 1 } else { feed.len() };

        // Row i holds the model's prediction after feed[..=i].
        let mut kept = 0;
        for i in 0..=draft.len() {
            let choice = sampler.sample(&rows[i * vocab..(i + 1) * vocab], &history);
            next = choice;
            if i < draft.len() && choice == draft[i] {
                kept += 1;
                done = emit(choice, &mut history, &mut out);
                if done {
                    break;
                }
            } else {
                // A correction (or, if every guess was right, one more free
                // token). It is not in the cache yet: it becomes the next feed.
                done = emit(choice, &mut history, &mut out);
                break;
            }
        }
        stats.accepted += kept;
        // The cache now holds `next`'s predecessor and the kept guesses.
        engine.truncate(base + 1 + kept);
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

#[cfg(test)]
mod tests {
    use super::lookup_draft;

    #[test]
    fn lookup_guesses_what_followed_the_last_match() {
        // "1 2 3 4 5 ... 1 2 3" -> the earlier "1 2 3" was followed by 4 5 6.
        let h = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3];
        assert_eq!(lookup_draft(&h, 3), vec![4, 5, 6]);
        assert_eq!(lookup_draft(&h, 10), vec![4, 5, 6, 9, 1, 2, 3]);
    }

    #[test]
    fn lookup_skips_matches_with_one_token_after_them() {
        // The most recent earlier "8 8" (positions 4-5) is followed by just one
        // token, so the older match at the start is used instead.
        let h = [8, 8, 1, 2, 8, 8, 8];
        assert_eq!(lookup_draft(&h, 4), vec![1, 2, 8, 8]);
        assert!(lookup_draft(&[1, 2, 3], 4).is_empty());
    }
}
