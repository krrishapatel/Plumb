//! Training data: text turned into one long list of token ids, and batches
//! of windows cut from it.
//!
//! Stories are joined with <|endoftext|> between them, so the model learns
//! where a story ends and `plumb generate` can stop there. A window can
//! start in the middle of one story and run into the next; the separator
//! tells the model the earlier text no longer matters.
//!
//! Tokens are cached on disk as little-endian u16 (the vocabulary is far
//! below 65536), next to the text, so tokenizing happens once.

use std::path::{Path, PathBuf};

use rayon::prelude::*;

use super::bpe::END_OF_TEXT;
use crate::Result;
use crate::sampler::Rng;
use crate::tokenizer::Tokenizer;

/// Tokenize `text`. Stories are tokenized in parallel; each ends with
/// <|endoftext|>.
pub fn tokenize(tok: &Tokenizer, text: &str) -> Result<Vec<u16>> {
    let eot = tok.token_id(END_OF_TEXT).ok_or("tokenizer has no <|endoftext|>")?;
    let stories: Vec<&str> = text
        .split(END_OF_TEXT)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let parts: Vec<Result<Vec<u16>>> = stories
        .par_iter()
        .map(|s| {
            let mut ids: Vec<u16> = tok.encode(s)?.into_iter().map(|i| i as u16).collect();
            ids.push(eot as u16);
            Ok(ids)
        })
        .collect();
    let mut out = Vec::new();
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// Tokens of `text_path`, read from the cache file if it is newer than both
/// the text and the tokenizer, else tokenized and cached.
pub fn load_tokens(tok: &Tokenizer, tok_path: &Path, text_path: &Path, max_bytes: usize) -> Result<Vec<u16>> {
    let cache = PathBuf::from(format!("{}.{}.tokens", text_path.display(), max_bytes));
    let modified = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let fresh = match (modified(&cache), modified(text_path), modified(tok_path)) {
        (Some(c), Some(t), Some(k)) => c > t && c > k,
        _ => false,
    };
    if fresh {
        let raw = std::fs::read(&cache)?;
        return Ok(raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect());
    }
    let text = read_text(text_path, max_bytes)?;
    let ids = tokenize(tok, &text)?;
    let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    super::checkpoint::write_atomic(&cache, &bytes)?;
    Ok(ids)
}

/// Up to `max_bytes` of a text file, cut back to the last whole story.
pub fn read_text(path: &Path, max_bytes: usize) -> Result<String> {
    let raw = std::fs::read(path)?;
    if raw.len() <= max_bytes {
        return Ok(String::from_utf8_lossy(&raw).into_owned());
    }
    let text = String::from_utf8_lossy(&raw[..max_bytes]).into_owned();
    Ok(match text.rfind(END_OF_TEXT) {
        Some(at) => text[..at + END_OF_TEXT.len()].to_string(),
        None => text,
    })
}

/// Random windows of `seq + 1` tokens. The first `seq` are the inputs and
/// the last `seq` are the targets: at every position the model predicts
/// the next token.
pub struct Batches {
    pub tokens: Vec<u16>,
    pub rng: Rng,
}

impl Batches {
    pub fn next(&mut self, batch: usize, seq: usize) -> (Vec<u32>, Vec<u32>) {
        let (mut x, mut y) = (Vec::with_capacity(batch * seq), Vec::with_capacity(batch * seq));
        let starts = self.tokens.len() - seq - 1;
        for _ in 0..batch {
            let at = (self.rng.next_u64() % starts as u64) as usize;
            let w = &self.tokens[at..at + seq + 1];
            x.extend(w[..seq].iter().map(|&t| t as u32));
            y.extend(w[1..].iter().map(|&t| t as u32));
        }
        (x, y)
    }
}

/// Validation windows: the first `count` back-to-back windows of the
/// validation tokens, the same ones every time, so losses compare across
/// steps and runs.
pub fn fixed_windows(tokens: &[u16], count: usize, seq: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..count)
        .map(|i| i * seq)
        .take_while(|at| at + seq < tokens.len())
        .map(|at| {
            let w = &tokens[at..at + seq + 1];
            (
                w[..seq].iter().map(|&t| t as u32).collect(),
                w[1..].iter().map(|&t| t as u32).collect(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_are_inputs_shifted_by_one() {
        let mut b = Batches {
            tokens: (0..100).collect(),
            rng: Rng::new(1),
        };
        let (x, y) = b.next(3, 8);
        assert_eq!(x.len(), 24);
        for (xr, yr) in x.chunks(8).zip(y.chunks(8)) {
            for i in 0..8 {
                assert_eq!(yr[i], xr[i] + 1);
            }
        }
    }

    #[test]
    fn validation_windows_do_not_overlap() {
        let tokens: Vec<u16> = (0..50).collect();
        let w = fixed_windows(&tokens, 10, 8);
        assert_eq!(w.len(), 6); // the 7th would need token 56
        assert_eq!(w[1].0[0], 8);
        assert_eq!(w[1].1[7], 16);
    }
}
