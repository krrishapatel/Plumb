//! Training a byte-level BPE tokenizer, written out as a tokenizer.json that
//! plumb's tokenizer and Hugging Face's both read.
//!
//! BPE training, in short:
//!
//!  1. Split the text into chunks with the same regex the tokenizer uses
//!     (GPT-2's: a word with its leading space, a number, a run of
//!     punctuation, whitespace) and count how often each chunk appears.
//!  2. Write every chunk as a list of single bytes. The vocabulary starts
//!     as the 256 byte values.
//!  3. Find the adjacent pair of symbols that appears most often across all
//!     chunks (weighted by how often each chunk appears). Make it a new
//!     symbol, record the merge, and replace the pair everywhere.
//!  4. Repeat until the vocabulary is the size asked for.
//!
//! The merge list, in order, is the tokenizer: encoding replays it.
//!
//! Pair counts are kept up to date as merges happen, instead of recounted:
//! a merge only changes the chunks that contained the pair, and an index
//! from each pair to those chunks finds them.

use std::collections::{HashMap, HashSet};

use fancy_regex::Regex;

use crate::Result;
use crate::tokenizer::{GPT2_SPLIT, bytes_to_unicode};

pub const END_OF_TEXT: &str = "<|endoftext|>";

pub struct Trained {
    /// Symbol strings by id, in the printable byte-character form.
    pub vocab: Vec<String>,
    pub merges: Vec<(String, String)>,
    pub eot_id: u32,
}

/// Count chunks in `text`. Stories are separated by <|endoftext|>, which is
/// never split or merged.
pub fn count_chunks(text: &str) -> Result<HashMap<String, u64>> {
    let re = Regex::new(GPT2_SPLIT)?;
    let mut counts = HashMap::new();
    for part in text.split(END_OF_TEXT) {
        for m in re.find_iter(part) {
            *counts.entry(m?.as_str().to_string()).or_insert(0) += 1;
        }
    }
    Ok(counts)
}

/// Learn merges until the vocabulary has `vocab_size` entries, counting the
/// 256 bytes and <|endoftext|>.
pub fn train(counts: &HashMap<String, u64>, vocab_size: usize) -> Trained {
    let table = bytes_to_unicode();
    // Ids: 0..256 are the bytes, 256 is <|endoftext|>, merges come after.
    let mut vocab: Vec<String> = table.iter().map(|c| c.to_string()).collect();
    vocab.push(END_OF_TEXT.to_string());
    let eot_id = 256;

    // Sort so the result does not depend on hash map order.
    let mut chunks: Vec<(&String, &u64)> = counts.iter().collect();
    chunks.sort();
    let mut words: Vec<Vec<u32>> = chunks
        .iter()
        .map(|(s, _)| s.bytes().map(|b| b as u32).collect())
        .collect();
    let freq: Vec<i64> = chunks.iter().map(|(_, c)| **c as i64).collect();

    let mut pairs: HashMap<(u32, u32), i64> = HashMap::new();
    let mut where_: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();
    for (i, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            *pairs.entry((p[0], p[1])).or_insert(0) += freq[i];
            where_.entry((p[0], p[1])).or_default().insert(i);
        }
    }

    let mut merges = Vec::new();
    while vocab.len() < vocab_size {
        // Most frequent pair; ties go to the smallest ids, so runs repeat.
        let Some((&best, &count)) = pairs
            .iter()
            .filter(|(_, c)| **c > 0)
            .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        else {
            break;
        };
        if count < 2 {
            break;
        }
        let new_id = vocab.len() as u32;
        vocab.push(format!("{}{}", vocab[best.0 as usize], vocab[best.1 as usize]));
        merges.push((vocab[best.0 as usize].clone(), vocab[best.1 as usize].clone()));

        let mut touched: Vec<usize> = where_.remove(&best).unwrap_or_default().into_iter().collect();
        touched.sort_unstable();
        for i in touched {
            let old = &words[i];
            // Take this chunk's pairs out of the counts, merge, put them back.
            for p in old.windows(2) {
                *pairs.get_mut(&(p[0], p[1])).unwrap() -= freq[i];
            }
            let mut merged = Vec::with_capacity(old.len());
            let mut j = 0;
            while j < old.len() {
                if j + 1 < old.len() && (old[j], old[j + 1]) == best {
                    merged.push(new_id);
                    j += 2;
                } else {
                    merged.push(old[j]);
                    j += 1;
                }
            }
            for p in merged.windows(2) {
                *pairs.entry((p[0], p[1])).or_insert(0) += freq[i];
                where_.entry((p[0], p[1])).or_default().insert(i);
            }
            words[i] = merged;
        }
        pairs.remove(&best);
    }
    Trained { vocab, merges, eot_id }
}

/// The tokenizer.json. Its settings match what plumb's tokenizer supports:
/// no normalizer, GPT-2's regex through the ByteLevel pre-tokenizer.
pub fn tokenizer_json(t: &Trained) -> serde_json::Value {
    let vocab: serde_json::Map<String, serde_json::Value> = t
        .vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), serde_json::json!(i)))
        .collect();
    let merges: Vec<[&str; 2]> = t.merges.iter().map(|(a, b)| [a.as_str(), b.as_str()]).collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [{
            "id": t.eot_id, "content": END_OF_TEXT, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }],
        "normalizer": null,
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
        "post_processor": null,
        "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    #[test]
    fn learns_common_pairs_first_and_round_trips() {
        let text = "the cat sat on the mat. the cat ran.<|endoftext|>the dog sat.";
        let t = train(&count_chunks(text).unwrap(), 257 + 20);
        // "at" is the most common pair (cat twice, sat twice, mat), then "th"
        // and "he" (four each; "th" has the smaller ids).
        let first: Vec<(&str, &str)> = t.merges.iter().take(3).map(|(a, b)| (a.as_str(), b.as_str())).collect();
        assert_eq!(first, [("a", "t"), ("h", "e"), ("t", "he")]);
        let path = std::env::temp_dir().join(format!("plumb-bpe-{}.json", std::process::id()));
        std::fs::write(&path, tokenizer_json(&t).to_string()).unwrap();
        let tok = Tokenizer::load(&path).unwrap();
        let ids = tok.encode(text).unwrap();
        assert!(ids.len() < text.len() / 2, "{} ids for {} bytes", ids.len(), text.len());
        assert!(ids.contains(&256));
        assert_eq!(tok.decode(&ids), text);
        std::fs::remove_file(&path).unwrap();
    }
}
