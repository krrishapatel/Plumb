//! Byte-level BPE tokenizer, read from the tokenizer.json that ships with
//! the model. This is the same scheme GPT-2 introduced and Qwen and Llama 3
//! still use.
//!
//! Encoding a string takes four steps:
//!
//!  1. Cut out special tokens like `<|im_start|>`. They map straight to
//!     their ids and never go through BPE.
//!  2. If the tokenizer asks for it (Qwen does, SmolLM2 does not), normalize
//!     the rest to Unicode NFC, so "é" typed as one code point
//!     and "é" typed as "e" plus an accent give the same tokens.
//!  3. Pre-tokenize: a regex splits the text into chunks (words with their
//!     leading space, single digits, runs of punctuation, whitespace).
//!     Merges never cross a chunk boundary.
//!  4. BPE each chunk. Start from its UTF-8 bytes, one symbol per byte.
//!     Then keep merging the adjacent pair with the best (lowest) rank in
//!     the merge list until no pair in the list is left. Each final symbol
//!     is a token in the vocabulary.
//!
//! "Byte-level" means the base alphabet is the 256 byte values, so any
//! string can be encoded and there is no unknown token. To keep the vocab
//! file readable, each byte is stored as a printable character (a space
//! becomes 'Ġ', a newline becomes 'Ċ'). `byte_to_char` is that mapping.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::Result;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    /// Rank of each merge: lower merges first. Key is the pair of symbols.
    ranks: HashMap<(String, String), u32>,
    /// Special tokens, longest first so that matching is greedy.
    added: Vec<(String, u32)>,
    added_ids: HashMap<u32, String>,
    split: Regex,
    /// Cut every digit out as its own chunk before `split` runs.
    single_digits: bool,
    nfc: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// BPE results per chunk. Common words repeat a lot, so this saves time.
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

/// GPT-2's byte-to-character table. Printable bytes map to themselves; the
/// rest (control characters, space, and a few others) are moved up to
/// code points 256 and beyond so every byte has a visible character.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u8 {
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        table[b as usize] = if printable {
            b as char
        } else {
            let c = char::from_u32(next).unwrap();
            next += 1;
            c
        };
    }
    table
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let model = &json["model"];
        if model["type"] != "BPE" {
            return Err("only BPE tokenizers are supported".into());
        }

        let mut vocab = HashMap::new();
        for (tok, id) in model["vocab"].as_object().ok_or("missing vocab")? {
            vocab.insert(tok.clone(), id.as_u64().ok_or("bad id")? as u32);
        }

        let mut ranks = HashMap::new();
        for (rank, m) in model["merges"].as_array().ok_or("missing merges")?.iter().enumerate() {
            // Older files store "a b", newer ones store ["a", "b"].
            let (a, b) = match m {
                serde_json::Value::String(s) => {
                    let (a, b) = s.split_once(' ').ok_or("bad merge")?;
                    (a.to_string(), b.to_string())
                }
                serde_json::Value::Array(p) => (
                    p[0].as_str().ok_or("bad merge")?.to_string(),
                    p[1].as_str().ok_or("bad merge")?.to_string(),
                ),
                _ => return Err("bad merge".into()),
            };
            ranks.insert((a, b), rank as u32);
        }

        let mut added = Vec::new();
        for t in json["added_tokens"].as_array().ok_or("missing added_tokens")? {
            let content = t["content"].as_str().ok_or("bad added token")?.to_string();
            added.push((content, t["id"].as_u64().ok_or("bad id")? as u32));
        }
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let added_ids: HashMap<u32, String> = added.iter().map(|(s, id)| (*id, s.clone())).collect();

        let (split, single_digits) = pre_tokenizer(&json["pre_tokenizer"])?;
        let nfc = match json["normalizer"]["type"].as_str() {
            None => false,
            Some("NFC") => true,
            Some(other) => return Err(format!("unsupported normalizer {other}").into()),
        };

        let size = vocab
            .values()
            .chain(added_ids.keys())
            .max()
            .map_or(0, |m| *m as usize + 1);
        let mut id_to_token = vec![String::new(); size];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }

        let byte_to_char = bytes_to_unicode();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();

        Ok(Self {
            vocab,
            id_to_token,
            ranks,
            added,
            added_ids,
            split,
            single_digits,
            nfc,
            byte_to_char,
            char_to_byte,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.added
            .iter()
            .find(|(t, _)| t == s)
            .map(|(_, id)| *id)
            .or_else(|| self.vocab.get(s).copied())
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut rest = text;
        // Step 1: peel off special tokens.
        while !rest.is_empty() {
            let next_special = self
                .added
                .iter()
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|pos| (pos, s.len(), *id)))
                .min_by_key(|(pos, len, _)| (*pos, std::cmp::Reverse(*len)));
            match next_special {
                Some((pos, len, id)) => {
                    self.encode_plain(&rest[..pos], &mut ids)?;
                    ids.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids)?;
                    break;
                }
            }
        }
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let text: String = if self.nfc { text.nfc().collect() } else { text.into() }; // step 2
        if !self.single_digits {
            return self.encode_chunks(&text, ids);
        }
        // The regex must see the text between digits on its own: it treats
        // whitespace at the end of its input differently from whitespace
        // before a word.
        let mut from = 0;
        for (at, digit) in text.char_indices().filter(|(_, c)| c.is_numeric()) {
            self.encode_chunks(&text[from..at], ids)?;
            from = at + digit.len_utf8();
            self.encode_chunks(&text[at..from], ids)?;
        }
        self.encode_chunks(&text[from..], ids)
    }

    fn encode_chunks(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for m in self.split.find_iter(text) {
            // step 3
            let chunk = m?.as_str();
            if let Some(hit) = self.cache.lock().unwrap().get(chunk) {
                ids.extend_from_slice(hit);
                continue;
            }
            let out = self.bpe(chunk)?; // step 4
            ids.extend_from_slice(&out);
            self.cache.lock().unwrap().insert(chunk.to_string(), out);
        }
        Ok(())
    }

    fn bpe(&self, chunk: &str) -> Result<Vec<u32>> {
        let mut symbols: Vec<String> = chunk
            .bytes()
            .map(|b| self.byte_to_char[b as usize].to_string())
            .collect();
        loop {
            // Find the adjacent pair with the lowest merge rank.
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.ranks.get(&(w[0].clone(), w[1].clone())).map(|r| (*r, i)))
                .min();
            let Some((rank, _)) = best else { break };
            // Merge every occurrence of that pair, left to right.
            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && self.ranks.get(&(symbols[i].clone(), symbols[i + 1].clone())) == Some(&rank)
                {
                    merged.push(format!("{}{}", symbols[i], symbols[i + 1]));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut symbols[i]));
                    i += 1;
                }
            }
            symbols = merged;
        }
        symbols
            .iter()
            .map(|s| {
                self.vocab
                    .get(s)
                    .copied()
                    .ok_or_else(|| format!("symbol {s:?} not in vocab").into())
            })
            .collect()
    }

    /// The raw bytes a token stands for. One token can be part of a UTF-8
    /// character (emoji often take several tokens), so this is bytes, not text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(s) = self.added_ids.get(&id) {
            return s.as_bytes().to_vec();
        }
        let tok = self.id_to_token.get(id as usize).map(String::as_str).unwrap_or("");
        tok.chars().filter_map(|c| self.char_to_byte.get(&c).copied()).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Prints tokens as they arrive. Holds back bytes until they form complete
/// UTF-8 characters, so an emoji split over two tokens prints correctly.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend(tok.token_bytes(id));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) if e.error_len().is_none() => {
                // The tail is an unfinished character. Print what is complete.
                let good = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..good]).into_owned();
                self.pending.drain(..good);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                out
            }
        }
    }
}

/// GPT-2's splitting regex, which Hugging Face's "ByteLevel" step uses when the
/// file does not bring its own.
pub const GPT2_SPLIT: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// The chunk regex, and whether digits are cut out one by one before it.
/// Anything not known here is an error: skipping a step would give ids that are
/// wrong only on some text.
fn pre_tokenizer(pre: &serde_json::Value) -> Result<(Regex, bool)> {
    let steps = match pre["pretokenizers"].as_array() {
        Some(steps) => steps.iter().collect(),
        None => vec![pre],
    };
    let (mut pattern, mut single_digits) = (None, false);
    for step in steps {
        match step["type"].as_str() {
            Some("Split") => pattern = step["pattern"]["Regex"].as_str(),
            Some("Digits") if step["individual_digits"] == true => single_digits = true,
            Some("ByteLevel") if step["use_regex"] == true => pattern = Some(GPT2_SPLIT),
            Some("ByteLevel") => {}
            other => return Err(format!("unsupported pre-tokenizer step {other:?}").into()),
        }
    }
    Ok((
        Regex::new(pattern.ok_or("no splitting regex in pre_tokenizer")?)?,
        single_digits,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_is_a_bijection_and_keeps_ascii() {
        let t = bytes_to_unicode();
        let unique: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
    }
}
