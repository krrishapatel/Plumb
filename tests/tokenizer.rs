//! The tokenizer must give exactly the ids Hugging Face gives, on every
//! string in tests/fixtures/ (made by harness/make_tokenizer_fixture.py),
//! for both models. One wrong id means the model sees
//! different input, so "close" does not count here.

mod common;

use plumb::tokenizer::{StreamDecoder, Tokenizer};

#[test]
fn matches_hugging_face_exactly_on_qwen() {
    let Some(dir) = common::find_model() else { return };
    check_fixture(&dir, "tests/fixtures/tokenizer.json");
}

/// SmolLM2 splits text another way (every digit alone, then GPT-2's regex) and
/// does no Unicode normalization.
#[test]
fn matches_hugging_face_exactly_on_smollm2() {
    let Some(dir) = common::find_smollm2() else { return };
    check_fixture(&dir, "tests/fixtures/tokenizer-smollm2.json");
}

fn check_fixture(dir: &std::path::Path, fixture: &str) {
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).unwrap();
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
    let mut total = 0;
    for case in cases.as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = tok.encode(text).unwrap();
        let short: String = text.chars().take(40).collect();
        assert_eq!(got, want, "encode differs for {short:?}");
        assert_eq!(
            tok.decode(&got),
            case["decoded"].as_str().unwrap(),
            "decode differs for {short:?}"
        );
        total += got.len();
    }
    assert!(total > 1000, "fixture looks too small");
}

#[test]
fn streaming_decode_holds_back_split_characters() {
    let Some(dir) = common::find_model() else { return };
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).unwrap();
    let text = "family 👨‍👩‍👧‍👦 and 日本語";
    let ids = tok.encode(text).unwrap();
    let mut stream = StreamDecoder::default();
    let mut out = String::new();
    for id in ids {
        let piece = stream.push(&tok, id);
        assert!(!piece.contains('\u{FFFD}'), "printed a broken character");
        out.push_str(&piece);
    }
    assert_eq!(out, text);
}
