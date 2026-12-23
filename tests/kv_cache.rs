//! The KV cache must not change the answer. Running a sequence in one pass,
//! or as a prompt followed by one token at a time, has to give the same
//! logits at every position.

mod common;

use plumb::model::Model;
use plumb::weights::Format;

#[test]
fn cached_decoding_matches_full_recompute() {
    for dir in common::models() {
        let tokens = common::sentence(&dir);
        let model = Model::load(&dir, Format::Bf16).unwrap();
        let vocab = model.cfg.vocab_size;
        let full = model.forward(&tokens, &mut |_, _, _| {}).unwrap();

        let prompt_len = 6;
        let mut cache = model.new_cache();
        let first = model
            .step(&tokens[..prompt_len], &mut cache, true, &mut |_, _, _| {}, None)
            .unwrap();
        let mut got = first;
        for &t in &tokens[prompt_len..] {
            got.extend(model.step(&[t], &mut cache, true, &mut |_, _, _| {}, None).unwrap());
        }
        assert_eq!(cache.len, tokens.len());

        for pos in 0..tokens.len() {
            let a = &full[pos * vocab..(pos + 1) * vocab];
            let b = &got[pos * vocab..(pos + 1) * vocab];
            let max_diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            // Same operations in the same order, so this should be (nearly) exact.
            assert!(max_diff < 1e-4, "position {pos}: logits differ by {max_diff}");
        }
    }
}
