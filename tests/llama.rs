//! The Llama family end to end, on the real SmolLM2-135M-Instruct weights. A
//! quick version of what harness/compare.py checks against PyTorch.

mod common;

use plumb::model::Model;
use plumb::tokenizer::Tokenizer;

#[test]
fn smollm2_predicts_tokyo() {
    let Some(dir) = common::find_smollm2() else { return };
    let model = Model::load(&dir, plumb::weights::Format::Bf16).expect("load model");
    assert!(model.layers.iter().all(|l| l.q_b.is_none()), "Llama has no biases");
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).unwrap();
    let ids = tok
        .encode("The capital of France is Paris, and the capital of Japan is")
        .unwrap();

    let mut names = 0;
    let logits = model
        .forward(&ids, &mut |name, _, data| {
            assert!(data.iter().all(|v| v.is_finite()), "{name} has NaN or inf");
            names += 1;
        })
        .expect("forward");
    // 1 embed + 9 checkpoints in each of 30 layers + final norm + logits.
    assert_eq!(names, 1 + 9 * 30 + 2);
    let last = &logits[(ids.len() - 1) * model.cfg.vocab_size..];
    assert_eq!(tok.decode(&[plumb::sampler::argmax(last)]), " Tokyo");
}
