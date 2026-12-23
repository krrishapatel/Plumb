//! Sharing a pass must not change anyone's answer. Conversations of different
//! lengths go through the batcher together, more of them than there are slots, so
//! they join and leave at different times and slots get reused. Each must
//! produce the tokens it produces alone.

mod common;

use std::sync::{Arc, Mutex};

use plumb::batch::{BatchEngine, Batcher, CpuBatchEngine, Finish, Request};
use plumb::generate::{CpuEngine, Engine, generate};
use plumb::model::Model;
use plumb::sampler::Sampler;
use plumb::weights::Format;

/// (prompt, tokens to generate). The prompts are cut from one sentence, repeated,
/// at different places, so every one is different.
fn jobs(text: &[u32], count: usize, longest: usize) -> Vec<(Vec<u32>, usize)> {
    (0..count)
        .map(|i| {
            let len = 1 + (i * 37) % longest;
            let prompt = text.iter().cycle().skip(i * 4).take(len).copied().collect();
            (prompt, 3 + (i * 5) % 11)
        })
        .collect()
}

fn alone(engine: &mut dyn Engine, jobs: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    jobs.iter()
        .map(|(prompt, n)| {
            engine.truncate(0);
            generate(engine, prompt, *n, &mut Sampler::greedy(), &[], &mut |_| {})
                .unwrap()
                .0
        })
        .collect()
}

fn together(engine: impl BatchEngine, prefill: usize, jobs: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    let out = Arc::new(Mutex::new(vec![Vec::new(); jobs.len()]));
    let mut batcher = Batcher::new(engine, prefill);
    for (i, (prompt, n)) in jobs.iter().enumerate() {
        let (out, n) = (out.clone(), *n);
        batcher
            .submit(Request {
                prompt: prompt.clone(),
                max_new: n,
                sampler: Sampler::greedy(),
                stop: Vec::new(),
                on_token: Box::new(move |t, finish| {
                    let mine = &mut out.lock().unwrap()[i];
                    mine.push(t);
                    assert_eq!(finish, (mine.len() == n).then_some(Finish::Length));
                    true
                }),
            })
            .unwrap();
    }
    while !batcher.idle() {
        batcher.step().unwrap();
    }
    drop(batcher);
    Arc::try_unwrap(out).unwrap().into_inner().unwrap()
}

#[test]
fn cpu_batching_does_not_change_the_output() {
    for dir in common::models() {
        let model = Model::load(&dir, Format::Bf16).unwrap();
        let jobs = jobs(&common::sentence(&dir), 5, 20);
        let want = alone(&mut CpuEngine::new(&model, true), &jobs);
        let got = together(CpuBatchEngine::new(&model, 64, 3), 7, &jobs);
        assert_eq!(got, want);
    }
}

#[test]
fn a_cancelled_or_finished_conversation_frees_its_slot() {
    for dir in common::models() {
        let model = Model::load(&dir, Format::Bf16).unwrap();
        let mut batcher = Batcher::new(CpuBatchEngine::new(&model, 16, 1), 64);
        let count = Arc::new(Mutex::new([0, 0]));
        for who in 0..2 {
            let count = count.clone();
            let req = Request {
                prompt: vec![785, 6722],
                max_new: 5,
                sampler: Sampler::greedy(),
                stop: Vec::new(),
                on_token: Box::new(move |_, _| {
                    count.lock().unwrap()[who] += 1;
                    who == 1 // the first caller hangs up after one token
                }),
            };
            batcher.submit(req).unwrap();
        }
        while !batcher.idle() {
            batcher.step().unwrap();
        }
        assert_eq!(*count.lock().unwrap(), [1, 5]);

        let too_long = Request {
            prompt: vec![785; 12],
            max_new: 5,
            sampler: Sampler::greedy(),
            stop: Vec::new(),
            on_token: Box::new(|_, _| true),
        };
        assert!(batcher.submit(too_long).is_err(), "17 tokens cannot fit in 16");
    }
}

#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use plumb::batch::Row;
    use plumb::metal::MetalEngine;

    #[test]
    fn gpu_batching_does_not_change_the_output() {
        if metal::Device::system_default().is_none() {
            eprintln!("skipping: no Metal device on this machine");
            return;
        }
        for dir in common::models() {
            // The logits test below covers the other formats.
            let model = Model::load(&dir, Format::Bf16).unwrap();
            let jobs = jobs(&common::sentence(&dir), 24, 90);
            let want = alone(&mut MetalEngine::new(&model, 128).unwrap(), &jobs);
            for (slots, prefill) in [(3, 16), (20, 128)] {
                let engine = MetalEngine::with_slots(&model, 128, slots).unwrap();
                assert_eq!(together(engine, prefill, &jobs), want, "{slots} slots");
            }
        }
    }

    /// Greedy tokens can hide a small error, so compare logits too: the same text
    /// at the same positions, once alone and once with other slots busy.
    #[test]
    fn gpu_logits_do_not_depend_on_who_shares_the_pass() {
        if metal::Device::system_default().is_none() {
            return;
        }
        for dir in common::models() {
            for format in [Format::Bf16, Format::Q8, Format::Q4] {
                let model = Model::load(&dir, format).unwrap();
                let vocab = model.cfg.vocab_size;
                let mut engine = MetalEngine::with_slots(&model, 128, 24).unwrap();
                let mut single = MetalEngine::new(&model, 128).unwrap();
                // One pass size per kernel path: 2, 6 and 12 rows, then the tiled kernel.
                for slots in [2, 6, 12, 24] {
                    let texts: Vec<Vec<u32>> = jobs(&common::sentence(&dir), slots, 90)
                        .into_iter()
                        .map(|j| j.0)
                        .collect();
                    // Read everything but the last token of each text, one slot at a time.
                    for (slot, t) in texts.iter().enumerate().filter(|(_, t)| t.len() > 1) {
                        let rows: Vec<Row> = (0..t.len() - 1)
                            .map(|pos| Row {
                                token: t[pos],
                                slot,
                                pos,
                            })
                            .collect();
                        engine.run_batch(&rows, rows.len() - 1).unwrap();
                    }
                    let rows: Vec<Row> = texts
                        .iter()
                        .enumerate()
                        .map(|(slot, t)| Row {
                            token: t[t.len() - 1],
                            slot,
                            pos: t.len() - 1,
                        })
                        .collect();
                    let shared = engine.run_batch(&rows, 0).unwrap().to_vec();
                    for (slot, t) in texts.iter().enumerate() {
                        single.reset();
                        let want = single.next_logits(t).unwrap();
                        let got = &shared[slot * vocab..(slot + 1) * vocab];
                        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let diff = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale;
                        assert!(
                            diff < 1e-4,
                            "{format:?}, {slots} slots, slot {slot}: logits differ by {diff}"
                        );
                    }
                }
            }
        }
    }
}
