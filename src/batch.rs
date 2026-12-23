//! Serving several conversations at once (continuous batching).
//!
//! One decode step reads every weight of the model to produce one token. A pass
//! that carries one token for each of 8 conversations still reads the weights
//! once, so it takes about half the time of 8 passes (measured on an M4).
//!
//! Every token in a pass is a `Row`: the token, its position in its own
//! conversation, and the slot of the KV cache that conversation owns. Rows only
//! look at keys in their own slot, so conversations cannot affect each other.
//!
//! "Continuous" is about who is in the batch. A finished conversation leaves its
//! slot right away and a waiting one takes it on the next pass; nobody waits for
//! the whole batch to finish. New prompts are read in pieces of at most
//! `prefill` tokens per pass, alongside the tokens being generated, so one long
//! prompt slows the others a little instead of stopping them.

use std::collections::VecDeque;

use rayon::prelude::*;

use crate::Result;
use crate::config::Config;
use crate::model::{KvCache, Model};
use crate::sampler::Sampler;

/// One token of a pass.
#[derive(Debug, Clone, Copy)]
pub struct Row {
    pub token: u32,
    pub slot: usize,
    pub pos: usize,
}

/// A model with a KV cache split into slots.
pub trait BatchEngine {
    fn config(&self) -> &Config;
    fn slots(&self) -> usize;
    /// Most tokens one slot can hold.
    fn max_ctx(&self) -> usize;
    /// Run all rows in one pass. Returns logits for rows[logits_from..], one
    /// vocab-sized row each. Rows of one slot must have consecutive positions
    /// that continue what the slot holds; position 0 starts it over.
    fn run_batch(&mut self, rows: &[Row], logits_from: usize) -> Result<&[f32]>;
}

/// The CPU version. It runs the slots one after another, so it is no faster than
/// separate runs. It exists so the scheduler can be tested without a GPU.
pub struct CpuBatchEngine<'a> {
    model: &'a Model,
    caches: Vec<KvCache>,
    max_ctx: usize,
    logits: Vec<f32>,
}

impl<'a> CpuBatchEngine<'a> {
    pub fn new(model: &'a Model, max_ctx: usize, slots: usize) -> Self {
        CpuBatchEngine {
            model,
            caches: (0..slots).map(|_| model.new_cache()).collect(),
            max_ctx,
            logits: Vec::new(),
        }
    }
}

impl BatchEngine for CpuBatchEngine<'_> {
    fn config(&self) -> &Config {
        &self.model.cfg
    }

    fn slots(&self) -> usize {
        self.caches.len()
    }

    fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn run_batch(&mut self, rows: &[Row], logits_from: usize) -> Result<&[f32]> {
        let vocab = self.model.cfg.vocab_size;
        self.logits.clear();
        self.logits.resize((rows.len() - logits_from) * vocab, 0.0);
        for slot in 0..self.caches.len() {
            let mine: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].slot == slot).collect();
            let Some(&first) = mine.first() else { continue };
            if rows[first].pos == 0 {
                self.caches[slot] = self.model.new_cache();
            }
            if rows[first].pos != self.caches[slot].len {
                return Err(format!("slot {slot} does not continue at position {}", rows[first].pos).into());
            }
            let tokens: Vec<u32> = mine.iter().map(|&i| rows[i].token).collect();
            let out = self
                .model
                .step(&tokens, &mut self.caches[slot], true, &mut |_, _, _| {}, None)?;
            for (k, &i) in mine.iter().enumerate().filter(|(_, i)| **i >= logits_from) {
                self.logits[(i - logits_from) * vocab..][..vocab].copy_from_slice(&out[k * vocab..][..vocab]);
            }
        }
        Ok(&self.logits)
    }
}

/// Why a conversation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model produced a stop token.
    Stop,
    /// It reached its token limit.
    Length,
}

/// Something to generate. `on_token` gets each token as it is chosen, with the
/// reason if it is the last one. Returning false cancels the rest.
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampler: Sampler,
    pub stop: Vec<u32>,
    pub on_token: Box<dyn FnMut(u32, Option<Finish>) -> bool + Send>,
}

struct Active {
    req: Request,
    /// Prompt and generated tokens so far.
    history: Vec<u32>,
    /// How many of them are in the KV cache.
    cached: usize,
}

pub struct Batcher<E: BatchEngine> {
    pub engine: E,
    slots: Vec<Option<Active>>,
    waiting: VecDeque<Request>,
    /// Most prompt tokens read per pass, over all conversations.
    prefill: usize,
}

impl<E: BatchEngine> Batcher<E> {
    pub fn new(engine: E, prefill: usize) -> Self {
        Batcher {
            slots: (0..engine.slots()).map(|_| None).collect(),
            engine,
            waiting: VecDeque::new(),
            prefill: prefill.max(1),
        }
    }

    /// Queue a request. It starts when a slot is free.
    pub fn submit(&mut self, req: Request) -> Result<()> {
        if req.prompt.is_empty() || req.max_new == 0 {
            return Err("the prompt and the token limit must not be empty".into());
        }
        let need = req.prompt.len() + req.max_new;
        if need > self.engine.max_ctx() {
            return Err(format!(
                "prompt plus new tokens is {need}, over this server's limit of {}",
                self.engine.max_ctx()
            )
            .into());
        }
        self.waiting.push_back(req);
        Ok(())
    }

    /// True if nothing is running or waiting.
    pub fn idle(&self) -> bool {
        self.waiting.is_empty() && self.slots.iter().all(Option::is_none)
    }

    /// Run one pass: a token for every conversation that is generating, plus the
    /// next piece of any prompts still being read.
    pub fn step(&mut self) -> Result<()> {
        for slot in self.slots.iter_mut().filter(|s| s.is_none()) {
            let Some(mut req) = self.waiting.pop_front() else { break };
            *slot = Some(Active {
                history: std::mem::take(&mut req.prompt),
                req,
                cached: 0,
            });
        }

        // Rows that need logits go last, so the output layer can run on just them.
        let (mut rows, mut last) = (Vec::new(), Vec::new());
        let mut budget = self.prefill;
        for (slot, a) in self.slots.iter_mut().enumerate() {
            let Some(a) = a else { continue };
            let todo = a.history.len() - a.cached;
            // One token is a normal decode step and always goes. More is a prompt.
            let take = if todo == 1 { 1 } else { todo.min(budget) };
            if todo > 1 {
                budget -= take;
            }
            for pos in a.cached..a.cached + take {
                let row = Row {
                    token: a.history[pos],
                    slot,
                    pos,
                };
                let wants_logits = pos + 1 == a.history.len();
                if wants_logits { &mut last } else { &mut rows }.push(row);
            }
            a.cached += take;
        }
        if rows.is_empty() && last.is_empty() {
            return Ok(());
        }
        // A pass must produce something; if every prompt is mid-way, take one row's.
        let from = rows.len().min(rows.len() + last.len() - 1);
        let sampled = !last.is_empty();
        rows.append(&mut last);
        let vocab = self.engine.config().vocab_size;
        let logits = self.engine.run_batch(&rows, from)?;
        if !sampled {
            return Ok(());
        }

        // Sampling reads a whole vocabulary per conversation, so spread it over cores.
        let mut due: Vec<(&mut Option<Active>, &[f32])> = Vec::new();
        let mut by_slot: Vec<Option<&mut Option<Active>>> = self.slots.iter_mut().map(Some).collect();
        for (row, l) in rows[from..].iter().zip(logits.chunks_exact(vocab)) {
            due.push((by_slot[row.slot].take().expect("one row per slot"), l));
        }
        due.par_iter_mut().for_each(|(slot, l)| {
            let a = slot.as_mut().expect("the slot is active");
            let next = a.req.sampler.sample(l, &a.history);
            a.history.push(next);
            a.req.max_new -= 1;
            let finish = if a.req.stop.contains(&next) {
                Some(Finish::Stop)
            } else if a.req.max_new == 0 {
                Some(Finish::Length)
            } else {
                None
            };
            let wanted = (a.req.on_token)(next, finish);
            if finish.is_some() || !wanted {
                **slot = None; // frees the slot for the next pass
            }
        });
        Ok(())
    }
}
