//! Training a small Llama from scratch: the same architecture plumb runs,
//! with a backward pass, an optimizer and a data pipeline added.
//!
//!   bpe.rs         learn a tokenizer from the training text
//!   data.rs        text to token ids, and random batches of windows
//!   params.rs      every weight in one flat buffer, and their starting values
//!   model.rs       forward pass that keeps what backward needs, loss, backward
//!   optim.rs       AdamW, gradient clipping, learning rate schedule
//!   checkpoint.rs  save and load, as a folder `plumb generate` can open
//!
//! This file has the training loop and the gradient dump the PyTorch
//! harness uses.

pub mod bpe;
pub mod checkpoint;
pub mod data;
pub mod model;
pub mod optim;
pub mod params;

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::config::Config;
use crate::npy;
use crate::sampler::Rng;
use crate::tokenizer::Tokenizer;
use model::Net;
use optim::AdamW;
use params::{Params, Shape};

/// Everything that decides a training run. Saved in state.json, so a resumed
/// run uses the same settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Settings {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub inter: usize,
    /// Tokens per training window.
    pub seq: usize,
    /// Windows per forward/backward pass.
    pub batch: usize,
    /// Passes whose gradients add up into one optimizer step.
    pub accum: usize,
    pub steps: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup: usize,
    pub weight_decay: f32,
    pub clip: f32,
    pub seed: u64,
    pub eval_every: usize,
    /// Validation windows of `seq` tokens.
    pub eval_windows: usize,
    pub save_every: usize,
    pub rope_theta: f32,
    pub eps: f32,
    /// Only the first this many bytes of the training text are used.
    pub train_bytes: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            hidden: 256,
            layers: 6,
            heads: 8,
            kv_heads: 4,
            inter: 688,
            seq: 256,
            batch: 16,
            accum: 1,
            steps: 5000,
            lr: 1e-3,
            min_lr: 1e-4,
            warmup: 200,
            weight_decay: 0.1,
            clip: 1.0,
            seed: 0,
            eval_every: 250,
            eval_windows: 256,
            save_every: 250,
            rope_theta: 10000.0,
            eps: 1e-5,
            train_bytes: usize::MAX,
        }
    }
}

impl Settings {
    pub fn shape(&self, vocab: usize) -> Shape {
        Shape {
            vocab,
            hidden: self.hidden,
            layers: self.layers,
            heads: self.heads,
            kv_heads: self.kv_heads,
            inter: self.inter,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    step: usize,
    rng: u64,
    seconds: f64,
    settings: Settings,
}

/// A trained or freshly made model folder, loaded for training.
pub fn load_net(dir: &Path) -> Result<Net> {
    let cfg = Config::load(&dir.join("config.json"))?;
    let shape = checkpoint::shape_of(&cfg)?;
    let mut params = Params::zeros(shape);
    checkpoint::load_into(&mut params, &dir.join("model.safetensors"))?;
    Ok(Net::new(shape, params, cfg.rope_theta, cfg.rms_norm_eps))
}

/// Write a freshly initialized model to `out`.
pub fn init_model(out: &Path, tokenizer: &Path, s: &Settings) -> Result<Net> {
    let tok = Tokenizer::load(tokenizer)?;
    let eot = tok.token_id(bpe::END_OF_TEXT).ok_or("tokenizer has no <|endoftext|>")?;
    let vocab = vocab_size(tokenizer)?;
    let shape = s.shape(vocab);
    if !shape.hidden.is_multiple_of(shape.heads)
        || !shape.heads.is_multiple_of(shape.kv_heads)
        || !shape.head_dim().is_multiple_of(2)
    {
        return Err("hidden must split evenly into heads, heads into kv heads, and heads must have even size".into());
    }
    let params = Params::init(shape, s.seed);
    std::fs::create_dir_all(out)?;
    if tokenizer != out.join("tokenizer.json") {
        std::fs::copy(tokenizer, out.join("tokenizer.json"))?;
    }
    // So Hugging Face's AutoTokenizer can open the folder too.
    let tok_config = serde_json::json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": bpe::END_OF_TEXT,
        "model_max_length": s.seq,
    });
    std::fs::write(
        out.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&tok_config)?,
    )?;
    checkpoint::save_model(
        out,
        &params,
        &checkpoint::config_json(shape, s.seq, s.rope_theta, s.eps, eot),
    )?;
    Ok(Net::new(shape, params, s.rope_theta, s.eps))
}

/// Number of ids in a tokenizer.json (model vocab plus added tokens).
fn vocab_size(path: &Path) -> Result<usize> {
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let model = json["model"]["vocab"].as_object().ok_or("no vocab")?.values();
    let added = json["added_tokens"]
        .as_array()
        .ok_or("no added_tokens")?
        .iter()
        .map(|t| &t["id"]);
    Ok(model
        .chain(added)
        .filter_map(|v| v.as_u64())
        .max()
        .ok_or("empty vocab")? as usize
        + 1)
}

/// Train, or carry on training, the model in `out`.
///
/// If `out/state.json` exists, the run resumes from that checkpoint with its
/// saved settings. Otherwise a new model is made with `settings` and the
/// tokenizer at `tokenizer`.
pub fn train(out: &Path, settings: Settings, tokenizer: &Path, train_text: &Path, val_text: &Path) -> Result<()> {
    let state_path = out.join("state.json");
    let (mut net, mut opt, mut state) = if state_path.exists() {
        let state: State = serde_json::from_str(&std::fs::read_to_string(&state_path)?)?;
        if state.settings != settings {
            eprintln!(
                "resuming with the settings saved in {} (command line settings ignored)",
                state_path.display()
            );
        }
        let net = load_net(out)?;
        let mut opt = AdamW::new(net.params.count(), state.settings.weight_decay);
        checkpoint::load_optimizer(&out.join("optimizer.safetensors"), &net.params, &mut opt.m, &mut opt.v)?;
        opt.t = state.step as u64;
        eprintln!("resuming at step {}", state.step);
        (net, opt, state)
    } else {
        let net = init_model(out, tokenizer, &settings)?;
        let opt = AdamW::new(net.params.count(), settings.weight_decay);
        let state = State {
            step: 0,
            rng: settings.seed.wrapping_add(1),
            seconds: 0.0,
            settings,
        };
        (net, opt, state)
    };
    let s = state.settings.clone();
    let tok_path = out.join("tokenizer.json");
    let tok = Tokenizer::load(&tok_path)?;
    let eot = tok.token_id(bpe::END_OF_TEXT).ok_or("tokenizer has no <|endoftext|>")?;
    let config = checkpoint::config_json(net.shape, s.seq, s.rope_theta, s.eps, eot);

    let t0 = Instant::now();
    let train_tokens = data::load_tokens(&tok, &tok_path, train_text, s.train_bytes)?;
    let val_tokens = data::load_tokens(&tok, &tok_path, val_text, usize::MAX)?;
    let val = data::fixed_windows(&val_tokens, s.eval_windows, s.seq);
    eprintln!(
        "{} training tokens, {} validation windows of {} (tokenized in {:.1?})",
        train_tokens.len(),
        val.len(),
        s.seq,
        t0.elapsed()
    );
    eprintln!(
        "{} parameters ({} in the embedding table)",
        net.params.count(),
        net.params.specs[net.params.embed].len
    );
    let mut batches = data::Batches {
        tokens: train_tokens,
        rng: Rng::new(state.rng),
    };

    // Keep only log lines up to the checkpoint we resume from, so steps
    // redone after a crash are not listed twice.
    let log_path = out.join("log.jsonl");
    let kept: String = std::fs::read_to_string(&log_path)
        .unwrap_or_default()
        .lines()
        .filter(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .is_ok_and(|v| v["step"].as_u64().unwrap_or(0) <= state.step as u64)
        })
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(&log_path, kept)?;
    let mut log = std::fs::OpenOptions::new().append(true).open(&log_path)?;

    let eval = |net: &Net| -> f32 {
        let mut total = 0.0;
        for chunk in val.chunks(s.batch) {
            let x: Vec<u32> = chunk.iter().flat_map(|w| w.0.iter().copied()).collect();
            let y: Vec<u32> = chunk.iter().flat_map(|w| w.1.iter().copied()).collect();
            total += net.eval_loss(&x, &y, chunk.len(), s.seq) * chunk.len() as f32;
        }
        total / val.len() as f32
    };
    let save = |net: &Net, opt: &AdamW, state: &State| -> Result<()> {
        checkpoint::save_model(out, &net.params, &config)?;
        checkpoint::save_optimizer(&out.join("optimizer.safetensors"), &net.params, &opt.m, &opt.v)?;
        checkpoint::write_atomic(&state_path, serde_json::to_string_pretty(state)?.as_bytes())
    };

    if state.step == 0 {
        let v = eval(&net);
        writeln!(
            log,
            "{}",
            serde_json::json!({ "step": 0, "val_loss": v, "seconds": 0.0 })
        )?;
        eprintln!("step 0: validation loss {v:.4}");
    }
    let mut grads = vec![0.0f32; net.params.count()];
    let tokens_per_step = s.batch * s.seq * s.accum;
    while state.step < s.steps {
        let t = Instant::now();
        let lr = optim::lr_at(state.step, s.lr, s.min_lr, s.warmup, s.steps);
        grads.fill(0.0);
        let mut loss = 0.0;
        for _ in 0..s.accum {
            let (x, y) = batches.next(s.batch, s.seq);
            let f = net.forward(&x, s.batch, s.seq);
            let (l, dl) = net.loss(&f, &y, 1.0 / s.accum as f32);
            net.backward(f, &x, dl, &mut grads, &mut |_, _, _| {});
            loss += l / s.accum as f32;
        }
        let norm = optim::clip_grad_norm(&mut grads, s.clip);
        opt.step(&mut net.params, &grads, lr);
        state.step += 1;
        let dt = t.elapsed().as_secs_f64();
        state.seconds += dt;
        let tok_s = tokens_per_step as f64 / dt;
        writeln!(
            log,
            "{}",
            serde_json::json!({ "step": state.step, "loss": loss, "lr": lr, "grad_norm": norm,
                                "tok_per_s": tok_s, "seconds": state.seconds })
        )?;
        if state.step % 10 == 0 || state.step == 1 {
            eprintln!(
                "step {}/{}: loss {loss:.4}, lr {lr:.2e}, grad norm {norm:.3}, {tok_s:.0} tok/s",
                state.step, s.steps
            );
        }
        if state.step % s.eval_every == 0 || state.step == s.steps {
            let v = eval(&net);
            writeln!(
                log,
                "{}",
                serde_json::json!({ "step": state.step, "val_loss": v, "seconds": state.seconds })
            )?;
            eprintln!("step {}: validation loss {v:.4}", state.step);
        }
        if state.step % s.save_every == 0 || state.step == s.steps {
            state.rng = batches.rng.state();
            save(&net, &opt, &state)?;
        }
    }
    Ok(())
}

/// For harness/check_grads.py: one forward and backward pass on a fixed
/// batch, dumping the loss and every gradient checkpoint to `dump` as .npy
/// (with manifest.txt listing them in the order they were computed). Then,
/// if `adam_steps` > 0, that many AdamW steps on the same batch with a
/// constant learning rate, and the weights after them.
pub fn dump_grads(
    model: &Path,
    tokens: &[u32],
    targets: &[u32],
    batch: usize,
    dump: &Path,
    adam_steps: usize,
    lr: f32,
) -> Result<()> {
    let mut net = load_net(model)?;
    let seq = tokens.len() / batch;
    std::fs::create_dir_all(dump)?;
    let mut grads = vec![0.0f32; net.params.count()];
    let f = net.forward(tokens, batch, seq);
    let (loss, dl) = net.loss(&f, targets, 1.0);
    let mut manifest = String::new();
    let mut err = None;
    net.backward(f, tokens, dl, &mut grads, &mut |name, shape, data| {
        if let Err(e) = npy::write_f32(&dump.join(format!("{name}.npy")), shape, data) {
            err.get_or_insert(e);
        }
        manifest.push_str(name);
        manifest.push('\n');
    });
    if let Some(e) = err {
        return Err(e);
    }
    std::fs::write(dump.join("manifest.txt"), manifest)?;

    let mut losses = vec![loss];
    if adam_steps > 0 {
        let mut opt = AdamW::new(net.params.count(), 0.1);
        for step in 0..adam_steps {
            if step > 0 {
                grads.fill(0.0);
                let f = net.forward(tokens, batch, seq);
                let (l, dl) = net.loss(&f, targets, 1.0);
                losses.push(l);
                net.backward(f, tokens, dl, &mut grads, &mut |_, _, _| {});
            }
            optim::clip_grad_norm(&mut grads, 1.0);
            opt.step(&mut net.params, &grads, lr);
        }
        let tensors: Vec<(&str, &[usize], &[f32])> = net
            .params
            .specs
            .iter()
            .map(|s| {
                (
                    s.name.as_str(),
                    &s.shape[..],
                    &net.params.data[s.offset..s.offset + s.len],
                )
            })
            .collect();
        checkpoint::write_safetensors(&dump.join("after_adam.safetensors"), &tensors)?;
    }
    std::fs::write(
        dump.join("loss.json"),
        serde_json::json!({ "losses": losses }).to_string(),
    )?;
    Ok(())
}
