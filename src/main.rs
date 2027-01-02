//! Command line.
//!
//!   plumb generate --model <dir> --prompt "text" [options]
//!       Chat with the model. Options:
//!         --raw               use the prompt as is, no chat template
//!         --max-tokens N      default 256
//!         --temperature T     default 0.7 (0 = greedy)
//!         --top-k K           default 20 (0 = off)
//!         --top-p P           default 0.8 (1 = off)
//!         --repetition-penalty R  default 1.1 (1 = off)
//!         --seed S            default 0
//!         --weights FMT       f32, bf16 (default), q8, q4
//!         --quantize-embedding  store the embedding (the output layer) in FMT too;
//!                             otherwise it stays bf16
//!         --no-cache          recompute everything each step (CPU only, for benchmarks)
//!         --device D          cpu (default) or metal
//!         --json              print ids and timings as JSON instead of text
//!         --lookup K          speculative decoding by prompt lookup, guessing up to K
//!                             tokens per step (needs --temperature 0; output unchanged)
//!         --tokens-file F --prompt-tokens N
//!                             use the first N ids of a token file as the prompt (benchmarks)
//!
//!   plumb serve --model <dir> [--device D] [--weights FMT] [--port P] [--slots N] [--ctx N] [--prefill N] [--name NAME]
//!       Answer chat requests over HTTP on 127.0.0.1 (see serve.rs), several at a
//!       time. Defaults: port 8080, 8 slots of 2048 tokens each, and at most 128
//!       prompt tokens read per pass.
//!
//!   plumb forward --model <dir> --tokens 1,2,3 [--dump <dir>] [--layer-inputs <dir>] [--weights FMT] [--device D]
//!       One forward pass. --dump writes every intermediate tensor as .npy
//!       plus manifest.txt, for the harness. --layer-inputs reads
//!       residual.0.npy, residual.1.npy, ... and uses them as the input to
//!       each layer (see model::ResidualOverrides).
//!
//!   plumb tokenizer-train --text F --vocab N --out tokenizer.json [--max-bytes N]
//!       Learn a byte-level BPE tokenizer from a text file (stories separated
//!       by <|endoftext|>).
//!
//!   plumb tokenize --tokenizer F --text F
//!       Print the token ids of a text file as JSON (for the harness).
//!
//!   plumb init --out <dir> --tokenizer F [model shape options]
//!       Write a freshly initialized model folder.
//!
//!   plumb train --out <dir> --tokenizer F --train F --val F [options]
//!       Train a small Llama from scratch, or resume the run in <dir>.
//!       Shape: --hidden 256 --layers 6 --heads 8 --kv-heads 4 --inter 688
//!       Run: --seq 256 --batch 16 --accum 1 --steps 5000 --lr 1e-3 --min-lr 1e-4
//!            --warmup 200 --weight-decay 0.1 --clip 1 --seed 0 --eval-every 250
//!            --eval-windows 256 --save-every 250 --train-bytes N
//!
//!   plumb grad --model <dir> --tokens 1,2,3 --targets 2,3,4 --batch B --dump <dir> [--adam-steps K --lr LR]
//!       One forward and backward pass; dumps every gradient (for the harness).
//!
//!   plumb perplexity --model <dir> --tokens-file ids.txt [--window N] [--weights FMT]
//!       Perplexity over a token file (whitespace-separated ids).
//!
//!   plumb eval --model <dir> --tokens-file ids.txt --weights FMT [--window N] [--device D] [--quantize-embedding]
//!       How much accuracy a weight format loses. Runs an f32 copy of the
//!       model and a FMT copy on the same text, and compares their
//!       next-token distributions at every position.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use plumb::batch::CpuBatchEngine;
use plumb::generate::{CpuEngine, Engine, Stats, chat_prompt, generate, generate_lookup, peak_rss_bytes, stop_tokens};
use plumb::model::Model;
use plumb::sampler::Sampler;
use plumb::tokenizer::{StreamDecoder, Tokenizer};
use plumb::train::{self, Settings};
use plumb::weights::Format;
use plumb::{Result, npy};
use rayon::prelude::*;

fn usage() -> ! {
    eprintln!(
        "usage: plumb generate|serve|forward|perplexity|eval|tokenizer-train|tokenize|init|train|grad ...  (see src/main.rs for options)"
    );
    std::process::exit(2);
}

/// Parse "--flag value" pairs; flags listed in `switches` take no value.
fn parse_flags(args: &[String], switches: &[&str]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let Some(name) = flag.strip_prefix("--") else { usage() };
        if switches.contains(&name) {
            out.insert(name.to_string(), String::new());
        } else {
            out.insert(name.to_string(), it.next().cloned().unwrap_or_else(|| usage()));
        }
    }
    out
}

fn get<T: std::str::FromStr>(flags: &HashMap<String, String>, name: &str, default: T) -> T {
    match flags.get(name) {
        Some(v) => v.parse().unwrap_or_else(|_| {
            eprintln!("bad value for --{name}: {v}");
            std::process::exit(2)
        }),
        None => default,
    }
}

fn parse_ids(s: &str) -> Result<Vec<u32>> {
    Ok(s.split([',', ' ', '\n'])
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse())
        .collect::<std::result::Result<_, _>>()?)
}

fn load_model(flags: &HashMap<String, String>) -> Result<(PathBuf, Model)> {
    let dir = PathBuf::from(flags.get("model").unwrap_or_else(|| usage()));
    let format = Format::parse(flags.get("weights").map_or("bf16", String::as_str)).unwrap_or_else(|| usage());
    let t0 = Instant::now();
    let model = Model::load_with(&dir, format, flags.contains_key("quantize-embedding"))?;
    eprintln!(
        "loaded {} layers as {format:?} in {:.2?} ({:.0} MB of weights)",
        model.cfg.num_hidden_layers,
        t0.elapsed(),
        model.weight_bytes() as f64 / 1e6
    );
    Ok((dir, model))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { usage() };
    let flags = parse_flags(&args[1..], &["raw", "no-cache", "json", "quantize-embedding"]);
    match cmd.as_str() {
        "generate" => cmd_generate(&flags),
        "forward" => cmd_forward(&flags),
        "perplexity" => cmd_perplexity(&flags),
        "eval" => cmd_eval(&flags),
        "serve" => cmd_serve(&flags),
        "tokenizer-train" => cmd_tokenizer_train(&flags),
        "tokenize" => cmd_tokenize(&flags),
        "init" => {
            let out = PathBuf::from(flags.get("out").unwrap_or_else(|| usage()));
            let tok = PathBuf::from(flags.get("tokenizer").unwrap_or_else(|| usage()));
            let net = train::init_model(&out, &tok, &train_settings(&flags))?;
            eprintln!("wrote {} with {} parameters", out.display(), net.params.count());
            Ok(())
        }
        "train" => {
            let path = |name: &str| PathBuf::from(flags.get(name).unwrap_or_else(|| usage()));
            let out = path("out");
            let tok = flags
                .get("tokenizer")
                .map_or_else(|| out.join("tokenizer.json"), PathBuf::from);
            train::train(&out, train_settings(&flags), &tok, &path("train"), &path("val"))
        }
        "grad" => {
            let model = PathBuf::from(flags.get("model").unwrap_or_else(|| usage()));
            let tokens = parse_ids(flags.get("tokens").unwrap_or_else(|| usage()))?;
            let targets = parse_ids(flags.get("targets").unwrap_or_else(|| usage()))?;
            let batch: usize = get(&flags, "batch", 1);
            if tokens.len() != targets.len() || tokens.is_empty() || !tokens.len().is_multiple_of(batch) {
                return Err("tokens and targets must be the same length, a multiple of --batch".into());
            }
            let dump = PathBuf::from(flags.get("dump").unwrap_or_else(|| usage()));
            train::dump_grads(
                &model,
                &tokens,
                &targets,
                batch,
                &dump,
                get(&flags, "adam-steps", 0),
                get(&flags, "lr", 1e-3),
            )
        }
        _ => usage(),
    }
}

fn cmd_generate(flags: &HashMap<String, String>) -> Result<()> {
    let (dir, model) = load_model(flags)?;
    let tok = Tokenizer::load(&dir.join("tokenizer.json"))?;
    let ids = match flags.get("tokens-file") {
        // For benchmarks: an exact number of prompt tokens from a token file.
        Some(path) => {
            let all = parse_ids(&std::fs::read_to_string(path)?)?;
            all[..get(flags, "prompt-tokens", all.len()).min(all.len())].to_vec()
        }
        None => {
            let prompt = flags.get("prompt").unwrap_or_else(|| usage());
            // A model trained here has no chat format, so its prompt is plain text.
            let raw = flags.contains_key("raw") || tok.token_id("<|im_start|>").is_none();
            tok.encode(&if raw {
                prompt.clone()
            } else {
                chat_prompt(&model.cfg.model_type, &[("user", prompt)])
            })?
        }
    };
    let max_new: usize = get(flags, "max-tokens", 256);

    let mut sampler = Sampler::new(
        get(flags, "temperature", 0.7),
        get(flags, "top-k", 20),
        get(flags, "top-p", 0.8),
        get(flags, "seed", 0),
    );
    // Defaults above and here match Qwen's generation_config.json.
    sampler.repetition_penalty = get(flags, "repetition-penalty", 1.1);
    let stop = stop_tokens(&tok);
    let json = flags.contains_key("json");
    let cfg = model.cfg.clone();

    let mut stream = StreamDecoder::default();
    let mut stdout = std::io::stdout();
    let mut on_token = |id: u32| {
        if !json && !stop.contains(&id) {
            print!("{}", stream.push(&tok, id));
            stdout.flush().ok();
        }
    };
    let lookup: usize = get(flags, "lookup", 0);
    let mut run = |engine: &mut dyn Engine| -> Result<(Vec<u32>, Stats)> {
        if lookup > 0 {
            generate_lookup(engine, &ids, max_new, lookup, &mut sampler, &stop, &mut on_token)
        } else {
            generate(engine, &ids, max_new, &mut sampler, &stop, &mut on_token)
        }
    };
    let (out, stats) = match flags.get("device").map_or("cpu", String::as_str) {
        "cpu" => run(&mut CpuEngine::new(&model, !flags.contains_key("no-cache")))?,
        #[cfg(target_os = "macos")]
        "metal" => {
            // Speculative steps feed up to 1 + K tokens past the last kept one.
            let mut engine = plumb::metal::MetalEngine::new(&model, ids.len() + max_new + lookup + 1)?;
            drop(model); // the GPU has its own copy now
            run(&mut engine)?
        }
        other => return Err(format!("unknown device {other}").into()),
    };
    let kv_bytes = (ids.len() + out.len()) * cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim() * 4;

    if json {
        println!(
            "{}",
            serde_json::json!({
                "prompt_ids": ids,
                "generated_ids": out,
                "prefill_ms": stats.prefill_time.as_secs_f64() * 1e3,
                "decode_ms": stats.decode_time.as_secs_f64() * 1e3,
                "prefill_tok_per_s": stats.prefill_tok_per_s(),
                "decode_tok_per_s": stats.decode_tok_per_s(),
                "peak_rss_mb": peak_rss_bytes() as f64 / 1e6,
                "kv_cache_mb": kv_bytes as f64 / 1e6,
                "drafted": stats.drafted,
                "accepted": stats.accepted,
                "decode_steps": stats.decode_steps,
            })
        );
    } else {
        println!();
        eprintln!(
            "\nprompt: {} tokens at {:.1} tok/s | generated: {} tokens at {:.1} tok/s | peak memory {:.0} MB",
            stats.prompt_tokens,
            stats.prefill_tok_per_s(),
            stats.generated,
            stats.decode_tok_per_s(),
            peak_rss_bytes() as f64 / 1e6
        );
        if lookup > 0 {
            eprintln!(
                "lookup: {} of {} guessed tokens kept | {} forward passes for {} tokens",
                stats.accepted, stats.drafted, stats.decode_steps, stats.generated
            );
        }
    }
    Ok(())
}

fn cmd_serve(flags: &HashMap<String, String>) -> Result<()> {
    let (dir, model) = load_model(flags)?;
    let tok = Tokenizer::load(&dir.join("tokenizer.json"))?;
    let (slots, ctx) = (get(flags, "slots", 8usize), get(flags, "ctx", 2048usize));
    let (port, prefill) = (get(flags, "port", 8080u16), get(flags, "prefill", 128usize));
    if slots == 0 || ctx == 0 {
        usage();
    }
    let listener = std::net::TcpListener::bind(("127.0.0.1", port))?;
    let name = flags.get("name").map_or("plumb", String::as_str);
    eprintln!(
        "listening on http://{} ({slots} slots of {ctx} tokens)",
        listener.local_addr()?
    );
    match flags.get("device").map_or("cpu", String::as_str) {
        "cpu" => plumb::serve::serve(CpuBatchEngine::new(&model, ctx, slots), tok, name, prefill, listener),
        #[cfg(target_os = "macos")]
        "metal" => {
            let engine = plumb::metal::MetalEngine::with_slots(&model, ctx, slots)?;
            drop(model); // the GPU has its own copy now
            plumb::serve::serve(engine, tok, name, prefill, listener)
        }
        other => Err(format!("unknown device {other}").into()),
    }
}

fn cmd_forward(flags: &HashMap<String, String>) -> Result<()> {
    let (_, model) = load_model(flags)?;
    let tokens = parse_ids(flags.get("tokens").unwrap_or_else(|| usage()))?;
    if tokens.is_empty() {
        usage();
    }
    let dump = flags.get("dump").map(PathBuf::from);
    let overrides = match flags.get("layer-inputs") {
        Some(dir) => Some(
            (0..=model.cfg.num_hidden_layers)
                .map(|i| npy::read_f32(&Path::new(dir).join(format!("residual.{i}.npy"))).map(|(_, data)| data))
                .collect::<Result<Vec<_>>>()?,
        ),
        None => None,
    };

    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
    }
    let mut manifest = String::new();
    let mut dump_err = None;
    let mut tap = |name: &str, shape: &[usize], data: &[f32]| {
        if let Some(dir) = &dump {
            if let Err(e) = npy::write_f32(&dir.join(format!("{name}.npy")), shape, data) {
                dump_err.get_or_insert(e);
            }
            manifest.push_str(name);
            manifest.push('\n');
        }
    };

    let t0 = Instant::now();
    let logits = match flags.get("device").map_or("cpu", String::as_str) {
        "cpu" => model.forward_with(&tokens, &mut tap, overrides.as_deref())?,
        #[cfg(target_os = "macos")]
        "metal" => plumb::metal::MetalEngine::new(&model, tokens.len())?.forward_debug(
            &tokens,
            &mut tap,
            overrides.as_deref(),
        )?,
        other => return Err(format!("unknown device {other}").into()),
    };
    eprintln!("forward pass over {} tokens took {:.2?}", tokens.len(), t0.elapsed());
    if let Some(e) = dump_err {
        return Err(e);
    }
    if let Some(dir) = &dump {
        std::fs::write(dir.join("manifest.txt"), &manifest)?;
    }

    let vocab = model.cfg.vocab_size;
    let last = &logits[(tokens.len() - 1) * vocab..];
    let mut ranked: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("top next-token guesses (id, logit):");
    for (id, logit) in ranked.iter().take(5) {
        println!("  {id:>6}  {logit:.4}");
    }
    Ok(())
}

/// Perplexity = exp(average negative log-likelihood of each true next
/// token). Lower is better: it measures how surprised the model is by real
/// text. The text is cut into windows, each run from an empty cache.
fn cmd_perplexity(flags: &HashMap<String, String>) -> Result<()> {
    let (_, model) = load_model(flags)?;
    let ids = parse_ids(&std::fs::read_to_string(
        flags.get("tokens-file").unwrap_or_else(|| usage()),
    )?)?;
    let window: usize = get(flags, "window", 512);
    let vocab = model.cfg.vocab_size;
    let (mut nll, mut count) = (0.0f64, 0usize);
    let t0 = Instant::now();
    for chunk in ids.chunks(window).filter(|c| c.len() > 1) {
        let logits = model.forward(chunk, &mut |_, _, _| {})?;
        for t in 0..chunk.len() - 1 {
            let row = &logits[t * vocab..(t + 1) * vocab];
            nll += log_sum_exp(row) - row[chunk[t + 1] as usize] as f64;
            count += 1;
        }
    }
    let ppl = (nll / count as f64).exp();
    println!(
        "{}",
        serde_json::json!({ "perplexity": ppl, "tokens": count, "seconds": t0.elapsed().as_secs_f64() })
    );
    Ok(())
}

/// log(sum(exp(row))), computed stably.
fn log_sum_exp(row: &[f32]) -> f64 {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
    row.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln() + max
}

/// Compare a weight format against f32 on real text.
///
///   perplexity   exp(mean negative log-likelihood of the true next token)
///                for each model. The headline number, but it can hide
///                damage: errors that hurt some tokens and help others
///                cancel out in the average.
///   KL           mean KL divergence from the f32 next-token distribution
///                to the quantized one. Zero means identical predictions.
///                It looks at the whole distribution, not just the true
///                token, so it does not cancel out. llama.cpp reports the
///                same number for its quantization types.
///   top-1        how often both pick the same most likely token.
fn cmd_eval(flags: &HashMap<String, String>) -> Result<()> {
    let dir = PathBuf::from(flags.get("model").unwrap_or_else(|| usage()));
    let format = Format::parse(flags.get("weights").map_or("q8", String::as_str)).unwrap_or_else(|| usage());
    let ids = parse_ids(&std::fs::read_to_string(
        flags.get("tokens-file").unwrap_or_else(|| usage()),
    )?)?;
    let window: usize = get(flags, "window", 512);
    let quantize_embedding = flags.contains_key("quantize-embedding");
    let load = || Model::load_with(&dir, format, quantize_embedding);

    // Both models as "tokens in, all logits out", on the chosen device.
    type Run<'a> = Box<dyn FnMut(&[u32]) -> Result<Vec<f32>> + 'a>;
    let (reference, model);
    let (vocab, weight_mb, mut run_ref, mut run): (usize, f64, Run, Run) =
        match flags.get("device").map_or("cpu", String::as_str) {
            "cpu" => {
                reference = Model::load(&dir, Format::F32)?;
                model = load()?;
                (
                    model.cfg.vocab_size,
                    model.weight_bytes() as f64 / 1e6,
                    Box::new(|t: &[u32]| reference.forward(t, &mut |_, _, _| {})),
                    Box::new(|t: &[u32]| model.forward(t, &mut |_, _, _| {})),
                )
            }
            #[cfg(target_os = "macos")]
            "metal" => {
                // The engines keep their own copies of the weights, so each
                // CPU copy is dropped once uploaded, before the next loads.
                let m = Model::load(&dir, Format::F32)?;
                let mut a = plumb::metal::MetalEngine::new(&m, window)?;
                drop(m);
                let m = load()?;
                let (vocab, mb) = (m.cfg.vocab_size, m.weight_bytes() as f64 / 1e6);
                let mut b = plumb::metal::MetalEngine::new(&m, window)?;
                drop(m);
                (
                    vocab,
                    mb,
                    Box::new(move |t: &[u32]| a.forward_all(t)),
                    Box::new(move |t: &[u32]| b.forward_all(t)),
                )
            }
            other => return Err(format!("unknown device {other}").into()),
        };

    // Per-window sums, so the spread between windows gives an error range.
    // Tokens inside a window share context and are not independent; windows
    // are treated as independent samples.
    let mut windows: Vec<[f64; 5]> = Vec::new(); // nll_ref, nll, kl, agree, count
    let mut kl_values = Vec::new();
    let t0 = Instant::now();
    for chunk in ids.chunks(window).filter(|c| c.len() > 1) {
        let a = run_ref(chunk)?;
        let b = run(chunk)?;
        // One row per position: (nll_ref, nll, kl, agree). The rows are
        // independent, so the cores share them.
        let rows: Vec<[f64; 4]> = (0..chunk.len() - 1)
            .into_par_iter()
            .map(|t| {
                let ra = &a[t * vocab..(t + 1) * vocab];
                let rb = &b[t * vocab..(t + 1) * vocab];
                let (la, lb) = (log_sum_exp(ra), log_sum_exp(rb));
                let target = chunk[t + 1] as usize;
                // KL(p || q) = sum p * (log p - log q)
                let mut k = 0.0f64;
                for (x, y) in ra.iter().zip(rb) {
                    let lp = *x as f64 - la;
                    k += lp.exp() * (lp - (*y as f64 - lb));
                }
                let same = plumb::sampler::argmax(ra) == plumb::sampler::argmax(rb);
                [la - ra[target] as f64, lb - rb[target] as f64, k, same as u8 as f64]
            })
            .collect();
        let mut w = [0.0; 5];
        for r in &rows {
            for i in 0..4 {
                w[i] += r[i];
            }
            kl_values.push(r[2]);
        }
        w[4] = rows.len() as f64;
        windows.push(w);
    }
    kl_values.sort_by(f64::total_cmp);
    let total = |f: &dyn Fn(&[f64; 5]) -> f64| windows.iter().map(f).sum::<f64>();
    let n = total(&|w| w[4]);
    // Mean per token of f(window sums), and its standard error across windows.
    let mean_se = |f: &dyn Fn(&[f64; 5]) -> f64| {
        let mean = total(f) / n;
        let k = windows.len() as f64;
        let ss: f64 = windows.iter().map(|w| (f(w) - mean * w[4]).powi(2)).sum();
        (mean, (ss * k / (k - 1.0).max(1.0)).sqrt() / n)
    };
    let range = |(m, se): (f64, f64), g: &dyn Fn(f64) -> f64| [g(m - 1.96 * se), g(m + 1.96 * se)];
    let (nll_ref, nll) = (mean_se(&|w| w[0]), mean_se(&|w| w[1]));
    let diff = mean_se(&|w| w[1] - w[0]);
    let (kl, agree) = (mean_se(&|w| w[2]), mean_se(&|w| w[3]));
    println!(
        "{}",
        serde_json::json!({
            "weights": format!("{format:?}"),
            "weight_mb": weight_mb,
            "tokens": n,
            "windows": windows.len(),
            "perplexity_f32": nll_ref.0.exp(),
            "perplexity": nll.0.exp(),
            "perplexity_95": range(nll, &f64::exp),
            // perplexity / f32 perplexity; the range is paired by window.
            "perplexity_ratio_95": range(diff, &f64::exp),
            "mean_kl": kl.0,
            "mean_kl_95": range(kl, &|x| x),
            "p99_kl": kl_values[(kl_values.len() * 99 / 100).min(kl_values.len() - 1)],
            "top1_agreement": agree.0,
            "top1_agreement_95": range(agree, &|x| x),
            "seconds": t0.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}

fn train_settings(flags: &HashMap<String, String>) -> Settings {
    let d = Settings::default();
    Settings {
        hidden: get(flags, "hidden", d.hidden),
        layers: get(flags, "layers", d.layers),
        heads: get(flags, "heads", d.heads),
        kv_heads: get(flags, "kv-heads", d.kv_heads),
        inter: get(flags, "inter", d.inter),
        seq: get(flags, "seq", d.seq),
        batch: get(flags, "batch", d.batch),
        accum: get(flags, "accum", d.accum),
        steps: get(flags, "steps", d.steps),
        lr: get(flags, "lr", d.lr),
        min_lr: get(flags, "min-lr", d.min_lr),
        warmup: get(flags, "warmup", d.warmup),
        weight_decay: get(flags, "weight-decay", d.weight_decay),
        clip: get(flags, "clip", d.clip),
        seed: get(flags, "seed", d.seed),
        eval_every: get(flags, "eval-every", d.eval_every),
        eval_windows: get(flags, "eval-windows", d.eval_windows),
        save_every: get(flags, "save-every", d.save_every),
        rope_theta: get(flags, "rope-theta", d.rope_theta),
        eps: get(flags, "eps", d.eps),
        train_bytes: get(flags, "train-bytes", d.train_bytes),
    }
}

fn cmd_tokenizer_train(flags: &HashMap<String, String>) -> Result<()> {
    let text_path = PathBuf::from(flags.get("text").unwrap_or_else(|| usage()));
    let out = PathBuf::from(flags.get("out").unwrap_or_else(|| usage()));
    let text = train::data::read_text(&text_path, get(flags, "max-bytes", usize::MAX))?;
    let t0 = Instant::now();
    let counts = train::bpe::count_chunks(&text)?;
    let trained = train::bpe::train(&counts, get(flags, "vocab", 4096));
    std::fs::write(&out, serde_json::to_string(&train::bpe::tokenizer_json(&trained))?)?;
    eprintln!(
        "{} distinct chunks in {} MB of text; {} merges, vocab {} ({:.1?})",
        counts.len(),
        text.len() / 1_000_000,
        trained.merges.len(),
        trained.vocab.len(),
        t0.elapsed()
    );
    Ok(())
}

fn cmd_tokenize(flags: &HashMap<String, String>) -> Result<()> {
    let tok = Tokenizer::load(Path::new(flags.get("tokenizer").unwrap_or_else(|| usage())))?;
    let text = std::fs::read_to_string(flags.get("text").unwrap_or_else(|| usage()))?;
    println!("{}", serde_json::to_string(&tok.encode(&text)?)?);
    Ok(())
}
