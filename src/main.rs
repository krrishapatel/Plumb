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
//!         --no-cache          recompute everything each step (for benchmarks)
//!         --json              print ids and timings as JSON instead of text
//!
//!   plumb forward --model <dir> --tokens 1,2,3 [--dump <dir>] [--layer-inputs <dir>] [--weights FMT]
//!       One forward pass. --dump writes every intermediate tensor as .npy
//!       plus manifest.txt, for the harness. --layer-inputs reads
//!       residual.0.npy, residual.1.npy, ... and uses them as the input to
//!       each layer (see model::ResidualOverrides).
//!
//!   plumb perplexity --model <dir> --tokens-file ids.txt [--window N] [--weights FMT]
//!       Perplexity over a token file (whitespace-separated ids).

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use plumb::generate::{CpuEngine, chat_prompt, generate, peak_rss_bytes};
use plumb::model::Model;
use plumb::sampler::Sampler;
use plumb::tokenizer::{StreamDecoder, Tokenizer};
use plumb::weights::Format;
use plumb::{Result, npy};

fn usage() -> ! {
    eprintln!("usage: plumb generate|forward|perplexity --model <dir> ...  (see src/main.rs for options)");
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
    let model = Model::load(&dir, format)?;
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
    let flags = parse_flags(&args[1..], &["raw", "no-cache", "json"]);
    match cmd.as_str() {
        "generate" => cmd_generate(&flags),
        "forward" => cmd_forward(&flags),
        "perplexity" => cmd_perplexity(&flags),
        _ => usage(),
    }
}

fn cmd_generate(flags: &HashMap<String, String>) -> Result<()> {
    let (dir, model) = load_model(flags)?;
    let tok = Tokenizer::load(&dir.join("tokenizer.json"))?;
    let prompt = flags.get("prompt").unwrap_or_else(|| usage());
    let text = if flags.contains_key("raw") {
        prompt.clone()
    } else {
        chat_prompt(prompt)
    };
    let ids = tok.encode(&text)?;

    let mut sampler = Sampler::new(
        get(flags, "temperature", 0.7),
        get(flags, "top-k", 20),
        get(flags, "top-p", 0.8),
        get(flags, "seed", 0),
    );
    // Defaults above and here match Qwen's generation_config.json.
    sampler.repetition_penalty = get(flags, "repetition-penalty", 1.1);
    let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|s| tok.token_id(s))
        .collect();
    let json = flags.contains_key("json");
    let mut engine = CpuEngine::new(&model, !flags.contains_key("no-cache"));

    let mut stream = StreamDecoder::default();
    let mut stdout = std::io::stdout();
    let (out, stats) = generate(
        &mut engine,
        &ids,
        get(flags, "max-tokens", 256),
        &mut sampler,
        &stop,
        &mut |id| {
            if !json && !stop.contains(&id) {
                print!("{}", stream.push(&tok, id));
                stdout.flush().ok();
            }
        },
    )?;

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
                "kv_cache_mb": engine.cache.bytes() as f64 / 1e6,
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
    }
    Ok(())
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
    let logits = model.forward_with(&tokens, &mut tap, overrides.as_deref())?;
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
            let max = row.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
            let log_sum: f64 = row.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln() + max;
            nll += log_sum - row[chunk[t + 1] as usize] as f64;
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
