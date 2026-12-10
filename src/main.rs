//! Command line entry point.
//!
//!   plumb forward --model <hf model dir> --tokens 1,2,3 [--dump <dir>] [--layer-inputs <dir>]
//!
//! Runs one forward pass and prints the model's top guesses for the next
//! token. With --dump, every intermediate tensor is written to <dir> as a
//! .npy file, plus manifest.txt listing them in order. The Python harness
//! compares those files against PyTorch.
//!
//! --layer-inputs <dir> is also for the harness: it reads residual.0.npy,
//! residual.1.npy, ... and uses them as the input to each layer, so each
//! layer can be checked on its own (see model::ResidualOverrides).

use std::path::PathBuf;
use std::time::Instant;

use plumb::model::Model;
use plumb::{Result, npy};

fn usage() -> ! {
    eprintln!("usage: plumb forward --model <dir> --tokens <id,id,...> [--dump <dir>] [--layer-inputs <dir>]");
    std::process::exit(2);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("forward") {
        usage();
    }
    let mut model_dir = None;
    let mut tokens = None;
    let mut dump = None;
    let mut layer_inputs = None;
    let mut it = args[1..].iter();
    while let Some(flag) = it.next() {
        let value = it.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--model" => model_dir = Some(PathBuf::from(value)),
            "--tokens" => {
                tokens = Some(
                    value
                        .split(',')
                        .map(|t| t.trim().parse::<u32>())
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                )
            }
            "--dump" => dump = Some(PathBuf::from(value)),
            "--layer-inputs" => layer_inputs = Some(PathBuf::from(value)),
            _ => usage(),
        }
    }
    let (Some(model_dir), Some(tokens)) = (model_dir, tokens) else {
        usage()
    };
    if tokens.is_empty() {
        usage();
    }

    let t0 = Instant::now();
    let model = Model::load(&model_dir)?;
    eprintln!("loaded {} layers in {:.2?}", model.cfg.num_hidden_layers, t0.elapsed());

    let overrides = match &layer_inputs {
        Some(dir) => Some(
            (0..=model.cfg.num_hidden_layers)
                .map(|i| npy::read_f32(&dir.join(format!("residual.{i}.npy"))).map(|(_, data)| data))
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
