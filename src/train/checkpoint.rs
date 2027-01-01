//! Saving and loading checkpoints.
//!
//! A checkpoint folder is a normal Hugging Face model folder, so both
//! `plumb generate` and PyTorch's `from_pretrained` can open it:
//!
//!   config.json          the model's shape
//!   model.safetensors    the weights, in f32
//!   tokenizer.json       copied in when training starts
//!
//! plus what resuming needs:
//!
//!   optimizer.safetensors   Adam's m and v for every weight
//!   state.json              step, data position, random state, settings
//!
//! Every file is written to a temporary name and then renamed, so a crash
//! in the middle of a save leaves the last good checkpoint in place.

use std::io::Write;
use std::path::Path;

use super::params::{Params, Shape};
use crate::Result;
use crate::config::Config;
use crate::safetensors::SafeTensors;

/// Write named f32 tensors as a .safetensors file.
///
/// Layout: 8 bytes of header length, a JSON header giving each tensor's
/// dtype, shape and byte range, padded with spaces to a multiple of 8, then
/// the raw little-endian data back to back.
pub fn write_safetensors(path: &Path, tensors: &[(&str, &[usize], &[f32])]) -> Result<()> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), serde_json::json!({ "format": "pt" }));
    let mut at = 0usize;
    for (name, shape, data) in tensors {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
        let end = at + data.len() * 4;
        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [at, end] }),
        );
        at = end;
    }
    let mut text = serde_json::to_string(&header)?;
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut out = Vec::with_capacity(8 + text.len() + at);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    for (_, _, data) in tensors {
        for v in *data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_atomic(path, &out)
}

pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The config.json for a trained model. It has the fields plumb reads and
/// the ones Hugging Face needs to build a LlamaForCausalLM.
pub fn config_json(s: Shape, max_positions: usize, rope_theta: f32, eps: f32, eos: u32) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": s.vocab,
        "hidden_size": s.hidden,
        "intermediate_size": s.inter,
        "num_hidden_layers": s.layers,
        "num_attention_heads": s.heads,
        "num_key_value_heads": s.kv_heads,
        "head_dim": s.head_dim(),
        "hidden_act": "silu",
        "max_position_embeddings": max_positions,
        "rms_norm_eps": eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": true,
        "attention_bias": false,
        "mlp_bias": false,
        "bos_token_id": eos,
        "eos_token_id": eos,
        "torch_dtype": "float32",
    })
}

pub fn save_model(dir: &Path, params: &Params, config: &serde_json::Value) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let tensors: Vec<(&str, &[usize], &[f32])> = params
        .specs
        .iter()
        .map(|s| (s.name.as_str(), &s.shape[..], &params.data[s.offset..s.offset + s.len]))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &tensors)?;
    write_atomic(
        &dir.join("config.json"),
        serde_json::to_string_pretty(config)?.as_bytes(),
    )
}

/// The shape from a config.json, if it is one this trainer can train.
pub fn shape_of(cfg: &Config) -> Result<Shape> {
    if cfg.model_type != "llama" || !cfg.tie_word_embeddings {
        return Err("training supports Llama models with tied embeddings".into());
    }
    Ok(Shape {
        vocab: cfg.vocab_size,
        hidden: cfg.hidden_size,
        layers: cfg.num_hidden_layers,
        heads: cfg.num_attention_heads,
        kv_heads: cfg.num_key_value_heads,
        inter: cfg.intermediate_size,
    })
}

/// Fill `params` with the tensors of the same names in `file`.
pub fn load_into(params: &mut Params, file: &Path) -> Result<()> {
    let st = SafeTensors::open(file)?;
    for spec in params.specs.clone() {
        let (shape, data) = st.get_f32(&spec.name)?;
        if shape != spec.shape {
            return Err(format!("{}: expected {:?}, file has {shape:?}", spec.name, spec.shape).into());
        }
        params.data[spec.offset..spec.offset + spec.len].copy_from_slice(&data);
    }
    Ok(())
}

/// Save Adam's m and v, with one tensor per weight in each.
pub fn save_optimizer(path: &Path, params: &Params, m: &[f32], v: &[f32]) -> Result<()> {
    let names: Vec<(String, String)> = params
        .specs
        .iter()
        .map(|s| (format!("m.{}", s.name), format!("v.{}", s.name)))
        .collect();
    let mut tensors: Vec<(&str, &[usize], &[f32])> = Vec::new();
    for (s, (mn, vn)) in params.specs.iter().zip(&names) {
        tensors.push((mn, &s.shape, &m[s.offset..s.offset + s.len]));
        tensors.push((vn, &s.shape, &v[s.offset..s.offset + s.len]));
    }
    write_safetensors(path, &tensors)
}

pub fn load_optimizer(path: &Path, params: &Params, m: &mut [f32], v: &mut [f32]) -> Result<()> {
    let st = SafeTensors::open(path)?;
    for s in &params.specs {
        m[s.offset..s.offset + s.len].copy_from_slice(&st.get_f32(&format!("m.{}", s.name))?.1);
        v[s.offset..s.offset + s.len].copy_from_slice(&st.get_f32(&format!("v.{}", s.name))?.1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_written_here_read_back_by_the_loader() {
        let dir = std::env::temp_dir().join(format!("plumb-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let a = [1.0f32, -2.5, 3.25];
        let b = [0.5f32; 6];
        write_safetensors(&path, &[("a", &[3], &a), ("b.weight", &[2, 3], &b)]).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.get_f32("a").unwrap(), (vec![3], a.to_vec()));
        assert_eq!(st.get_f32("b.weight").unwrap(), (vec![2, 3], b.to_vec()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
