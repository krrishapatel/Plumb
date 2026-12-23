"""Find a model in the local Hugging Face cache."""

from pathlib import Path

from huggingface_hub import snapshot_download

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
SMOLLM2 = "HuggingFaceTB/SmolLM2-135M-Instruct"
# The files plumb and transformers need. The SmolLM2 repo also holds ONNX exports
# and training logs, which nothing here uses.
FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def model_dir(name):
    """`name` is a folder or a Hugging Face repo id. Never downloads."""
    if Path(name).is_dir():
        return Path(name)
    path = Path(snapshot_download(name, local_files_only=True, allow_patterns=FILES))
    if not (path / "model.safetensors").exists():
        raise SystemExit(f"{name} is not in the Hugging Face cache; see 'Running it' in the README")
    return path
