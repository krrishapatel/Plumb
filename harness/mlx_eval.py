"""Perplexity and speed of the same model in MLX, as a reference for plumb.

MLX loads the same safetensors file. Quantization is done in memory with
mlx.nn.quantize, which is affine: each group stores a scale and an offset
(w = q * scale + bias), unlike plumb's scale-only int4.

  .venv/bin/python harness/mlx_eval.py [--bits 4] [--group 32] [--speed] [--tokens-file ids.txt]
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--bits", type=int, default=0, help="0 = no quantization (bf16)")
ap.add_argument("--group", type=int, default=32)
ap.add_argument("--window", type=int, default=512)
ap.add_argument("--keep-embedding", action="store_true",
                help="quantize only the Linear layers and leave the embedding (also the output layer) in bf16, like plumb")
ap.add_argument("--speed", action="store_true", help="measure generation speed instead of perplexity")
ap.add_argument("--prompt-tokens", type=int, default=128)
ap.add_argument("--gen-tokens", type=int, default=128)
ap.add_argument("--tokens-file", default=str(ROOT / "data" / "wikitext2.txt"), help="whitespace-separated token ids")
args = ap.parse_args()

model_dir = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
model, tok = load(model_dir)
if args.bits:
    pred = (lambda _path, m: isinstance(m, nn.Linear)) if args.keep_embedding else None
    nn.quantize(model, group_size=args.group, bits=args.bits, class_predicate=pred)
label = f"mlx {'bf16' if not args.bits else f'q{args.bits} g{args.group}'}" + (" (bf16 embedding)" if args.keep_embedding else "")

ids = list(map(int, Path(args.tokens_file).read_text().split()))
if args.speed:
    prompt = ids[: args.prompt_tokens]
    sampler = make_sampler(temp=0.0)
    runs = []
    for _ in range(2):  # the first run is cold: it also warms up kernels
        last = None
        for r in stream_generate(model, tok, prompt, max_tokens=args.gen_tokens, sampler=sampler):
            last = r
        runs.append(last)
    cold, last = runs
    print(json.dumps({"engine": label, "prefill_tok_per_s": last.prompt_tps, "decode_tok_per_s": last.generation_tps,
                      "peak_memory_gb": last.peak_memory, "cold_prefill_tok_per_s": cold.prompt_tps,
                      "cold_decode_tok_per_s": cold.generation_tps, "mlx_version": mx.__version__}))
else:
    nll, count, t0 = 0.0, 0, time.time()
    for i in range(0, len(ids), args.window):
        chunk = ids[i : i + args.window]
        if len(chunk) < 2:
            continue
        logits = model(mx.array([chunk]))[0].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(chunk[1:])
        nll -= mx.take_along_axis(logp[:-1], targets[:, None], axis=-1).sum().item()
        count += len(chunk) - 1
    print(json.dumps({"engine": label, "perplexity": math.exp(nll / count), "tokens": count, "seconds": time.time() - t0}))
