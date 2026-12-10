"""Tokenize the WikiText-2 test set into data/wikitext2.txt (space-separated ids).

Also prints Hugging Face's own float32 perplexity on the same windows, so
plumb's number can be checked against it.

  .venv/bin/python harness/make_eval_tokens.py [--tokens 4096] [--window 512]
"""

import argparse
import math
import os
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=4096)
ap.add_argument("--window", type=int, default=512)
args = ap.parse_args()

path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
text = "".join(pq.read_table(path).column("text").to_pylist())

os.environ["HF_HUB_OFFLINE"] = "1"
model_dir = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
tok = AutoTokenizer.from_pretrained(model_dir)
ids = tok(text)["input_ids"][: args.tokens]
out = ROOT / "data" / "wikitext2.txt"
out.parent.mkdir(exist_ok=True)
out.write_text(" ".join(map(str, ids)))
print(f"wrote {len(ids)} tokens to {out}")

model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
nll, count = 0.0, 0
with torch.no_grad():
    for i in range(0, len(ids), args.window):
        chunk = torch.tensor([ids[i : i + args.window]])
        if chunk.shape[1] < 2:
            continue
        logp = torch.log_softmax(model(chunk).logits[0, :-1].double(), -1)
        nll -= logp.gather(1, chunk[0, 1:, None]).sum().item()
        count += chunk.shape[1] - 1
print(f"Hugging Face float32 perplexity: {math.exp(nll / count):.4f} over {count} tokens")
