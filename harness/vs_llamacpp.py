"""Compare next-token log-probabilities from plumb and llama.cpp against float64.

For each prompt, every engine runs the same token ids in float32 weights.
The score is the largest |logprob - float64 logprob| over float64's 40 most
likely next tokens. PyTorch float32 is shown as the baseline for normal
float32 error.

llama.cpp is run through llama-server three ways: CPU with an f32 KV cache,
Metal with an f32 KV cache and flash attention off, and Metal with its
default settings (f16 KV cache). The f32 GGUF comes from llama.cpp's
convert_hf_to_gguf.py with --outtype f32.

    python harness/vs_llamacpp.py --gguf ~/.cache/plumb-bench/qwen2.5-0.5b-f32.gguf
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TOP = 40

LLAMA_SETUPS = {
    "llama.cpp CPU, f32 cache": ["-ngl", "0", "-ctk", "f32", "-ctv", "f32", "-fa", "off"],
    "llama.cpp Metal, f32 cache": ["-ngl", "99", "-ctk", "f32", "-ctv", "f32", "-fa", "off"],
    "llama.cpp Metal, defaults": ["-ngl", "99"],
}


def start_server(gguf, port, extra):
    proc = subprocess.Popen(["llama-server", "-m", str(gguf), "--port", str(port), "-c", "4096", "--no-webui", *extra],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if b"ok" in urllib.request.urlopen(f"http://localhost:{port}/health").read():
                return proc
        except OSError:
            pass
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError(f"llama-server on port {port} did not start")


def llama_logprobs(port, ids):
    body = {"prompt": ids, "n_predict": 1, "n_probs": TOP, "temperature": 0, "cache_prompt": False,
            "post_sampling_probs": False, "samplers": []}
    req = urllib.request.Request(f"http://localhost:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req))
    return {t["id"]: t["logprob"] for t in out["completion_probabilities"][0]["top_logprobs"]}


def plumb_logprobs(binary, model_dir, ids, device):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [binary, "forward", "--model", str(model_dir), "--tokens", ",".join(map(str, ids)),
               "--dump", tmp, "--weights", "f32", "--device", device]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logits = np.load(Path(tmp) / "logits.npy").astype(np.float64)
    last = logits.reshape(len(ids), -1)[-1]
    return torch.log_softmax(torch.from_numpy(last), -1)


@torch.no_grad()
def torch_logprobs(model, ids):
    return torch.log_softmax(model(torch.tensor([ids])).logits[0, -1].double(), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="f32 GGUF of the same model")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--bin", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--lengths", default="8,16,17,32,64,512")
    args = ap.parse_args()

    model_dir = Path(snapshot_download(args.model, local_files_only=True))
    tok = AutoTokenizer.from_pretrained(model_dir)
    text_ids = tok.encode((ROOT / "data" / "wikitext2.txt").read_text())[1000:]
    prompts = [text_ids[:int(n)] for n in args.lengths.split(",")]

    load = lambda dtype: AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager").eval()
    m64, m32 = load(torch.float64), load(torch.float32)

    servers = {}
    try:
        for i, (name, extra) in enumerate(LLAMA_SETUPS.items()):
            servers[name] = (18090 + i, start_server(args.gguf, 18090 + i, extra))

        cols = ["PyTorch f32", "plumb CPU", "plumb Metal", *LLAMA_SETUPS]
        print("| tokens | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for ids in prompts:
            truth = torch_logprobs(m64, ids)
            top = torch.topk(truth, TOP).indices.tolist()
            def err(lp):
                # llama-server only returns its own top 40, so score the ids both lists share
                ids_ = [i for i in top if i in lp] if isinstance(lp, dict) else top
                return max(abs(float(lp[i]) - float(truth[i])) for i in ids_)
            row = [err(torch_logprobs(m32, ids)),
                   err(plumb_logprobs(args.bin, model_dir, ids, "cpu")),
                   err(plumb_logprobs(args.bin, model_dir, ids, "metal"))]
            row += [err(llama_logprobs(port, ids)) for port, _ in servers.values()]
            print(f"| {len(ids)} | " + " | ".join(f"{e:.1e}" for e in row) + " |", flush=True)
    finally:
        for _, proc in servers.values():
            proc.kill()


if __name__ == "__main__":
    main()
