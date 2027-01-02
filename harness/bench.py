"""Speed and memory benchmarks: plumb (CPU and Metal) vs PyTorch and MLX.

Same workload for every engine: the first 512 tokens of WikiText-2 as the
prompt, then 128 tokens generated greedily. The configurations take turns
for 5 rounds, and each run first waits up to 40 seconds for the CPU to be at
least 80% idle; the table shows the median. Prefill = processing the prompt.
Decode = generating one token at a time with the KV cache.

Each engine runs in its own process, one at a time, so they never compete
for the CPU, GPU or memory bandwidth.

  .venv/bin/python harness/bench.py [--quick] [--metal] [--report reports/bench.md]
"""

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
PROMPT, GEN = 512, 128

# PyTorch on CPU, run in a child process so its threads and memory are its own.
TORCH_SNIPPET = r"""
import json, os, sys, time, resource
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM
dtype = {"f32": torch.float32, "bf16": torch.bfloat16}[sys.argv[1]]
P, G = int(sys.argv[2]), int(sys.argv[3])
model = AutoModelForCausalLM.from_pretrained(snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True), dtype=dtype).eval()
ids = list(map(int, open(sys.argv[4]).read().split()))[:P]
with torch.no_grad():
    model(torch.tensor([ids]), use_cache=True, logits_to_keep=1)  # warm-up; the first pass is slower
    t0 = time.time()
    out = model(torch.tensor([ids]), use_cache=True, logits_to_keep=1)
    prefill = time.time() - t0
    past, tok = out.past_key_values, out.logits[0, -1].argmax()
    t0 = time.time()
    for _ in range(G - 1):
        out = model(tok.view(1, 1), past_key_values=past, use_cache=True)
        past, tok = out.past_key_values, out.logits[0, -1].argmax()
    decode = time.time() - t0
print(json.dumps({"prefill_tok_per_s": P / prefill, "decode_tok_per_s": (G - 1) / decode,
                  "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}))
"""


def model_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import snapshot_download

    return snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)


def run_json(cmd):
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads([l for l in out.splitlines() if l.startswith("{")][-1])


def plumb(device, weights, *extra):
    return run_json([str(ROOT / "target" / "release" / "plumb"), "generate", "--model", model_dir(), "--device", device,
                     "--weights", weights, "--tokens-file", str(ROOT / "data" / "wikitext2.txt"),
                     "--prompt-tokens", str(PROMPT), "--max-tokens", str(GEN), "--temperature", "0",
                     "--repetition-penalty", "1", "--json", *extra])


def mlx(bits, keep_embedding):
    cmd = [PY, str(ROOT / "harness" / "mlx_eval.py"), "--speed", "--prompt-tokens", str(PROMPT), "--gen-tokens", str(GEN)]
    if bits:
        cmd += ["--bits", str(bits)] + (["--keep-embedding"] if keep_embedding else ["--group", "64"])
    r = run_json(cmd)
    r["peak_rss_mb"] = r.pop("peak_memory_gb") * 1e3
    return r


def torch_cpu(dtype):
    return run_json([PY, "-c", TORCH_SNIPPET, dtype, str(PROMPT), str(GEN), str(ROOT / "data" / "wikitext2.txt")])


def wait_until_quiet(idle_percent=80, timeout=40):
    end = time.time() + timeout
    while time.time() < end:
        out = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "2"], capture_output=True, text=True).stdout
        if float(re.findall(r"([\d.]+)% idle", out)[-1]) >= idle_percent:
            return


def median_of(runs):
    return {k: statistics.median([x[k] for x in runs])
            for k in ("prefill_tok_per_s", "decode_tok_per_s", "peak_rss_mb")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 round instead of 5")
    ap.add_argument("--report")
    ap.add_argument("--metal", action="store_true", help="only the Metal rows (plumb and MLX)")
    ap.add_argument("--out", help="also write every run here, as JSON")
    args = ap.parse_args()
    repeats = 1 if args.quick else 5

    configs = [
        ("plumb", "CPU", "bf16", lambda: plumb("cpu", "bf16")),
        ("plumb", "CPU", "int8", lambda: plumb("cpu", "q8")),
        ("plumb", "CPU", "int4", lambda: plumb("cpu", "q4")),
        ("PyTorch", "CPU", "f32", lambda: torch_cpu("f32")),
        ("PyTorch", "CPU", "bf16", lambda: torch_cpu("bf16")),
        ("plumb", "Metal", "bf16", lambda: plumb("metal", "bf16")),
        ("plumb", "Metal", "int8", lambda: plumb("metal", "q8")),
        ("plumb", "Metal", "int4", lambda: plumb("metal", "q4")),
        ("plumb", "Metal", "int4, embedding quantized too", lambda: plumb("metal", "q4", "--quantize-embedding")),
        ("MLX", "Metal", "bf16", lambda: mlx(0, True)),
        ("MLX", "Metal", "int8 (bf16 embedding)", lambda: mlx(8, True)),
        ("MLX", "Metal", "int4 (bf16 embedding)", lambda: mlx(4, True)),
        ("MLX", "Metal", "int4 (MLX default, group 64)", lambda: mlx(4, False)),
    ]
    if args.metal:
        configs = [c for c in configs if c[1] == "Metal"]
    runs = [[] for _ in configs]
    for _ in range(repeats):
        for i, (_, _, _, fn) in enumerate(configs):
            wait_until_quiet()
            runs[i].append(fn())
    rows = []
    for (engine, device, weights, _), results in zip(configs, runs):
        r = median_of(results)
        rows.append((engine, device, weights, r))
        print(f"{engine:<8} {device:<6} {weights:<30} prefill {r['prefill_tok_per_s']:8.1f} tok/s   "
              f"decode {r['decode_tok_per_s']:7.1f} tok/s   peak {r['peak_rss_mb']:6.0f} MB", flush=True)

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    lines = [
        f"Machine: {chip}, {platform.mac_ver()[0] and 'macOS ' + platform.mac_ver()[0]}. "
        f"Workload: {PROMPT}-token prompt, {GEN} generated tokens, greedy. Median of {repeats} runs.",
        "",
        "| engine | device | weights | prefill (tok/s) | decode (tok/s) | peak memory (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for engine, device, weights, r in rows:
        lines.append(f"| {engine} | {device} | {weights} | {r['prefill_tok_per_s']:.0f} | {r['decode_tok_per_s']:.1f} | {r['peak_rss_mb']:.0f} |")
    print("\n" + "\n".join(lines))
    if args.report:
        Path(args.report).write_text("\n".join(lines) + "\n")
    if args.out:
        Path(args.out).write_text(json.dumps(
            [{"engine": e, "device": d, "weights": w,
              "runs": [{k: r[k] for k in ("prefill_tok_per_s", "decode_tok_per_s", "peak_rss_mb")} for r in rs]}
             for (e, d, w, _), rs in zip(configs, runs)], indent=1) + "\n")


if __name__ == "__main__":
    main()
