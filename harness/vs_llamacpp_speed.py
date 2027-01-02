"""plumb against llama.cpp on Metal, taking turns, on Qwen2.5-0.5B-Instruct.

llama.cpp is measured with llama-bench: prefill with -p 512 -n 0, decode with
-p 0 -n 128 -d 512 (128 tokens after 512 tokens of context), 4 CPU threads,
one repeat per call (llama-bench warms up first). plumb is measured with
`plumb generate` on the first 512 WikiText-2 tokens and 128 generated tokens:
its prefill there is a first pass, with no warm-up. The warm plumb prefill
comes from examples/bench_metal_prefill (the median of passes 2 and 3).

Each round runs every format once, llama.cpp and plumb in turn, with the order
flipped every round. Before each run it waits up to 40 seconds for the CPU to
be at least 80% idle, then logs the time, the 1-minute load and swap in use.

GGUFs: made with llama.cpp's convert_hf_to_gguf.py (bf16) and llama-quantize
(Q8_0 and Q4_0, with --token-embedding-type bf16 for the bf16-embedding ones).

  .venv/bin/python harness/vs_llamacpp_speed.py --gguf-dir DIR [--rounds 5] [--out FILE]
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_metal import cold, machine, warm  # noqa: E402
from bench import ROOT, wait_until_quiet  # noqa: E402

# name: (gguf file, plumb weights, plumb extra flags)
FORMATS = {
    "bf16": ("qwen2.5-0.5b-bf16.gguf", "bf16", []),
    "q8, bf16 embedding": ("q8_0-bf16emb.gguf", "q8", []),
    "q4, bf16 embedding": ("q4_0-bf16emb.gguf", "q4", []),
    "q4, embedding quantized too": ("q4_0.gguf", "q4", ["--quantize-embedding"]),
}


def llama(gguf, args):
    out = subprocess.run(["llama-bench", "-m", str(gguf), "-ngl", "99", "-t", "4", "-r", "1", "-o", "jsonl", *args],
                         check=True, capture_output=True, text=True).stdout
    r = json.loads(out.strip().splitlines()[-1])
    return r["avg_ts"], r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", required=True)
    ap.add_argument("--plumb", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--plumb-warm", default=str(ROOT / "target" / "release" / "examples" / "bench_metal_prefill"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out")
    args = ap.parse_args()
    runs = []

    def record(run):
        runs.append(run)
        print(json.dumps(run), flush=True)
        if args.out:
            Path(args.out).write_text("[\n" + ",\n".join(json.dumps(x) for x in runs) + "\n]\n")

    for r in range(args.rounds):
        order = ("llama.cpp", "plumb") if r % 2 == 0 else ("plumb", "llama.cpp")
        for name, (gguf, weights, extra) in FORMATS.items():
            for engine in order:
                wait_until_quiet()
                base = {"round": r + 1, "engine": engine, "format": name} | machine()
                if engine == "llama.cpp":
                    pre, raw_p = llama(Path(args.gguf_dir) / gguf, ["-p", "512", "-n", "0"])
                    wait_until_quiet()
                    dec, raw_d = llama(Path(args.gguf_dir) / gguf, ["-p", "0", "-n", "128", "-d", "512"])
                    record(base | {"prefill_tok_per_s": pre, "decode_tok_per_s": dec,
                                   "build": f"{raw_p['build_number']} ({raw_p['build_commit']})"})
                else:
                    res = cold(args.plumb, weights, 512, *extra)
                    res.pop("generated_ids")
                    if not extra:
                        res["warm_prefill_tok_per_s"] = warm(args.plumb_warm, weights)["warm_prefill_tok_per_s"]
                    record(base | res)

    def med(engine, name, key):
        xs = [x[key] for x in runs if x["engine"] == engine and x["format"] == name and key in x]
        return f"{statistics.median(xs):7.1f} ({min(xs):.1f} to {max(xs):.1f})" if xs else "   n/a"

    print("\nmedian (min to max), tokens per second")
    for name in FORMATS:
        print(f"{name}\n  prefill  llama.cpp {med('llama.cpp', name, 'prefill_tok_per_s')}"
              f"  plumb first pass {med('plumb', name, 'prefill_tok_per_s')}"
              f"  plumb warm {med('plumb', name, 'warm_prefill_tok_per_s')}")
        print(f"  decode   llama.cpp {med('llama.cpp', name, 'decode_tok_per_s')}"
              f"  plumb {med('plumb', name, 'decode_tok_per_s')}")
    print(f"\nload during runs: {min(x['load_1m'] for x in runs)} to {max(x['load_1m'] for x in runs)}")



if __name__ == "__main__":
    main()
