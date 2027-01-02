"""Old and new plumb builds on Metal, taking turns, and both against MLX.

Three parts, all on Qwen2.5-0.5B-Instruct with the first N tokens of
WikiText-2 as the prompt and 128 tokens generated greedily:

  cold   `plumb generate` for each build, prompt lengths and weight format.
         This times the first pass, as `plumb generate` always does.
  warm   examples/bench_metal_prefill for each build: 3 passes over a
         512-token prompt in one process; the first is cold, the others warm.
  mlx    harness/mlx_eval.py --speed, which reports its first (cold) and
         second (warm) run, same prompt and formats.

Each round runs every configuration once; the order of old and new flips
every round. Before each run it waits up to 40 seconds for the CPU to be at
least 80% idle, then logs the time, the 1-minute load and swap in use with
the result.
Writes every run to --out (one per line) and prints medians and ranges.

  .venv/bin/python harness/ab_metal.py --old OLD_PLUMB --old-warm OLD_BENCH_METAL_PREFILL
      [--new target/release/plumb] [--new-warm target/release/examples/bench_metal_prefill]
      [--rounds 5] [--out reports/metal-ab.json]
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import GEN, PY, ROOT, model_dir, run_json, wait_until_quiet  # noqa: E402

TOKENS = ROOT / "data" / "wikitext2.txt"
FORMATS = {"bf16": (0, True), "q8": (8, True), "q4": (4, True)}  # MLX bits, bf16 embedding


def machine():
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    return {"time": time.strftime("%H:%M:%S"), "load_1m": round(os.getloadavg()[0], 2), "swap_used_mb": used}


def cold(binary, weights, prompt, *extra):
    out = run_json([binary, "generate", "--model", model_dir(), "--device", "metal", "--weights", weights,
                    "--tokens-file", str(TOKENS), "--prompt-tokens", str(prompt), "--max-tokens", str(GEN),
                    "--temperature", "0", "--repetition-penalty", "1", "--json", *extra])
    return {k: out[k] for k in ("prefill_tok_per_s", "decode_tok_per_s", "peak_rss_mb", "generated_ids")}


def warm(binary, weights):
    out = subprocess.run([binary, model_dir(), str(TOKENS), weights, "3"], check=True, capture_output=True,
                         text=True).stdout
    tps = [float(x) for x in re.findall(r"([\d.]+) tok/s", out)]
    return {"cold_prefill_tok_per_s": tps[0], "warm_prefill_tok_per_s": statistics.median(tps[1:])}


def mlx(weights, prompt):
    bits, keep = FORMATS[weights]
    cmd = [PY, str(ROOT / "harness" / "mlx_eval.py"), "--speed", "--prompt-tokens", str(prompt),
           "--gen-tokens", str(GEN)]
    if bits:
        cmd += ["--bits", str(bits)] + (["--keep-embedding"] if keep else [])
    return run_json(cmd)


def spread(xs):
    return f"{statistics.median(xs):7.1f} ({min(xs):.1f} to {max(xs):.1f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--old-warm", required=True)
    ap.add_argument("--new-warm", default=str(ROOT / "target" / "release" / "examples" / "bench_metal_prefill"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out")
    args = ap.parse_args()

    # (part, weights, prompt length)
    configs = [("cold", w, p) for w in ("bf16", "q4") for p in (32, 128, 512)] + [("cold", "q8", 512)]
    configs += [("warm", w, 512) for w in FORMATS]
    configs += [("mlx", w, 512) for w in FORMATS]
    runs = []
    for r in range(args.rounds):
        order = ("old", "new") if r % 2 == 0 else ("new", "old")
        for part, w, p in configs:
            for build in (order if part != "mlx" else ("mlx",)):
                wait_until_quiet()
                m = machine()
                if part == "cold":
                    res = cold(getattr(args, build), w, p)
                elif part == "warm":
                    res = warm(getattr(args, f"{build}_warm"), w)
                else:
                    res = mlx(w, p)
                run = {"round": r + 1, "part": part, "build": build, "weights": w, "prompt": p} | m | res
                runs.append(run)
                show = {k: v for k, v in run.items() if k != "generated_ids"}
                print(json.dumps(show), flush=True)
                if args.out:
                    Path(args.out).write_text("[\n" + ",\n".join(json.dumps(x) for x in runs) + "\n]\n")

    def pick(part, build, w, p):
        return [x for x in runs if (x["part"], x["build"], x["weights"], x["prompt"]) == (part, build, w, p)]

    print("\ncold (first pass), median (min to max) over rounds")
    for _, w, p in [c for c in configs if c[0] == "cold"]:
        o, n = pick("cold", "old", w, p), pick("cold", "new", w, p)
        ratio = [b["prefill_tok_per_s"] / a["prefill_tok_per_s"] for a, b in zip(o, n)]
        same = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(o, n))
        print(f"{w:<5} {p:>4} tokens  prefill old {spread([x['prefill_tok_per_s'] for x in o])}"
              f"  new {spread([x['prefill_tok_per_s'] for x in n])}  new/old {spread(ratio)}")
        print(f"{'':<16} decode  old {spread([x['decode_tok_per_s'] for x in o])}"
              f"  new {spread([x['decode_tok_per_s'] for x in n])}  peak MB old {statistics.median(x['peak_rss_mb'] for x in o):.0f}"
              f" new {statistics.median(x['peak_rss_mb'] for x in n):.0f}  same tokens: {same}")
    print("\nwarm, 512 tokens, prefill median (min to max)")
    for w in FORMATS:
        for b in ("old", "new"):
            xs = pick("warm", b, w, 512)
            print(f"{w:<5} {b}  cold {spread([x['cold_prefill_tok_per_s'] for x in xs])}"
                  f"  warm {spread([x['warm_prefill_tok_per_s'] for x in xs])}")
        xs = pick("mlx", "mlx", w, 512)
        print(f"{w:<5} MLX  cold {spread([x['cold_prefill_tok_per_s'] for x in xs])}"
              f"  warm {spread([x['prefill_tok_per_s'] for x in xs])}"
              f"  decode cold {spread([x['cold_decode_tok_per_s'] for x in xs])}"
              f" warm {spread([x['decode_tok_per_s'] for x in xs])}")
    print(f"\nload during runs: {min(x['load_1m'] for x in runs)} to {max(x['load_1m'] for x in runs)}; "
          f"swap {min(x['swap_used_mb'] for x in runs):.0f} to {max(x['swap_used_mb'] for x in runs):.0f} MB")


if __name__ == "__main__":
    main()
