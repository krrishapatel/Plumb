"""Old and new plumb builds on Metal, taking turns.

Same workload as harness/bench.py: the first 512 tokens of WikiText-2 as the
prompt, then 128 tokens generated greedily. Every configuration runs once per
round, in the same order, for --rounds rounds, and each run first waits up to
40 seconds for the CPU to be at least 80% idle. Prints the median of each
configuration and the median of the per-round new/old ratios, and writes
every run to --out.

  .venv/bin/python harness/ab_metal.py --old path/to/old/plumb [--new target/release/plumb]
      [--rounds 10] [--out reports/metal-ab.json]

Also times the new build with --quantize-embedding for int8 and int4 (the old
build has no such option).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import GEN, PROMPT, ROOT, model_dir, run_json, wait_until_quiet  # noqa: E402


def generate(binary, weights, extra=()):
    return run_json([binary, "generate", "--model", model_dir(), "--device", "metal", "--weights", weights,
                     "--tokens-file", str(ROOT / "data" / "wikitext2.txt"), "--prompt-tokens", str(PROMPT),
                     "--max-tokens", str(GEN), "--temperature", "0", "--repetition-penalty", "1", "--json",
                     *extra])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--out")
    args = ap.parse_args()

    configs = []
    for w in ("bf16", "q8", "q4"):
        configs.append((f"old {w}", args.old, w, ()))
        configs.append((f"new {w}", args.new, w, ()))
    for w in ("q8", "q4"):
        configs.append((f"new {w} quantized embedding", args.new, w, ("--quantize-embedding",)))

    runs = {name: [] for name, *_ in configs}
    for r in range(args.rounds):
        for name, binary, w, extra in configs:
            wait_until_quiet()
            out = generate(binary, w, extra)
            runs[name].append({k: out[k] for k in ("prefill_tok_per_s", "decode_tok_per_s", "peak_rss_mb")}
                              | {"generated_ids": out["generated_ids"]})
            print(f"round {r + 1} {name:<30} prefill {out['prefill_tok_per_s']:7.0f}  "
                  f"decode {out['decode_tok_per_s']:6.1f}", flush=True)

    # Old and new must generate the same tokens.
    for w in ("bf16", "q8", "q4"):
        same = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(runs[f"old {w}"], runs[f"new {w}"]))
        print(f"{w}: old and new generate the same tokens: {same}")

    med = lambda name, k: statistics.median(x[k] for x in runs[name])  # noqa: E731
    print(f"\n{'config':<30} {'prefill':>8} {'decode':>8}   medians of {args.rounds} runs")
    for name, *_ in configs:
        print(f"{name:<30} {med(name, 'prefill_tok_per_s'):8.0f} {med(name, 'decode_tok_per_s'):8.1f}")
    print("\nnew / old, median of the per-round ratios")
    for w in ("bf16", "q8", "q4"):
        ratio = lambda k: statistics.median(  # noqa: E731
            b[k] / a[k] for a, b in zip(runs[f"old {w}"], runs[f"new {w}"]))
        print(f"{w:<6} prefill {ratio('prefill_tok_per_s'):.2f}x   decode {ratio('decode_tok_per_s'):.2f}x")
    print("\nquantized embedding / bf16 embedding, new build, median of the per-round ratios")
    for w in ("q8", "q4"):
        ratio = lambda k: statistics.median(  # noqa: E731
            b[k] / a[k] for a, b in zip(runs[f"new {w}"], runs[f"new {w} quantized embedding"]))
        print(f"{w:<6} prefill {ratio('prefill_tok_per_s'):.2f}x   decode {ratio('decode_tok_per_s'):.2f}x")
    if args.out:
        # One run per line; generated_ids are kept to show old and new agree.
        lines = [f"  {json.dumps(name)}: [\n" + ",\n".join(f"    {json.dumps(r)}" for r in rs) + "\n  ]"
                 for name, rs in runs.items()]
        Path(args.out).write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
