"""Plot reports/decode-2026-12-19.json as docs/decode-speed.png.

    .venv/bin/python harness/plot_decode.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
data = json.loads((root / "reports/decode-2026-12-19.json").read_text())["decode_tok_per_s"]

groups = [("int4\n512 ctx", data["512"]["int4"]), ("int8\n512 ctx", data["512"]["int8"]),
          ("bf16\n512 ctx", data["512"]["bf16"]), ("int4\n1024 ctx", data["1024"]["int4"])]
series = [("plumb before", "plumb_before", "#b8c4d6"), ("plumb now", "plumb_after", "#2f6fdb"),
          ("llama.cpp", "llama.cpp", "#8a8f98")]

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
width = 0.26
for i, (label, key, color) in enumerate(series):
    xs = [g + (i - 1) * width for g in range(len(groups))]
    ys = [vals[key] for _, vals in groups]
    bars = ax.bar(xs, ys, width, label=label, color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
ax.set_xticks(range(len(groups)), [name for name, _ in groups])
ax.set_ylabel("decode speed (tokens/s)")
ax.set_title("Decode speed on an Apple M4 GPU, Qwen2.5-0.5B (same session, best of 4)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncols=3, loc="upper left")
ax.set_ylim(0, max(v[k] for _, v in groups for _, k, _ in series) * 1.2)
fig.tight_layout()
fig.savefig(root / "docs/decode-speed.png")
print("wrote docs/decode-speed.png")
