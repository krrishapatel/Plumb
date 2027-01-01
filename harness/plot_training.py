"""Plot a training run's log.jsonl: training loss (smoothed) and validation loss.

    .venv/bin/python harness/plot_training.py data/run/log.jsonl docs/training-loss.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(line) for line in log.read_text().splitlines()]
train = [(r["step"], r["loss"]) for r in rows if "loss" in r]
val = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]
run = log.parent
settings = json.loads((run / "state.json").read_text())["settings"]
cfg = json.loads((run / "config.json").read_text())
tokens_per_step = settings["batch"] * settings["seq"] * settings["accum"]
h, i, kv = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_key_value_heads"] * cfg["head_dim"]
params = cfg["vocab_size"] * h + h + cfg["num_hidden_layers"] * (2 * h * h + 2 * h * kv + 3 * h * i + 2 * h)

# Mean of the last 50 steps, so the noise of single batches does not hide the trend.
smooth = []
for i, (step, _) in enumerate(train):
    window = [l for _, l in train[max(0, i - 49): i + 1]]
    smooth.append((step, sum(window) / len(window)))

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
ax.plot([s for s, _ in train], [l for _, l in train], color="#b8c4d6", linewidth=0.6, label="training loss, each step")
ax.plot([s for s, _ in smooth], [l for _, l in smooth], color="#2f6fdb", linewidth=1.5, label="training loss, mean of 50 steps")
ax.plot([s for s, _ in val], [l for _, l in val], "o-", color="#d9822b", markersize=3, label="validation loss")
ax.set_xlabel(f"step ({tokens_per_step:,} tokens each)")
ax.set_ylabel("cross-entropy (nats per token)")
ax.set_ylim(1, 8.6)
ax.set_title(f"Training a {params / 1e6:.2f}M-parameter Llama on TinyStories with plumb, on an M4 CPU")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out)
print(f"wrote {out}; last validation loss {val[-1][1]:.4f} at step {val[-1][0]} ({val[-1][0] * tokens_per_step / 1e6:.1f}M tokens)")
