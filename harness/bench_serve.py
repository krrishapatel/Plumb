"""How does plumb's server hold up as more people use it at once?

Starts `plumb serve` twice: once with a slot per user (requests share GPU
passes) and once with a single slot (requests take turns). For each number of
users, everyone sends a different question at the same moment and streams back
TOKENS tokens. Reported per run:

  total      tokens per second, all users together
  per user   tokens per second one user sees while their answer streams
  first      seconds until a user's first token (median and slowest)

    .venv/bin/python harness/bench_serve.py             # prints and saves the numbers
    .venv/bin/python harness/bench_serve.py --plot      # redraws the chart from them
"""

import argparse
import json
import statistics as st
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from models import QWEN, model_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "serve.json"
CHART = ROOT / "docs" / "serve.png"
PORT = 8099
TOPICS = ["tides", "bread", "volcanoes", "chess", "glaciers", "bees", "comets", "jazz"]


def ask(user, tokens, out, gate):
    text = f"Question {user}: write a long, detailed explanation of {TOPICS[user % len(TOPICS)]} for a curious reader."
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": tokens, "temperature": 0,
            "stream": True, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode())
    gate.wait()
    start = time.perf_counter()
    times = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if line.startswith(b"data: {") and b'"content"' in line:
                times.append(time.perf_counter())
    assert len(times) == tokens, f"user {user} got {len(times)} tokens"
    out[user] = (start, times)


def round_of(users, tokens):
    out, gate = {}, threading.Barrier(users)
    threads = [threading.Thread(target=ask, args=(u, tokens, out, gate)) for u in range(users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == users, "a request failed"
    begin = min(s for s, _ in out.values())
    end = max(t[-1] for _, t in out.values())
    first = [t[0] - s for s, t in out.values()]
    return {
        "total": users * tokens / (end - begin),
        "per_user": st.median((tokens - 1) / (t[-1] - t[0]) for _, t in out.values()),
        "first_median": st.median(first),
        "first_slowest": max(first),
    }


def measure(slots, counts, args):
    server = subprocess.Popen(
        [str(ROOT / "target" / "release" / "plumb"), "serve", "--model", str(model_dir(QWEN)), "--device", "metal",
         "--weights", args.weights, "--slots", str(slots), "--ctx", "512", "--port", str(PORT)],
        stderr=subprocess.DEVNULL)
    try:
        while True:  # until the weights are loaded
            assert server.poll() is None, "the server did not start"
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.2)
        round_of(1, 16)  # warm up
        rows = []
        for users in counts:
            # The run with the median total, so the numbers in a row belong together.
            runs = sorted((round_of(users, args.tokens) for _ in range(args.repeats)), key=lambda r: r["total"])
            rows.append({"users": users, **runs[len(runs) // 2]})
            r = rows[-1]
            print(f"slots {slots:2}  users {users:2}  total {r['total']:6.1f} tok/s  per user {r['per_user']:6.1f}"
                  f"  first token {r['first_median']:.2f} s (slowest {r['first_slowest']:.2f})", flush=True)
        return rows
    finally:
        server.terminate()
        server.wait()


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(RESULTS.read_text())
    ink, muted, grid = "#1f2328", "#59636e", "#d8dee4"
    lines = [("together", "#2a78d6", "sharing passes"), ("turns", "#eb6834", "taking turns")]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=160)
    for ax, key, title in [(axes[0], "total", "Tokens per second, everyone together"),
                           (axes[1], "first_slowest", "Longest wait for a first token (seconds)")]:
        for name, color, label in lines:
            rows = data[name]
            xs, ys = range(len(rows)), [r[key] for r in rows]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6, label=label)
            ax.annotate(f"{ys[-1]:.0f}" if ys[-1] >= 10 else f"{ys[-1]:.1f}", (len(rows) - 1, ys[-1]),
                        textcoords="offset points", xytext=(8, -4), color=ink)
        ax.set_xticks(range(len(data["together"])), [r["users"] for r in data["together"]])
        ax.set_xlim(-0.3, len(data["together"]) - 0.4)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("people asking at once")
        ax.set_title(title, loc="left", fontsize=12, color=ink, pad=12)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=3)
    fig.savefig(CHART, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="1,2,4,8,16,32")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--weights", default="q4")
    ap.add_argument("--only", choices=["together", "turns"])
    ap.add_argument("--plot", action="store_true", help="only redraw the chart")
    args = ap.parse_args()
    if not args.plot:
        counts = [int(x) for x in args.users.split(",")]
        data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        data.update(weights=args.weights, tokens=args.tokens)
        for name, slots in [("together", max(counts)), ("turns", 1)]:
            if args.only in (None, name):
                data[name] = measure(slots, counts, args)
                RESULTS.write_text(json.dumps(data, indent=1) + "\n")
    data = json.loads(RESULTS.read_text())
    if "together" in data and "turns" in data:
        plot()


if __name__ == "__main__":
    main()
