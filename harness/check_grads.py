"""Check plumb's backward pass and optimizer against PyTorch.

Same idea as compare.py, for training. A small random model and one batch
go through three runs:

  truth    PyTorch float64 (Hugging Face's LlamaForCausalLM), the exact answer.
  torch32  PyTorch float32, to show how much error float32 itself makes.
  plumb    `plumb grad`, float32. It dumps the gradient at every step of the
           backward pass, in the order it computes them.

Compared: the loss, the gradient with respect to every intermediate value
(the logits, each layer's output, the inputs to each projection, ...) and
every weight's gradient. A checkpoint passes if

  plumb_err <= RATIO * torch_err     (err = max |x - truth| / max |truth|)

The checkpoints are listed in the order the backward pass reaches them, so
the first failure is the first wrong step: everything before it was right.

Then both sides take a few AdamW steps (with gradient clipping and weight
decay) on the same batch, and the total change in every weight is compared
the same way.

  --plant   Also run plumb with each planted bug in turn (PLUMB_PLANT_BUG) and
            check that every one fails, at the step where the bug is.

The tokenizer trained by plumb is checked too: Hugging Face's tokenizers
library must give exactly the same ids on the sample text.

Usage:
  .venv/bin/python harness/check_grads.py [--plant] [--report reports/grads.md]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

ROOT = Path(__file__).resolve().parent.parent
RATIO = 4.0
ERR_FLOOR = 1e-6
ADAM_STEPS, ADAM_LR = 5, 1e-2

# Each planted bug, and the checkpoint where the check should first see it.
# `layers.L` is the last layer. The bugs live in src/train/model.rs.
BUGS = {
    "rms_norm_mean": "layers.L.out",  # final norm's backward is the first RMSNorm reached
    "silu_derivative": "layers.L.gate",
    "softmax_rowsum": "layers.L.q_proj",
    "rope_direction": "layers.L.q_proj",
    "gqa_sum": "layers.L.k_proj",
    "tied_head": "model.embed_tokens.weight",
}

SHAPE = dict(hidden=64, layers=2, heads=4, kv_heads=2, inter=96)


def run(cmd, env=None, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, env=env, **kw)


def make_model(binary, tmp):
    """Tokenizer and a random model, made by plumb. Then the norm weights are
    moved off 1 and q, k scaled up, so a bug that multiplies by the wrong norm
    weight or mishandles sharp attention cannot hide."""
    text = ROOT / "tests" / "fixtures" / "stories.txt"
    tok_path = tmp / "tokenizer.json"
    run([binary, "tokenizer-train", "--text", text, "--vocab", 400, "--out", tok_path], stderr=subprocess.DEVNULL)
    model = tmp / "model"
    flags = [x for k, v in SHAPE.items() for x in (f"--{k.replace('_', '-')}", v)]
    run([binary, "init", "--out", model, "--tokenizer", tok_path, "--seq", 64, "--seed", 1, *flags], stderr=subprocess.DEVNULL)
    w = load_file(model / "model.safetensors")
    g = torch.Generator().manual_seed(0)
    for name, t in w.items():
        if name.endswith("norm.weight"):
            w[name] = t + 0.3 * torch.randn(t.shape, generator=g)
        elif "q_proj" in name or "k_proj" in name:
            w[name] = t * 8
    save_file(w, model / "model.safetensors", metadata={"format": "pt"})

    # Tokenizer: plumb and Hugging Face must agree on every id.
    plumb_ids = json.loads(run([binary, "tokenize", "--tokenizer", tok_path, "--text", text], capture_output=True).stdout)
    hf_ids = Tokenizer.from_file(str(tok_path)).encode(text.read_text()).ids
    if plumb_ids != hf_ids:
        first = next(i for i, (a, b) in enumerate(zip(plumb_ids, hf_ids)) if a != b)
        sys.exit(f"FAIL: tokenizer ids differ from Hugging Face's at position {first}")
    print(f"tokenizer: plumb and Hugging Face give the same {len(hf_ids)} ids on the sample text")
    return model, hf_ids


def torch_grads(model_dir, x, y, dtype):
    """Loss, gradients at the checkpoints plumb dumps, and the AdamW update."""
    model = LlamaForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager")
    m = model.model
    got = {}
    handles = []

    def first(out):
        return out[0] if isinstance(out, tuple) else out

    def keep(name, t):
        t.register_hook(lambda g: got.__setitem__(name, g.detach().clone().double().numpy()))

    def on_output(name):
        return lambda _m, _i, out: keep(name, first(out))

    def on_input(name):
        return lambda _m, inputs: keep(name, inputs[0])

    handles.append(m.embed_tokens.register_forward_hook(on_output("embed")))
    handles.append(m.norm.register_forward_hook(on_output("final_norm")))
    for i, layer in enumerate(m.layers):
        p = f"layers.{i}."
        a, mlp = layer.self_attn, layer.mlp
        handles += [
            layer.register_forward_hook(on_output(p + "out")),
            layer.input_layernorm.register_forward_hook(on_output(p + "input_norm")),
            a.q_proj.register_forward_hook(on_output(p + "q_proj")),
            a.k_proj.register_forward_hook(on_output(p + "k_proj")),
            a.v_proj.register_forward_hook(on_output(p + "v_proj")),
            a.o_proj.register_forward_pre_hook(on_input(p + "attn_context")),
            layer.post_attention_layernorm.register_forward_pre_hook(on_input(p + "mid")),
            layer.post_attention_layernorm.register_forward_hook(on_output(p + "post_norm")),
            mlp.gate_proj.register_forward_hook(on_output(p + "gate")),
            mlp.up_proj.register_forward_hook(on_output(p + "up")),
            mlp.down_proj.register_forward_pre_hook(on_input(p + "act")),
        ]
    x_t, y_t = torch.tensor(x), torch.tensor(y)
    logits = model(input_ids=x_t, use_cache=False).logits
    logits.retain_grad()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_t.reshape(-1))
    loss.backward()
    got["logits"] = logits.grad.clone().double().numpy()
    for h in handles:
        h.remove()
    for name, p in model.named_parameters():
        # A copy: numpy() shares memory, and clipping below scales .grad in place.
        got[name] = p.grad.clone().double().numpy()

    # AdamW on the same batch, as plumb's dump_grads does it.
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    decay = [p for p in model.parameters() if p.dim() == 2]
    no_decay = [p for p in model.parameters() if p.dim() == 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=ADAM_LR, betas=(0.9, 0.95), eps=1e-8,
    )
    losses = [float(loss)]
    for step in range(ADAM_STEPS):
        if step > 0:
            opt.zero_grad()
            l = F.cross_entropy(model(input_ids=x_t, use_cache=False).logits.reshape(-1, logits.shape[-1]), y_t.reshape(-1))
            losses.append(float(l))
            l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    update = {n: (p.detach() - before[n]).double().numpy() for n, p in model.named_parameters()}
    return losses, got, update


def plumb_grads(binary, model_dir, x, y, tmp, bug=None):
    dump = tmp / f"dump-{bug or 'clean'}"
    env = dict(os.environ)
    if bug:
        env["PLUMB_PLANT_BUG"] = bug
    flat = lambda a: ",".join(str(v) for v in np.asarray(a).ravel())
    run([binary, "grad", "--model", model_dir, "--tokens", flat(x), "--targets", flat(y), "--batch", len(x),
         "--dump", dump, "--adam-steps", ADAM_STEPS, "--lr", ADAM_LR], env=env, stderr=subprocess.DEVNULL)
    names = (dump / "manifest.txt").read_text().split()
    grads = {n: np.load(dump / f"{n}.npy") for n in names}
    losses = json.loads((dump / "loss.json").read_text())["losses"]
    before = load_file(model_dir / "model.safetensors")
    after = load_file(dump / "after_adam.safetensors")
    update = {n: (after[n].double() - before[n].double()).numpy() for n in after}
    return names, losses, grads, update


def rel_err(x, truth):
    return float(np.abs(x.astype(np.float64) - truth).max()) / (float(np.abs(truth).max()) or 1.0)


def score(names, plumb, t32, t64):
    rows = []
    for n in names:
        if plumb[n].shape != t64[n].shape:
            sys.exit(f"{n}: plumb shape {plumb[n].shape}, torch shape {t64[n].shape}")
        p, t = rel_err(plumb[n], t64[n]), rel_err(t32[n], t64[n])
        rows.append({"name": n, "plumb_err": p, "torch_err": t, "ok": p <= max(RATIO * t, ERR_FLOOR)})
    return rows


def loss_row(plumb_losses, l32, l64):
    p, t = abs(plumb_losses[0] - l64[0]) / l64[0], abs(l32[0] - l64[0]) / l64[0]
    return {"name": "loss", "plumb_err": p, "torch_err": t, "ok": p <= max(RATIO * t, ERR_FLOOR)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--plant", action="store_true", help="also check that each planted bug is caught")
    ap.add_argument("--report", help="write a markdown report here")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=24)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model_dir, ids = make_model(args.bin, tmp)
        B, T = args.batch, args.seq
        windows = [ids[i * 37: i * 37 + T + 1] for i in range(B)]
        x = [w[:T] for w in windows]
        y = [w[1:] for w in windows]

        l64, t64, u64 = torch_grads(model_dir, x, y, torch.float64)
        l32, t32, u32 = torch_grads(model_dir, x, y, torch.float32)
        names, pl, pg, pu = plumb_grads(args.bin, model_dir, x, y, tmp)
        last = SHAPE["layers"] - 1

        missing = set(t64) - set(names)
        if missing:
            sys.exit(f"plumb dumped no gradient for {sorted(missing)}")
        rows = [loss_row(pl, l32, l64)] + score(names, pg, t32, t64)
        adam = score(sorted(pu), pu, u32, u64)
        lines = [
            f"Model: {SHAPE}, vocab 400, batch {B} x {T} tokens. Errors are relative to PyTorch float64.",
            f"A row passes if plumb's error is at most {RATIO:g}x PyTorch float32's (or below {ERR_FLOOR:g}).",
            "Rows are in the order plumb's backward pass computes them.",
            "",
            "| gradient of | plumb error | PyTorch f32 error | ok |",
            "|---|---|---|---|",
        ]
        lines += [f"| {r['name']} | {r['plumb_err']:.1e} | {r['torch_err']:.1e} | {'yes' if r['ok'] else 'NO'} |" for r in rows]
        worst_adam = max(adam, key=lambda r: r["plumb_err"] / max(r["torch_err"], ERR_FLOOR))
        lines += [
            "",
            f"AdamW, {ADAM_STEPS} steps at lr {ADAM_LR} with clipping and weight decay: the change in each of "
            f"{len(adam)} weights. {sum(r['ok'] for r in adam)}/{len(adam)} pass. Worst: {worst_adam['name']}, "
            f"plumb error {worst_adam['plumb_err']:.1e}, PyTorch f32 error {worst_adam['torch_err']:.1e}.",
            f"Loss over those steps, plumb: {', '.join(f'{v:.4f}' for v in pl)}; "
            f"PyTorch f64: {', '.join(f'{v:.4f}' for v in l64)}",
        ]

        failed = False
        bad = [r for r in rows + adam if not r["ok"]]
        if bad:
            failed = True
            lines.append(f"\nFAIL: {len(bad)} check(s) out of tolerance. First wrong step: {bad[0]['name']}")
        else:
            lines.append(f"\nPASS: loss, {len(rows) - 1} gradients and {len(adam)} AdamW updates.")

        if args.plant:
            lines += ["", "Planted bugs (PLUMB_PLANT_BUG):", "", "| bug | first failing check | expected | caught |", "|---|---|---|---|"]
            for bug, where in BUGS.items():
                where = where.replace("layers.L", f"layers.{last}")
                bn, bl, bg, _ = plumb_grads(args.bin, model_dir, x, y, tmp, bug)
                brows = [loss_row(bl, l32, l64)] + score(bn, bg, t32, t64)
                first_bad = next((r["name"] for r in brows if not r["ok"]), None)
                caught = first_bad == where
                failed |= not caught
                lines.append(f"| {bug} | {first_bad or 'none (missed)'} | {where} | {'yes' if caught else 'NO'} |")

        print("\n" + "\n".join(lines))
        if args.report:
            Path(args.report).write_text("\n".join(lines) + "\n")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
