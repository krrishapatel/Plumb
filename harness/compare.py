"""Check plumb against PyTorch, one layer at a time.

The same prompt goes through three runs:

  truth    Hugging Face transformers in float64. About a billion times more
           precise than float32, so we treat it as the exact answer.
  torch32  Hugging Face transformers in float32. This is the baseline: it
           shows how much error is normal for float32 on this model.
  plumb    The Rust engine, also float32. It dumps every intermediate tensor.

Each run is captured at 219 checkpoints (9 inside each of the 24 layers,
plus the embedding, the final norm, and the logits). For each checkpoint:

  plumb_err = max |plumb - truth| / max |truth|
  torch_err = max |torch32 - truth| / max |truth|

A checkpoint passes if plumb_err <= RATIO * torch_err. In words: plumb is
about as accurate as PyTorch itself. A real bug (wrong RoPE pairing,
missing bias, off-by-one causal mask) is thousands of times worse.

Two modes, both run every time:

  isolated     Before each layer, the residual stream is replaced with the
               float64 truth. So every layer starts from the right input,
               and any error inside it was made by that layer alone. This
               is the pass/fail test, and it points at the exact step that
               is wrong.
  end to end   A normal forward pass. Errors carry from layer to layer, so
               this shows how far the output drifts overall, and whether
               plumb still picks the same next token as float64.

Why both: in a full run, error made in layer 3 shows up in layer 20 too.
And Qwen has a few huge values in its residual stream (about 1657 at
token 0, dimension 62) that layer 21 cancels down to about 40. Normal
float32 rounding on 1657 becomes large next to 40. End to end, that looks
like layer 21 went wrong even though it did nothing unusual. The isolated
mode separates "this layer is wrong" from "this layer inherited error".

Usage:
  .venv/bin/python harness/compare.py
  .venv/bin/python harness/compare.py --prompt "Some other text" --report reports/m1.md
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach the network

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPT = "The capital of France is Paris, and the capital of Japan is"
DEFAULT_RATIO = 4.0
# float32 machine epsilon is 1.2e-7. Below about 8 of those, both sides are
# at the limit of float32 and the ratio between them is just noise.
ERR_FLOOR = 1e-6


def run_torch(model, ids, layer_inputs=None):
    """Run a Hugging Face model and capture tensors at the names plumb uses.

    If layer_inputs is given, entry i replaces the input to decoder layer i
    and the last entry replaces the input to the final norm.
    """
    got = {}

    def first(out):
        return out[0] if isinstance(out, tuple) else out

    def save(name):
        def hook(_module, _inputs, output):
            got[name] = first(output).detach()[0].double().numpy()

        return hook

    def save_input(name):
        def hook(_module, inputs):
            got[name] = inputs[0].detach()[0].double().numpy()

        return hook

    def replace_input(value):
        tensor = torch.from_numpy(value).to(model.dtype)[None]

        def hook(_module, args, kwargs):
            if args:
                return (tensor,) + tuple(args[1:]), kwargs
            return args, {**kwargs, "hidden_states": tensor}

        return hook

    m = model.model
    handles = [m.embed_tokens.register_forward_hook(save("embed"))]
    for i, layer in enumerate(m.layers):
        p = f"layers.{i}."
        attn = layer.self_attn
        if layer_inputs is not None:
            handles.append(layer.register_forward_pre_hook(replace_input(layer_inputs[i]), with_kwargs=True))
        handles += [
            layer.input_layernorm.register_forward_hook(save(p + "input_norm")),
            attn.q_proj.register_forward_hook(save(p + "q_proj")),
            attn.k_proj.register_forward_hook(save(p + "k_proj")),
            attn.v_proj.register_forward_hook(save(p + "v_proj")),
            # The input to o_proj is the attention output before projection.
            attn.o_proj.register_forward_pre_hook(save_input(p + "attn_context")),
            attn.register_forward_hook(save(p + "attn")),
            layer.post_attention_layernorm.register_forward_hook(save(p + "post_norm")),
            layer.mlp.register_forward_hook(save(p + "mlp")),
            layer.register_forward_hook(save(p + "out")),
        ]
    if layer_inputs is not None:
        handles.append(m.norm.register_forward_pre_hook(replace_input(layer_inputs[-1]), with_kwargs=True))
    handles.append(m.norm.register_forward_hook(save("final_norm")))

    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False)
    got["logits"] = out.logits[0].double().numpy()
    for h in handles:
        h.remove()
    return got


def run_plumb(binary, model_dir, ids, layer_inputs=None, extra=()):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cmd = [binary, "forward", "--model", str(model_dir), "--tokens", ",".join(map(str, ids)), "--dump", str(tmp / "dump"), *extra]
        if layer_inputs is not None:
            (tmp / "inputs").mkdir()
            for i, x in enumerate(layer_inputs):
                np.save(tmp / "inputs" / f"residual.{i}.npy", x.astype(np.float32))
            cmd += ["--layer-inputs", str(tmp / "inputs")]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        names = (tmp / "dump" / "manifest.txt").read_text().split()
        return names, {n: np.load(tmp / "dump" / f"{n}.npy") for n in names}


def rel_err(x, truth):
    return float(np.abs(x.astype(np.float64) - truth).max()) / (float(np.abs(truth).max()) or 1.0)


def score(names, plumb, torch32, truth, ratio):
    rows = []
    for n in names:
        if plumb[n].shape != truth[n].shape:
            sys.exit(f"{n}: plumb shape {plumb[n].shape}, torch shape {truth[n].shape}")
        p, t = rel_err(plumb[n], truth[n]), rel_err(torch32[n], truth[n])
        rows.append({"name": n, "plumb_err": p, "torch_err": t, "ok": p <= max(ratio * t, ERR_FLOOR)})
    return rows


def by_layer(rows):
    groups = {}
    for r in rows:
        key = ".".join(r["name"].split(".")[:2]) if r["name"].startswith("layers.") else r["name"]
        groups.setdefault(key, []).append(r)
    return groups


def ratio_of(r):
    return r["plumb_err"] / max(r["torch_err"], ERR_FLOOR)


def format_report(args, n_tokens, iso, e2e, agree, torch_agree, next_tok):
    out = [
        f"Prompt: `{args.prompt}` ({n_tokens} tokens)",
        "",
        "Errors are relative to a float64 PyTorch run. Each row is one layer, showing its worst checkpoint.",
        f"Isolated: each layer gets the exact float64 input. Passes if plumb's error is at most {args.ratio:g}x PyTorch float32's.",
        "End to end: a normal run, where error carries from layer to layer. Shown for context.",
        "",
        "| checkpoint | worst step (isolated) | plumb error | PyTorch f32 error | ok | end to end: plumb | end to end: PyTorch f32 |",
        "|---|---|---|---|---|---|---|",
    ]
    e2e_groups = by_layer(e2e)
    for key, rs in by_layer(iso).items():
        worst = max(rs, key=ratio_of)
        sub = worst["name"].split(".")[-1] if key.startswith("layers.") else ""
        e2e_worst_plumb = max(r["plumb_err"] for r in e2e_groups[key])
        e2e_worst_torch = max(r["torch_err"] for r in e2e_groups[key])
        out.append(
            f"| {key} | {sub} | {worst['plumb_err']:.1e} | {worst['torch_err']:.1e} "
            f"| {'yes' if all(r['ok'] for r in rs) else 'NO'} | {e2e_worst_plumb:.1e} | {e2e_worst_torch:.1e} |"
        )
    out += [
        "",
        f"End to end, plumb picks the same top-1 next token as float64 at {agree}/{n_tokens} positions "
        f"(PyTorch float32: {torch_agree}/{n_tokens}). Next token after the prompt: `{next_tok}`",
    ]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF repo id (from local cache) or a folder")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--ratio", type=float, default=DEFAULT_RATIO, help="allowed plumb_err / torch_err")
    ap.add_argument("--bin", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--report", help="also write a markdown report (and a .json with every checkpoint) here")
    ap.add_argument("--device", default="cpu", help="cpu or metal")
    ap.add_argument("--weights", default="bf16",
                    help="plumb's weight format. f32 and bf16 are exact copies of the file's weights; "
                         "q8 and q4 are not, so for those the table is a report of quantization error, not a pass/fail test")
    ap.add_argument("--verbose", action="store_true", help="print every isolated checkpoint")
    args = ap.parse_args()

    model_dir = Path(args.model) if Path(args.model).is_dir() else Path(snapshot_download(args.model, local_files_only=True))
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(args.prompt)["input_ids"]
    print(f"prompt: {args.prompt!r}\n{len(ids)} tokens: {ids}")

    hf = lambda dtype: AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager").eval()

    model64 = hf(torch.float64)
    truth = run_torch(model64, ids)
    del model64
    n_layers = sum(1 for k in truth if k.endswith(".out"))
    layer_inputs = [truth["embed"]] + [truth[f"layers.{i}.out"] for i in range(n_layers)]

    model32 = hf(torch.float32)
    torch_e2e = run_torch(model32, ids)
    torch_iso = run_torch(model32, ids, layer_inputs)
    del model32

    extra = ["--device", args.device, "--weights", args.weights]
    names, plumb_e2e = run_plumb(args.bin, model_dir, ids, extra=extra)
    _, plumb_iso = run_plumb(args.bin, model_dir, ids, layer_inputs, extra=extra)
    if set(names) != set(truth):
        sys.exit(f"checkpoint names differ between plumb and torch: {sorted(set(names) ^ set(truth))}")

    iso = score(names, plumb_iso, torch_iso, truth, args.ratio)
    e2e = score(names, plumb_e2e, torch_e2e, truth, args.ratio)

    top_truth = truth["logits"].argmax(-1)
    agree = int((plumb_e2e["logits"].argmax(-1) == top_truth).sum())
    torch_agree = int((torch_e2e["logits"].argmax(-1) == top_truth).sum())
    next_tok = tok.decode([int(plumb_e2e["logits"][-1].argmax())])

    lines = format_report(args, len(ids), iso, e2e, agree, torch_agree, next_tok)
    lines.insert(0, f"plumb device: {args.device}, weights: {args.weights}")
    print("\n" + "\n".join(lines))
    if args.verbose:
        print("\nevery isolated checkpoint:")
        for r in iso:
            print(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['name']:<26} plumb {r['plumb_err']:.2e}  torch {r['torch_err']:.2e}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text("\n".join(lines) + "\n")
        Path(args.report).with_suffix(".json").write_text(
            json.dumps({"prompt": args.prompt, "tokens": ids, "isolated": iso, "end_to_end": e2e}, indent=1)
        )

    failures = [r for r in iso if not r["ok"]]
    if args.weights in ("q8", "q4"):
        print(f"\nREPORT ONLY: {args.weights} weights are rounded on purpose, so the float32 bar does not apply.")
        return
    if failures:
        f = failures[0]
        print(f"\nFAIL: {len(failures)} checkpoint(s) out of tolerance. First one: {f['name']} "
              f"(plumb error {f['plumb_err']:.2e}, PyTorch float32 error {f['torch_err']:.2e})")
        sys.exit(1)
    if agree < torch_agree:
        print("\nFAIL: plumb's top-1 token disagrees with float64 more often than PyTorch float32 does")
        sys.exit(1)
    worst = max(iso, key=ratio_of)
    print(f"\nPASS: all {len(iso)} checkpoints. Worst is {worst['name']}, where plumb's error is "
          f"{ratio_of(worst):.1f}x PyTorch float32's.")


if __name__ == "__main__":
    main()
