"""Check that plumb generates the same text as Hugging Face.

For each prompt, both sides apply the chat template, then generate greedily
(always the top token) for up to N tokens. The token ids must match.

This runs twice: with no repetition penalty, and with Qwen's default of
1.1. Note that Hugging Face reads the penalty from the model's
generation_config.json and applies it even when do_sample=False, so a
"plain greedy" comparison has to turn it off explicitly.

Also checks that plumb's chat-template ids equal Hugging Face's
apply_chat_template, so the tokenizer and template are tested together.

Greedy decoding can legitimately split when two tokens are almost tied: a
1e-6 difference in logits picks a different winner, and the texts then go
their own way. So if the sequences differ, this script measures the gap
between the top two tokens at the split point, in float64. A real bug
shows up as a split where the winner was clear.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import QWEN, model_dir

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Write a Python function that checks if a string is a palindrome.",
    "What is the capital of Australia? Answer in one word.",
    "List three prime numbers greater than 100.",
    "Translate 'good morning, how are you?' into French and Japanese.",
]
# Openings for a model trained on children's stories (--stories), which has no
# chat format: the prompt is plain text and the model carries on the story.
STORY_PROMPTS = [
    "Once upon a time, there was a little girl named",
    "Tom and his dog went to the park. They",
    "The sun was hot, so Lily wanted to",
    "One day, a big bear found a",
    "Sam had a red ball. He",
]
# A split is "near-tie" if the top two float64 logits differ by less than this.
NEAR_TIE = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QWEN, help="HF repo id (from local cache) or a folder")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--bin", default=str(ROOT / "target" / "release" / "plumb"))
    ap.add_argument("--weights", default="bf16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stories", action="store_true", help="plain-text story prompts, no chat template")
    args = ap.parse_args()

    folder = model_dir(args.model)
    tok = AutoTokenizer.from_pretrained(folder)
    hf = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()
    hf64 = None
    stop = [i for i in tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]) if i is not None]
    prompts = STORY_PROMPTS if args.stories else PROMPTS

    failed = False
    for penalty, prompt in [(p, q) for p in (1.0, 1.1) for q in prompts]:
        cmd = [args.bin, "generate", "--model", str(folder), "--prompt", prompt, "--temperature", "0",
               "--max-tokens", str(args.max_tokens), "--weights", args.weights, "--json",
               "--repetition-penalty", str(penalty), "--device", args.device] + (["--raw"] if args.stories else [])
        ours = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

        if args.stories:
            want_prompt = tok(prompt)["input_ids"]
        else:
            msgs = [{"role": "user", "content": prompt}]
            want_prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
        if ours["prompt_ids"] != list(want_prompt):
            print(f"FAIL prompt ids differ for {prompt!r}")
            failed = True
            continue

        with torch.no_grad():
            out = hf.generate(torch.tensor([want_prompt]), max_new_tokens=args.max_tokens, do_sample=False,
                              repetition_penalty=penalty, top_k=None, top_p=None, temperature=None,
                              eos_token_id=stop, pad_token_id=stop[-1])
        theirs = out[0, len(want_prompt):].tolist()
        mine = ours["generated_ids"]

        split = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), None)
        if split is None and len(mine) == len(theirs):
            print(f"ok    penalty {penalty}  {len(mine):>3} tokens identical   {prompt!r}")
            print(f"      -> {tok.decode(mine, skip_special_tokens=True)[:100]!r}")
            continue
        if split is None:
            split = min(len(mine), len(theirs))

        if hf64 is None:
            hf64 = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float64, attn_implementation="eager").eval()
        with torch.no_grad():
            logits = hf64(torch.tensor([want_prompt + theirs[:split]])).logits[0, -1]
        history = set(want_prompt + theirs[:split]) if penalty != 1.0 else set()
        for i in history:
            logits[i] = logits[i] / penalty if logits[i] > 0 else logits[i] * penalty
        top2 = torch.topk(logits, 2)
        gap = float(top2.values[0] - top2.values[1])
        verdict = "near-tie" if gap < NEAR_TIE else "REAL SPLIT"
        print(f"{'ok' if gap < NEAR_TIE else 'FAIL':<5} penalty {penalty}  split at token {split} ({verdict}, float64 top-2 gap {gap:.2e})  {prompt!r}")
        failed |= gap >= NEAR_TIE

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
