"""Write tests/fixtures/tokenizer.json: strings plus the ids Hugging Face gives them.

The Rust test tests/tokenizer.rs must reproduce every one exactly.
Rerun this only if the strings below change.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    "",
    "Hello, world!",
    "The capital of France is Paris, and the capital of Japan is",
    "  leading spaces and trailing spaces   ",
    "tabs\tand\nnewlines\r\nand\n\n\nblank lines",
    "I'm sure they'll say it's what we'd've done. DON'T SHOUT, I'LL hear.",
    "Numbers: 1234567890, 3.14159, -42, 1e-6, 0x1F",
    "café naïve résumé coöperate",
    "café (decomposed accent, NFC should compose it)",
    "日本語のテキストも大丈夫ですか？",
    "中文分词测试：你好，世界！",
    "Ελληνικά, русский, العربية, עברית, हिन्दी",
    "emoji 😀👍🏽 family 👨‍👩‍👧‍👦 flags 🇫🇷🇯🇵",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "text<|endoftext|>more text<|im_end|>",
    "https://github.com/krrishapatel/plumb?tab=readme#roadmap",
    "!!!??? ... --- *** ''' \"\"\" ```",
    "a" * 300,
    " " * 50 + "x",
    " non-breaking thin​zero-width",
    "Mixed CASE wORDS and camelCaseIdentifiers_with_underscores",
]


def main():
    model_dir = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    # Longer real text: this repo's own README and source code.
    texts = CASES + [(ROOT / p).read_text() for p in ["README.md", "src/ops.rs", "harness/compare.py"]]
    out = [{"text": t, "ids": tok(t)["input_ids"], "decoded": tok.decode(tok(t)["input_ids"])} for t in texts]
    path = ROOT / "tests" / "fixtures" / "tokenizer.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(f"wrote {len(out)} cases, {sum(len(c['ids']) for c in out)} tokens, to {path}")


if __name__ == "__main__":
    main()
