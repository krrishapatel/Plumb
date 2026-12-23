"""Write tests/fixtures/tokenizer.json (Qwen2.5) and tokenizer-smollm2.json:
strings plus the ids Hugging Face gives them.

The Rust test tests/tokenizer.rs must reproduce every one exactly.
Rerun this only if the strings below change.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from tokenizers import Tokenizer

from models import QWEN, SMOLLM2, model_dir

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
    "7 up, 24/7, 3  4   5\n6 ½ ² ٣ x9y",
    "Mixed CASE wORDS and camelCaseIdentifiers_with_underscores",
]


MODELS = {
    "tokenizer.json": QWEN,
    "tokenizer-smollm2.json": SMOLLM2,
}


def main():
    # Longer real text: this repo's own README and source code.
    texts = CASES + [(ROOT / p).read_text() for p in ["README.md", "src/ops.rs", "harness/compare.py"]]
    for name, repo in MODELS.items():
        # Straight from the model's tokenizer.json. transformers 5 rebuilds
        # SmolLM2's tokenizer as a GPT-2 one, which loses its digit splitting.
        tok = Tokenizer.from_file(str(model_dir(repo) / "tokenizer.json"))
        out = []
        for text in texts:
            ids = tok.encode(text).ids
            out.append({"text": text, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)})
        path = ROOT / "tests" / "fixtures" / name
        path.write_text("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in out) + "\n]\n")
        print(f"wrote {len(out)} cases, {sum(len(c['ids']) for c in out)} tokens, to {path}")


if __name__ == "__main__":
    main()
