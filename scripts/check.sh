#!/usr/bin/env bash
# Run every check: Rust unit tests, the end-to-end Rust test, and the
# PyTorch comparison on three different prompts. Reports go to reports/.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo test --release
cargo build --release

py=.venv/bin/python
$py harness/compare.py --report reports/m1-capital.md \
    --prompt "The capital of France is Paris, and the capital of Japan is"
$py harness/compare.py --report reports/m1-code.md \
    --prompt $'def fibonacci(n):\n    if n < 2:\n        return n\n    return'
$py harness/compare.py --report reports/m1-story.md \
    --prompt "Once upon a time, in a small village at the edge of a large forest, there lived an old woman who kept bees. Every morning she walked out to the hives, spoke to them softly, and told them the news of the village. The other villagers thought she was strange, but"

echo
echo "all checks passed"
