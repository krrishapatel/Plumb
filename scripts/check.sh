#!/usr/bin/env bash
# Run every check. Reports go to reports/.
#   1. Rust tests (unit tests, tokenizer vs Hugging Face, KV cache, batching,
#      the server, GPU vs CPU).
#   2. Layer-by-layer comparison against PyTorch, CPU and Metal: three prompts on
#      Qwen2.5-0.5B, one on SmolLM2-135M.
#   3. Greedy generation compared token for token with Hugging Face, CPU and Metal.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo test --release
cargo build --release

py=.venv/bin/python
smol=HuggingFaceTB/SmolLM2-135M-Instruct
capital="The capital of France is Paris, and the capital of Japan is"
code=$'def fibonacci(n):\n    if n < 2:\n        return n\n    return'
story="Once upon a time, in a small village at the edge of a large forest, there lived an old woman who kept bees. Every morning she walked out to the hives, spoke to them softly, and told them the news of the village. The other villagers thought she was strange, but"

for device in cpu metal; do
    $py harness/compare.py --device $device --report reports/layers-$device-capital.md --prompt "$capital"
    $py harness/compare.py --device $device --report reports/layers-$device-code.md --prompt "$code"
    $py harness/compare.py --device $device --report reports/layers-$device-story.md --prompt "$story"
    $py harness/check_generate.py --device $device
    $py harness/compare.py --device $device --model $smol --report reports/layers-$device-smollm2.md --prompt "$capital"
    $py harness/check_generate.py --device $device --model $smol
done

echo
echo "all checks passed"
