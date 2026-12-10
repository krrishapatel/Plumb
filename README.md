# plumb

A small LLM inference engine written from scratch in Rust, checked against PyTorch at every layer.

It runs [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on the CPU. No ML framework is used for the math. Weight loading, matmul, RMSNorm, RoPE, attention, and the MLP are all in `src/`, in about 1,000 lines counting comments and unit tests.

The name comes from a plumb line, the weighted string builders use to check that a wall is truly vertical. The main idea of this project is checking: every one of the 219 intermediate tensors in a forward pass is compared against PyTorch, with a tolerance that is measured instead of guessed.

**Status:** milestone 1 of 5 is done. One forward pass on CPU matches PyTorch layer by layer. See the [roadmap](#roadmap).

## Why "it gives the right answer" is not enough

Given the prompt "The capital of France is Paris, and the capital of Japan is", plumb predicts " Tokyo". That feels like proof. It isn't.

To test this, I planted four bugs in the engine, one at a time:

| planted bug | still predicts " Tokyo"? | harness result |
|---|---|---|
| RoPE rotates neighbor pairs (0,1), (2,3) instead of halves (0,32), (1,33) | no | fails at `layers.0.attn_context` |
| attention loop is off by one and reads one token ahead | **yes** | fails at `layers.0.attn_context` |
| forgot the bias on the query projection | no | fails at `layers.0.q_proj` |
| RMSNorm epsilon is 1e-5 instead of the model's 1e-6 | **yes** | fails at `layers.0.input_norm` |

Two of the four bugs still produce the right next token, and the eps bug gets every position right (13 out of 13). A test that only checks output text would pass both. The harness catches all four, and it names the exact step where the bug lives, because it checks every step in order.

## How the harness works

`harness/compare.py` runs the same tokens three ways:

- **truth:** Hugging Face transformers in float64. This is far more precise than float32, so it stands in for the exact answer.
- **PyTorch float32:** the same model in float32. This shows how much error is normal for float32 on this model.
- **plumb:** float32, dumping every intermediate tensor as a `.npy` file.

Hooks on the PyTorch modules capture the same 219 checkpoints plumb dumps: the embedding, then nine points inside each of the 24 layers (input norm, q/k/v projections, attention output before and after its projection, post-attention norm, MLP output, and the layer output), then the final norm and the logits.

For each checkpoint, the error is `max |x - truth| / max |truth|`. A checkpoint passes if plumb's error is at most 4 times PyTorch float32's error at the same checkpoint. Put simply, plumb has to be about as accurate as PyTorch itself. Real bugs are not close: the planted bugs above have errors around 1e-2 to 1, against a normal 1e-6.

It runs in two modes.

**Isolated.** Before each layer, the residual stream is replaced with the float64 truth (in both plumb and PyTorch). Every layer starts from the right input, so any error inside it was made by that layer. This is the pass or fail test.

**End to end.** A normal forward pass, where error carries from layer to layer. This shows overall drift and whether plumb picks the same next token as float64.

I started with only end to end and a fixed tolerance. It broke on a longer prompt, which is how I found the next part.

### What the harness found

**Huge activations in Qwen.** On a 59-token prompt, plumb's end-to-end error jumped 26x at layer 21. The attention and MLP outputs in that layer were fine. The jump was at the residual add. At token 0, dimension 62, the residual stream holds about 1657. Layer 21's MLP outputs about -1617 at the same spot, and the sum is about 40. Both plumb and PyTorch carry about 0.004 of normal rounding error on each of those big numbers. Next to 40, that is a large relative error. PyTorch's two errors happened to cancel; plumb's did not. This pattern (a few huge values in the residual stream that later layers cancel) is a known behavior of LLMs, often called massive activations. It is why the isolated mode exists: it separates "this layer is wrong" from "this layer inherited error from earlier".

**A real precision problem in my RMSNorm.** Once the isolated mode was in place, it showed my RMSNorm was up to 14x less accurate than PyTorch's. I was adding up 896 squares in one float32 running sum. When one square is 2.7 million, the small squares added after it lose their low bits. Summing in float64 fixed it. llama.cpp does the same thing in its RMSNorm.

### Current results

Three prompts: a fact (13 tokens), code (17 tokens), and a story (59 tokens). Run `./scripts/check.sh` to reproduce. Full tables are in [`reports/`](reports/).

| prompt | isolated checkpoints passing | plumb error at or below PyTorch's | largest plumb error (isolated) | same next token as float64 (end to end) |
|---|---|---|---|---|
| fact | 219 / 219 | 192 / 218 | 1.3e-5 | 13 / 13 |
| code | 219 / 219 | 192 / 218 | 8.6e-6 | 17 / 17 |
| story | 219 / 219 | 191 / 218 | 1.1e-5 | 59 / 59 |

(The embedding is exact on both sides, so it is left out of the middle column.)

Where plumb's error is above PyTorch's, it is almost always a norm output, and the difference is about one float32 rounding step (plumb's error there is never above 5e-7). For those cases the harness has a floor: errors under 1e-6 pass, since that is within about 8 float32 rounding steps and the ratio between two numbers that small is mostly noise.

## How one forward pass works

```
tokens -> embedding lookup                          [n, 896]
for each of 24 layers:
    h = RMSNorm(x)
    q, k, v = linear projections of h               (Qwen adds a bias here)
    rotate q and k by position (RoPE)
    a = causal attention over q, k, v               (14 query heads share 2 key/value heads)
    x = x + output projection of a
    h = RMSNorm(x)
    x = x + down( silu(gate(h)) * up(h) )           (gated MLP)
logits = RMSNorm(x) @ embedding table transposed    [n, 151936]
```

`x` is the residual stream. Each attention block and MLP reads it and adds something back. [`docs/walkthrough.md`](docs/walkthrough.md) goes through each piece in plain words.

## Running it

You need Rust, Python 3.12, and the model weights (about 1 GB, bf16 safetensors).

```bash
# Python side, for the harness
uv venv .venv -p 3.12
VIRTUAL_ENV=.venv uv pip install -r harness/requirements.txt

# get the model into the Hugging Face cache
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"

# run every check: unit tests, an end-to-end Rust test, and the harness on three prompts
./scripts/check.sh

# or run the engine directly on token ids
cargo run --release -- forward --model ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<hash> \
    --tokens 785,6722,315,9625,374,12095,11,323,279,6722,315,6323,374
```

There is no tokenizer yet (that is milestone 2), so the engine takes token ids. The harness uses the Hugging Face tokenizer to get them.

## Layout

```
src/safetensors.rs   reads the weights file (memory-mapped), converts bf16/f16 to f32
src/config.rs        model shape from config.json
src/ops.rs           the math: linear (matmul), RMSNorm, RoPE, softmax, attention, SiLU
src/model.rs         the Qwen2 model, built from ops.rs
src/npy.rs           reads and writes .npy files for the harness
src/main.rs          command line
tests/qwen.rs        end-to-end test on the real weights
harness/compare.py   layer-by-layer comparison against PyTorch
scripts/check.sh     runs everything
reports/             harness output for three prompts
```

## Roadmap

**1. One forward pass on CPU, matching PyTorch layer by layer.** Done.

**2. Tokenizer, sampling, text generation.** Byte-level BPE read from `tokenizer.json` (vocab, merge rules, the pre-tokenizer split pattern, special tokens), plus the chat template. Sampling with greedy, temperature, top-k, and top-p, using a seeded random generator. Tests: encoding and decoding match the Hugging Face tokenizer exactly on a set of tricky strings (Unicode, emoji, code, long whitespace), and greedy generation matches `model.generate` token for token.

**3. KV cache and benchmarks.** Keep each layer's keys and values so each new token costs one row of work instead of redoing the whole prompt. The harness gets a new check: logits from cached decoding must match a full recompute. Then measure prefill speed and decode speed (tokens per second) and peak memory, and keep weights in bf16 in memory to halve the 2 GB they take as f32. Compare against PyTorch on CPU and llama.cpp on CPU.

**4. int8 and int4 quantization.** int8 with one scale per output row, and int4 in groups of 32 weights with a scale per group (like llama.cpp's Q4_0). Weights are unpacked inside the matmul. Measure accuracy with perplexity on a fixed text sample and with the harness, where quantized error is compared against an error budget instead of the float32 baseline. Report size, speed, and accuracy side by side.

**5. Metal GPU kernels.** Compute shaders for matmul (tiled), quantized matrix-vector products, RMSNorm, RoPE, and attention (with the running-softmax trick from FlashAttention so the full score matrix is never stored). The harness runs on the GPU path too. Benchmark against llama.cpp's Metal backend and MLX on the same model, quantization, and prompt lengths.

## Limits right now

- CPU only, float32 only. Weights take about 2 GB in memory after widening from bf16.
- No KV cache, so it only does one forward pass over a prompt. A 13-token prompt takes about 0.2 to 0.7 seconds on an M4.
- Only Qwen2 models. Llama 3.2 needs a small change (no q/k/v bias, different RoPE scaling).
- The matmul is a straightforward threaded dot-product loop. No tiling or cache blocking yet.
