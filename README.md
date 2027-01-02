# plumb

**An AI engine built from scratch.**

[![CI](https://github.com/krrishapatel/Plumb/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/Plumb/actions/workflows/ci.yml)

An LLM inference engine written from scratch in Rust, checked against PyTorch at every layer.

It runs [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (a Llama-style model) on the CPU or on an Apple GPU with Metal, from the command line or as a server that answers many people at once. No ML framework is used: the tokenizer, sampling, KV cache, batching, int8/int4 quantization, HTTP server, and every kernel are in `src/`, in about 6,300 lines of Rust and Metal counting comments and unit tests. It can also train a small Llama-style model from scratch on the CPU (`src/train/`, another 1,900 lines), with every gradient checked against PyTorch.

The name comes from a plumb line, the weighted string builders use to check that a wall is truly vertical. The main idea of this project is checking: every one of the 219 intermediate tensors in a Qwen forward pass is compared against PyTorch, with a tolerance that is measured instead of guessed.

```
$ plumb generate --model <dir> --device metal --temperature 0 --prompt "What is the capital of Australia?"
The capital of Australia is Canberra.
```

**Status:** all eight milestones are done. See the [roadmap](#roadmap) for what each one covers and [results](#results) for the numbers.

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

**Precision in RMSNorm.** The isolated mode also shows why RMSNorm needs care. It adds up 896 squares, and when one square is 2.7 million, the small squares added after it lose their low bits in float32. With the whole step in float32, the harness flags `layers.5.post_norm` at 14 times PyTorch's error on its default prompt. plumb sums the squares in float64, as llama.cpp does.

### Current results

Three prompts: a fact (13 tokens), code (17 tokens), and a story (59 tokens), on both backends. Run `./scripts/check.sh` to reproduce. Full tables are in [`reports/`](reports/).

| backend | prompt | isolated checkpoints passing | plumb error at or below PyTorch's | largest plumb error (isolated) | same next token as float64 (end to end) |
|---|---|---|---|---|---|
| CPU | fact | 219 / 219 | 191 / 218 | 6.5e-6 | 13 / 13 |
| CPU | code | 219 / 219 | 188 / 218 | 1.4e-5 | 17 / 17 |
| CPU | story | 219 / 219 | 189 / 218 | 1.9e-5 | 59 / 59 |
| Metal | fact | 219 / 219 | 193 / 218 | 9.6e-6 | 13 / 13 |
| Metal | code | 219 / 219 | 171 / 218 | 4.1e-5 | 17 / 17 |
| Metal | story | 219 / 219 | 169 / 218 | 3.0e-5 | 59 / 59 |

SmolLM2 goes through the same harness on the fact prompt: 273 of 273 checkpoints pass on both backends (nine in each of its 30 layers, plus three), with the same next token as float64 at 13 of 13 positions.

(The embedding is exact on both sides, so it is left out of the middle column.)

Where plumb's error is above PyTorch's on the CPU, it is almost always a norm output, where the difference is about one float32 rounding step. The few others are MLP and projection outputs, at up to 1.7 times PyTorch's error and never above 2.3e-6. For the smallest errors the harness has a floor: errors under 1e-6 pass, since that is within about 8 float32 rounding steps and the ratio between two numbers that small is mostly noise.

On Metal, prompts of 16 tokens or more use the tiled matrix-unit kernel, and prompts of 9 or more use the block attention kernel, which both add in blocks of 8 and so in a different order. The error is up to 1.7 times PyTorch's at some checkpoints, inside the 4x bar.

The harness also covers generation. `harness/check_generate.py` runs greedy decoding on 5 prompts in plumb and in Hugging Face `model.generate()` and requires the same tokens. It passes for both models on both backends, with the repetition penalty at 1.0 and at 1.1 (see the [walkthrough](docs/walkthrough.md#6-generating-text-srcsamplerrs-srcgeneraters) for why both).

## How one forward pass works

```
tokens -> embedding lookup                          [n, 896]
for each of 24 layers:
    h = RMSNorm(x)
    q, k, v = linear projections of h               (Qwen adds a bias here, Llama has none)
    rotate q and k by position (RoPE)
    a = causal attention over q, k, v               (14 query heads share 2 key/value heads)
    x = x + output projection of a
    h = RMSNorm(x)
    x = x + down( silu(gate(h)) * up(h) )           (gated MLP)
logits = RMSNorm(x) @ embedding table transposed    [n, 151936]
```

`x` is the residual stream. Each attention block and MLP reads it and adds something back. [`docs/walkthrough.md`](docs/walkthrough.md) goes through each piece in plain words.

## Running it

You need Rust, Python 3.12, and the model weights (about 1 GB, bf16 safetensors). The GPU backend needs a Mac with Apple silicon.

```bash
# Python side, for the harness
uv venv .venv -p 3.12
VIRTUAL_ENV=.venv uv pip install -r harness/requirements.txt

# get the model into the Hugging Face cache
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
# optional second model (270 MB); point M at its folder to use it
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct', allow_patterns=['*.json', 'model.safetensors'])"
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*)

# chat with it (--device cpu or metal, --weights bf16, q8 or q4)
cargo run --release -- generate --model $M --device metal --weights q4 --prompt "Explain a KV cache in one sentence."

# speculative decoding by prompt lookup (greedy only; helps when the output repeats the input)
cargo run --release -- generate --model $M --device metal --weights q4 --temperature 0 --lookup 3 --prompt "Add type hints to: def add(a, b): return a + b"

# answer chat requests over HTTP, up to 8 at a time
cargo run --release -- serve --model $M --device metal --weights q4 --port 8080 --slots 8
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi!"}], "stream": true}'

# run every check: Rust tests, the layer-by-layer harness on both backends, generation vs Hugging Face
./scripts/check.sh

# accuracy of a quantized format on WikiText-2
.venv/bin/python harness/make_eval_tokens.py
cargo run --release -- eval --model $M --tokens-file data/wikitext2.txt --weights q4 --device metal

# speed against PyTorch and MLX
.venv/bin/python harness/bench.py --report reports/bench.md

# server speed as more people use it
.venv/bin/python harness/bench_serve.py

# train a tiny story model (needs the TinyStoriesV2 text files in data/)
cargo run --release -- tokenizer-train --text data/TinyStoriesV2-GPT4-train.txt --vocab 4096 --out data/tokenizer.json --max-bytes 20000000
cargo run --release -- train --out data/run --tokenizer data/tokenizer.json \
    --train data/TinyStoriesV2-GPT4-train.txt --train-bytes 200000000 --val data/TinyStoriesV2-GPT4-valid.txt \
    --hidden 192 --layers 6 --heads 6 --kv-heads 2 --inter 512 --steps 4000 --warmup 150 --lr 2e-3 --min-lr 2e-4
cargo run --release -- generate --model data/run --prompt "Once upon a time, there was a little girl named"

# check every gradient against PyTorch, then plant six bugs and check each is caught
.venv/bin/python harness/check_grads.py --plant
```

`train` saves a checkpoint every 250 steps and picks up from the last one if it is run again with the same `--out`.

Sampling defaults follow Qwen's `generation_config.json`: temperature 0.7, top-k 20, top-p 0.8, repetition penalty 1.1. `--temperature 0` is greedy.

## Layout

```
src/safetensors.rs   reads the weights file (memory-mapped)
src/config.rs        model shape from config.json
src/weights.rs       one weight matrix in f32, bf16, int8 or int4, and the quantizers
src/ops.rs           CPU math: linear (matmul), RMSNorm, RoPE, softmax, attention, SiLU
src/simd.rs          several dot products side by side with NEON
src/sme.rs           matmul on the M4's matrix unit (SME2), in assembly
src/model.rs         the model on the CPU, with the KV cache
src/metal.rs         the same model on the GPU: buffers, kernel launches, debug taps
src/kernels.metal    GPU kernels: three matmul paths, RMSNorm, RoPE, attention, and small ones
src/tokenizer.rs     byte-level BPE, read from tokenizer.json
src/sampler.rs       repetition penalty, temperature, top-k, top-p
src/generate.rs      chat template and the generation loop
src/batch.rs         many conversations sharing each pass
src/serve.rs         the HTTP server
src/npy.rs           reads and writes .npy files for the harness
src/main.rs          command line: generate, serve, forward, perplexity, eval, and the training commands
src/train/model.rs   training forward and backward pass for every layer
src/train/optim.rs   AdamW, gradient clipping, learning rate schedule
src/train/bpe.rs     learns a byte-level BPE tokenizer
src/train/data.rs    tokenizes the text once, then samples random windows
src/train/checkpoint.rs   saves weights, config and optimizer state for resuming
tests/               end to end on the real weights: logits, tokenizer, KV cache, batching, server, GPU vs CPU
harness/compare.py   layer-by-layer comparison against PyTorch float64
harness/check_generate.py   greedy generation vs Hugging Face
harness/check_grads.py   every gradient and AdamW step vs PyTorch float64
harness/plot_training.py   loss curve from a training log
harness/bench.py     speed and memory vs PyTorch and MLX
harness/ab_metal.py  old and new builds on Metal, taking turns
harness/bench_serve.py   server speed by number of users
harness/mlx_eval.py  MLX perplexity and speed on the same model
scripts/check.sh     runs every check
reports/             harness and benchmark output
docs/walkthrough.md  every piece explained in plain words
```

## Roadmap

**1. One forward pass on CPU, matching PyTorch layer by layer.** Done. The harness above.

**2. Tokenizer, sampling, text generation.** Done. Byte-level BPE read from `tokenizer.json`, matching the Hugging Face tokenizer on over 15,000 tokens of tricky text per model (emoji, Chinese, code, long whitespace, special tokens). Greedy, temperature, top-k, top-p and repetition penalty with a seeded random generator. Greedy output matches `model.generate()` token for token.

**3. KV cache and benchmarks.** Done. Each layer keeps its keys and values, so a new token only processes itself. A test checks cached logits against a full recompute. Weights stay in bf16 in memory, which halves them to 1 GB. Speed and memory are in the table below.

**4. int8 and int4 quantization.** Done. int8 with one scale per row, int4 in groups of 32 with one scale per group (llama.cpp's Q4_0 layout). The int4 quantizer searches for the scale with the least error in each group. Accuracy is measured with perplexity, KL divergence and top-1 agreement against f32 on WikiText-2.

**5. Metal GPU kernels.** Done. A matrix-vector kernel for decode, a tiled kernel using the GPU's 8x8 matrix instructions for prefill, and FlashAttention-style attention with an online softmax, which for prompts also runs on the matrix instructions. The same layer-by-layer harness runs on the GPU. Compared against MLX on the same model and prompt.

**6. A server with continuous batching.** Done. Conversations of different lengths share each GPU pass, and they join and leave between passes. [Results](#serving-many-people-at-once) are below.

**7. A second model family.** Done. SmolLM2 is a Llama-style model: no biases on its projections, 30 layers, 9 heads sharing 3 key/value heads, and a tokenizer that splits text another way. It passes the same harness.

**8. Training a tiny model from scratch.** Done. Backward passes for every layer, cross-entropy, AdamW, a warmup and cosine learning rate schedule, a BPE tokenizer trainer and resumable checkpoints, all in Rust. A 3.15M-parameter model trained on TinyStories runs in plumb like any other model. [Results](#training-a-tiny-model) are below.

## Results

### Accuracy of quantized weights

The whole WikiText-2 test split (298,938 tokens with Qwen's tokenizer), in windows of 512, run on Metal with `plumb eval`. Perplexity is how surprised the model is by the real next token, lower is better. KL and top-1 compare each format's next-token distribution to the f32 model's at every position. The ranges are 95% ranges, treating each window as one sample (tokens inside a window share context, so they are not independent). The ratio to f32 is paired by window, so it is much tighter than the perplexity range itself. Every number is in [`reports/eval-wikitext2-full.json`](reports/eval-wikitext2-full.json).

| weights | size | perplexity | perplexity / f32's | mean KL vs f32 | top-1 same as f32 |
|---|---|---|---|---|---|
| f32 | 1,976 MB | 18.53 (18.00 to 19.09) | 1 | 0 | 100% |
| bf16 | 988 MB | 18.53 | 1 | 0 | 100% |
| int8 | 632 MB | 18.50 | 0.998 to 0.999 | 0.0035 | 97.1% |
| int4 | 496 MB | 21.59 | 1.161 to 1.168 | 0.165 | 79.3% |
| int8, embedding quantized too | 496 MB | 18.51 | 0.999 to 0.999 | 0.0039 | 96.7% |
| int4, embedding quantized too | 309 MB | 22.34 | 1.201 to 1.209 | 0.208 | 75.2% |

bf16 is exact because the file is stored in bf16. int8's perplexity is 0.2% *lower* than f32's, and the paired range leaves out 1, so on this text the rounding happens to help a little. It still changes the distribution: KL is above zero and the top token differs at 2.9% of positions.

The embedding table is also the output layer here, so every logit depends on it. By default it stays bf16 in every format (llama.cpp's default too). `--quantize-embedding` stores it in the chosen format as well, which MLX does by default. For int8 that costs almost nothing in accuracy; for int4 it raises perplexity by another 3.5% (21.59 to 22.34). Its effect on speed is in [faster prompt reading on Metal](#faster-prompt-reading-on-metal).

An earlier version of this table used only the first 4,088 tokens, with no ranges: f32 19.61, int8 19.51, int4 22.49. On those tokens the simple int4 scale (max / 7, no search) gave 23.24 against the searched scale's 22.49, at the same size.

The same text in MLX (`harness/mlx_eval.py`), which stores an offset per group as well as a scale:

| MLX weights | perplexity |
|---|---|
| bf16 | 18.55 |
| int8, groups of 32, bf16 embedding | 18.55 |
| int4, groups of 32, bf16 embedding | 21.01 |
| int4, groups of 32, embedding quantized too | 21.91 |
| int4, groups of 64, embedding quantized too (MLX's default) | 22.68 |

At matched settings plumb's int4 is 0.6 perplexity worse than MLX's (21.59 against 21.01 with a bf16 embedding, 22.34 against 21.91 with it quantized), which fits MLX storing an offset per group and plumb not. Both of plumb's int4 settings are better than MLX's default. MLX's bf16 run also keeps its activations in bf16, where plumb's are float32, which may explain why it is 0.02 above plumb's.

### Speed and memory

Machine: Apple M4, macOS 26.6.2. Workload: 512-token prompt, 128 generated tokens, greedy. Median of 5 runs. The engines take turns for 5 rounds, and each run first waits up to 40 seconds for the CPU to be at least 80% idle. Prefill is processing the prompt. Decode is generating one token at a time with the KV cache. PyTorch and MLX get a warm-up pass first; plumb is timed on its first pass.

On the CPU (2026-12-30, [`reports/bench-2026-12-30.json`](reports/bench-2026-12-30.json)):

| engine | weights | prefill (tok/s) | decode (tok/s) | peak memory (MB) |
|---|---|---|---|---|
| plumb | bf16 | 597 | 26.7 | 1937 |
| plumb | int8 | 524 | 34.0 | 1361 |
| plumb | int4 | 526 | 30.7 | 1256 |
| PyTorch | f32 | 964 | 21.1 | 2312 |
| PyTorch | bf16 | 65 | 26.2 | 1364 |

Single runs moved a lot in that session: plumb's bf16 prefill ranged from 415 to 733 tok/s.

On the GPU (2027-01-02, with the faster prompt kernels below, on a quiet machine, [`reports/bench-metal-2027-01-02.json`](reports/bench-metal-2027-01-02.json)):

| engine | weights | prefill (tok/s) | decode (tok/s) | peak memory (MB) |
|---|---|---|---|---|
| plumb | bf16 | 2047 | 81.4 | 1985 |
| plumb | int8 | 2368 | 116.7 | 1650 |
| plumb | int4 | 2315 | 134.3 | 1540 |
| plumb | int4, embedding quantized too | 2248 | 175.6 | 1463 |
| MLX | bf16 | 3377 | 88.7 | 1345 |
| MLX | int8 (bf16 embedding) | 3295 | 127.2 | 1245 |
| MLX | int4 (bf16 embedding) | 3442 | 161.0 | 1358 |
| MLX | int4 (MLX default, group 64) | 3471 | 256.1 | 1374 |

What the tables show:

- **On the GPU, MLX reads prompts 1.4 to 1.7 times faster than plumb** at matched settings. Against the old build's medians from the same night (below), it was 2.5 to 3.2 times. MLX's activations are bf16, where plumb's are float32.
- **MLX also decodes faster on a quiet machine:** 9% in bf16 and int8, 20% in int4. An earlier session, with other work running, had the two level. MLX's default int4, which also quantizes the embedding and uses groups of 64, is faster again at 256 tok/s against plumb's 176 with its embedding quantized.
- **Smaller weights speed up decode, as expected.** On Metal, int8 is 1.4 times and int4 1.6 times faster than bf16 at decode, and int4 is 2.2 times faster with the embedding quantized too.
- **On the CPU,** plumb's int8 is the fastest at decode, at 34 tok/s against 26 for PyTorch's faster setting. In bf16 the two are level. PyTorch in f32 reads prompts 1.6 to 1.8 times faster than plumb.
- **Memory is measured differently per engine.** plumb and PyTorch report the peak memory of the whole process. MLX reports its own peak GPU allocation. plumb's Metal runs also count the weights twice, once as loaded from the file and once in GPU buffers, because the CPU copy is kept around.

The workload is fixed by `harness/bench.py` (`--metal` runs only the GPU rows). Each engine runs in its own process, one at a time.

### Against llama.cpp

llama.cpp (build 12977) on the same model, converted to GGUF with its own script and quantized with `llama-quantize`. Measured with `llama-bench`: prefill on a 512-token prompt, decode as 128 tokens generated after 512 tokens of context, 4 CPU threads. plumb and llama.cpp took turns for 5 rounds in a separate session from the tables above, before the faster Metal prompt kernels below, so plumb's Metal prefill here is the old one. Medians, in tokens per second. Raw output is in [`reports/llama-cpp-bench.jsonl`](reports/llama-cpp-bench.jsonl).

| device | weights | llama.cpp prefill | plumb prefill | llama.cpp decode | plumb decode |
|---|---|---|---|---|---|
| Metal | bf16 | 1,021 | 643 | 48.1 | 50.5 |
| Metal | int8 (Q8_0), bf16 embedding | 1,088 | 645 | 62.3 | 73.9 |
| Metal | int4 (Q4_0), bf16 embedding | 1,107 | 950 | 90.0 | 86.1 |
| Metal | int4 (Q4_0), embedding quantized too (llama.cpp's default) | 1,216 |  | 109.9 |  |
| CPU | bf16 | 332 | 506 | 5.2 | 27.2 |
| CPU | int8 (Q8_0), bf16 embedding | 313 | 569 | 15.4 | 34.1 |
| CPU | int4 (Q4_0), bf16 embedding | 328 | 564 | 14.9 | 29.5 |
| CPU | int4 (Q4_0), embedding quantized too (llama.cpp's default) | 339 |  | 61.8 |  |

On the GPU, plumb decoded at 96 to 119% of llama.cpp's speed at matched settings, and read prompts at 59 to 86% of it. llama.cpp has not been rerun since plumb's prompt reading got faster.

On the CPU, plumb reads prompts 1.5 to 1.8 times faster than llama.cpp with 4 threads. llama.cpp's best thread count depends on the weights, so I also ran its prefill with 4 to 8 threads, taking turns with plumb:

| weights | llama.cpp's best | threads | plumb |
|---|---|---|---|
| bf16 | 344 | 4 | 597 |
| int8 | 475 | 7 | 524 |
| int4 | 515 | 7 | 526 |

So plumb is 1.7 times faster in bf16, 1.1 times in int8, and level in int4.

plumb also decodes faster on the CPU when the 151936 x 896 output layer is kept in bf16. llama.cpp's CPU path is slow on bf16, and that one matrix is over a quarter of the model. Once it is quantized too, llama.cpp's CPU decode jumps to 62 tok/s.

### Faster prompt reading on Metal

`PLUMB_GPU_PROFILE=1` gives every kernel launch its own command buffer and prints the GPU time of each, summed by kernel and matrix shape. `cargo run --release --example bench_metal_prefill` runs a 512-token prompt several times in a row with it. One warm bf16 pass on a quiet machine, before and after ([`reports/metal-profile-2027-01-02.txt`](reports/metal-profile-2027-01-02.txt)):

| kernel | calls | before (ms) | after (ms) |
|---|---|---|---|
| matmul gate and up, 4864 x 896 | 48 | 173.1 | 97.2 |
| matmul down, 896 x 4864 | 24 | 129.1 | 50.4 |
| matmul q and o, 896 x 896 | 48 | 37.3 | 18.8 |
| matmul k and v, 128 x 896 | 48 | 9.4 | 3.3 |
| attention | 24 | 32.2 | 7.7 |
| SiLU times up | 24 | 7.8 | 7.5 |
| everything else | 171 | 7.8 | 7.0 |
| total | 387 | 396.6 | 191.8 |

Matrix multiplies were 88% of the time, and int8 and int4 took as long as bf16, so the kernel was limited by its own instructions, not by reading weights. Recording all 387 launches takes the CPU under 3 ms, and a pass is already one command buffer, so fewer launches had little to win.

Two changes:

- **The tiled matmul reads memory in wide pieces.** Each thread used to copy one value at a time into on-chip memory, with an index division for each. Now each copies 8 neighboring values with vector reads, and each on-chip row is padded by 4 floats so the simdgroups reading it do not all hit the same memory bank. This follows the design of MLX's "steel" GEMM kernels (credited in `src/kernels.metal`; no MLX code is copied). Timed alone at 512 tokens, each of Qwen's matrix shapes got 1.6 to 2.6 times faster. That is the kernel on its own; the whole-prompt speedup is below.
- **Prompt attention runs on the matrix instructions.** The old kernel gave each (head, token) pair its own simdgroup, which read every earlier key and value from memory one dot product at a time. The new one (`attention_prefill`) gives a threadgroup one head and 32 tokens, copies each block of 32 keys and then values on chip once for all of them, and does both products as 8x8 matrix multiplies, with the same online softmax. This follows the design of MLX's steel attention kernel, which implements FlashAttention-2 (no MLX code is copied; MLX keeps the scores in registers, plumb stages them on chip). It is 4.2 times faster here. A pass whose tokens are not one conversation's consecutive positions (possible in `plumb serve`) still uses the old kernel.

Old and new builds taking turns for 10 rounds, same workload as above, medians ([`reports/metal-ab.json`](reports/metal-ab.json), from `harness/ab_metal.py`):

| weights | prefill before | prefill after | median speedup per round | decode before | decode after |
|---|---|---|---|---|---|
| bf16 | 1,072 | 1,902 | 1.75x | 82.4 | 82.7 |
| int8 | 1,333 | 2,394 | 1.81x | 119.6 | 119.5 |
| int4 | 1,355 | 2,317 | 1.71x | 138.7 | 139.5 |

Both builds generate the same tokens in every round. Decode does not change, since it uses other kernels. These prefill numbers are for the first pass, which is what `plumb generate` times; a warm pass in the profile above runs at about 2,650 tok/s in bf16.

What did not help:

- Bigger 64 x 64 tiles with 32 x 32 per simdgroup took 1.3 to 2 times as long as the old kernel. plumb keeps float32 values on chip and in the running sums, so a tile that size probably needs more registers than the GPU has per thread.
- 64 x 64 tiles split eight ways were no faster than 32 x 32. Starting the next step's memory reads before the current multiplies was no faster either.
- Under memory pressure the first pass once took 690 ms longer than its GPU time, which looked like weights being moved into GPU memory. On a quiet machine the gap is about 11 ms, so there was nothing to fix.

The layer harness still passes on Metal (219 of 219 checkpoints on each of the three Qwen prompts, 273 of 273 on SmolLM2), greedy generation still matches Hugging Face on both models, and tests check the new attention against the CPU for head sizes 32 to 128 and for a prompt read in two passes. A fresh check found that the tiled kernel, old and new, read past the end of rows that are not a multiple of 32 wide (none of the real models have one, but a model trained with the default settings does, at 688). Such matrices now use the untiled kernel, and widths that are not a multiple of 16 are refused on Metal.

**Quantizing the embedding.** `--quantize-embedding` stores the embedding, which is also the 151936 x 896 output layer, in int8 or int4 like the other matrices. Decode reads that whole matrix for every token, so it gets faster: 1.19 times in int8 and 1.33 times in int4 (median per round of 10, same runs as the table above). Prompt reading computes logits for the last token only, and gains 1 to 2%. The accuracy cost is in [the accuracy table](#accuracy-of-quantized-weights): almost none for int8, and 3.5% more perplexity for int4.

### Faster CPU prefill

Reading a prompt on the CPU is almost all matrix multiplication. That now runs on the M4's matrix unit, through a kernel written in assembly (`src/sme.rs`). One instruction multiplies 16 weight rows by 16 input rows for one feature. Chips without SME2 use NEON kernels that run several dot products side by side (`src/simd.rs`), and RoPE, SiLU, RMSNorm and attention are split across cores.

Old and new builds run back to back on the same 512-token prompt, median speedup:

| weights | prefill speedup | pairs of runs |
|---|---|---|
| bf16 | 5.9x | 16 |
| int8 | 4.6x | 10 |

Loading a model as int4 is about 7 times faster, because the search for each group's scale now uses every core and tries 8 scales at a time. The NEON path gives the same bits as before at all 219 checkpoints of the harness. The matrix unit rounds once per multiply-add, so its logits differ slightly, by about 0.0002 at most in the prompts I compared, and it passes the same float64 harness. `PLUMB_NO_SME=1` turns it off, and `cargo run --release --example bench_prefill` times each operation.

### Faster decoding

The gap to llama.cpp on the GPU was mostly attention. When generating one token, the attention kernel gave each of the 14 query heads a single simdgroup that walked every cached key in order. That is 14 simdgroups on the whole GPU, each running a long chain of dependent loads, and at a few hundred tokens of context it took about half of every decode step (decode ran 72 tok/s with an 8-token prompt and 39 with a 512-token one).

Now each head's keys are split across 16 simdgroups ("flash-decoding"). Each keeps its own running max, sum and output, exactly like the online softmax already did between blocks of keys, and the partial results are merged with the same exp(max - overall max) correction. Only the order of the additions changes. A test checks cached decoding at positions 600 to 608, where every simdgroup handles several blocks, against a full recompute; with the merge deliberately broken it fails with an error of 0.27.

![Decode speed before and after, and llama.cpp](docs/decode-speed.png)

Same session, best of 4 runs each, 128 generated tokens (raw numbers in [`reports/decode-2026-12-19.json`](reports/decode-2026-12-19.json), chart from `harness/plot_decode.py`). The machine had other work running, so single runs moved a lot; all three engines were measured under the same conditions.

| weights, context | plumb before | plumb now | llama.cpp |
|---|---|---|---|
| int4, 512 | 41.1 | 61.3 | 58.9 |
| int8, 512 | 41.7 | 46.5 | 42.7 |
| bf16, 512 | 31.7 | 36.3 | 36.0 |
| int4, 1024 | 35.4 | 53.3 | 58.5 |

At 512 tokens of context plumb now matches llama.cpp's decode speed at matched settings. At 1024 it is at 91%.

### Serving many people at once

`plumb serve` answers many conversations together. Each GPU pass carries the next token for everyone who is active, so the weights are read once for all of them. A finished conversation gives its place to the next one between passes, and a long prompt is read 128 tokens at a time so nobody else stalls behind it.

![Server speed and waiting time by number of users](docs/serve.png)

| people asking at once | tok/s, taking turns | tok/s, sharing passes | tok/s each person sees (sharing) | longest wait for a first token, taking turns | longest wait, sharing |
|---|---|---|---|---|---|
| 1 | 60 | 69 | 78 | 0.1 s | 0.1 s |
| 2 | 63 | 89 | 50 | 1.2 s | 0.2 s |
| 4 | 72 | 109 | 32 | 2.8 s | 0.4 s |
| 8 | 72 | 143 | 21 | 6.3 s | 0.7 s |
| 16 | 73 | 187 | 14 | 13.2 s | 1.4 s |
| 32 | 73 | 208 | 9 | 27.5 s | 4.4 s |

With 32 people, sharing gives 2.9 times the total speed, and the last person waits 4.4 seconds for their first word instead of 27.5.

M4, int4 weights, Qwen2.5-0.5B. Everyone sends a different question at the same moment over HTTP and streams back 64 tokens. Each row is the run with the median total out of 3, from `harness/bench_serve.py`.

Sharing never changes an answer. The tests run 24 conversations of different lengths through 3 and then 20 slots, joining and leaving at different times, and require the exact tokens each one gets alone. They also compare the logits for every kernel path, on both models.

### Speculative decoding by prompt lookup

`--lookup K` (with `--temperature 0`) guesses up to K next tokens by finding the last few tokens earlier in the text and copying what followed. The last chosen token and the guesses go through one forward pass; every guess the model agrees with is kept, the first disagreement is replaced by the model's own choice, and the KV cache is rolled back past the rest. The output is the same as plain greedy decoding, token for token: a guess is kept only if it equals what the model would have picked anyway, and the benchmark confirmed identical output on every run.

There is no smaller Qwen2.5 model to draft with, so the guesses come from the text itself. That helps when the output repeats the input:

| prompt (int4, 200 new tokens max) | forward passes, plain | forward passes, `--lookup 3` | guesses kept | wall clock |
|---|---|---|---|---|
| add type hints to a given function | 199 | 159 | 40 of 84 | 1.22x faster |
| explain why the sky is blue | 123 | 123 | 3 of 30 | 0.73x (slower) |

Each check costs more than a one-token step, so this is for output that repeats its input, and it is off by default. Checking several tokens at once needed attention that is fast for more than one new token (the split kernel above now covers 1 to 8) and matrix kernels that read each weight once for all of them. `examples/bench_verify` times passes of 1 to 8 tokens; with those changes a 4-token pass costs about 1.5 one-token steps. The wall-clock numbers moved by 20% or more between runs on a busy machine; the pass counts do not.

### Accuracy against llama.cpp

The same check as the harness, pointed at llama.cpp: every engine runs the same token ids with float32 weights (llama.cpp gets an f32 GGUF), and each is scored by the largest gap between its next-token log-probabilities and float64's, over float64's 40 most likely tokens. Run `harness/vs_llamacpp.py --gguf <f32 gguf>` to reproduce.

| tokens | PyTorch f32 | plumb CPU | plumb Metal | llama.cpp CPU, f32 cache | llama.cpp Metal, f32 cache | llama.cpp Metal, defaults |
|---|---|---|---|---|---|---|
| 8 | 2.2e-5 | 7.4e-6 | 1.2e-5 | 9.0e-4 | 9.0e-4 | 7.9e-3 |
| 16 | 3.5e-5 | 1.5e-5 | 3.2e-5 | 9.2e-4 | 9.1e-4 | 6.0e-3 |
| 17 | 4.0e-5 | 1.9e-5 | 4.4e-5 | 7.3e-4 | 1.0e-2 | 8.1e-3 |
| 32 | 4.0e-5 | 2.8e-5 | 4.5e-5 | 4.8e-4 | 1.4e-2 | 1.0e-2 |
| 64 | 6.0e-5 | 1.6e-5 | 4.0e-5 | 3.2e-4 | 1.3e-2 | 9.9e-3 |
| 512 | 6.3e-5 | 1.7e-5 | 4.9e-5 | 8.2e-5 | 7.0e-3 | 8.7e-3 |

The differences come from where each engine rounds:

- **llama.cpp's default KV cache is f16.** That alone puts it around 1e-2. Switching the cache to f32 (`-ctk f32 -ctv f32`) brings the CPU to between 1.3 and 41 times PyTorch's error, closer on longer prompts.
- **On Metal, the jump is at 17 tokens.** For a batch of more than 16 tokens, llama.cpp's Metal matrix multiply loads both the weights and the activations as f16 before multiplying, even for an f32 model. Its error goes from 9e-4 at 16 tokens to 1e-2 at 17 and stays there. plumb's tiled Metal kernel uses f32 matrix tiles, so its error stays near PyTorch's at every length. The same f16 step is behind llama.cpp issue [#33854](https://github.com/ggml-org/llama.cpp/issues/33854), where activations above f16's maximum of 65504 turn into inf and the model outputs garbage.
- **Tokenizer.** Qwen's tokenizer normalizes text to Unicode NFC first. llama.cpp's BPE tokenizer skips that step ([#30747](https://github.com/ggml-org/llama.cpp/issues/30747)), so text with separate accent marks tokenizes differently: decomposed Korean (as macOS often stores file names) becomes 8 tokens instead of 3. On 4,040 fuzzed strings, 537 differed from Hugging Face, all from this one cause. plumb applies NFC and matches Hugging Face on all of its tokenizer tests.

### Training a tiny model

**Gradients.** `harness/check_grads.py` runs one forward and backward pass on a small model (2 layers, vocabulary 400) in plumb and in PyTorch float64, and compares the loss, 45 gradients (every weight, and the intermediate tensors at each projection, norm and MLP step) and the weight updates of five AdamW steps. Each uses the same rule as the inference harness: plumb's error must be at most 4 times PyTorch float32's. All 66 checks pass. The gradient table is in [reports/grads.md](reports/grads.md). With `--plant`, it breaks the backward pass in six ways (RMSNorm, SiLU, softmax, RoPE direction, summing key/value heads, the tied output layer), and each is caught at the first gradient it touches.

**The run.** A Llama-style model with 6 layers, hidden size 192, 6 query heads sharing 2 key/value heads, tied embeddings and a 4,096-token BPE vocabulary: 3,148,224 parameters. It trained for 4,000 steps of 16 windows of 256 tokens (16.4M tokens) from the first 200 MB of TinyStoriesV2, on the M4's CPU. That took 3.9 hours while other work was using the machine. The median speed was 3,190 tokens per second, and up to 7,250 when the machine was quiet. Validation loss is on 65,536 tokens of the TinyStoriesV2 validation file.

![Training and validation loss](docs/training-loss.png)

| step | tokens | validation loss |
|---|---|---|
| 0 | 0 | 8.37 |
| 500 | 2.0M | 2.83 |
| 1,000 | 4.1M | 2.52 |
| 2,000 | 8.2M | 2.20 |
| 3,000 | 12.3M | 2.03 |
| 4,000 | 16.4M | 1.96 |

**Plumb vs PyTorch on the trained weights.** On a story prompt, all 57 layer checkpoints pass the harness on both CPU and Metal ([CPU](reports/layers-cpu-tinystories.md), [Metal](reports/layers-metal-tinystories.md)). With f32 weights, greedy generation matches Hugging Face token for token on 5 story prompts at two repetition penalties, 64 tokens each, on both backends. This model's head size is 32. The Metal attention kernels are built for head sizes 32, 64, 96 and 128.

**Samples.** Unedited output from `plumb generate --model data/run --seed 1 --max-tokens 150` with the default sampling settings and bf16 weights. The first one hits the 150-token limit mid-sentence.

> **Once upon a time, there was a little girl named** Lily. She loved to eat tasty food. One day, she found a big bowl of cheese on the table. It was very yummy.
> Lily wanted to eat the cheese, but she didn't know how to eat it. She thought that if she ate the cheese, she would not be able to eat it. So, she went to find a friend, a little bird named Tim.
> Tim saw Lily looking at the cheese and said, "Hi, I am Tim. Can you help me?" Lily smiled and said, "Yes, I can help you." They walked together, and Tim got some cheese for Lily. Lily was so happy! She thanked Tim and they both enjoyed the tasty cheese together. From that day on, Lily

> **One day, a little bird** was in the park. The bird saw a big tree and wanted to climb it.
> The bird said, "I will help you." The bird was happy and said, "Yes, I will help you." So, the bird flew up high in the sky and started to climb. It went up and down, and then he could see the bird's friends.
> As the bird flew, it saw a little girl who was sad. She asked, "Why are you sad?" The little girl said, "I want to go home. I can't climb trees." The little girl smiled and said, "I will help you." They both climbed the tree together and had a fun day at the park.

The grammar is mostly right and the stories have a shape, but the model loses track of who is talking and why.

## Supported

- Qwen2.5-0.5B-Instruct and SmolLM2-135M-Instruct, in bf16, int8 and int4, on CPU and Metal.
- Models trained with `plumb train`, on CPU and Metal (Metal needs a head size of 32, 64, 96 or 128). Prompts go in as plain text when the tokenizer has no chat template.
- `generate` runs one conversation. `serve` runs up to `--slots` of them together, each with room for `--ctx` tokens, on 127.0.0.1 with the OpenAI chat format.
