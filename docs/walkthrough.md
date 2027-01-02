# Walkthrough

A plain-words tour of the code, in the order data flows through it. Read this next to the source files.

## 1. Loading weights (`src/safetensors.rs`, `src/config.rs`)

A `.safetensors` file has three parts: 8 bytes giving the header length, a JSON header, then raw bytes. The header maps each tensor name (like `model.layers.3.self_attn.q_proj.weight`) to its dtype, its shape, and where its bytes start and end.

We memory-map the file. The OS treats the file as if it were already in memory and reads pages from disk only when we touch them. Then loading a tensor is a lookup in the header plus a slice.

The weights are stored as bf16. A bf16 number is the top 16 bits of a float32: same sign bit, same 8 exponent bits, only 7 mantissa bits. To widen it, shift it left 16 places. No rounding happens, so our f32 weights are exactly PyTorch's f32 weights. That matters for the harness: any difference we see later comes from the math, not the weights.

`config.json` gives the shape: 896 hidden size, 24 layers, 14 query heads, 2 key/value heads, 4864 MLP size, 151936 vocab. `Model::load` checks every tensor's shape against these numbers, so a wrong file fails right away and not halfway through a forward pass.

## 2. The math (`src/ops.rs`)

All tensors are flat `Vec<f32>` in row-major order. A matrix with `cols` columns keeps element (r, c) at index `r * cols + c`. There is no tensor type. Each function takes slices and sizes. This keeps every memory access visible, which matters once we write GPU kernels.

**`dot`** keeps 8 running sums instead of 1. With one sum, every add has to wait for the one before it. With 8 independent sums the compiler can use SIMD (NEON on Apple chips, 4 floats per instruction) and keep several adds in flight. It also changes the order of additions, which is one reason our results differ from PyTorch in the last bits.

**`linear`** computes `y = x @ W^T + b`. PyTorch stores `W` as [out_features, in_features], one row per output. So each output value is the dot product of an input row with a weight row, and both rows are contiguous in memory, which the cache likes. The output features are split across CPU threads. Each thread writes into its own contiguous block of a transposed output, so no two threads touch the same memory, then we transpose back. With more than 4 input rows the inner loop goes to `src/sme.rs`, which uses the M4's matrix unit: one instruction multiplies every element of a 16-float vector with every element of another and adds the 256 products to a tile of running sums. Chips without it use `src/simd.rs`, which runs several dot products side by side so the core's 4 vector units stay busy.

**`rms_norm`** divides each token's vector by its root-mean-square, then multiplies by a learned weight per feature. It keeps the size of the residual stream steady from layer to layer. The sum of squares is done in f64 (see the README for why).

**`apply_rope`** encodes position by rotating. Each head's 64 numbers are treated as 32 pairs, and pair i is rotated by angle `position * inv_freq[i]`. Early pairs spin fast, later ones slowly, like the hands of a clock. The useful property: after rotation, the dot product of a query at position p and a key at position q only depends on p - q. So attention sees relative distance. The test `rope_scores_depend_only_on_relative_position` checks exactly this. Qwen pairs dimension i with dimension i + 32 (the two halves), not neighbors. Mixing those up is a classic bug, and it is one the harness catches.

**`causal_attention`** does, for each head and each token t: score every earlier token s by `q_t . k_s / sqrt(64)`, softmax the scores so they sum to 1, then take the weighted sum of the `v_s` vectors. "Causal" means s only goes up to t, so a token never sees the future. Dividing by sqrt(64) keeps scores from getting so large that softmax puts all the weight on one token.

**Grouped-query attention:** Qwen has 14 query heads but only 2 key/value heads. Query heads 0 to 6 share kv head 0, and 7 to 13 share kv head 1. That is `kvh = h / group` in the code. It saves memory in the KV cache later (7 times less) with little loss in quality.

**`softmax`** subtracts the max before `exp`. The answer is the same, and `exp` can no longer overflow.

**`silu`** is `x * sigmoid(x)`, a smooth version of ReLU.

## 3. The model (`src/model.rs`)

`forward` is the diagram in the README written out. Two details worth knowing:

- **Residual stream.** `x` goes through all 24 layers. Attention and the MLP each read a normalized copy and add their result back into `x`. They never replace it. This is why deep networks train at all, and it is also where the "massive activations" live.
- **Tied embeddings.** The last step (turning a 896-vector into 151936 scores, one per token) reuses the embedding table instead of having its own weight. That saves 136M parameters, over a quarter of the model.

The `tap` argument is a callback called at every checkpoint with a name, shape, and data. Normal runs pass a function that does nothing. The harness passes one that writes `.npy` files. `forward_with` can also take "residual overrides", which replace `x` before each layer. Only the harness uses those (the isolated mode).

## 4. The harness (`harness/compare.py`)

The goal is to show the engine is right in a way that holds up to questioning.

- **Why compare every layer?** If only the logits are wrong, you know something broke but not where. Checking 219 points in order shows the first place things go wrong.
- **Why float64 as truth?** Two float32 programs will never match bit for bit, because float addition gives slightly different answers in a different order. So "do they match?" is the wrong question. The right one is "is plumb as close to the true answer as PyTorch is?" Float64 is close enough to the true answer to measure both.
- **Why a ratio and not a fixed tolerance?** A fixed number like 1e-4 is a guess, and it was wrong: it failed on a longer prompt where nothing was broken. The normal error depends on the layer and the input. Measuring PyTorch's own error at each checkpoint gives a fair bar that adjusts itself.
- **Why the isolated mode?** Error builds up. In a normal run, layer 20 inherits everything layers 0 to 19 got slightly wrong. Feeding each layer the exact input means each check only measures that layer.

## 5. The tokenizer (`src/tokenizer.rs`)

The model reads token ids, so text has to become ids first. Qwen uses byte-level BPE, the same scheme as GPT-2.

1. **Special tokens first.** Strings like `<|im_start|>` are pulled out whole and get their own ids. Everything between them is ordinary text.
2. **NFC normalization.** Unicode can write "é" as one code point or as "e" plus an accent. NFC picks one form so the same text always gives the same ids.
3. **Split into chunks.** A regular expression from `tokenizer.json` splits text into words, numbers (one digit at a time for Qwen), punctuation runs and whitespace. BPE never merges across chunk boundaries. The pattern uses a lookahead, which Rust's standard `regex` crate does not support, so this uses `fancy-regex`.
4. **Bytes to symbols.** Each byte is mapped to a printable character with GPT-2's `bytes_to_unicode` table. That way any byte sequence, even broken UTF-8, can be tokenized.
5. **Merge.** Start with one symbol per byte. Repeatedly find the adjacent pair with the best (lowest) merge rank and join it, until no pair is in the merge list. Then look up each final symbol's id.

Decoding runs it backwards. One wrinkle: an emoji is 4 bytes and can be split across two tokens, so printing tokens one at a time can show half a character. `StreamDecoder` holds bytes back until they form complete UTF-8.

The test compares against the Hugging Face tokenizer on 26 tricky strings (emoji, Chinese, code, long runs of spaces, special tokens): 10,759 tokens, all identical.

## 6. Generating text (`src/sampler.rs`, `src/generate.rs`)

Generation is a loop: run the model, pick the next token from the last position's logits, append it, repeat until an end token.

**Picking a token** goes in this order: repetition penalty, then temperature, then top-k, then top-p, then a random draw.

- **Repetition penalty** makes tokens that already appeared less likely: a positive logit is divided by 1.1, a negative one multiplied by 1.1.
- **Temperature** divides all logits. Below 1 makes the top choices sharper, above 1 flatter. Temperature 0 means always take the top token (greedy).
- **Top-k** keeps only the k most likely tokens. **Top-p** keeps the smallest set whose probabilities add up to p.
- The random generator is SplitMix64 with a seed, so a run can be repeated exactly.

**A finding worth knowing.** My first greedy output split from Hugging Face's at the very first generated token, even though the logits matched. The reason: Qwen ships a `generation_config.json` that sets `repetition_penalty: 1.1`, and `model.generate()` applies it even when you ask for greedy decoding. So "greedy" in Hugging Face is not plain argmax for this model. I added the penalty to plumb, and the harness now tests both 1.0 and 1.1 explicitly. Greedy output matches Hugging Face token for token on 5 prompts at both settings.

## 7. The KV cache (`src/model.rs`)

Without a cache, generating token 500 means running all 500 tokens through the model again. But the keys and values of old tokens never change: a token only attends to earlier tokens, so nothing after it affects it. So each layer keeps every key and value it has computed. A new token only computes its own q, k and v, appends k and v to the cache, and attends over the whole cache.

That splits generation into two phases with very different costs:

- **Prefill** runs the whole prompt at once. Every weight is read once and used for every prompt token, so this is limited by arithmetic.
- **Decode** runs one token at a time. Every weight (about 1 GB in bf16) is read for just one token, about 2 flops per weight. So its speed is set by how fast memory can be read.

Two other small things: during decode, logits are only computed for the last token (the 151936 x 896 output layer is the biggest single matmul), and the test `tests/kv_cache.rs` checks that cached decoding gives the same logits as recomputing from scratch.

## 8. Quantization (`src/weights.rs`)

Since decode is limited by reading weights, smaller weights mean faster decode. `Weight` holds one matrix in one of four formats:

| format | bytes per weight | how a weight is stored |
|---|---|---|
| f32 | 4 | as is |
| bf16 | 2 | top 16 bits of the f32. The file is already bf16, so this is exact |
| int8 | about 1 | one scale per row: `w = q * scale`, q from -127 to 127, scale = max abs / 127 |
| int4 | about 0.625 | groups of 32 weights, one f32 scale per group: `w = (nibble - 8) * scale` |

The matmul never builds a full f32 copy. For one token, it widens each weight inside the dot product. For many tokens it widens one row into a small buffer and reuses it for every token.

**Choosing the int4 scale.** The simple choice is scale = max abs / 7, which uses levels -7 to 7. That wastes one of the 16 levels (-8) and lets one large weight set the step size for the other 31. My first int4 used that and raised perplexity from 19.6 to 23.2. The quantizer now tries 41 candidate scales per group (both signs, since -8 only exists on one side), keeps the one with the least squared error, then refits the scale by least squares for the chosen integers. Same file format, same kernels. Perplexity dropped to 22.5.

**int4 layout.** Byte i of a group holds weight i in its low 4 bits and weight i + 16 in its high 4 bits (llama.cpp's Q4_0 layout). Pairing neighbors (2i and 2i+1) is more obvious, but this way all the low nibbles unpack into one contiguous run of 16 weights. That made the CPU int4 matmul about 2 times faster.

**The embedding table stays bf16.** It is also the output layer (tied embeddings), and the output layer is the most sensitive matrix in the model. MLX quantizes it by default; doing the same in MLX costs about 1 point of perplexity (23.3 vs 22.2).

**Measuring accuracy.** `plumb eval` runs 4,088 tokens of WikiText-2 through an f32 copy and a quantized copy, and reports perplexity, KL divergence between their next-token distributions, and how often their top token agrees.

## 9. The GPU (`src/metal.rs`, `src/kernels.metal`)

Apple chips have unified memory: the CPU and GPU share the same RAM. Weights are copied once into Metal buffers at load time, and nothing moves between CPU and GPU after that, except the final logits.

Kernels are written in Metal Shading Language and compiled when the program starts, with fast math turned off so `exp` and division behave like the CPU's. Each forward pass records all kernels for all 24 layers into one command buffer, then submits it once. The GPU runs them back to back with no CPU round trips.

There are three matmul kernels, picked by how many tokens are in the batch:

- **1 token (decode): `matvec_*`.** Limited by memory reads. Each simdgroup (32 threads that run in lockstep) handles 4 rows. Each thread loads 16 bytes at a time (8 bf16 weights, or 32 int4 weights), the widest single load, so as many bytes as possible are in flight. The 32 partial sums are added with `simd_sum`.
- **2 to 15 tokens: `matmul_*`.** One simdgroup per row, each weight read once for up to 8 tokens.
- **16 tokens or more (prefill): `matmul_tiled_*`.** Limited by arithmetic. A threadgroup computes a 32 x 32 tile of the output. It copies 32 x 32 blocks of x and W into threadgroup memory (fast on-chip memory shared by the group), then each simdgroup does 8 x 8 matrix multiplies with `simdgroup_multiply_accumulate`, Apple's equivalent of tensor cores. Each weight brought on chip is used 32 times. Each thread copies 8 neighboring values at once, and each on-chip row has 4 floats of padding so the simdgroups reading it do not collide on the same memory bank; together that made it about twice as fast as copying one value per thread.

**Attention** uses the online softmax from FlashAttention. The usual way computes all scores, finds the max, then normalizes, which means storing all scores. The online way keeps a running max and a running sum, and when a new score raises the max, it rescales what it has so far. One pass, no stored score matrix.

For prompts (9 tokens or more from one conversation), `attention_prefill` does the same math on the matrix instructions. A threadgroup takes one head and 32 tokens. It copies a block of 32 keys on chip once for all 32 tokens, scores them as 8 x 8 matrix multiplies, updates each token's running max and sum, then copies the 32 values into the same memory and adds their weighted sum, again as matrix multiplies. Rescaling the running output by exp(old max - new max) is a multiply by a diagonal 8 x 8 matrix, so no thread needs to know which output values it holds.

**Debugging the GPU** uses the same harness. In debug mode, `MetalEngine` ends the command buffer at every checkpoint, waits for it, and hands the buffer to the same `tap` callback the CPU uses. So the 219-checkpoint comparison against float64 runs on the GPU unchanged. Normal runs skip all of that.

## 10. Serving many people (`src/batch.rs`, `src/serve.rs`)

Producing one token means reading every weight of the model from memory. If eight people each want a token, eight separate passes read all the weights eight times. So the server puts everyone's next token into the same pass and reads them once. The arithmetic still has to be done for each person, so eight people do not come free, but on an M4 they get twice the total speed of taking turns, and 32 get almost three times.

**Slots.** The KV cache is split into equal parts, one per conversation. Every row in a pass carries three numbers: the token, whose slot it belongs to, and its position in that conversation. RoPE uses the position. The attention kernel uses the slot to find that conversation's keys, and only reads as many as it has. Everything else (norms, matmuls, the MLP) works on one row at a time already, so it needed no change.

**Continuous batching.** The simple way to batch is to collect eight requests, run them all, and wait for the longest. The batcher works between passes instead. Before each one it gives any free slot to the next person in line, then builds the pass from whoever is active. When someone finishes, their slot is free for the next pass.

**Long prompts.** A new prompt could be hundreds of tokens, and everyone else would wait while it is read. So a pass takes at most 128 prompt tokens. A longer prompt is read over several passes while the others keep getting a token from each.

**How I know sharing changes nothing.** One test runs 24 conversations of different lengths through 3 and then 20 slots, so they join, leave and reuse slots at different times, and requires the tokens each gets alone. Another compares the logits themselves for passes of 2, 6, 12 and 24 rows, which covers every matmul kernel, in three weight formats, on both models.

## 11. A second model

SmolLM2 is a Llama-style model, which is close to Qwen2 with a few differences that all matter: no bias on q, k and v, another shape (30 layers, 9 heads sharing 3 key/value heads), a different system prompt, and a tokenizer that puts every digit in its own chunk, uses GPT-2's splitting rule, and skips Unicode normalization. plumb reads the model type and the tokenizer's steps from the model's own files and refuses anything it does not know, so an unsupported model gives an error instead of quiet nonsense. The harness needed no change, since it compares whatever checkpoints the model has.

## Questions you might get

**How do you know your engine is correct?** It is checked against a float64 reference at 219 points per forward pass. At each point, it has to be within 4 times PyTorch float32's own error. Each layer is also tested on its own with exact inputs. I planted four common bugs and the harness caught each one at the exact step. Two of them still gave the right next token.

**Why doesn't it match PyTorch exactly?** Float addition is not associative: (a + b) + c can differ from a + (b + c) in the last bit. My dot product adds in a different order than Apple's BLAS inside PyTorch. The differences are around 1e-7 per operation.

**What surprised you?** Qwen's residual stream has a value of about 1657 in one dimension at the first token, and layer 21 cancels it back down to about 40. Normal float32 rounding on the big number looks like a large error once it is cancelled. That led me to build the isolated mode. Also, my first RMSNorm was measurably less accurate than PyTorch's because of how it summed, and fixing it meant summing in float64, which is what llama.cpp does.

**Why is the weight layout [out, in]?** That is how `nn.Linear` stores it. Each output is then a dot product of two contiguous rows, which reads memory in order.

**What is GQA for?** It shrinks the KV cache. Generating text is mostly limited by how fast you can read memory, so a 7 times smaller cache makes long contexts faster and cheaper.

**Why is generation slower than prefill?** Prefill processes the whole prompt in one pass, so each weight read from memory is used for hundreds of tokens. Decode reads every weight to produce one token. For a 1 GB model that is 1 GB of reads per token, so decode speed is capped by memory bandwidth.

**Why does int4 make decode faster but not always prefill?** Decode is limited by memory reads, and int4 reads about a third of the bytes of bf16. Prefill is limited by arithmetic, and int4 adds work: every weight has to be unpacked and scaled before it can be multiplied.

**How did you check the GPU code?** The same way as the CPU: the float64 harness at all 219 checkpoints, plus Rust tests that compare GPU logits to CPU logits for every weight format and every kernel path, plus greedy generation matching Hugging Face token for token.

**How does plumb compare to llama.cpp?** On the GPU at matched settings, plumb decodes at 96 to 119% of llama.cpp's speed and prefills at 59 to 86%. On the CPU, both use Apple's matrix hardware for prefill and against llama.cpp's best thread count plumb is 1.7 times faster in bf16, 1.1 times in int8, and level in int4. plumb also decodes faster when the output layer is in bf16, a case llama.cpp's CPU code handles slowly.

**How does plumb compare to MLX?** See the benchmark table in the README. On the GPU at matched settings the two decode at about the same speed, and MLX prefills 1.4 to 2.3 times faster. Its matmul kernels are more tuned than my 32 x 32 tile. On accuracy, at the same settings (int4, groups of 32, bf16 output layer) plumb's int4 is a bit worse (22.5 vs 22.2 perplexity) because MLX stores an offset per group as well as a scale.

**Why not quantize the KV cache or activations?** For a 0.5B model with short contexts, the weights are most of the memory reads. Quantizing the cache matters for long contexts and big batches, which this project does not target.

**What would you do next?** Drop the CPU copy of the weights once they are on the GPU, fuse more kernels (RMSNorm into the next matmul, the residual add into the previous one) to cut the number of kernel launches per token, store an offset per int4 group like MLX, and try speculative decoding.
