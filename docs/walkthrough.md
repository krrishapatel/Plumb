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

**`linear`** computes `y = x @ W^T + b`. PyTorch stores `W` as [out_features, in_features], one row per output. So each output value is the dot product of an input row with a weight row, and both rows are contiguous in memory, which the cache likes. The output features are split across CPU threads. Each thread writes into its own contiguous block of a transposed output, so no two threads touch the same memory, then we transpose back.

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

## Questions you might get

**How do you know your engine is correct?** It is checked against a float64 reference at 219 points per forward pass. At each point, it has to be within 4 times PyTorch float32's own error. Each layer is also tested on its own with exact inputs. I planted four common bugs and the harness caught each one at the exact step. Two of them still gave the right next token.

**Why doesn't it match PyTorch exactly?** Float addition is not associative: (a + b) + c can differ from a + (b + c) in the last bit. My dot product adds in a different order than Apple's BLAS inside PyTorch. The differences are around 1e-7 per operation.

**What surprised you?** Qwen's residual stream has a value of about 1657 in one dimension at the first token, and layer 21 cancels it back down to about 40. Normal float32 rounding on the big number looks like a large error once it is cancelled. That led me to build the isolated mode. Also, my first RMSNorm was measurably less accurate than PyTorch's because of how it summed, and fixing it meant summing in float64, which is what llama.cpp does.

**Why is the weight layout [out, in]?** That is how `nn.Linear` stores it. Each output is then a dot product of two contiguous rows, which reads memory in order.

**What is GQA for?** It shrinks the KV cache. Generating text is mostly limited by how fast you can read memory, so a 7 times smaller cache makes long contexts faster and cheaper.

**What would make it faster?** Keeping weights in bf16 or int8 (less memory to read per token), a KV cache so each new token only processes itself, cache-blocked matmul, and moving the work to the GPU with Metal. Those are milestones 3 to 5.
