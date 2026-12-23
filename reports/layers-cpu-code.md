Model: Qwen/Qwen2.5-0.5B-Instruct. plumb device: cpu, weights: bf16
Prompt: `def fibonacci(n):
    if n < 2:
        return n
    return` (17 tokens)

Errors are relative to a float64 PyTorch run. Each row is one layer, showing its worst checkpoint.
Isolated: each layer gets the exact float64 input. Passes if plumb's error is at most 4x PyTorch float32's.
End to end: a normal run, where error carries from layer to layer. Shown for context.

| checkpoint | worst step (isolated) | plumb error | PyTorch f32 error | ok | end to end: plumb | end to end: PyTorch f32 |
|---|---|---|---|---|---|---|
| embed |  | 0.0e+00 | 0.0e+00 | yes | 0.0e+00 | 0.0e+00 |
| layers.0 | attn | 7.7e-07 | 2.2e-06 | yes | 8.6e-06 | 3.0e-05 |
| layers.1 | attn | 1.3e-06 | 4.6e-06 | yes | 4.4e-06 | 1.3e-05 |
| layers.2 | attn | 1.2e-06 | 4.5e-06 | yes | 1.7e-06 | 1.0e-05 |
| layers.3 | v_proj | 3.5e-07 | 9.8e-07 | yes | 2.2e-06 | 1.1e-05 |
| layers.4 | v_proj | 4.9e-07 | 7.4e-07 | yes | 2.3e-06 | 9.5e-06 |
| layers.5 | attn | 6.4e-07 | 8.8e-07 | yes | 2.4e-06 | 1.1e-05 |
| layers.6 | v_proj | 4.2e-07 | 1.0e-06 | yes | 2.0e-06 | 1.0e-05 |
| layers.7 | v_proj | 3.4e-07 | 8.6e-07 | yes | 2.5e-06 | 7.6e-06 |
| layers.8 | v_proj | 4.6e-07 | 1.2e-06 | yes | 1.9e-06 | 1.1e-05 |
| layers.9 | attn | 6.1e-07 | 2.3e-06 | yes | 1.1e-06 | 1.1e-05 |
| layers.10 | v_proj | 2.6e-07 | 8.7e-07 | yes | 1.8e-06 | 7.6e-06 |
| layers.11 | mlp | 7.0e-07 | 2.1e-06 | yes | 1.4e-06 | 9.4e-06 |
| layers.12 | mlp | 7.0e-07 | 2.0e-06 | yes | 1.9e-06 | 1.0e-05 |
| layers.13 | mlp | 5.7e-07 | 1.4e-06 | yes | 1.7e-06 | 7.6e-06 |
| layers.14 | attn_context | 6.3e-07 | 2.4e-06 | yes | 1.5e-06 | 7.6e-06 |
| layers.15 | v_proj | 2.8e-07 | 8.7e-07 | yes | 1.4e-06 | 8.2e-06 |
| layers.16 | k_proj | 2.4e-07 | 1.1e-06 | yes | 1.5e-06 | 7.0e-06 |
| layers.17 | attn | 3.1e-07 | 1.2e-06 | yes | 1.2e-06 | 5.2e-06 |
| layers.18 | attn | 7.3e-07 | 4.3e-06 | yes | 1.3e-06 | 5.0e-06 |
| layers.19 | v_proj | 3.6e-07 | 9.1e-07 | yes | 1.4e-06 | 8.3e-06 |
| layers.20 | attn | 4.9e-07 | 1.3e-06 | yes | 8.6e-07 | 3.8e-06 |
| layers.21 | attn_context | 3.3e-07 | 9.8e-07 | yes | 3.8e-06 | 5.7e-05 |
| layers.22 | attn_context | 1.2e-06 | 2.3e-06 | yes | 8.0e-06 | 8.5e-05 |
| layers.23 | v_proj | 2.6e-07 | 6.6e-07 | yes | 4.3e-06 | 3.8e-05 |
| final_norm |  | 1.1e-07 | 4.5e-08 | yes | 1.3e-06 | 8.0e-06 |
| logits |  | 3.4e-07 | 1.1e-06 | yes | 2.2e-06 | 1.1e-05 |

End to end, plumb picks the same top-1 next token as float64 at 17/17 positions (PyTorch float32: 17/17). Next token after the prompt: ` fibonacci`
