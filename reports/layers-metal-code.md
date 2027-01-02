Model: Qwen/Qwen2.5-0.5B-Instruct. plumb device: metal, weights: bf16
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
| layers.0 | attn_context | 1.3e-05 | 3.0e-05 | yes | 1.3e-05 | 3.0e-05 |
| layers.1 | attn | 2.7e-06 | 4.6e-06 | yes | 6.1e-06 | 1.3e-05 |
| layers.2 | v_proj | 1.3e-06 | 8.1e-07 | yes | 3.8e-06 | 1.0e-05 |
| layers.3 | mlp | 1.2e-06 | 1.4e-06 | yes | 5.4e-06 | 1.1e-05 |
| layers.4 | v_proj | 1.2e-06 | 7.4e-07 | yes | 3.5e-06 | 9.5e-06 |
| layers.5 | attn | 1.7e-06 | 8.8e-07 | yes | 4.7e-06 | 1.1e-05 |
| layers.6 | v_proj | 1.4e-06 | 1.0e-06 | yes | 8.7e-06 | 1.0e-05 |
| layers.7 | mlp | 2.3e-06 | 3.2e-06 | yes | 5.5e-06 | 7.6e-06 |
| layers.8 | v_proj | 1.6e-06 | 1.2e-06 | yes | 3.5e-06 | 1.1e-05 |
| layers.9 | v_proj | 1.0e-06 | 8.0e-07 | yes | 3.4e-06 | 1.1e-05 |
| layers.10 | v_proj | 8.2e-07 | 8.7e-07 | yes | 5.2e-06 | 7.6e-06 |
| layers.11 | mlp | 1.9e-06 | 2.1e-06 | yes | 4.8e-06 | 9.4e-06 |
| layers.12 | v_proj | 8.4e-07 | 8.0e-07 | yes | 5.1e-06 | 1.0e-05 |
| layers.13 | mlp | 2.2e-06 | 1.4e-06 | yes | 5.6e-06 | 7.6e-06 |
| layers.14 | v_proj | 1.1e-06 | 1.3e-06 | yes | 4.4e-06 | 7.6e-06 |
| layers.15 | v_proj | 8.7e-07 | 8.7e-07 | yes | 5.6e-06 | 8.2e-06 |
| layers.16 | v_proj | 8.8e-07 | 6.7e-07 | yes | 3.7e-06 | 7.0e-06 |
| layers.17 | attn | 1.7e-06 | 1.2e-06 | yes | 2.7e-06 | 5.2e-06 |
| layers.18 | mlp | 1.5e-06 | 1.5e-06 | yes | 4.4e-06 | 5.0e-06 |
| layers.19 | mlp | 2.3e-06 | 2.1e-06 | yes | 3.5e-06 | 8.3e-06 |
| layers.20 | mlp | 1.6e-06 | 9.4e-07 | yes | 2.3e-06 | 3.8e-06 |
| layers.21 | mlp | 1.8e-06 | 1.8e-06 | yes | 5.5e-05 | 5.7e-05 |
| layers.22 | mlp | 1.4e-06 | 1.3e-06 | yes | 8.2e-05 | 8.5e-05 |
| layers.23 | mlp | 2.8e-06 | 2.3e-06 | yes | 3.6e-05 | 3.8e-05 |
| final_norm |  | 1.1e-07 | 4.5e-08 | yes | 7.5e-06 | 8.0e-06 |
| logits |  | 1.1e-06 | 1.1e-06 | yes | 9.6e-06 | 1.1e-05 |

End to end, plumb picks the same top-1 next token as float64 at 17/17 positions (PyTorch float32: 17/17). Next token after the prompt: ` fibonacci`
