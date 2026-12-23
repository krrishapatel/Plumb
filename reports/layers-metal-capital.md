Model: Qwen/Qwen2.5-0.5B-Instruct. plumb device: metal, weights: bf16
Prompt: `The capital of France is Paris, and the capital of Japan is` (13 tokens)

Errors are relative to a float64 PyTorch run. Each row is one layer, showing its worst checkpoint.
Isolated: each layer gets the exact float64 input. Passes if plumb's error is at most 4x PyTorch float32's.
End to end: a normal run, where error carries from layer to layer. Shown for context.

| checkpoint | worst step (isolated) | plumb error | PyTorch f32 error | ok | end to end: plumb | end to end: PyTorch f32 |
|---|---|---|---|---|---|---|
| embed |  | 0.0e+00 | 0.0e+00 | yes | 0.0e+00 | 0.0e+00 |
| layers.0 | attn_context | 7.5e-06 | 1.4e-05 | yes | 7.5e-06 | 1.4e-05 |
| layers.1 | post_norm | 5.3e-07 | 1.6e-06 | yes | 6.9e-06 | 1.9e-05 |
| layers.2 | attn | 1.4e-06 | 3.6e-06 | yes | 2.6e-06 | 1.1e-05 |
| layers.3 | mlp | 2.6e-07 | 2.5e-07 | yes | 3.1e-06 | 1.1e-05 |
| layers.4 | v_proj | 2.5e-07 | 7.3e-07 | yes | 3.5e-06 | 1.8e-05 |
| layers.5 | attn | 9.6e-07 | 1.1e-06 | yes | 2.0e-06 | 9.0e-06 |
| layers.6 | attn | 5.9e-07 | 3.5e-06 | yes | 1.8e-06 | 7.9e-06 |
| layers.7 | attn | 6.6e-07 | 4.8e-06 | yes | 3.2e-06 | 8.7e-06 |
| layers.8 | attn | 8.0e-07 | 3.6e-06 | yes | 1.3e-06 | 7.6e-06 |
| layers.9 | attn | 6.5e-07 | 1.8e-06 | yes | 9.8e-07 | 4.2e-06 |
| layers.10 | mlp | 4.2e-07 | 2.4e-06 | yes | 1.2e-06 | 7.0e-06 |
| layers.11 | mlp | 3.9e-07 | 2.3e-06 | yes | 1.1e-06 | 1.1e-05 |
| layers.12 | mlp | 2.4e-07 | 1.4e-06 | yes | 1.6e-06 | 9.4e-06 |
| layers.13 | attn | 2.9e-07 | 1.3e-06 | yes | 1.2e-06 | 7.2e-06 |
| layers.14 | mlp | 4.0e-07 | 1.6e-06 | yes | 1.4e-06 | 7.1e-06 |
| layers.15 | attn | 4.7e-07 | 2.7e-06 | yes | 1.7e-06 | 5.5e-06 |
| layers.16 | attn | 8.1e-07 | 3.7e-06 | yes | 2.0e-06 | 8.3e-06 |
| layers.17 | attn | 4.5e-07 | 1.7e-06 | yes | 7.3e-07 | 5.6e-06 |
| layers.18 | mlp | 2.3e-07 | 1.4e-06 | yes | 1.1e-06 | 6.0e-06 |
| layers.19 | v_proj | 1.8e-07 | 9.7e-07 | yes | 1.5e-06 | 8.1e-06 |
| layers.20 | attn_context | 2.4e-07 | 1.4e-06 | yes | 1.1e-06 | 3.8e-06 |
| layers.21 | attn_context | 2.8e-07 | 1.1e-06 | yes | 1.8e-06 | 4.7e-05 |
| layers.22 | attn_context | 4.7e-07 | 2.6e-06 | yes | 2.3e-06 | 6.1e-05 |
| layers.23 | attn_context | 5.8e-07 | 2.4e-06 | yes | 2.3e-06 | 4.4e-05 |
| final_norm |  | 1.4e-07 | 3.3e-08 | yes | 4.2e-07 | 1.4e-05 |
| logits |  | 1.8e-07 | 1.2e-06 | yes | 8.1e-07 | 1.2e-05 |

End to end, plumb picks the same top-1 next token as float64 at 13/13 positions (PyTorch float32: 13/13). Next token after the prompt: ` Tokyo`
