Model: HuggingFaceTB/SmolLM2-135M-Instruct. plumb device: cpu, weights: bf16
Prompt: `The capital of France is Paris, and the capital of Japan is` (13 tokens)

Errors are relative to a float64 PyTorch run. Each row is one layer, showing its worst checkpoint.
Isolated: each layer gets the exact float64 input. Passes if plumb's error is at most 4x PyTorch float32's.
End to end: a normal run, where error carries from layer to layer. Shown for context.

| checkpoint | worst step (isolated) | plumb error | PyTorch f32 error | ok | end to end: plumb | end to end: PyTorch f32 |
|---|---|---|---|---|---|---|
| embed |  | 0.0e+00 | 0.0e+00 | yes | 0.0e+00 | 0.0e+00 |
| layers.0 | out | 3.9e-07 | 1.3e-06 | yes | 3.9e-07 | 1.3e-06 |
| layers.1 | attn_context | 4.4e-07 | 7.1e-07 | yes | 4.4e-07 | 4.3e-06 |
| layers.2 | attn_context | 9.6e-07 | 1.0e-06 | yes | 9.2e-07 | 2.8e-06 |
| layers.3 | mlp | 6.3e-07 | 9.8e-07 | yes | 2.6e-06 | 2.6e-06 |
| layers.4 | attn_context | 1.4e-06 | 2.1e-06 | yes | 1.8e-06 | 4.8e-06 |
| layers.5 | attn_context | 1.2e-06 | 1.9e-06 | yes | 2.6e-06 | 4.2e-06 |
| layers.6 | attn | 6.3e-07 | 1.5e-06 | yes | 2.5e-06 | 4.1e-06 |
| layers.7 | mlp | 8.8e-07 | 8.8e-07 | yes | 2.1e-06 | 3.1e-06 |
| layers.8 | attn | 1.2e-06 | 2.0e-06 | yes | 4.3e-06 | 4.9e-06 |
| layers.9 | attn_context | 5.2e-07 | 1.3e-06 | yes | 1.2e-05 | 1.1e-05 |
| layers.10 | attn | 7.1e-07 | 1.6e-06 | yes | 1.6e-05 | 1.5e-05 |
| layers.11 | q_proj | 3.9e-07 | 5.2e-07 | yes | 1.8e-05 | 1.2e-05 |
| layers.12 | attn_context | 1.7e-06 | 2.1e-06 | yes | 3.4e-06 | 4.0e-06 |
| layers.13 | k_proj | 4.7e-07 | 8.8e-07 | yes | 2.7e-06 | 3.2e-06 |
| layers.14 | attn | 7.1e-07 | 1.1e-06 | yes | 3.0e-06 | 2.5e-06 |
| layers.15 | attn_context | 1.1e-06 | 1.3e-06 | yes | 2.6e-06 | 3.7e-06 |
| layers.16 | q_proj | 4.5e-07 | 8.4e-07 | yes | 2.1e-06 | 3.3e-06 |
| layers.17 | attn | 6.3e-07 | 9.5e-07 | yes | 5.7e-06 | 3.4e-06 |
| layers.18 | attn | 6.9e-07 | 9.0e-07 | yes | 2.1e-06 | 2.2e-06 |
| layers.19 | q_proj | 5.0e-07 | 7.7e-07 | yes | 2.8e-06 | 5.0e-06 |
| layers.20 | attn | 8.9e-07 | 1.4e-06 | yes | 2.2e-06 | 3.5e-06 |
| layers.21 | attn_context | 6.0e-07 | 1.1e-06 | yes | 1.1e-06 | 1.9e-06 |
| layers.22 | mlp | 6.4e-07 | 7.8e-07 | yes | 2.6e-06 | 2.3e-06 |
| layers.23 | attn_context | 1.1e-06 | 9.1e-07 | yes | 1.9e-06 | 3.0e-06 |
| layers.24 | mlp | 4.0e-07 | 1.0e-06 | yes | 1.8e-06 | 2.5e-06 |
| layers.25 | attn_context | 1.1e-06 | 1.5e-06 | yes | 2.2e-06 | 4.0e-06 |
| layers.26 | mlp | 4.9e-07 | 1.0e-06 | yes | 2.2e-06 | 3.0e-06 |
| layers.27 | k_proj | 5.0e-07 | 1.1e-06 | yes | 2.1e-06 | 2.1e-06 |
| layers.28 | q_proj | 4.8e-07 | 9.7e-07 | yes | 2.2e-06 | 2.7e-06 |
| layers.29 | attn_context | 1.2e-06 | 1.8e-06 | yes | 3.4e-06 | 2.6e-06 |
| final_norm |  | 1.1e-07 | 3.3e-08 | yes | 1.2e-06 | 1.0e-06 |
| logits |  | 9.1e-07 | 1.1e-06 | yes | 1.6e-06 | 2.2e-06 |

End to end, plumb picks the same top-1 next token as float64 at 13/13 positions (PyTorch float32: 13/13). Next token after the prompt: ` Tokyo`
