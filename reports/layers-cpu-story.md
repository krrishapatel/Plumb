Model: Qwen/Qwen2.5-0.5B-Instruct. plumb device: cpu, weights: bf16
Prompt: `Once upon a time, in a small village at the edge of a large forest, there lived an old woman who kept bees. Every morning she walked out to the hives, spoke to them softly, and told them the news of the village. The other villagers thought she was strange, but` (59 tokens)

Errors are relative to a float64 PyTorch run. Each row is one layer, showing its worst checkpoint.
Isolated: each layer gets the exact float64 input. Passes if plumb's error is at most 4x PyTorch float32's.
End to end: a normal run, where error carries from layer to layer. Shown for context.

| checkpoint | worst step (isolated) | plumb error | PyTorch f32 error | ok | end to end: plumb | end to end: PyTorch f32 |
|---|---|---|---|---|---|---|
| embed |  | 0.0e+00 | 0.0e+00 | yes | 0.0e+00 | 0.0e+00 |
| layers.0 | mlp | 1.4e-06 | 6.0e-06 | yes | 6.2e-06 | 3.7e-05 |
| layers.1 | attn_context | 2.6e-06 | 6.0e-06 | yes | 2.0e-06 | 8.3e-06 |
| layers.2 | out | 1.0e-06 | 3.1e-06 | yes | 2.4e-06 | 9.6e-06 |
| layers.3 | mlp | 5.3e-07 | 8.2e-07 | yes | 2.5e-06 | 1.1e-05 |
| layers.4 | mlp | 3.6e-07 | 9.1e-07 | yes | 2.6e-06 | 1.5e-05 |
| layers.5 | mlp | 9.4e-07 | 1.5e-06 | yes | 2.2e-06 | 7.5e-06 |
| layers.6 | v_proj | 4.5e-07 | 8.6e-07 | yes | 2.7e-06 | 1.3e-05 |
| layers.7 | mlp | 5.0e-07 | 2.2e-06 | yes | 3.3e-06 | 1.3e-05 |
| layers.8 | v_proj | 2.9e-07 | 1.1e-06 | yes | 2.0e-06 | 8.8e-06 |
| layers.9 | attn | 9.3e-07 | 2.9e-06 | yes | 2.0e-06 | 1.1e-05 |
| layers.10 | attn | 2.9e-07 | 1.5e-06 | yes | 1.7e-06 | 9.0e-06 |
| layers.11 | k_proj | 3.3e-07 | 9.4e-07 | yes | 3.5e-06 | 9.3e-06 |
| layers.12 | v_proj | 2.9e-07 | 8.8e-07 | yes | 3.3e-06 | 1.6e-05 |
| layers.13 | attn | 4.6e-07 | 1.7e-06 | yes | 1.4e-06 | 6.1e-06 |
| layers.14 | mlp | 4.4e-07 | 1.9e-06 | yes | 1.5e-06 | 6.2e-06 |
| layers.15 | v_proj | 2.4e-07 | 7.8e-07 | yes | 1.9e-06 | 6.8e-06 |
| layers.16 | attn | 9.3e-07 | 2.8e-06 | yes | 1.3e-06 | 1.1e-05 |
| layers.17 | attn | 5.8e-07 | 1.5e-06 | yes | 1.6e-06 | 5.3e-06 |
| layers.18 | mlp | 4.9e-07 | 1.7e-06 | yes | 2.3e-06 | 8.1e-06 |
| layers.19 | mlp | 3.7e-07 | 1.4e-06 | yes | 1.2e-06 | 5.2e-06 |
| layers.20 | attn_context | 1.1e-06 | 1.6e-06 | yes | 9.9e-07 | 3.1e-06 |
| layers.21 | out | 1.1e-05 | 3.5e-05 | yes | 3.0e-05 | 5.1e-06 |
| layers.22 | attn_context | 6.0e-07 | 2.3e-06 | yes | 6.2e-05 | 4.4e-05 |
| layers.23 | out | 8.9e-07 | 3.2e-06 | yes | 2.3e-05 | 2.0e-05 |
| final_norm |  | 8.7e-08 | 3.4e-08 | yes | 5.7e-06 | 4.3e-06 |
| logits |  | 4.3e-07 | 1.5e-06 | yes | 1.0e-05 | 6.6e-06 |

End to end, plumb picks the same top-1 next token as float64 at 59/59 positions (PyTorch float32: 59/59). Next token after the prompt: ` the`
