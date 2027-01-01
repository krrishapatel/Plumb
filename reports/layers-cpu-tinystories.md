Model: data/run. plumb device: cpu, weights: f32
Prompt: `Once upon a time, there was a little girl named Lily. She loved to play in the garden with her dog.` (24 tokens)

Errors are relative to a float64 PyTorch run. Each row is one layer, showing its worst checkpoint.
Isolated: each layer gets the exact float64 input. Passes if plumb's error is at most 4x PyTorch float32's.
End to end: a normal run, where error carries from layer to layer. Shown for context.

| checkpoint | worst step (isolated) | plumb error | PyTorch f32 error | ok | end to end: plumb | end to end: PyTorch f32 |
|---|---|---|---|---|---|---|
| embed |  | 0.0e+00 | 0.0e+00 | yes | 0.0e+00 | 0.0e+00 |
| layers.0 | attn_context | 4.8e-07 | 4.0e-07 | yes | 4.8e-07 | 5.2e-07 |
| layers.1 | attn_context | 3.0e-07 | 4.6e-07 | yes | 5.7e-07 | 7.1e-07 |
| layers.2 | mlp | 2.1e-07 | 5.6e-07 | yes | 2.9e-07 | 8.2e-07 |
| layers.3 | mlp | 4.0e-07 | 7.6e-07 | yes | 4.0e-07 | 8.0e-07 |
| layers.4 | mlp | 2.9e-07 | 7.4e-07 | yes | 4.0e-07 | 1.1e-06 |
| layers.5 | attn_context | 4.5e-07 | 5.6e-07 | yes | 3.8e-07 | 7.8e-07 |
| final_norm |  | 1.0e-07 | 3.8e-08 | yes | 1.8e-07 | 2.4e-07 |
| logits |  | 2.5e-07 | 4.8e-07 | yes | 3.1e-07 | 8.7e-07 |

End to end, plumb picks the same top-1 next token as float64 at 24/24 positions (PyTorch float32: 24/24). Next token after the prompt: ` One`
