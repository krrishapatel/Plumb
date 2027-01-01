Model: {'hidden': 64, 'layers': 2, 'heads': 4, 'kv_heads': 2, 'inter': 96}, vocab 400, batch 2 x 24 tokens. Errors are relative to PyTorch float64.
A row passes if plumb's error is at most 4x PyTorch float32's (or below 1e-06).
Rows are in the order plumb's backward pass computes them.

| gradient of | plumb error | PyTorch f32 error | ok |
|---|---|---|---|
| loss | 7.1e-09 | 8.7e-08 | yes |
| logits | 7.5e-08 | 7.3e-08 | yes |
| final_norm | 3.3e-07 | 1.0e-06 | yes |
| model.norm.weight | 3.5e-07 | 5.0e-07 | yes |
| layers.1.out | 2.6e-07 | 7.8e-07 | yes |
| layers.1.act | 1.9e-07 | 4.3e-07 | yes |
| model.layers.1.mlp.down_proj.weight | 4.4e-07 | 4.8e-07 | yes |
| layers.1.gate | 2.6e-07 | 4.5e-07 | yes |
| layers.1.up | 3.1e-07 | 4.9e-07 | yes |
| model.layers.1.mlp.gate_proj.weight | 3.3e-07 | 4.0e-07 | yes |
| model.layers.1.mlp.up_proj.weight | 3.5e-07 | 4.3e-07 | yes |
| layers.1.post_norm | 3.0e-07 | 5.1e-07 | yes |
| model.layers.1.post_attention_layernorm.weight | 2.9e-07 | 5.2e-07 | yes |
| layers.1.mid | 2.7e-07 | 7.7e-07 | yes |
| layers.1.attn_context | 2.4e-07 | 4.5e-07 | yes |
| model.layers.1.self_attn.o_proj.weight | 4.6e-07 | 5.7e-07 | yes |
| layers.1.q_proj | 3.0e-07 | 6.2e-07 | yes |
| layers.1.k_proj | 3.9e-07 | 4.9e-07 | yes |
| layers.1.v_proj | 2.9e-07 | 3.6e-07 | yes |
| model.layers.1.self_attn.q_proj.weight | 4.9e-07 | 7.3e-07 | yes |
| model.layers.1.self_attn.k_proj.weight | 3.8e-07 | 7.1e-07 | yes |
| model.layers.1.self_attn.v_proj.weight | 3.6e-07 | 5.1e-07 | yes |
| layers.1.input_norm | 4.0e-07 | 6.7e-07 | yes |
| model.layers.1.input_layernorm.weight | 4.1e-07 | 4.9e-07 | yes |
| layers.0.out | 3.6e-07 | 8.6e-07 | yes |
| layers.0.act | 3.1e-07 | 5.3e-07 | yes |
| model.layers.0.mlp.down_proj.weight | 3.3e-07 | 3.3e-07 | yes |
| layers.0.gate | 3.4e-07 | 5.4e-07 | yes |
| layers.0.up | 2.4e-07 | 6.4e-07 | yes |
| model.layers.0.mlp.gate_proj.weight | 4.2e-07 | 4.7e-07 | yes |
| model.layers.0.mlp.up_proj.weight | 2.8e-07 | 5.7e-07 | yes |
| layers.0.post_norm | 2.9e-07 | 5.4e-07 | yes |
| model.layers.0.post_attention_layernorm.weight | 3.5e-07 | 7.2e-07 | yes |
| layers.0.mid | 3.5e-07 | 9.2e-07 | yes |
| layers.0.attn_context | 3.7e-07 | 4.9e-07 | yes |
| model.layers.0.self_attn.o_proj.weight | 3.0e-07 | 4.4e-07 | yes |
| layers.0.q_proj | 5.5e-07 | 5.5e-07 | yes |
| layers.0.k_proj | 6.5e-07 | 9.0e-07 | yes |
| layers.0.v_proj | 4.4e-07 | 5.7e-07 | yes |
| model.layers.0.self_attn.q_proj.weight | 5.8e-07 | 5.6e-07 | yes |
| model.layers.0.self_attn.k_proj.weight | 4.2e-07 | 8.1e-07 | yes |
| model.layers.0.self_attn.v_proj.weight | 3.9e-07 | 4.5e-07 | yes |
| layers.0.input_norm | 3.5e-07 | 6.7e-07 | yes |
| model.layers.0.input_layernorm.weight | 5.3e-07 | 5.0e-07 | yes |
| embed | 3.3e-07 | 7.4e-07 | yes |
| model.embed_tokens.weight | 3.4e-07 | 4.0e-07 | yes |

AdamW, 5 steps at lr 0.01 with clipping and weight decay: the change in each of 20 weights. 20/20 pass. Worst: model.layers.1.mlp.down_proj.weight, plumb error 8.2e-05, PyTorch f32 error 3.7e-05.
Loss over those steps, plumb: 5.9942, 5.2249, 4.8516, 4.2140, 3.7504; PyTorch f64: 5.9942, 5.2249, 4.8516, 4.2140, 3.7504

PASS: loss, 45 gradients and 20 AdamW updates.

Planted bugs (PLUMB_PLANT_BUG):

| bug | first failing check | expected | caught |
|---|---|---|---|
| rms_norm_mean | layers.1.out | layers.1.out | yes |
| silu_derivative | layers.1.gate | layers.1.gate | yes |
| softmax_rowsum | layers.1.q_proj | layers.1.q_proj | yes |
| rope_direction | layers.1.q_proj | layers.1.q_proj | yes |
| gqa_sum | layers.1.k_proj | layers.1.k_proj | yes |
| tied_head | model.embed_tokens.weight | model.embed_tokens.weight | yes |
