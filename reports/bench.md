Machine: Apple M4, macOS 26.6.2. Workload: 512-token prompt, 128 generated tokens, greedy. Median of 5 runs.

| engine | device | weights | prefill (tok/s) | decode (tok/s) | peak memory (MB) |
|---|---|---|---|---|---|
| plumb | CPU | bf16 | 597 | 26.7 | 1937 |
| plumb | CPU | int8 | 524 | 34.0 | 1361 |
| plumb | CPU | int4 | 526 | 30.7 | 1256 |
| PyTorch | CPU | f32 | 964 | 21.1 | 2312 |
| PyTorch | CPU | bf16 | 65 | 26.2 | 1364 |
| plumb | Metal | bf16 | 575 | 45.9 | 1985 |
| plumb | Metal | int8 | 651 | 75.8 | 1650 |
| plumb | Metal | int4 | 868 | 85.5 | 1539 |
| MLX | Metal | bf16 | 1333 | 48.4 | 1345 |
| MLX | Metal | int8 (bf16 embedding) | 1285 | 67.0 | 1180 |
| MLX | Metal | int4 (bf16 embedding) | 1226 | 74.7 | 1152 |
| MLX | Metal | int4 (MLX default, group 64) | 1444 | 113.6 | 1374 |
