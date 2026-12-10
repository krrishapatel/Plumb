Machine: Apple M4, macOS 26.6.2. Workload: 512-token prompt, 128 generated tokens, greedy. Median of 3 runs.

| engine | device | weights | prefill (tok/s) | decode (tok/s) | peak memory (MB) |
|---|---|---|---|---|---|
| plumb | CPU | bf16 | 40 | 16.2 | 1423 |
| plumb | CPU | int8 | 63 | 24.8 | 1649 |
| plumb | CPU | int4 | 63 | 12.3 | 1536 |
| PyTorch | CPU | f32 | 343 | 19.5 | 3163 |
| PyTorch | CPU | bf16 | 47 | 22.8 | 1488 |
| plumb | Metal | bf16 | 749 | 32.9 | 2059 |
| plumb | Metal | int8 | 655 | 42.4 | 1649 |
| plumb | Metal | int4 | 622 | 49.9 | 1538 |
| MLX | Metal | bf16 | 1174 | 51.1 | 1345 |
| MLX | Metal | int8 (bf16 embedding) | 1243 | 66.0 | 1298 |
| MLX | Metal | int4 (bf16 embedding) | 1256 | 81.7 | 1319 |
| MLX | Metal | int4 (MLX default, group 64) | 1319 | 114.7 | 1374 |
