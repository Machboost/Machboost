# Serving Benchmark, December 22, 2026

This benchmark compares servers on one Mac when several people or programs use
them at once. Raw rows are in
[`results/serving-benchmark-20261222.json`](../results/serving-benchmark-20261222.json),
and `scripts/benchmark_serving.py` reproduces them.

## Setup

- Apple M5 Pro with 48 GB of memory; MLX 0.32.0, mlx-lm 0.31.3, mlx-vlm 0.6.13.
- Llama 3.2 3B: the same 4-bit MLX weights for MachBoost and mlx-lm. Ollama ran
  its own `llama3.2:3b` build, which has different weights and quantization, with
  `OLLAMA_NUM_PARALLEL=16`.
- Gemma 4 26B: 4-bit MLX weights, MachBoost only.
- Greedy decoding, 128 output tokens, and two rounds per level.

## Simultaneous requests

Total tokens per second across all users. Higher is better.

| Server | 1 user | 4 users | 16 users | Failed at 16 users |
|---|---:|---:|---:|---:|
| MachBoost, this branch | 115 | 303 | 309 | 0 of 32 |
| mlx-lm server | 111 | 301 | 324 | 1 of 32 |
| Ollama | 84 | 181 | 213 | 0 of 32 |
| MachBoost 0.17.0 | 121 | 118 | 117 | 7 of 32 |

| Gemma 4 26B | 1 user | 8 users | Failed at 8 users |
|---|---:|---:|---:|
| MachBoost, this branch | 71 | 201 | 0 of 16 |
| MachBoost 0.17.0 | 62 | 60 | 2 of 16 |

## Staying responsive

Six replies are streaming when someone sends a prompt of about 11,000 tokens,
followed by a short chat. Times are in seconds. Lower is better.

| Server | Short chat, first token | Longest pause in a streaming reply | Long prompt, first token |
|---|---:|---:|---:|
| MachBoost, this branch | 0.8 | 0.2 | 11.0 |
| Ollama | 3.0 | 4.1 | 46.3 |
| mlx-lm server | 11.0 | 4.3 | 13.7 |
| MachBoost 0.17.0 | 16.4 | 0.02 | 16.4 |

MachBoost 0.17.0 never paused a reply because it served one request at a time and
made the others wait.

## Follow-up turns

First token for the second turn of one long conversation, in seconds.

| Server and model | First turn | Second turn |
|---|---:|---:|
| MachBoost, this branch, Gemma 4 26B | 10.3 | 0.35 |
| MachBoost 0.17.0, Gemma 4 26B | 10.0 | 10.0 |
| MachBoost, this branch, Llama 3.2 3B | 4.9 | 0.18 |
| MachBoost 0.17.0, Llama 3.2 3B | 4.7 | 0.14 |
| mlx-lm server, Llama 3.2 3B | 5.5 | 0.16 |
| Ollama, Llama 3.2 3B | 15.2 | 0.62 |

## Limits of these results

- Throughput is level with mlx-lm, whose batch generator MachBoost uses. The
  difference between the two at 16 users is within run-to-run variation.
- One user sees no speedup. In these runs a single Llama request was about 5%
  slower than in 0.17.0.
- Batched arithmetic is not bit-identical. In spot checks, answers matched
  single-request output in 7 or 8 of 8 prompts, depending on the model. Each model
  is checked when it loads and falls back to one request at a time if its batched
  probabilities diverge. Requests with images also run alone.
- This is one machine, two models, and short outputs, while other applications
  were open. vLLM was not tested, and multi-Mac pooling was tested only with
  simulated hosts.
