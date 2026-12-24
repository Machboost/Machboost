# Serving Benchmark, December 24, 2026

This benchmark compares the released MachBoost 0.18.2 with the mlx-lm server and with
Ollama on one Mac. It replaces the comparison with MachBoost 0.17 on the website. Raw
rows are in
[`results/serving-benchmark-20261224.json`](../results/serving-benchmark-20261224.json),
and `scripts/benchmark_serving.py` reproduces them.

## Summary

- For one person, MachBoost writes at the speed of MLX. It uses MLX, so this is expected.
- With sixteen people at once, MachBoost and the mlx-lm server produced about the same
  number of tokens. Ollama produced almost twice as many.
- While the Mac was busy, MachBoost answered a new short chat much sooner than the
  mlx-lm server, and made a long prompt wait about twice as long. Ollama was as quick
  as MachBoost for the short chat and did not make the long prompt wait.
- The mlx-lm server refused 15 of 64 connections at sixteen people. MachBoost and
  Ollama answered every request.

## Setup

- Apple M5 Pro with 48 GB of memory, macOS 27.3.
- MachBoost 0.18.2 from PyPI, MLX 0.32.2 (the wheel for macOS 26), and mlx-lm 0.31.3,
  all in the same Python 3.13. Ollama 0.40.25.
- Llama 3.2 3B: the same 4-bit MLX weights for MachBoost and mlx-lm. Ollama ran its own
  `llama3.2:3b` build, which has different weights and quantization, with
  `OLLAMA_NUM_PARALLEL=16` and `OLLAMA_CONTEXT_LENGTH=16384`.
- Gemma 4 26B: 4-bit MLX weights, MachBoost and mlx-lm.
- Greedy decoding and 128 output tokens. Every server ran alone, with default settings
  apart from those named above. The whole series ran twice; both values are given.

## Simultaneous requests, Llama 3.2 3B

Total tokens per second across all users. Higher is better.

| Server | 1 user | 4 users | 16 users | Failed at 16 users |
|---|---:|---:|---:|---:|
| MachBoost 0.18.2 | 115, 114 | 306, 305 | 336, 343 | 0 of 64 |
| mlx-lm server | 112, 113 | 319, 288 | 355, 345 | 15 of 64 |
| Ollama | 113, 113 | 325, 328 | 620, 628 | 0 of 64 |

The mlx-lm server's failures were connections it refused or closed (`Broken pipe`,
`Invalid argument`); its rate counts only the replies that arrived.

## Staying responsive, Llama 3.2 3B

Six replies are streaming when someone sends a prompt of about 11,000 tokens, followed
by a short chat. Times are in seconds. Lower is better.

| Server | Short chat, first token | Longest pause in a streaming reply | Long prompt, first token |
|---|---:|---:|---:|
| MachBoost 0.18.2 | 0.60, 0.64 | 0.72, 0.20 | 9.3, 8.3 |
| mlx-lm server | 3.55, 3.07 | 1.30, 1.92 | 4.3, 4.4 |
| Ollama | 0.43, 0.35 | 0.33, 0.33 | 4.9, 4.9 |

MachBoost reads a long prompt in pieces so that other requests can run in between.
That is why its short chat starts sooner than on the mlx-lm server, and why its long
prompt starts later.

## Follow-up turns, Llama 3.2 3B

First token for the second turn of one long conversation, in seconds.

| Server | First turn | Second turn |
|---|---:|---:|
| MachBoost 0.18.2 | 1.5, 1.6 | 0.18, 0.18 |
| mlx-lm server | 1.6, 1.7 | 0.15, 0.15 |
| Ollama | 1.9, 2.1 | 0.06, 0.07 |

## Gemma 4 26B, one request alone

| Server | Writing, tokens per second | First token after a prompt of about 14,000 tokens |
|---|---:|---:|
| MachBoost 0.18.2 | 82.5, 82.1, 81.1 | 6.8 s, 6.9 s |
| mlx-lm server | 74.2, 74.3, 73.7 | 6.8 s, 7.0 s |

With eight people at once MachBoost produced 207 tokens per second on this model, with
no failed requests. The mlx-lm server was not measured at eight people.

## Limits of these results

- This is one machine, two runs, two models, and short outputs, while other
  applications were open. Differences of a few percent are noise.
- Ollama does not run the same weights, so its rows compare products, not engines.
- With these settings Ollama reported 32 GB of memory in use for the 3B model. The
  memory of MachBoost and of the mlx-lm server was not measured.
- In the Gemma comparison the mlx-lm server wrote its reasoning and MachBoost wrote the
  answer, so the two wrote different text. The rate counts tokens of either kind.
- Ollama's results differ from those of December 22, where it was slower in every test.
  The notes of that run name an older Ollama (0.40.22) and no context length setting.
  The cause of the difference was not investigated.
- vLLM was not tested.
