# Serving Benchmark, MachBoost 0.19.0

This benchmark compares MachBoost 0.19.0 with vLLM, Ollama, and the mlx-lm server on one
Mac, when several people or programs use it at once. It was run on December 24, 2026. Raw
rows are in
[`results/serving-benchmark-0.19.0.json`](../results/serving-benchmark-0.19.0.json), and
`scripts/benchmark_serving.py` reproduces them.

## Summary

- With sixteen people at once, MachBoost produced about twice the tokens per second of
  Ollama and 1.8 times those of the mlx-lm server. vLLM produced 8% more than MachBoost.
- A new short chat on a busy Mac started soonest with MachBoost: after 0.23 seconds,
  against 0.41 with Ollama, 2.5 with vLLM, and 3.5 with the mlx-lm server.
- vLLM started answers sooner when the Mac was not busy, and read a long prompt sooner
  while others were writing.
- For one person, all four are close, because they do the same arithmetic.

## Setup

- Apple M5 Pro with 48 GB of memory, macOS 27.3.
- MachBoost 0.19.0 and mlx-lm 0.31.3 with MLX 0.32.5, in the package versions that the Mac
  app ships. vLLM 0.35.0 with its Apple plugin vllm-metal 0.35.0, which also uses MLX
  0.32.5. Ollama 0.40.25.
- Llama 3.2 3B: the same 4-bit MLX weights for MachBoost, mlx-lm, and vLLM. Ollama ran its
  own `llama3.2:3b` build, which has different weights and quantization.
- Ollama ran with `OLLAMA_CONTEXT_LENGTH=16384` and `OLLAMA_NUM_PARALLEL=16`, or 32 for the
  test with 32 people. vLLM ran with `--max-model-len 16384`. Everything else was left at
  its default.
- Greedy decoding and 128 output tokens. Every server ran alone. Two series; both values
  are given, except for 32 people on Ollama and mlx-lm, which ran once.

## Simultaneous requests

Total tokens per second across all users. Higher is better.

| Server | 1 user | 4 users | 16 users | 32 users |
|---|---:|---:|---:|---:|
| MachBoost 0.19.0 | 128, 128 | 416, 424 | 1254, 1303 | 1627, 1673 |
| vLLM | 118, 122 | 402, 413 | 1370, 1383 | 1777, 1768 |
| Ollama | 112, 112 | 320, 321 | 616, 599 | 237 |
| mlx-lm server | 107, 112 | 329, 325 | 716, 699 | 722 |
| MachBoost 0.18.2 | 115, 114 | 306, 305 | 336, 343 | not run |

The mlx-lm server refused 4 of 64 requests at 16 users and 17 of 64 at 32. The others
answered every request. The mlx-lm rate counts only the replies that arrived.

Seconds until half of the users saw the first word. Lower is better.

| Server | 1 user | 4 users | 16 users | 32 users |
|---|---:|---:|---:|---:|
| MachBoost 0.19.0 | 0.05, 0.05 | 0.07, 0.07 | 0.18, 0.18 | 0.33, 0.33 |
| vLLM | 0.03, 0.03 | 0.06, 0.06 | 0.14, 0.14 | 0.25, 0.25 |
| Ollama | 0.04, 0.04 | 0.09, 0.09 | 0.30, 0.30 | 2.24 |
| mlx-lm server | 0.08, 0.08 | 0.24, 0.25 | 0.87, 0.85 | 1.37 |

## Staying responsive

Six replies are streaming when someone sends a prompt of about 9,700 tokens, followed by a
short chat. Times are in seconds. Lower is better.

| Server | Short chat, first word | Longest pause in a streaming reply | Long prompt, first word |
|---|---:|---:|---:|
| MachBoost 0.19.0 | 0.24, 0.23 | 0.30, 0.31 | 4.5, 4.4 |
| Ollama | 0.41, 0.42 | 0.33, 0.35 | 5.0, 5.2 |
| vLLM | 2.58, 2.39 | 0.66, 0.64 | 3.0, 2.8 |
| mlx-lm server | 3.39, 3.62 | 1.24, 1.38 | 4.1, 4.3 |

MachBoost reads short prompts first, and long ones in pieces between which the other
replies continue. That is why its long prompt starts later than vLLM's.

## Follow-up turns

First word in one long conversation, in seconds.

| Server | First turn | Second turn |
|---|---:|---:|
| MachBoost 0.19.0 | 1.42, 1.39 | 0.08, 0.08 |
| vLLM | 1.46, 1.27 | 0.05, 0.05 |
| Ollama | 1.93, 2.06 | 0.06, 0.07 |
| mlx-lm server | 1.45, 1.50 | 0.13, 0.13 |

## Gemma 4 26B

4-bit MLX weights. Total tokens per second.

| Server | 1 user | 8 users | 16 users |
|---|---:|---:|---:|
| MachBoost 0.19.0 | 80 | 242 | 314 |
| MachBoost 0.18.2 | 81 | 207 | not run |

For one person and longer replies of 256 tokens, MachBoost wrote 82 tokens per second and
the mlx-lm server 74, without MachBoost's optional speed add-on. The mlx-lm server wrote
its reasoning and MachBoost wrote the answer, so the text differed. Both needed 6.4 seconds
to start after a prompt of about 14,000 tokens. vLLM and Ollama were not measured with this
model.

## Correctness

- Eight prompts of about 100 to 8,000 tokens gave the same 48 greedy tokens together as alone, on
  Llama 3.2 3B and on Gemma 4 26B.
- Twelve conversations of three turns ran at once, each with a number that only its own
  history held. Every answer had the right number, on Llama 3.2 3B, Qwen3 4B, and
  Gemma 4 26B.
- 48 clients of different kinds ran at once, some of which cancelled, stopped reading, or
  sent invalid values. No well-formed request failed.

Batched arithmetic still rounds differently from single requests, so longer replies can
differ in wording.

## Limits of these results

- This is one machine and short outputs, while other applications were open. Differences
  of a few percent are noise.
- Ollama does not run the same weights, so its rows compare products, not engines. Its
  drop at 32 users was not investigated.
- vLLM was tested on this Mac only. On servers with NVIDIA or AMD GPUs it is a different
  comparison, which this says nothing about.
- MachBoost 0.18.2 was measured earlier the same day with MLX 0.32.2. Part of the gain
  since then comes from the newer MLX.
