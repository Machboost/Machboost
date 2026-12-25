# Serving Benchmark, MachBoost 0.20.0

This benchmark compares MachBoost 0.20.0 with vLLM, Ollama, and the mlx-lm server on one
Mac, when several people or programs use it at once. It was run on December 24, 2026. Raw
rows are in
[`results/serving-benchmark-0.20.0.json`](../results/serving-benchmark-0.20.0.json), and
`scripts/benchmark_serving.py` reproduces them.

## Summary

- When people keep coming and going, MachBoost 0.20.0 produced 61% more tokens per second
  than 0.19.1 with sixteen people and 77% more with thirty-two. vLLM still produced about
  20% more than MachBoost in this test.
- When everyone asks at the same moment, vLLM produced 6% more tokens per second than
  MachBoost with sixteen and thirty-two people. With one and four people, MachBoost
  produced 10% and 5% more than vLLM.
- The first word arrives as soon with MachBoost as with vLLM for one person, sooner for
  four, and later for sixteen and thirty-two.
- A new short chat on a busy Mac started soonest with MachBoost: after 0.23 seconds,
  against 0.41 with Ollama, 2.5 with vLLM, and 3.5 with the mlx-lm server. vLLM read the
  long prompt sooner.

## Setup

- Apple M5 Pro with 48 GB of memory, macOS 27.3.
- MachBoost 0.20.0 and mlx-lm 0.31.3 with MLX 0.32.5, in the package versions that the Mac
  app ships. vLLM 0.35.0 with its Apple plugin vllm-metal 0.35.0, which also uses MLX
  0.32.5. Ollama 0.40.25.
- Llama 3.2 3B: the same 4-bit MLX weights for MachBoost, mlx-lm, and vLLM. Ollama ran its
  own `llama3.2:3b` build, which has different weights and quantization.
- Ollama ran with `OLLAMA_CONTEXT_LENGTH=16384` and `OLLAMA_NUM_PARALLEL=16`, or 32 for the
  test with 32 people. vLLM ran with `--max-model-len 16384`. Everything else was left at
  its default.
- Greedy decoding. Every server ran alone. Two series; both values are given.
- MachBoost and vLLM were measured for this report, one after the other. The rows of Ollama
  and the mlx-lm server are those measured for 0.19.0 earlier the same day, with the same
  versions on the same Mac. They did not run the test with people coming and going.

## People coming and going

Every person asks for a reply of 24 to 256 tokens and asks again as soon as it ends, so
replies keep ending and starting at different moments. Total tokens per second over 25
seconds, after 3 seconds that are not counted. Higher is better.

| Server | 16 people | 32 people |
|---|---:|---:|
| MachBoost 0.20.0 | 1077, 1086 | 1392, 1398 |
| vLLM | 1274, 1303 | 1659, 1681 |
| MachBoost 0.19.1 | 674, 670 | 790, 786 |

MachBoost 0.19.1 copied the memory of every running reply whenever one of them ended or
a new one started, and often ran the replies in two groups, each with its own pass over
the model. MachBoost 0.20.0 writes a new reply into the place of one that ended, and keeps
the replies in one group. Reading the new prompt is still a pass of its own. vLLM reads
new prompts in the same pass that writes the running replies, which is most of the
remaining difference.

## Simultaneous requests

Everyone asks at the same moment, for 128 tokens. Total tokens per second across all
users. Higher is better.

| Server | 1 user | 4 users | 16 users | 32 users |
|---|---:|---:|---:|---:|
| MachBoost 0.20.0 | 130, 131 | 427, 425 | 1270, 1313 | 1682, 1676 |
| vLLM | 121, 118 | 410, 401 | 1384, 1368 | 1789, 1767 |
| Ollama | 112, 112 | 320, 321 | 616, 598 | 237 |
| mlx-lm server | 107, 112 | 329, 325 | 716, 699 | 722 |

The mlx-lm server refused 4 of 64 requests at 16 users and 17 of 64 at 32. The others
answered every request. The mlx-lm rate counts only the replies that arrived.

Seconds until half of the users saw the first word. Lower is better.

| Server | 1 user | 4 users | 16 users | 32 users |
|---|---:|---:|---:|---:|
| MachBoost 0.20.0 | 0.03, 0.03 | 0.05, 0.05 | 0.15, 0.15 | 0.29, 0.29 |
| vLLM | 0.03, 0.03 | 0.06, 0.06 | 0.14, 0.14 | 0.25, 0.25 |
| Ollama | 0.04, 0.04 | 0.09, 0.09 | 0.30, 0.30 | 2.24 |
| mlx-lm server | 0.08, 0.08 | 0.24, 0.25 | 0.87, 0.85 | 1.37 |

MachBoost 0.19.0 needed 0.05, 0.07, 0.18, and 0.33 seconds. Since then a reply starts in
the pass that reads the end of its prompt, and requests that arrive within a fiftieth of
a second of each other are read together.

In these runs one step of sixteen replies took MachBoost as long as it takes mlx-lm
alone, 10.9 milliseconds. What vLLM gains with sixteen and thirty-two people is inside
that step, where it uses its own code for attention.

## Staying responsive

Six replies are streaming when someone sends a prompt of about 9,700 tokens, followed by a
short chat. Times are in seconds. Lower is better.

| Server | Short chat, first word | Longest pause in a streaming reply | Long prompt, first word |
|---|---:|---:|---:|
| MachBoost 0.20.0 | 0.20, 0.25 | 0.30, 0.30 | 4.4, 4.5 |
| Ollama | 0.41, 0.41 | 0.33, 0.34 | 5.0, 5.2 |
| vLLM | 2.38, 2.59 | 0.64, 0.67 | 2.8, 3.0 |
| mlx-lm server | 3.39, 3.62 | 1.24, 1.38 | 4.1, 4.3 |

MachBoost reads short prompts first, and long ones in pieces between which the other
replies continue. That is why its long prompt starts later than vLLM's.

## Follow-up turns

First word in one long conversation, in seconds.

| Server | First turn | Second turn |
|---|---:|---:|
| MachBoost 0.20.0 | 1.38, 1.37 | 0.06, 0.06 |
| vLLM | 1.24, 1.47 | 0.06, 0.05 |
| Ollama | 1.93, 2.06 | 0.06, 0.07 |
| mlx-lm server | 1.45, 1.50 | 0.13, 0.13 |

## Gemma 4 26B

4-bit MLX weights. Eight people coming and going, total tokens per second.

| Server | 8 people |
|---|---:|
| MachBoost 0.20.0 | 209, 209 |
| MachBoost 0.19.1 | 169, 170 |

Most layers of this model keep a sliding window of memory, into which a new reply cannot
be written in place. Its gain comes from keeping the replies in one group. vLLM and Ollama
were not measured with this model.

## Correctness

- With 12 and with 28 people coming and going on Llama 3.2 3B, 280 replies were asked for
  again alone. None belonged to another request. 10 differed in wording from the reply
  given alone, against 12 of 280 with MachBoost 0.19.1.
- Twelve conversations of three turns ran at once, each with a number that only its own
  history held. Every answer had the right number, on Llama 3.2 3B, Qwen3 4B, and
  Gemma 4 26B.
- 48 clients of different kinds ran at once, some of which cancelled, stopped reading, or
  sent invalid values. No well-formed request failed.
- Replies of one token, replies that end at a stop word, and cancelled replies ran
  together with ordinary ones. Each got its own answer.

Batched arithmetic still rounds differently from single requests, so longer replies can
differ in wording. On Gemma 4 26B, 27 of 57 replies differed from the reply given alone,
against 5 of 34 with MachBoost 0.19.1, which ran fewer replies in each group. None
belonged to another request.

## Limits of these results

- This is one machine and short outputs, while other applications were open. Differences
  of a few percent are noise, and the same build measured two percent lower in the evening
  than in the morning.
- Ollama does not run the same weights, so its rows compare products, not engines. Its
  drop at 32 users was not investigated.
- Ollama and the mlx-lm server were not measured again for this report, and not with
  people coming and going.
- vLLM was tested on this Mac only. On servers with NVIDIA or AMD GPUs it is a different
  comparison, which this says nothing about.
- With people coming and going, the first word of a new reply was not measured.
