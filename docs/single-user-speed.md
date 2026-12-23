# Speed for One Person

Measured on 22 December 2026 on an M5 Pro with 48 GB, macOS 27.3, MLX 0.32.0,
mlx-lm 0.31.3, and mlx-vlm 0.6.13, with
`lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit`. Other work was running on the
Mac, so differences of a few percent are noise.

## Reading prompts: the MLX build for macOS 26.2

MLX includes its kernels for the M5's Neural Accelerators only in the wheels for
macOS 26. The app used to bundle just the macOS 14 wheels, which run everywhere but
never use that hardware. The runtime now carries both builds of the same MLX version,
and `machboost/mlx_build.py` picks one when Python starts. Macs before the M5 and
systems before macOS 26.2 behave as before.

| Case | macOS 14 build | macOS 26 build |
| --- | ---: | ---: |
| 8,192 tokens, read directly | 758 tokens/s | 2,083 tokens/s |
| First token after a 9,483-token prompt | 12.9 s | 4.8 s |
| First token, long prompt through the server | 9.6 s | 3.6 s |
| Decoding, one short chat | 78 tokens/s | 78 tokens/s |

The extra build takes about 180 MB inside the app. Set `MACHBOOST_COMPATIBLE_MLX=1` to
stay on the older one.

## Writing replies: the optional speed add-on

Google publishes a small draft model for Gemma 4 26B
(`google/gemma-4-26B-A4B-it-assistant`, Apache-2.0, 0.87 GB). It guesses the next
tokens, and the main model checks them all in one step. MachBoost offers it on the
Models screen and through `machboost pull MODEL --speed-addon`. It adds about 0.5 GB of
memory and is used only while one request has the model to itself.

| Reply (256 tokens, greedy) | Normal | With add-on |
| --- | ---: | ---: |
| Worked math | 81 tokens/s | 114 tokens/s |
| JSON | 81 tokens/s | 109 tokens/s |
| Python, SQL | 81 tokens/s | 99 tokens/s |
| TypeScript | 80 tokens/s | 90 tokens/s |
| Explanations and stories | 81 tokens/s | 83 to 87 tokens/s |
| Poem | 81 tokens/s | 79 tokens/s |
| After a 9,500-token prompt | 66 tokens/s | 66 tokens/s |

With sampling (temperature 1), the gain ran from none to 35%. On average over ten short
prompts it was 17% for greedy and 12% for sampled replies.

The gain is modest because this model picks different experts for each token: checking
one more token costs about 5 ms next to a normal step of 12 ms. MachBoost measures both
when the model loads and during each reply, chooses how many tokens to guess, and
returns to normal decoding when guessing does not pay. The stock mlx-vlm loop, which
always guesses, was slower than normal decoding in most of these cases.

### Does it change answers?

The main model chooses every token, but the text is not always byte-identical. Checking
several tokens at once rounds differently from one at a time, and this model's 16-bit
scores often tie. Of 20 greedy replies of 256 tokens:

- the same request repeated alone: 20 identical;
- with the add-on: 4 identical;
- while three other people use the model, without the add-on: 3 identical.

At every first difference, the two best tokens were at most 0.625 apart in score, where
the format's own step is 0.125. The add-on therefore varies about as much as sharing
the model already does. Leave it out when exact repeatability matters.

Images, seeded sampling, and requests that share the model use normal decoding.

## Several people at once

Replies of 128 tokens through the server, in tokens per second for everyone together:

| Users | Before | macOS 26 build | With add-on too |
| ---: | ---: | ---: | ---: |
| 1 | 72.8 | 74.2 | 78.9 |
| 4 | 156.1 | 158.2 | 159.9 |
| 8 | 202.4 | 209.1 | 208.9 |
| 16 | 210.4 | 227.1 | 227.2 |

With six replies streaming and a long prompt being read, over five runs before and six
after: a new short chat got its first token after 0.82 to 1.12 s before and 0.77 to
1.03 s after, the long prompt after 37 s before and 27 to 28 s after, and the longest
pause in a stream was 0.33 to 0.37 s before and 0.32 to 0.45 s after. The two longest
pauses came from the first long prompt after a server start.

## Reproduce

`scripts/benchmark_serving.py` runs the server tests (`burst`, `mixed`, `followup`).
`machboost ps` and `/api/metrics` show whether the add-on is on, how many guesses were
right, and its speed.
