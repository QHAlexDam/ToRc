# Performance

How fast ToRc runs on the machines it was built and tested on: one section per model, one table per machine. Each
cell is **read / write** in tokens per second: read is the prompt (prefill), write is the reply (decode). The columns
are the prompt length, from a short question to 128k tokens of text.

These are indicative. Every machine differs (memory speed, cooling, what else is running, drivers), so results may
vary. [RESULTS.md](RESULTS.md) explains how to measure your own machine and contribute your numbers, if you wish.

All values were measured through `torc-server`, warm (the first request, which may be slower, thrown away), with the
server's own timings, 128-token replies (1,024 at 32k and up, except on the laptop) and the texts in `tools/bench/`.
Each figure is the median of several warm requests (the 128k figures are single requests). NPU rows are from the
second session on, once the NPU has its usage file. llama.cpp is shown on the CPU only, as a
like-for-like comparison: ToRc does not put experts on the GPU yet (it is on the roadmap), and its GPU tier is
configured to take a share of a long prompt's attention only. The two-machine tables for the Snapdragons are ToRc only,
since llama.cpp's RPC is not a directly comparable setup. Write speed will depend on how predictable the reply is:
code, prose and so on will produce different speeds.

Modes (0.1.16): a **CPU** row is the default, bit-exact mode (the same answers as 0.1.15 bit for bit), not fast mode.
A **fast mode** row has `TORC_CPU_FAST=1` (the Fast mode switch on the app's Load screen): on ARM, Qwen4's attention
and indexer score in 8-bit integers and its mixers read their input at 8 bits, a rounding-level change (on x86 only
the indexer changes). An **NPU** row has the NPU on, which
is not bit-exact either: against Qwen's own BF16 weights on a 4,096-token text the GSQ file measures a KL divergence
of 0.372 on the CPU, 0.378 with the NPU on and 0.382 in fast mode (one text, one file). Qwen4 files write with their
own draft block on (it checks every drafted token, so the default mode's replies are the same text as without it).
A **drafts off** row has `TORC_MTP=0`: the prompt reads a little faster, because the draft block no longer reads it
too, and the reply writes slower.

The **Version** column is the ToRc release each row was measured with. Rows from an earlier release have not been
measured again since; the models at the top of this page were measured with 0.1.16. A llama.cpp row gives the date
it was measured instead. A cell with "-" is a size that was not measured for that row.

## Qwen4-35B-A3B GSQ-RCO (IQ3_XXS)

ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF (experts IQ2_XXS, IQ3_XXS and IQ3_S, attention K and V in BF16), converted with
`torc convert-gguf`. Tuned with Auto-tune.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 99.7 / 25.7 | 103 / 30.9 | 98.1 / 32.5 | 94.7 / 28.8 | 91.0 / 33.9 | 86.5 / 24.1 | ToRc 0.1.16 |
| CPU, drafts off | 102 / 25.2 | 104 / 25.2 | 99.3 / 24.3 | 96.4 / 24.1 | 93.2 / 23.8 | 87.9 / 22.7 | ToRc 0.1.16 |
| CPU, fast mode | 109 / 26.5 | 113 / 29.5 | 110 / 37.5 | 109 / 29.2 | 108 / 33.3 | 108 / 24.1 | ToRc 0.1.16 |
| CPU + NPU | 223 / 24.7 | 248 / 32.0 | 250 / 28.2 | 234 / 27.2 | 249 / 30.7 | 244 / 24.5 | ToRc 0.1.16 |
| CPU + NPU, drafts off | 246 / 24.7 | 262 / 24.9 | 263 / 22.3 | 237 / 23.0 | 255 / 22.6 | 247 / 22.5 | ToRc 0.1.16 |
| CPU + NPU, fast mode | 223 / 26.2 | 240 / 35.5 | 247 / 33.5 | 230 / 26.5 | 246 / 34.7 | 242 / 27.5 | ToRc 0.1.16 |
| llama.cpp (CPU, 8 threads) | 49.8 / 20.7 | 50.0 / 20.4 | 48.9 / 19.0 | 47.2 / 18.1 | 44.5 / 17.0 | 39.9 / 16.9 | llama.cpp, 11 Dec |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 131 / 31.2 | 153 / 43.1 | 170 / 40.0 | 168 / 37.9 | 165 / 38.8 | 156 / 30.4 | ToRc 0.1.16 |
| CPU, fast mode | 143 / 34.5 | 172 / 40.4 | 191 / 41.5 | 194 / 37.5 | 194 / 39.9 | 193 / 32.4 | ToRc 0.1.16 |
| CPU + NPU | 264 / 34.1 | 266 / 37.7 | 397 / 40.1 | 391 / 38.7 | 423 / 29.9 | 414 / 32.7 | ToRc 0.1.16 |
| CPU + NPU, fast mode | 243 / 22.4 | 252 / 21.2 | 375 / 39.6 | 394 / 37.3 | 384 / 25.4 | 415 / 31.8 | ToRc 0.1.16 |
| CPU + NPU, drafts off | 266 / 25.1 | 314 / 24.7 | 405 / 23.2 | 400 / 23.6 | 428 / 23.5 | 406 / 22.5 | ToRc 0.1.16 |
| CPU, drafts off | 130 / 24.8 | 162 / 25.2 | 173 / 24.2 | 169 / 24.3 | 167 / 22.1 | 158 / 23.1 | ToRc 0.1.16 |

Two conversations at once on the pair (`TORC_SLOTS=2`, two 512-token code replies at the same time), tokens per
second written between them. By the clock (1,024 tokens over the time both took): 56.6 on the CPU, 62.8 in fast mode,
56.5 with the NPU on. Each conversation's own speed added together: 61.1, 67.0 and 59.8. Medians of two runs, ToRc
0.1.16. The same test on 0.1.15, the same day: 51.0 by the clock, 51.4 added together.

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 112 / 22.6 | 120 / 29.0 | 117 / 29.5 | 113 / 24.1 | 108 / 22.5 | 102 / 20.4 | ToRc 0.1.16 |
| llama.cpp (CPU, 16 threads) | 97.8 / 20.4 | 99.1 / 20.1 | 97.4 / 19.2 | 92.6 / 18.5 | 85.8 / 18.1 | 74.5 / 17.7 | llama.cpp, 11 Dec |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

This laptop's runs scatter by about 8% from one to the next.

| | short | 1k | 4k | 8k | 16k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 70.9 / 11.8 | 66.9 / 17.7 | 68.7 / 15.7 | 70.3 / 15.0 | 62.7 / 18.6 | ToRc 0.1.16 |

## Qwen4-35B-A3B (Q4_K_M)

Qwen's Q4_K_M GGUF, converted with `torc convert-gguf`. Tuned with Auto-tune on each machine (where the defaults were
already the best it found, the rows are the same as untuned).

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 92.1 / 25.0 | 93.7 / 24.9 | 88.9 / 23.8 | 86.9 / 23.7 | 83.6 / 23.3 | 79.8 / 22.7 | ToRc 0.1.16 |
| CPU, fast mode | 95.4 / 25.2 | 97.7 / 25.3 | 94.9 / 22.6 | 94.5 / 23.3 | 93.5 / 23.1 | 92.6 / 22.6 | ToRc 0.1.16 |
| CPU + NPU | 180 / 24.9 | 185 / 24.8 | 178 / 23.1 | 176 / 23.0 | 172 / 22.1 | 168 / 22.4 | ToRc 0.1.16 |
| CPU + GPU (Adreno X1-45) | 90.0 / 24.3 | 91.8 / 24.6 | 86.6 / 24.2 | 84.5 / 23.9 | 80.2 / 23.3 | 75.1 / 21.9 | ToRc 0.1.12 |
| CPU + NPU + GPU (Adreno X1-45) | 99.4 / 24.8 | 101 / 25.0 | 94.6 / 23.8 | 91.6 / 23.4 | 87.3 / 23.0 | 81.3 / 21.7 | ToRc 0.1.12 |
| llama.cpp (CPU, 8 threads) | 79.0 / 18.9 | 87.7 / 19.8 | 88.2 / 19.3 | 84.0 / 18.0 | 76.0 / 16.5 | 63.6 / 17.1 | llama.cpp, 6 Dec |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 142 / 22.9 | 156 / 23.0 | 159 / 21.5 | 156 / 21.3 | 147 / 21.1 | 138 / 19.8 | ToRc 0.1.12 |
| CPU + NPU | 153 / 23.1 | 165 / 22.6 | 174 / 22.2 | 169 / 21.9 | 160 / 21.0 | 149 / 20.2 | ToRc 0.1.12 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

The model (about 33 GB) is bigger than this laptop's memory, so part of it is read from the SSD as it goes.

| | short | 1k | 4k | 8k | 16k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 58.3 / 11.4 | 58.5 / 10.5 | 58.9 / 10.4 | 58.2 / 10.4 | 57.0 / 10.1 | ToRc 0.1.12 |
| CPU + GPU (Radeon 780M, integrated) | 42.9 / 6.2 | 51.8 / 8.0 | 58.3 / 10.0 | 56.0 / 9.8 | 51.2 / 9.6 | ToRc 0.1.12 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | - | - | 110 / 17.0 | - | 103 / 16.8 | - | ToRc 0.1.16 |
| CPU, 16 threads | 123 / 20.5 | 125 / 20.5 | 121 / 20.0 | 118 / 19.9 | 113 / 19.7 | 106 / 19.2 | ToRc 0.1.12 |
| CPU + GPU (Radeon AI PRO R9700*), 16 threads | 122 / 20.5 | 125 / 20.5 | 120 / 20.1 | 119 / 20.0 | 115 / 19.7 | 109 / 19.2 | ToRc 0.1.12 |
| llama.cpp (CPU, 16 threads) | 95.8 / 17.7 | - | - | - | 82.5 / 16.0 | - | llama.cpp, 6 Dec |

*The R9700 takes a share of attention only; the experts stay on the CPU.

The 0.1.16 row was measured at 4k and 16k only. On the same day the released 0.1.12 read 104 and 97 and wrote 17.0 and
16.8 on this machine, so the 0.1.12 rows above reflect a faster day for it.

## Qwen4-35B-A3B UD-IQ2_XXS

Unsloth's UD-IQ2_XXS GGUF (two parts, 23.4 GB), converted with `torc convert-gguf`. Tuned with Auto-tune for each
row (on the CPU it kept the defaults; with the NPU it chose blocks of 256). It needs 0.1.15 or later: 0.1.14 stops at
the first token on this file.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 85.2 / 29.0 | 86.8 / 31.7 | 83.1 / 32.5 | 80.6 / 28.7 | 77.6 / 25.2 | 74.2 / 23.7 | ToRc 0.1.16 |
| CPU, fast mode | 85.3 / 26.2 | 86.9 / 31.0 | 85.1 / 27.4 | 84.8 / 27.8 | 84.3 / 25.7 | 83.6 / 22.4 | ToRc 0.1.16 |
| CPU + NPU | 226 / 25.1 | 248 / 34.1 | 244 / 32.1 | 224 / 25.5 | 244 / 23.4 | 240 / 23.3 | ToRc 0.1.16 |
| CPU + NPU, fast mode | 232 / 23.5 | 244 / 30.8 | 244 / 27.3 | 226 / 26.5 | 245 / 23.2 | 240 / 23.4 | ToRc 0.1.16 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 104 / 20.9 | 110 / 25.2 | 107 / 24.5 | 104 / 24.3 | 99.9 / 19.1 | 94.0 / 18.5 | ToRc 0.1.16 |

## Qwen3.8 Flash Next on two boxes!!! (IQ4_NL)

Read / write, tokens per second. A 107 GB model on machines with less memory than that: the experts that don't fit
are read from the SSD as they are needed, so on two mini PCs with 64 GB of RAM between them, and on one machine with
32 GB or 96 GB. ggml-org's IQ4_NL file (Qwen3.8-Flash-Next-IQ4_NL), converted with `torc convert-gguf`; the GGUF has
no MTP block, so drafting uses one from a Q8_0 file of its own (`TORC_MTP_FILE`). One measured run a size (each takes
minutes on this model).

**Two Snapdragon X mini PCs (X1-26-100, 8 cores, 32 GB each) over USB4**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU + NPU | 81.0 / 18.4 | 103 / 16.3 | 131 / 17.4 | 74.5 / 14.1 | 129 / 14.4 | 117 / 16.0 | ToRc 0.1.16 |
| CPU + NPU | 64.3 / 19.7 | 75.5 / 18.1 | 77.1-89.8 / 16.3-17.0 | 63.0 / 14.6 | 79.1 / 14.3 | 73.0 / 14.5 | ToRc 0.1.15 |

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB**

The whole 107 GB on one 32 GB box, CPU only (with the NPU on, its copies of the busiest weights leave too little memory
for the expert cache, and writing falls below 1 token a second). Same settings as the pair.

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 29.5 / 9.1 | 31.2 / 7.7 | 30.7 / 7.4 | 28.3 / 7.0 | 29.0 / 7.4 | 28.0 / 9.3 | ToRc 0.1.16 |
| CPU | - | - | 30.0 / 7.1 | - | 28.2 / 7.2 | - | ToRc 0.1.15 |

0.1.15 was measured at 4k and 16k only, the same day. On one box this model waits mostly on the SSD, so the two
releases are close.

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, 16 threads**

The experts that don't fit in memory are read from the SSD as they are needed. On this machine the drafts from the MTP
file give no gain in writing, so the plain rows are the ones to compare.

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 53.7 / 9.8 | 54.5 / 9.7 | 52.2 / 9.5 | 51.7 / 9.5 | 50.2 / 9.3 | 47.8 / 9.3 | ToRc 0.1.16 |
| CPU, drafts on (MTP file) | 51.1 / 10.1 | 49.9 / 7.2 | 51.7 / 9.1 | 51.2 / 9.8 | 48.2 / 9.0 | 47.5 / 9.4 | ToRc 0.1.16 |
| CPU | 54.4 / 11.4 | 55.5 / 11.4 | 53.7 / 11.2 | 52.8 / 11.2 | 51.2 / 11.0 | 48.8 / 10.7 | ToRc 0.1.12 |
| CPU + GPU (Radeon AI PRO R9700*) | 54.4 / 11.4 | 55.5 / 11.3 | 53.8 / 11.2 | 50.7 / 11.1 | 49.2 / 11.0 | 47.0 / 10.7 | ToRc 0.1.12 |

*The R9700 takes a share of attention only; the experts stay on the CPU.

Measured again on 16 Dec 2026 beside the released 0.1.12 on the same setup, 4k and 16k: 0.1.16 reads 47-52 tok/s against
0.1.12's 46-47 and writes 9.1-9.8 against 8.6-9.3, so the 0.1.12 rows above reflect a faster day for this machine.

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600**

The whole 107 GB on a 32 GB laptop, CPU only, drafting with the MTP file, the pair's cache and read-ahead settings.
0.1.15 was measured at 4k and 16k only.

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 24.5 / 6.7 | 25.8 / 6.2 | 24.9 / 5.3 | 23.6 / 5.0 | 22.5 / 4.6 | 21.3 / 5.5 | ToRc 0.1.16 |
| CPU | - | - | 23.1 / 5.7 | - | 22.1 / 4.1 | - | ToRc 0.1.15 |

## Inkling 2 Mini (IQ4_NL)

ggml-org's IQ4_NL file, converted with `torc convert-gguf`. Attention keeps an int8 cache (the default for Inkling,
see `TORC_KV`), and the sliding-window layers keep only their window. Replies are 128 tokens at every length here,
and the figures up to 4k are the average of two warm requests (single requests from 8k). llama.cpp was measured to
8k only.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 76.3 / 18.7 | 74.2 / 17.9 | 67.5 / 17.1 | 64.8 / 16.1 | 58.9 / 14.6 | 52.3 / 12.4 | ToRc 0.1.9 |
| CPU + NPU | 89.2 / 18.4 | 83.2 / 17.6 | 75.4 / 16.9 | 75.4 / 16.1 | 66.6 / 14.4 | 57.8 / 12.3 | ToRc 0.1.9 |
| llama.cpp (CPU) | 56.3 / 13.3 | 52.4 / 12.1 | 48.5 / 9.8 | 47.2 / 7.4 | - | - | llama.cpp, 27 Nov |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 105.5 / 17.2 | 116.2 / 16.7 | 126.1 / 16.2 | 122.8 / 15.4 | 115.7 / 14.2 | 102.5 / 11.9 | ToRc 0.1.9 |
| CPU + NPU | 119.5 / 16.8 | 124.9 / 17.0 | 134.8 / 15.9 | 138.7 / 15.4 | 123.3 / 13.9 | 108.4 / 12.0 | ToRc 0.1.9 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 61.5 / 11.6 | 59.5 / 11.4 | 55.3 / 11.2 | 55.1 / 10.9 | 52.2 / 10.4 | 46.7 / 9.2 | ToRc 0.1.9 |
| CPU + GPU (Radeon 780M, integrated) | 58.3 / 11.3 | 59.4 / 11.4 | 59.2 / 11.1 | 57.1 / 10.4 | 53.6 / 10.1 | 50.0 / 9.1 | ToRc 0.1.9 |
| llama.cpp (CPU) | 36.2 / 10.0 | 33.8 / 9.4 | 32.2 / 8.6 | 31.6 / 7.5 | - | - | llama.cpp, 27 Nov |

The RTX 4070 measured slower than the CPU alone for Inkling's attention on this laptop, so ToRc switches it off.

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, ToRc at 8 threads**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 80.9 / 15.8 | 81.8 / 15.5 | 76.7 / 15.1 | 75.0 / 14.7 | 71.1 / 13.9 | 65.5 / 12.1 | ToRc 0.1.9 |
| CPU + GPU (Radeon AI PRO R9700*) | 78.9 / 15.7 | 81.1 / 15.5 | 80.3 / 15.1 | 81.0 / 14.5 | 80.1 / 13.8 | 79.0 / 12.3 | ToRc 0.1.9 |
| llama.cpp (CPU, 8 threads: its best write) | 58.3 / 12.6 | 56.4 / 12.0 | 52.5 / 11.0 | 49.6 / 10.1 | - | - | llama.cpp, 27 Nov |
| llama.cpp (CPU, 32 threads: its best read) | 80.2 / 10.3 | 79.8 / 9.7 | 73.8 / 9.0 | 69.1 / 8.6 | - | - | llama.cpp, 27 Nov |

*The R9700 takes a share of attention only; the experts stay on the CPU.

## Ling-3.0-tiny (Q4_K_M)

inclusionAI's Q4_K_M file, converted with `torc convert-gguf`. Replies are 128 tokens, and the figures up to 4k are
the average of two warm requests (single requests from 8k; on the 13900K, two runs of each). Ling ends its reply early
on the 16k text (after 38 tokens) and almost at once on the 32k text, so the 16k write figure is from 38 tokens and
there is none at 32k. On the 13900K, llama.cpp was measured to 8k only.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 305 / 87.9 | 301 / 95.7 | 246 / 84.3 | 194 / 71.2 | 139 / 55.9 | 88.0 / - | ToRc 0.1.10 |
| CPU + NPU | 335 / 88.0 | 333 / 92.4 | 288 / 83.0 | 227 / 70.4 | 165 / 55.8 | 106 / - | ToRc 0.1.10 |
| llama.cpp (CPU) | 304 / 58.9 | 302 / 55.5 | 253 / 38.2 | 207 / 26.2 | 152 / 15.7 | 98.5 / - | llama.cpp, 1 Dec |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, ToRc at 8 threads**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 418 / 77.7 | 442 / 80.1 | 394 / 77.2 | 327 / 70.2 | 243 / 61.2 | 160 / - | ToRc 0.1.10 |
| llama.cpp (CPU, 8 threads) | 405 / 56.1 | 432 / 54.2 | 342 / 43.0 | 275 / 34.6 | - | - | llama.cpp, 1 Dec |
| llama.cpp (CPU, 24 threads: its default, and its best) | 467 / 56.5 | 467 / 55.7 | 375 / 48.3 | 298 / 41.1 | - | - | llama.cpp, 1 Dec |

## Qwen3.6-35B-A3B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | 128k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 169 / 54 | 173 / 63 | 156 / 53 | 134 / 56 | 117 / 38 | 96 / 29 | 39.8 / 12.4 | ToRc 0.1.4 |
| CPU + NPU | 316 / 52 | 312 / 61.2 | 283 / 57 | 229 / 54.5 | 187 / 45 | 127 / 30 | 43.1 / 12.7 | ToRc 0.1.4 |
| CPU + GPU (Adreno X1-45) | 181 / 54 | 179 / 60 | 163 / 53 | 151 / 55 | 131 / 44 | 108 / 30 | 45.2 / 12.5 | ToRc 0.1.4 |
| CPU + NPU + GPU (Adreno X1-45) | 302 / 53 | 307 / 62.3 | 283 / 55.7 | 239 / 54.8 | 203 / 44 | 141 / 30.2 | 48 / 11 | ToRc 0.1.4 |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k | 128k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 263 / 55 | 282 / 59 | 308 / 52 | 275 / 52 | 235 / 38 | 177 / 29 | 72.0 / 10.4 | ToRc 0.1.4 |
| CPU + NPU | 358 / 53 | 374 / 61 | 406 / 56 | 357 / 55 | 286 / 42 | 207 / 30 | 77.2 / 10.1 | ToRc 0.1.4 |
| CPU + GPU (Adreno X1-45) | 272 / 52 | 285 / 60 | 307 / 51 | 282 / 48 | 247 / 38 | 191 / 30 | 81.3 / 10.2 | ToRc 0.1.4 |
| CPU + NPU + GPU (Adreno X1-45) | 352 / 52 | 378 / 59 | 406 / 54 | 370 / 55 | 310 / 40 | 229 / 30 | 86.7 / 11.3 | ToRc 0.1.4 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 172 / 34.2 | 178 / 32.4 | 167 / 35.7 | 151 / 51.9 | 130 / 26.4 | 100 / 22.8 | ToRc 0.1.3 |
| CPU + GPU (RTX 4070 Laptop) | 170 / 33.4 | 177 / 34.7 | 166 / 39.4 | 152 / 51.9 | 147 / 27.0 | 144 / 23.3 | ToRc 0.1.3 |
| CPU + GPU (Radeon 780M, integrated) | 171 / 34.3 | 177 / 32.8 | 166 / 35.4 | 159 / 51.8 | 149 / 25.2 | - | ToRc 0.1.3 |
| llama.cpp (CPU) | 119 / 19.9 | 124 / 19.9 | 122 / 17.9 | 112 / 15.9 | 98.3 / 10.1 | 80.1 / 4.7 | llama.cpp, 16 Nov |

**Desktop: Core i5-12600K (6P + 4E), 64 GB DDR5-5800, RTX 3060 12 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 190 / 40 | 195 / 40 | 182 / 41 | 164 / 51 | 140 / 28 | 107 / 22 | ToRc 0.1.0 |
| CPU + GPU (RTX 3060) | 192 / 39 | 197 / 41 | 183 / 43 | 170 / 51 | 161 / 27 | 147 / 22 | ToRc 0.1.0 |
| llama.cpp (CPU) | 112 / 24 | 112 / 23 | 107 / 21 | 101 / 18 | 90 / 14 | 74 / 9 | llama.cpp, 15 Nov |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, 8 threads for both engines**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 252 / 43.8 | 259 / 52.7 | 243 / 44.2 | 221 / 47.9 | 191 / 43.4 | 148 / 31.7 | ToRc 0.1.3 |
| CPU, drafts off | 253 / 32.7 | 264 / 32.7 | 248 / 32 | 224 / 31.1 | 194 / 29.4 | 149 / 26.1 | ToRc 0.1.1 |
| CPU + GPU (Radeon AI PRO R9700*) | 253 / 42.6 | 262 / 52.6 | 246 / 47.2 | 250 / 51.5 | 252 / 36.4 | 245 / 32.4 | ToRc 0.1.3 |
| llama.cpp (CPU) | 143 / 26.5 | 154 / 26.4 | 143 / 24.2 | 133 / 21.1 | 116 / 15.6 | 91.4 / 7.5 | llama.cpp, 16 Nov |
| llama.cpp (CPU, drafts on) | 151 / 25.3 | 152 / 34.1 | 143 / 23.6 | 132 / 23.4 | 113 / 16.1 | 88.4 / 4.1 | llama.cpp, 16 Nov |

*The R9700 takes a share of attention only; the experts stay on the CPU.

## Qwen3.6-35B-A3B (UD-IQ2_M)

Unsloth's UD-IQ2_M GGUF (experts IQ2_XXS and IQ3_XXS), converted with `torc convert-gguf`. Tuned with Auto-tune.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 160 / 40.2 | 162 / 40.3 | 151 / 38.1 | 139 / 35.8 | 118 / 31.7 | 91.1 / 26.0 | ToRc 0.1.14 |
| llama.cpp (CPU, 8 threads) | 72.4 / 27.1 | 72.5 / 26.5 | 70.3 / 21.7 | 67.2 / 15.9 | 62.0 / 9.3 | 53.0 / 4.9 | llama.cpp, 11 Dec |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 289 / 31.3 | 287 / 33.7 | 277 / 31.4 | 249 / 31.1 | 209 / 29.0 | 165 / 25.9 | ToRc 0.1.14 |
| llama.cpp (CPU, 16 threads) | 129 / 27.2 | 131 / 26.9 | 126 / 24.2 | 117 / 21.1 | 109 / 16.8 | 90.8 / 10.2 | llama.cpp, 11 Dec |

## Qwen3-30B-A3B-Instruct-2507 (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 177 / 43.2 | 177 / 42.9 | 125 / 32.8 | 89.9 / 25.6 | 58.2 / 17.9 | 33.7 / 11 | ToRc 0.1.0 |
| CPU + NPU | 195 / 44 | 201 / 44 | 135 / 33 | 94 / 26 | 59 / 18 | 34 / 11 | ToRc 0.1.0 |
| llama.cpp (CPU) | 127 / 30.6 | 119 / 28.1 | 71.4 / 13.2 | 45.7 / 5.1 | 26.2 / 2 | 14.2 / 0.9 | llama.cpp, 15 Nov |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 179 / 26.7 | 174 / 26.4 | 126 / 23 | 92.5 / 19.7 | 60.9 / 15.5 | 36.2 / 10.8 | ToRc 0.1.4 |
| CPU + GPU (RTX 4070 Laptop) | 180 / 26.6 | 177 / 26.5 | 128 / 23.1 | 130 / 19.6 | 105 / 15.4 | 72.9 / 10.7 | ToRc 0.1.4 |
| llama.cpp (CPU) | 117 / 22.2 | 119 / 21.3 | 92.8 / 12.4 | 59.9 / 6.4 | 43.1 / 2.8 | 25.3 / 1 | llama.cpp, 16 Nov |

## Gemma 4 26B-A4B (QAT Q4_0)

A note on memory: 25 of Gemma 4's 30 layers read only the last 1024 tokens, but ToRc keeps every position's keys and
values for them, so that a chat can be edited or regenerated from any point without reading it again. That is about
205 KB a token: 6.7 GB at a 32k prompt, on top of the model. A long prompt therefore needs more memory with Gemma than
with the other models here.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 164 / 34.8 | 170 / 33.7 | 143 / 29.9 | 129 / 28.9 | 112 / 25.5 | 87.7 / 20.4 | ToRc 0.1.0 |
| CPU + NPU | 223 / 35 | 227 / 34 | 186 / 31 | 163 / 29 | 137 / 26 | 102 / 21 | ToRc 0.1.0 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 142 / 20.9 | 146 / 20.3 | 124 / 19.4 | 114 / 18.4 | 102 / 17.1 | 82.6 / 14.6 | ToRc 0.1.4 |
| CPU + GPU (RTX 4070 Laptop) | 133 / 20.9 | 146 / 20.3 | 118 / 19.4 | 125 / 17.9 | 122 / 16.7 | 110 / 14.6 | ToRc 0.1.4 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, 8 threads for both engines**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 202 / 29.8 | 204 / 28.8 | 183 / 27.6 | 169 / 26.5 | 150 / 23.9 | 122 / 22.2 | ToRc 0.1.1 |
| CPU + GPU (Radeon AI PRO R9700*) | 203 / 29.8 | 206 / 29.1 | 184 / 27.6 | 183 / 26.4 | 181 / 24.6 | 168 / 20.5 | ToRc 0.1.1 |

## gpt-oss-20b (MXFP4)

Tuned with Auto-tune on the Snapdragon X box.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 158 / 29.1 | 167 / 29.1 | 132 / 27.2 | 114 / 25.4 | 105 / 22.3 | 75.7 / 17.6 | ToRc 0.1.14 |
| llama.cpp (CPU, 8 threads) | 112 / 32.3 | 111 / 31.1 | 102 / 24.1 | 90.7 / 14.1 | 73.0 / 6.1 | 51.7 / 2.7 | llama.cpp, 11 Dec |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 110 / 17.6 | 114 / 17.6 | 107 / 16.6 | 99.9 / 16.3 | 83.9 / 15.2 | 65.3 / 13 | ToRc 0.1.0 |
| CPU + GPU (RTX 4070 Laptop) | 118 / 17.7 | 123 / 17.5 | 113 / 17.1 | 106 / 16.2 | 103 / 15.1 | 102 / 13.1 | ToRc 0.1.0 |
| llama.cpp (CPU) | 101 / 19.5 | 102 / 19 | 98.4 / 16.3 | 88.5 / 13.5 | 72.9 / 9.8 | 52.6 / 3.6 | llama.cpp, 16 Nov |

## GLM-4.7-Flash (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 120 / 27.4 | 113 / 26 | 66.8 / 18.9 | 42.8 / 12.8 | 25.4 / 7.9 | 14 / 4.5 | ToRc 0.1.1 |
| CPU + GPU (Adreno X1-45) | 118 / 27.5 | 112 / 26.1 | 66.5 / 18.9 | 42.7 / 12.9 | 25.3 / 7.9 | 14 / 4.5 | ToRc 0.1.1 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 102 / 18.7 | 98.5 / 18.3 | 63 / 15 | 42.8 / 11.7 | 26.4 / 8.3 | 14.9 / 5.2 | ToRc 0.1.4 |
| CPU + GPU (RTX 4070 Laptop) | 105 / 18.7 | 101 / 18.3 | 65.9 / 15.2 | 60.5 / 11.8 | 45.3 / 8.3 | 28.7 / 5.3 | ToRc 0.1.4 |
| llama.cpp (CPU) | 98.5 / 17.5 | 91.3 / 16.5 | 66 / 9.9 | 46.3 / 6.6 | 29.3 / 4.4 | 17.1 / 2.1 | llama.cpp, 16 Nov |

## Moonlight 16B-A3B (Q4_0)

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 139 / 26.1 | 138 / 26.3 | 101 / 22.7 | 74.5 / 19.2 | 49.5 / 14.6 | 29.9 / 10 | ToRc 0.1.4 |
| CPU + GPU (RTX 4070 Laptop) | 142 / 26.2 | 139 / 26.3 | 104 / 22.9 | 96.6 / 19.1 | 75.6 / 14.8 | 51.9 / 10 | ToRc 0.1.4 |
| llama.cpp (CPU) | 122 / 28.6 | 144 / 27.5 | 110 / 19.3 | 82.3 / 12.5 | - | - | llama.cpp, 16 Nov |

## ERNIE-4.5-21B-A3B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 183 / 40.1 | 183 / 39.2 | 158 / 32.1 | 131 / 26.4 | 97.6 / 19.7 | 64.1 / 13 | ToRc 0.1.0 |
| CPU + NPU | 198 / 39.9 | 198 / 39 | 171 / 32 | 142 / 26.3 | 105 / 19.7 | 69.2 / 13 | ToRc 0.1.0 |
| CPU + GPU (Adreno X1-45) | 184 / 39.8 | 184 / 39.1 | 160 / 31.9 | 135 / 26.4 | 101 / 19.7 | 68 / 13 | ToRc 0.1.0 |
| CPU + NPU + GPU (Adreno X1-45) | 199 / 39.8 | 199 / 39.1 | 171 / 32.1 | 142 / 26.6 | 105 / 19.7 | 69.6 / 13 | ToRc 0.1.0 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 173 / 23.4 | 166 / 22.9 | 147 / 21.1 | 127 / 19 | 98.1 / 15.8 | 68 / 11.9 | ToRc 0.1.4 |
| CPU + GPU (RTX 4070 Laptop) | 173 / 23.5 | 169 / 23.3 | 149 / 21 | 128 / 18.9 | 98.5 / 15.8 | 68 / 11.7 | ToRc 0.1.4 |
| llama.cpp (CPU) | 106 / 21.8 | 101 / 21.2 | 105 / 16.3 | 92 / 12.4 | 69.8 / 5.2 | 47.9 / 2.2 | llama.cpp, 16 Nov |

## LFM2.5-8B-A1B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 430 / 81.9 | 440 / 84.3 | 424 / 80.7 | 387 / 74 | 331 / 63.8 | 255 / 50.8 | ToRc 0.1.0 |
| CPU + NPU | 542 / 87.6 | 596 / 87.6 | 564 / 81.5 | 494 / 75.2 | 409 / 65.7 | 298 / 51.9 | ToRc 0.1.6 |
| CPU + GPU (Adreno X1-45) | 433 / 77.2 | 438 / 85.5 | 419 / 80.3 | 387 / 73.9 | 340 / 64.1 | 264 / 50.9 | ToRc 0.1.1 |
| llama.cpp (CPU) | 317 / 75.7 | 313 / 74.2 | 284 / 57 | 245 / 33.5 | 194 / 17.4 | 135 / 9.1 | llama.cpp, 15 Nov |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 408 / 50.4 | 406 / 50.1 | 384 / 48 | 350 / 46 | 306 / 42.3 | 237 / 36.4 | ToRc 0.1.4 |
| CPU + GPU (RTX 4070 Laptop) | 414 / 50.2 | 400 / 49.7 | 377 / 48.2 | 352 / 45.5 | 343 / 41.9 | 342 / 35.9 | ToRc 0.1.4 |
| llama.cpp (CPU) | 252 / 49.4 | 250 / 48.5 | 248 / 41.5 | 233 / 33 | 206 / 22.7 | 169 / 9.4 | llama.cpp, 16 Nov |

## Qwen3.8-27B GSQ-RCO (IQ3_S)

ISTA-DASLab's GSQ-RCO IQ3_S GGUF, converted with `torc convert-gguf`. Tuned with Auto-tune. A dense 27B reads every
weight for every token, so it is slow on these machines; shown to 4k.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | Version |
|---|:-:|:-:|:-:|:-:|
| CPU | 14.5 / 6.1 | 14.6 / 6.2 | 14.3 / 5.9 | ToRc 0.1.14 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | Version |
|---|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 35.1 / 3.2 | 36.1 / 3.2 | 35.8 / 3.1 | ToRc 0.1.14 |
| llama.cpp (CPU, 16 threads) | 36.3 / 5.1 | 36.7 / 5.0 | 36.6 / 4.8 | llama.cpp, 11 Dec |

## Qwen3.5-9B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 102 / 20.1 | 102 / 20.2 | 101 / 19.6 | 95.9 / 18.8 | 87.7 / 17.6 | 74.1 / 15.3 | ToRc 0.1.0 |
| CPU + NPU | 238 / 19.7 | 252 / 20.2 | 241 / 19.6 | 216 / 18.5 | 178 / 17.6 | 131 / 15.3 | ToRc 0.1.1 |
| CPU + GPU (Adreno X1-45) | 103 / 20.1 | 105 / 19.7 | 101 / 19.5 | 96.4 / 18.8 | 88.1 / 17.1 | 74.7 / 15.3 | ToRc 0.1.1 |
| CPU + NPU + GPU (Adreno X1-45) | 238 / 20.2 | 253 / 20.1 | 241 / 19.5 | 215 / 18.8 | 178 / 17.6 | 131 / 15.3 | ToRc 0.1.1 |
| llama.cpp (CPU) | 116 / 17.7 | 114 / 17.4 | 105 / 13.8 | 92.4 / 10.1 | 74.3 / 7 | 53 / 4.2 | llama.cpp, 15 Nov |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 83 / 10.7 | 83.3 / 10.6 | 81.7 / 10.6 | 78.9 / 10.2 | 73.7 / 10.1 | 64.9 / 9.4 | ToRc 0.1.1 |
| CPU + GPU (RTX 4070 Laptop) | 83.8 / 10.7 | 83.9 / 10.7 | 82 / 10.6 | 79.7 / 10.3 | 76.2 / 10.1 | 75.2 / 9.5 | ToRc 0.1.1 |
| llama.cpp (CPU) | 79.4 / 10.6 | 81.6 / 10.5 | 79.4 / 9.9 | 76.2 / 8.3 | 70.2 / 5.9 | 61 / 3.8 | llama.cpp, 16 Nov |

## Qwen3.5-4B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 181 / 36.2 | 183 / 36.1 | 173 / 34.2 | 159 / 32 | 138 / 28.5 | 108 / 23 | ToRc 0.1.0 |
| CPU + NPU | 378 / 34.5 | 382 / 36.2 | 348 / 33.8 | 296 / 30.6 | 229 / 28.3 | 157 / 22.9 | ToRc 0.1.1 |
| CPU + GPU (Adreno X1-45) | 181 / 36 | 183 / 36.1 | 173 / 34.1 | 159 / 31.8 | 138 / 28.5 | 108 / 22.9 | ToRc 0.1.1 |
| CPU + NPU + GPU (Adreno X1-45) | 359 / 35.8 | 381 / 35.7 | 346 / 34 | 295 / 32 | 229 / 27.3 | 156 / 23 | ToRc 0.1.1 |
| llama.cpp (CPU) | 194 / 27.9 | 192 / 27.2 | 164 / 19 | 135 / 12.7 | 99.4 / 8.1 | 64.8 / 4.6 | llama.cpp, 15 Nov |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 152 / 18.4 | 147 / 18.3 | 145 / 18 | 137 / 17.2 | 121 / 16.7 | 98.8 / 14.4 | ToRc 0.1.1 |
| CPU + GPU (RTX 4070 Laptop) | 154 / 18.5 | 154 / 18.6 | 148 / 17.5 | 140 / 17.6 | 134 / 16.7 | 131 / 15.1 | ToRc 0.1.1 |
| llama.cpp (CPU) | 143 / 18.1 | 144 / 17.9 | 137 / 16.3 | 126 / 12.3 | 112 / 7.6 | 89.4 / 4.4 | llama.cpp, 16 Nov |

## Qwen3.5-2B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 449 / 68.3 | 436 / 74.5 | 426 / 72.6 | 392 / 68.8 | 343 / 62.6 | 272 / 52 | ToRc 0.1.0 |
| CPU + NPU | 938 / 66.5 | 970 / 66.8 | 873 / 70.9 | 749 / 67.2 | 586 / 61.3 | 406 / 51.1 | ToRc 0.1.1 |
| CPU + GPU (Adreno X1-45) | 447 / 67.3 | 436 / 73.3 | 424 / 70.6 | 390 / 67.1 | 342 / 61.1 | 272 / 50.8 | ToRc 0.1.1 |
| CPU + NPU + GPU (Adreno X1-45) | 927 / 69.9 | 977 / 67 | 853 / 70.9 | 743 / 67.1 | 587 / 61.1 | 407 / 50.7 | ToRc 0.1.1 |
| llama.cpp (CPU) | 505 / 56.3 | 493 / 54.9 | 422 / 47.6 | 353 / 37.7 | 265 / 27.1 | 177 / 17.2 | llama.cpp, 15 Nov |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 378 / 39.2 | 382 / 39.4 | 361 / 39 | 343 / 38 | 307 / 36.3 | 254 / 33 | ToRc 0.1.1 |
| CPU + GPU (RTX 4070 Laptop) | 413 / 39.3 | 417 / 39.3 | 402 / 38.6 | 379 / 37.5 | 347 / 35.8 | 316 / 32.1 | ToRc 0.1.1 |
| llama.cpp (CPU) | 353 / 38.7 | 343 / 38.6 | 339 / 36.2 | 321 / 33.2 | 287 / 23.9 | 238 / 12.9 | llama.cpp, 16 Nov |

## Qwen3.5-0.8B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 923 / 152 | 920 / 154 | 803 / 143 | 690 / 128 | 551 / 107 | 390 / 79.2 | ToRc 0.1.0 |
| CPU + NPU | 1464 / 147 | 1472 / 150 | 1246 / 139 | 1007 / 124 | 735 / 106 | 474 / 80.3 | ToRc 0.1.1 |
| CPU + GPU (Adreno X1-45) | 919 / 148 | 916 / 149 | 800 / 138 | 682 / 125 | 551 / 105 | 390 / 78.9 | ToRc 0.1.1 |
| CPU + NPU + GPU (Adreno X1-45) | 1481 / 148 | 1509 / 146 | 1236 / 137 | 995 / 125 | 735 / 106 | 473 / 79.8 | ToRc 0.1.1 |
| llama.cpp (CPU) | 931 / 92.6 | 914 / 88.4 | 675 / 71.5 | 508 / 51.4 | 345 / 33.6 | 210 / 19.6 | llama.cpp, 15 Nov |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k | Version |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 909 / 92.8 | 913 / 92.3 | 820 / 87.8 | 719 / 84.3 | 580 / 77.1 | 415 / 65.3 | ToRc 0.1.1 |
| CPU + GPU (RTX 4070 Laptop) | 881 / 92.4 | 885 / 92.9 | 795 / 89.8 | 706 / 83.9 | 651 / 76 | 640 / 64.4 | ToRc 0.1.1 |
| llama.cpp (CPU) | 683 / 77.2 | 674 / 75.5 | 619 / 66.7 | 570 / 56.6 | 473 / 33.7 | 351 / 15.3 | llama.cpp, 16 Nov |
