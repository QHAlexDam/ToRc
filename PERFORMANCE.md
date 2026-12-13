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

## Qwen4-35B-A3B (Q4_K_M)

Qwen's Q4_K_M GGUF, converted with `torc convert-gguf`. Tuned with Auto-tune on each machine (where the defaults were
already the best it found, the rows are the same as untuned).

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 89.5 / 24.9 | 90.8 / 24.8 | 86.3 / 23.8 | 84.1 / 23.7 | 80.1 / 23.1 | 74.7 / 21.8 |
| CPU + NPU | 100 / 24.8 | 101 / 24.9 | 95.6 / 23.7 | 92.7 / 23.5 | 87.9 / 22.8 | 81.7 / 21.7 |
| CPU + GPU (Adreno X1-45) | 90.0 / 24.3 | 91.8 / 24.6 | 86.6 / 24.2 | 84.5 / 23.9 | 80.2 / 23.3 | 75.1 / 21.9 |
| CPU + NPU + GPU (Adreno X1-45) | 99.4 / 24.8 | 101 / 25.0 | 94.6 / 23.8 | 91.6 / 23.4 | 87.3 / 23.0 | 81.3 / 21.7 |
| llama.cpp (CPU, 8 threads) | 79.0 / 18.9 | 87.7 / 19.8 | 88.2 / 19.3 | 84.0 / 18.0 | 76.0 / 16.5 | 63.6 / 17.1 |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 142 / 22.9 | 156 / 23.0 | 159 / 21.5 | 156 / 21.3 | 147 / 21.1 | 138 / 19.8 |
| CPU + NPU | 153 / 23.1 | 165 / 22.6 | 174 / 22.2 | 169 / 21.9 | 160 / 21.0 | 149 / 20.2 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

The model (about 33 GB) is bigger than this laptop's memory, so part of it is read from the SSD as it goes.

| | short | 1k | 4k | 8k | 16k |
|---|:-:|:-:|:-:|:-:|:-:|
| CPU | 58.3 / 11.4 | 58.5 / 10.5 | 58.9 / 10.4 | 58.2 / 10.4 | 57.0 / 10.1 |
| CPU + GPU (Radeon 780M, integrated) | 42.9 / 6.2 | 51.8 / 8.0 | 58.3 / 10.0 | 56.0 / 9.8 | 51.2 / 9.6 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 123 / 20.5 | 125 / 20.5 | 121 / 20.0 | 118 / 19.9 | 113 / 19.7 | 106 / 19.2 |
| CPU + GPU (Radeon AI PRO R9700*), 16 threads | 122 / 20.5 | 125 / 20.5 | 120 / 20.1 | 119 / 20.0 | 115 / 19.7 | 109 / 19.2 |
| llama.cpp (CPU, 16 threads) | 95.8 / 17.7 | - | - | - | 82.5 / 16.0 | - |

*The R9700 takes a share of attention only; the experts stay on the CPU.

## Qwen4-35B-A3B GSQ-RCO (IQ3_XXS)

ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF (experts IQ2_XXS, IQ3_XXS and IQ3_S, attention K and V in BF16), converted with
`torc convert-gguf`. Tuned with Auto-tune.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 81.0 / 24.6 | 83.4 / 24.5 | 80.2 / 23.9 | 77.7 / 23.7 | 74.7 / 22.8 | 69.9 / 21.1 |
| CPU + NPU | 92.6 / 23.9 | 90.3 / 24.3 | 87.6 / 23.5 | 81.8 / 21.9 | 82.2 / 22.6 | 77.1 / 21.5 |
| llama.cpp (CPU, 8 threads) | 49.8 / 20.7 | 50.0 / 20.4 | 48.9 / 19.0 | 47.2 / 18.1 | 44.5 / 17.0 | 39.9 / 16.9 |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 125 / 25.6 | 141 / 25.7 | 150 / 24.6 | 145 / 23.7 | 140 / 23.8 | 132 / 22.6 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 108 / 19.5 | 107 / 19.6 | 107 / 19.1 | 104 / 18.8 | 101 / 19.3 | 94.6 / 18.2 |
| llama.cpp (CPU, 16 threads) | 97.8 / 20.4 | 99.1 / 20.1 | 97.4 / 19.2 | 92.6 / 18.5 | 85.8 / 18.1 | 74.5 / 17.7 |

## Qwen4-35B-A3B UD-IQ2_XXS

Unsloth's UD-IQ2_XXS GGUF (two parts, 23.4 GB), converted with `torc convert-gguf`. Tuned with Auto-tune for each
row (on the CPU it kept the defaults; with the NPU it chose blocks of 256). It needs 0.1.15 or later: 0.1.14 stops at
the first token on this file.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 81.4 / 25.6 | 82.2 / 25.4 | 78.5 / 24.3 | 76.4 / 24.0 | 73.0 / 23.3 | 69.0 / 22.3 |
| CPU + NPU | 86.9 / 25.9 | 87.8 / 25.1 | 85.1 / 24.8 | 78.2 / 23.7 | 80.0 / 23.0 | 75.1 / 22.7 |

## Qwen3.8 Flash Next on two boxes!!! (IQ4_NL)

Read / write, tokens per second. A 107 GB model on two mini PCs with 64 GB of RAM between them: the experts that
don't fit are read from the SSDs as they are needed. ggml-org's IQ4_NL file (Qwen3.8-Flash-Next-IQ4_NL), converted
with `torc convert-gguf`; the GGUF has no MTP block, so drafting uses one from a Q8_0 file of its own (`TORC_MTP_FILE`).

**Two Snapdragon X mini PCs (X1-26-100, 8 cores, 32 GB each) over USB4**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU + NPU | 70.8 / 19 | 74.3 / 17.3 | 83.5 / 17.3 | 62.2 / 16.1 | 68.6 / 16.1 | 53.6 / 15.6 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, 16 threads**

Without drafting (no MTP file). The experts that don't fit in memory are read from the SSD as they are needed.

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 54.4 / 11.4 | 55.5 / 11.4 | 53.7 / 11.2 | 52.8 / 11.2 | 51.2 / 11.0 | 48.8 / 10.7 |
| CPU + GPU (Radeon AI PRO R9700*) | 54.4 / 11.4 | 55.5 / 11.3 | 53.8 / 11.2 | 50.7 / 11.1 | 49.2 / 11.0 | 47.0 / 10.7 |

*The R9700 takes a share of attention only; the experts stay on the CPU.

## Inkling 2 Mini (IQ4_NL)

ggml-org's IQ4_NL file, converted with `torc convert-gguf`. Attention keeps an int8 cache (the default for Inkling,
see `TORC_KV`), and the sliding-window layers keep only their window. Replies are 128 tokens at every length here,
and the figures up to 4k are the average of two warm requests (single requests from 8k). llama.cpp was measured to
8k only.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 76.3 / 18.7 | 74.2 / 17.9 | 67.5 / 17.1 | 64.8 / 16.1 | 58.9 / 14.6 | 52.3 / 12.4 |
| CPU + NPU | 89.2 / 18.4 | 83.2 / 17.6 | 75.4 / 16.9 | 75.4 / 16.1 | 66.6 / 14.4 | 57.8 / 12.3 |
| llama.cpp (CPU) | 56.3 / 13.3 | 52.4 / 12.1 | 48.5 / 9.8 | 47.2 / 7.4 | - | - |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 105.5 / 17.2 | 116.2 / 16.7 | 126.1 / 16.2 | 122.8 / 15.4 | 115.7 / 14.2 | 102.5 / 11.9 |
| CPU + NPU | 119.5 / 16.8 | 124.9 / 17.0 | 134.8 / 15.9 | 138.7 / 15.4 | 123.3 / 13.9 | 108.4 / 12.0 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 61.5 / 11.6 | 59.5 / 11.4 | 55.3 / 11.2 | 55.1 / 10.9 | 52.2 / 10.4 | 46.7 / 9.2 |
| CPU + GPU (Radeon 780M, integrated) | 58.3 / 11.3 | 59.4 / 11.4 | 59.2 / 11.1 | 57.1 / 10.4 | 53.6 / 10.1 | 50.0 / 9.1 |
| llama.cpp (CPU) | 36.2 / 10.0 | 33.8 / 9.4 | 32.2 / 8.6 | 31.6 / 7.5 | - | - |

The RTX 4070 measured slower than the CPU alone for Inkling's attention on this laptop, so ToRc switches it off.

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, ToRc at 8 threads**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 80.9 / 15.8 | 81.8 / 15.5 | 76.7 / 15.1 | 75.0 / 14.7 | 71.1 / 13.9 | 65.5 / 12.1 |
| CPU + GPU (Radeon AI PRO R9700*) | 78.9 / 15.7 | 81.1 / 15.5 | 80.3 / 15.1 | 81.0 / 14.5 | 80.1 / 13.8 | 79.0 / 12.3 |
| llama.cpp (CPU, 8 threads: its best write) | 58.3 / 12.6 | 56.4 / 12.0 | 52.5 / 11.0 | 49.6 / 10.1 | - | - |
| llama.cpp (CPU, 32 threads: its best read) | 80.2 / 10.3 | 79.8 / 9.7 | 73.8 / 9.0 | 69.1 / 8.6 | - | - |

*The R9700 takes a share of attention only; the experts stay on the CPU.

## Ling-3.0-tiny (Q4_K_M)

inclusionAI's Q4_K_M file, converted with `torc convert-gguf`. Replies are 128 tokens, and the figures up to 4k are
the average of two warm requests (single requests from 8k; on the 13900K, two runs of each). Ling ends its reply early
on the 16k text (after 38 tokens) and almost at once on the 32k text, so the 16k write figure is from 38 tokens and
there is none at 32k. On the 13900K, llama.cpp was measured to 8k only.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 305 / 87.9 | 301 / 95.7 | 246 / 84.3 | 194 / 71.2 | 139 / 55.9 | 88.0 / - |
| CPU + NPU | 335 / 88.0 | 333 / 92.4 | 288 / 83.0 | 227 / 70.4 | 165 / 55.8 | 106 / - |
| llama.cpp (CPU) | 304 / 58.9 | 302 / 55.5 | 253 / 38.2 | 207 / 26.2 | 152 / 15.7 | 98.5 / - |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, ToRc at 8 threads**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 418 / 77.7 | 442 / 80.1 | 394 / 77.2 | 327 / 70.2 | 243 / 61.2 | 160 / - |
| llama.cpp (CPU, 8 threads) | 405 / 56.1 | 432 / 54.2 | 342 / 43.0 | 275 / 34.6 | - | - |
| llama.cpp (CPU, 24 threads: its default, and its best) | 467 / 56.5 | 467 / 55.7 | 375 / 48.3 | 298 / 41.1 | - | - |

## Qwen3.6-35B-A3B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k | 128k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 169 / 54 | 173 / 63 | 156 / 53 | 134 / 56 | 117 / 38 | 96 / 29 | 39.8 / 12.4 |
| CPU + NPU | 316 / 52 | 312 / 61.2 | 283 / 57 | 229 / 54.5 | 187 / 45 | 127 / 30 | 43.1 / 12.7 |
| CPU + GPU (Adreno X1-45) | 181 / 54 | 179 / 60 | 163 / 53 | 151 / 55 | 131 / 44 | 108 / 30 | 45.2 / 12.5 |
| CPU + NPU + GPU (Adreno X1-45) | 302 / 53 | 307 / 62.3 | 283 / 55.7 | 239 / 54.8 | 203 / 44 | 141 / 30.2 | 48 / 11 |

**Two Snapdragon X mini PCs over USB4: the same, 32 GB each**

| | short | 1k | 4k | 8k | 16k | 32k | 128k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 263 / 55 | 282 / 59 | 308 / 52 | 275 / 52 | 235 / 38 | 177 / 29 | 72.0 / 10.4 |
| CPU + NPU | 358 / 53 | 374 / 61 | 406 / 56 | 357 / 55 | 286 / 42 | 207 / 30 | 77.2 / 10.1 |
| CPU + GPU (Adreno X1-45) | 272 / 52 | 285 / 60 | 307 / 51 | 282 / 48 | 247 / 38 | 191 / 30 | 81.3 / 10.2 |
| CPU + NPU + GPU (Adreno X1-45) | 352 / 52 | 378 / 59 | 406 / 54 | 370 / 55 | 310 / 40 | 229 / 30 | 86.7 / 11.3 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, Radeon 780M (integrated), RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 172 / 34.2 | 178 / 32.4 | 167 / 35.7 | 151 / 51.9 | 130 / 26.4 | 100 / 22.8 |
| CPU + GPU (RTX 4070 Laptop) | 170 / 33.4 | 177 / 34.7 | 166 / 39.4 | 152 / 51.9 | 147 / 27.0 | 144 / 23.3 |
| CPU + GPU (Radeon 780M, integrated) | 171 / 34.3 | 177 / 32.8 | 166 / 35.4 | 159 / 51.8 | 149 / 25.2 | - |
| llama.cpp (CPU) | 119 / 19.9 | 124 / 19.9 | 122 / 17.9 | 112 / 15.9 | 98.3 / 10.1 | 80.1 / 4.7 |

**Desktop: Core i5-12600K (6P + 4E), 64 GB DDR5-5800, RTX 3060 12 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 190 / 40 | 195 / 40 | 182 / 41 | 164 / 51 | 140 / 28 | 107 / 22 |
| CPU + GPU (RTX 3060) | 192 / 39 | 197 / 41 | 183 / 43 | 170 / 51 | 161 / 27 | 147 / 22 |
| llama.cpp (CPU) | 112 / 24 | 112 / 23 | 107 / 21 | 101 / 18 | 90 / 14 | 74 / 9 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, 8 threads for both engines**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 252 / 43.8 | 259 / 52.7 | 243 / 44.2 | 221 / 47.9 | 191 / 43.4 | 148 / 31.7 |
| CPU, drafts off | 253 / 32.7 | 264 / 32.7 | 248 / 32 | 224 / 31.1 | 194 / 29.4 | 149 / 26.1 |
| CPU + GPU (Radeon AI PRO R9700*) | 253 / 42.6 | 262 / 52.6 | 246 / 47.2 | 250 / 51.5 | 252 / 36.4 | 245 / 32.4 |
| llama.cpp (CPU) | 143 / 26.5 | 154 / 26.4 | 143 / 24.2 | 133 / 21.1 | 116 / 15.6 | 91.4 / 7.5 |
| llama.cpp (CPU, drafts on) | 151 / 25.3 | 152 / 34.1 | 143 / 23.6 | 132 / 23.4 | 113 / 16.1 | 88.4 / 4.1 |

*The R9700 takes a share of attention only; the experts stay on the CPU.

## Qwen3.6-35B-A3B (UD-IQ2_M)

Unsloth's UD-IQ2_M GGUF (experts IQ2_XXS and IQ3_XXS), converted with `torc convert-gguf`. Tuned with Auto-tune.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 160 / 40.2 | 162 / 40.3 | 151 / 38.1 | 139 / 35.8 | 118 / 31.7 | 91.1 / 26.0 |
| llama.cpp (CPU, 8 threads) | 72.4 / 27.1 | 72.5 / 26.5 | 70.3 / 21.7 | 67.2 / 15.9 | 62.0 / 9.3 | 53.0 / 4.9 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU, 16 threads | 289 / 31.3 | 287 / 33.7 | 277 / 31.4 | 249 / 31.1 | 209 / 29.0 | 165 / 25.9 |
| llama.cpp (CPU, 16 threads) | 129 / 27.2 | 131 / 26.9 | 126 / 24.2 | 117 / 21.1 | 109 / 16.8 | 90.8 / 10.2 |

## Qwen3-30B-A3B-Instruct-2507 (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 177 / 43.2 | 177 / 42.9 | 125 / 32.8 | 89.9 / 25.6 | 58.2 / 17.9 | 33.7 / 11 |
| CPU + NPU | 195 / 44 | 201 / 44 | 135 / 33 | 94 / 26 | 59 / 18 | 34 / 11 |
| llama.cpp (CPU) | 127 / 30.6 | 119 / 28.1 | 71.4 / 13.2 | 45.7 / 5.1 | 26.2 / 2 | 14.2 / 0.9 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 179 / 26.7 | 174 / 26.4 | 126 / 23 | 92.5 / 19.7 | 60.9 / 15.5 | 36.2 / 10.8 |
| CPU + GPU (RTX 4070 Laptop) | 180 / 26.6 | 177 / 26.5 | 128 / 23.1 | 130 / 19.6 | 105 / 15.4 | 72.9 / 10.7 |
| llama.cpp (CPU) | 117 / 22.2 | 119 / 21.3 | 92.8 / 12.4 | 59.9 / 6.4 | 43.1 / 2.8 | 25.3 / 1 |

## Gemma 4 26B-A4B (QAT Q4_0)

A note on memory: 25 of Gemma 4's 30 layers read only the last 1024 tokens, but ToRc keeps every position's keys and
values for them, so that a chat can be edited or regenerated from any point without reading it again. That is about
205 KB a token: 6.7 GB at a 32k prompt, on top of the model. A long prompt therefore needs more memory with Gemma than
with the other models here.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 164 / 34.8 | 170 / 33.7 | 143 / 29.9 | 129 / 28.9 | 112 / 25.5 | 87.7 / 20.4 |
| CPU + NPU | 223 / 35 | 227 / 34 | 186 / 31 | 163 / 29 | 137 / 26 | 102 / 21 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 142 / 20.9 | 146 / 20.3 | 124 / 19.4 | 114 / 18.4 | 102 / 17.1 | 82.6 / 14.6 |
| CPU + GPU (RTX 4070 Laptop) | 133 / 20.9 | 146 / 20.3 | 118 / 19.4 | 125 / 17.9 | 122 / 16.7 | 110 / 14.6 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000, 8 threads for both engines**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 202 / 29.8 | 204 / 28.8 | 183 / 27.6 | 169 / 26.5 | 150 / 23.9 | 122 / 22.2 |
| CPU + GPU (Radeon AI PRO R9700*) | 203 / 29.8 | 206 / 29.1 | 184 / 27.6 | 183 / 26.4 | 181 / 24.6 | 168 / 20.5 |

## gpt-oss-20b (MXFP4)

Tuned with Auto-tune on the Snapdragon X box.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 158 / 29.1 | 167 / 29.1 | 132 / 27.2 | 114 / 25.4 | 105 / 22.3 | 75.7 / 17.6 |
| llama.cpp (CPU, 8 threads) | 112 / 32.3 | 111 / 31.1 | 102 / 24.1 | 90.7 / 14.1 | 73.0 / 6.1 | 51.7 / 2.7 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 110 / 17.6 | 114 / 17.6 | 107 / 16.6 | 99.9 / 16.3 | 83.9 / 15.2 | 65.3 / 13 |
| CPU + GPU (RTX 4070 Laptop) | 118 / 17.7 | 123 / 17.5 | 113 / 17.1 | 106 / 16.2 | 103 / 15.1 | 102 / 13.1 |
| llama.cpp (CPU) | 101 / 19.5 | 102 / 19 | 98.4 / 16.3 | 88.5 / 13.5 | 72.9 / 9.8 | 52.6 / 3.6 |

## GLM-4.7-Flash (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 120 / 27.4 | 113 / 26 | 66.8 / 18.9 | 42.8 / 12.8 | 25.4 / 7.9 | 14 / 4.5 |
| CPU + GPU (Adreno X1-45) | 118 / 27.5 | 112 / 26.1 | 66.5 / 18.9 | 42.7 / 12.9 | 25.3 / 7.9 | 14 / 4.5 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 102 / 18.7 | 98.5 / 18.3 | 63 / 15 | 42.8 / 11.7 | 26.4 / 8.3 | 14.9 / 5.2 |
| CPU + GPU (RTX 4070 Laptop) | 105 / 18.7 | 101 / 18.3 | 65.9 / 15.2 | 60.5 / 11.8 | 45.3 / 8.3 | 28.7 / 5.3 |
| llama.cpp (CPU) | 98.5 / 17.5 | 91.3 / 16.5 | 66 / 9.9 | 46.3 / 6.6 | 29.3 / 4.4 | 17.1 / 2.1 |

## Moonlight 16B-A3B (Q4_0)

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 139 / 26.1 | 138 / 26.3 | 101 / 22.7 | 74.5 / 19.2 | 49.5 / 14.6 | 29.9 / 10 |
| CPU + GPU (RTX 4070 Laptop) | 142 / 26.2 | 139 / 26.3 | 104 / 22.9 | 96.6 / 19.1 | 75.6 / 14.8 | 51.9 / 10 |
| llama.cpp (CPU) | 122 / 28.6 | 144 / 27.5 | 110 / 19.3 | 82.3 / 12.5 |  |  |

## ERNIE-4.5-21B-A3B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 183 / 40.1 | 183 / 39.2 | 158 / 32.1 | 131 / 26.4 | 97.6 / 19.7 | 64.1 / 13 |
| CPU + NPU | 198 / 39.9 | 198 / 39 | 171 / 32 | 142 / 26.3 | 105 / 19.7 | 69.2 / 13 |
| CPU + GPU (Adreno X1-45) | 184 / 39.8 | 184 / 39.1 | 160 / 31.9 | 135 / 26.4 | 101 / 19.7 | 68 / 13 |
| CPU + NPU + GPU (Adreno X1-45) | 199 / 39.8 | 199 / 39.1 | 171 / 32.1 | 142 / 26.6 | 105 / 19.7 | 69.6 / 13 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 173 / 23.4 | 166 / 22.9 | 147 / 21.1 | 127 / 19 | 98.1 / 15.8 | 68 / 11.9 |
| CPU + GPU (RTX 4070 Laptop) | 173 / 23.5 | 169 / 23.3 | 149 / 21 | 128 / 18.9 | 98.5 / 15.8 | 68 / 11.7 |
| llama.cpp (CPU) | 106 / 21.8 | 101 / 21.2 | 105 / 16.3 | 92 / 12.4 | 69.8 / 5.2 | 47.9 / 2.2 |

## LFM2.5-8B-A1B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 430 / 81.9 | 440 / 84.3 | 424 / 80.7 | 387 / 74 | 331 / 63.8 | 255 / 50.8 |
| CPU + NPU | 542 / 87.6 | 596 / 87.6 | 564 / 81.5 | 494 / 75.2 | 409 / 65.7 | 298 / 51.9 |
| CPU + GPU (Adreno X1-45) | 433 / 77.2 | 438 / 85.5 | 419 / 80.3 | 387 / 73.9 | 340 / 64.1 | 264 / 50.9 |
| llama.cpp (CPU) | 317 / 75.7 | 313 / 74.2 | 284 / 57 | 245 / 33.5 | 194 / 17.4 | 135 / 9.1 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 408 / 50.4 | 406 / 50.1 | 384 / 48 | 350 / 46 | 306 / 42.3 | 237 / 36.4 |
| CPU + GPU (RTX 4070 Laptop) | 414 / 50.2 | 400 / 49.7 | 377 / 48.2 | 352 / 45.5 | 343 / 41.9 | 342 / 35.9 |
| llama.cpp (CPU) | 252 / 49.4 | 250 / 48.5 | 248 / 41.5 | 233 / 33 | 206 / 22.7 | 169 / 9.4 |

## Qwen3.8-27B GSQ-RCO (IQ3_S)

ISTA-DASLab's GSQ-RCO IQ3_S GGUF, converted with `torc convert-gguf`. Tuned with Auto-tune. A dense 27B reads every
weight for every token, so it is slow on these machines; shown to 4k.

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k |
|---|:-:|:-:|:-:|
| CPU | 14.5 / 6.1 | 14.6 / 6.2 | 14.3 / 5.9 |

**Workstation: Core i9-13900K (8P + 16E), 96 GB DDR5-6000**

| | short | 1k | 4k |
|---|:-:|:-:|:-:|
| CPU, 16 threads | 35.1 / 3.2 | 36.1 / 3.2 | 35.8 / 3.1 |
| llama.cpp (CPU, 16 threads) | 36.3 / 5.1 | 36.7 / 5.0 | 36.6 / 4.8 |

## Qwen3.5-9B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 102 / 20.1 | 102 / 20.2 | 101 / 19.6 | 95.9 / 18.8 | 87.7 / 17.6 | 74.1 / 15.3 |
| CPU + NPU | 238 / 19.7 | 252 / 20.2 | 241 / 19.6 | 216 / 18.5 | 178 / 17.6 | 131 / 15.3 |
| CPU + GPU (Adreno X1-45) | 103 / 20.1 | 105 / 19.7 | 101 / 19.5 | 96.4 / 18.8 | 88.1 / 17.1 | 74.7 / 15.3 |
| CPU + NPU + GPU (Adreno X1-45) | 238 / 20.2 | 253 / 20.1 | 241 / 19.5 | 215 / 18.8 | 178 / 17.6 | 131 / 15.3 |
| llama.cpp (CPU) | 116 / 17.7 | 114 / 17.4 | 105 / 13.8 | 92.4 / 10.1 | 74.3 / 7 | 53 / 4.2 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 83 / 10.7 | 83.3 / 10.6 | 81.7 / 10.6 | 78.9 / 10.2 | 73.7 / 10.1 | 64.9 / 9.4 |
| CPU + GPU (RTX 4070 Laptop) | 83.8 / 10.7 | 83.9 / 10.7 | 82 / 10.6 | 79.7 / 10.3 | 76.2 / 10.1 | 75.2 / 9.5 |
| llama.cpp (CPU) | 79.4 / 10.6 | 81.6 / 10.5 | 79.4 / 9.9 | 76.2 / 8.3 | 70.2 / 5.9 | 61 / 3.8 |

## Qwen3.5-4B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 181 / 36.2 | 183 / 36.1 | 173 / 34.2 | 159 / 32 | 138 / 28.5 | 108 / 23 |
| CPU + NPU | 378 / 34.5 | 382 / 36.2 | 348 / 33.8 | 296 / 30.6 | 229 / 28.3 | 157 / 22.9 |
| CPU + GPU (Adreno X1-45) | 181 / 36 | 183 / 36.1 | 173 / 34.1 | 159 / 31.8 | 138 / 28.5 | 108 / 22.9 |
| CPU + NPU + GPU (Adreno X1-45) | 359 / 35.8 | 381 / 35.7 | 346 / 34 | 295 / 32 | 229 / 27.3 | 156 / 23 |
| llama.cpp (CPU) | 194 / 27.9 | 192 / 27.2 | 164 / 19 | 135 / 12.7 | 99.4 / 8.1 | 64.8 / 4.6 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 152 / 18.4 | 147 / 18.3 | 145 / 18 | 137 / 17.2 | 121 / 16.7 | 98.8 / 14.4 |
| CPU + GPU (RTX 4070 Laptop) | 154 / 18.5 | 154 / 18.6 | 148 / 17.5 | 140 / 17.6 | 134 / 16.7 | 131 / 15.1 |
| llama.cpp (CPU) | 143 / 18.1 | 144 / 17.9 | 137 / 16.3 | 126 / 12.3 | 112 / 7.6 | 89.4 / 4.4 |

## Qwen3.5-2B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 449 / 68.3 | 436 / 74.5 | 426 / 72.6 | 392 / 68.8 | 343 / 62.6 | 272 / 52 |
| CPU + NPU | 938 / 66.5 | 970 / 66.8 | 873 / 70.9 | 749 / 67.2 | 586 / 61.3 | 406 / 51.1 |
| CPU + GPU (Adreno X1-45) | 447 / 67.3 | 436 / 73.3 | 424 / 70.6 | 390 / 67.1 | 342 / 61.1 | 272 / 50.8 |
| CPU + NPU + GPU (Adreno X1-45) | 927 / 69.9 | 977 / 67 | 853 / 70.9 | 743 / 67.1 | 587 / 61.1 | 407 / 50.7 |
| llama.cpp (CPU) | 505 / 56.3 | 493 / 54.9 | 422 / 47.6 | 353 / 37.7 | 265 / 27.1 | 177 / 17.2 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 378 / 39.2 | 382 / 39.4 | 361 / 39 | 343 / 38 | 307 / 36.3 | 254 / 33 |
| CPU + GPU (RTX 4070 Laptop) | 413 / 39.3 | 417 / 39.3 | 402 / 38.6 | 379 / 37.5 | 347 / 35.8 | 316 / 32.1 |
| llama.cpp (CPU) | 353 / 38.7 | 343 / 38.6 | 339 / 36.2 | 321 / 33.2 | 287 / 23.9 | 238 / 12.9 |

## Qwen3.5-0.8B (Q4_0)

**One Snapdragon X mini PC: X1-26-100 (8 Oryon cores), 32 GB, Hexagon NPU, Adreno X1-45**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 923 / 152 | 920 / 154 | 803 / 143 | 690 / 128 | 551 / 107 | 390 / 79.2 |
| CPU + NPU | 1464 / 147 | 1472 / 150 | 1246 / 139 | 1007 / 124 | 735 / 106 | 474 / 80.3 |
| CPU + GPU (Adreno X1-45) | 919 / 148 | 916 / 149 | 800 / 138 | 682 / 125 | 551 / 105 | 390 / 78.9 |
| CPU + NPU + GPU (Adreno X1-45) | 1481 / 148 | 1509 / 146 | 1236 / 137 | 995 / 125 | 735 / 106 | 473 / 79.8 |
| llama.cpp (CPU) | 931 / 92.6 | 914 / 88.4 | 675 / 71.5 | 508 / 51.4 | 345 / 33.6 | 210 / 19.6 |

**Laptop: Ryzen 7 7840HS (8 cores), 32 GB DDR5-5600, RTX 4070 Laptop 8 GB**

| | short | 1k | 4k | 8k | 16k | 32k |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CPU | 909 / 92.8 | 913 / 92.3 | 820 / 87.8 | 719 / 84.3 | 580 / 77.1 | 415 / 65.3 |
| CPU + GPU (RTX 4070 Laptop) | 881 / 92.4 | 885 / 92.9 | 795 / 89.8 | 706 / 83.9 | 651 / 76 | 640 / 64.4 |
| llama.cpp (CPU) | 683 / 77.2 | 674 / 75.5 | 619 / 66.7 | 570 / 56.6 | 473 / 33.7 | 351 / 15.3 |

