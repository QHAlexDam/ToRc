# Accuracy

How close each quant of a model comes to the original BF16 weights, measured in ToRc (on the CPU and with the NPU) and
in llama.cpp, on the same file and the same tokens. It answers two questions: how much a quant costs in quality, and
whether ToRc's maths gives the same answer as llama.cpp's on that quant.

## Qwen4-35B-A3B, every bartowski quant

One maker's static set ([bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)), so
the files are comparable: the label is the type of the experts, and each file's other tensors are chosen the same way.
KL is KL(BF16 || engine) in nats, lower is closer. BF16's own perplexity on this text is 9.91; a quant can land a
little below it on 2,047 positions, so read KL first.

| Quant | KL llama.cpp | KL ToRc CPU | KL ToRc NPU | PPL llama.cpp | PPL ToRc CPU | PPL ToRc NPU |
|---|---|---|---|---|---|---|
| IQ1_M | 0.960 | 0.982 | 0.976 | 15.83 | 16.06 | 16.05 |
| IQ2_XS | 0.684 | 0.680 | 0.690 | 13.20 | 12.98 | 13.31 |
| IQ2_S | 0.653 | 0.656 | 0.649 | 12.89 | 13.04 | 12.69 |
| IQ2_M | 0.569 | 0.592 | 0.572 | 12.27 | 12.37 | 12.38 |
| Q2_K | 0.578 | 0.586 | 0.572 | 12.54 | 12.42 | 12.25 |
| IQ3_XXS | 0.385 | 0.375 | 0.386 | 10.94 | 10.91 | 10.92 |
| IQ3_XS | 0.302 | 0.319 | 0.309 | 10.21 | 10.34 | 10.49 |
| Q3_K_S | 0.320 | 0.323 | 0.325 | 10.48 | 10.69 | 10.61 |
| Q3_K_M | 0.302 | 0.302 | 0.299 | 10.45 | 10.32 | 10.40 |
| IQ3_M | 0.266 | 0.273 | 0.267 | 10.33 | 10.46 | 10.40 |
| Q3_K_L | 0.274 | 0.271 | 0.274 | 10.19 | 10.10 | 10.12 |
| IQ4_XS | 0.173 | 0.170 | 0.161 | 10.27 | 10.24 | 10.00 |
| Q4_0 | 0.447 | 0.454 | 0.450 | 11.55 | 11.58 | 11.48 |
| IQ4_NL | 0.164 | 0.164 | 0.160 | 10.18 | 10.17 | 10.09 |
| Q4_1 | 0.247 | 0.245 | 0.246 | 9.97 | 10.12 | 10.18 |
| Q4_K_S | 0.164 | 0.164 | 0.161 | 10.04 | 9.98 | 9.77 |
| Q4_K_M | 0.153 | 0.146 | 0.142 | 10.13 | 10.09 | 9.95 |
| Q4_K_L | 0.137 | 0.136 | 0.137 | 10.01 | 9.99 | 10.12 |
| Q5_K_S | 0.116 | 0.109 | 0.104 | 9.81 | 9.72 | 9.85 |
| Q5_K_M | 0.106 | 0.103 | 0.099 | 9.81 | 9.80 | 9.90 |
| Q6_K_S | 0.091 | 0.081 | 0.085 | 9.89 | 10.11 | 10.06 |
| Q6_K | 0.088 | 0.076 | 0.081 | 10.07 | 10.01 | 10.09 |
| Q6_K_L | 0.086 | 0.074 | 0.076 | 10.09 | 9.96 | 10.16 |
| Q8_0 | 0.085 | 0.074 | 0.072 | 9.89 | 9.97 | 9.99 |

The two engines land close together on every quant, sometimes one nearer BF16 and sometimes the other. With the NPU
on, ToRc's numbers move by about as much as the two engines differ, in either direction. Q4_0 reads much further from
BF16 than IQ4_XS of the same size in all three columns, so that is the file, not the engine. bartowski's Q4_1, Q5_K_S
and Q5_K_M keep the n-gram table in Q4_1 or Q5_1, which ToRc before 0.1.17 refused to load.
Q6_K_L and Q8_0 read about the same (0.07 to 0.09), so near the top this comparison no longer separates quants.

### How it was measured

- **Reference:** Qwen/Qwen4-35B-A3B in BF16 through transformers, float32 logits, on the first 4,096 tokens of
  Pride and Prejudice (the 13k bench prompt).
- **llama.cpp** b13019, CPU: `llama-perplexity -m <file>.gguf -f <text> -c 4096 --chunks 1 --kl-divergence-base
  base.kld`. The text tokenizes to exactly the reference's tokens (checked token by token).
- **ToRc** 0.1.17, default settings: the same GGUF converted to .torc (`torc convert-gguf`, then `torc check
  --against` the GGUF), logits written for the same 4,096 tokens in blocks of 2048. CPU: the bit-exact path. NPU:
  `TORC_NPU=1` with GenieX 0.13 (the NPU rounds differently, see [GUIDE.md](GUIDE.md)).
- **Scoring:** llama-perplexity's own scored positions (2048 to 4094, 2,047 positions), the same for all three. KL is
  summed over the tokens within 16 nats of the reference's top token, as llama.cpp's base file keeps them. The
  llama.cpp perplexity computed this way equals llama-perplexity's own Final estimate (IQ1_M: 15.8337 both).
- Machines: two Snapdragon X1-26-100 boxes, 32 GB each, one quant at a time on each. Every quant's GGUF sha256 was
  checked against Hugging Face's.

## Which weight types the NPU takes

The Snapdragon NPU (Hexagon, through GenieX's ggml backend) gets each matrix in a type it can run. ToRc picks it in
[model/src/tiers/npu.rs](model/src/tiers/npu.rs) (`up_ty`):

- **As they are:** Q4_0, Q8_0, Q6_K.
- **Exact copies, no loss:** IQ3_XXS and IQ3_S as Q6_K (`iq3_to_q6k`, with a test that every value equals the IQ3
  dequantiser's); IQ4_NL and Q5_0 as Q8_0 (the same scale, each code as an int8).
- **Requantised Q8_0 copies, slightly lossy:** every other type the runtime does not take.
- **Wider types on a newer runtime:** at load ToRc asks the backend which of Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K,
  Q5_K, IQ2_XXS, IQ4_NL, BF16 and MXFP4 it takes as they are (`takes` in
  [kernels/src/platform/npu/split.rs](kernels/src/platform/npu/split.rs)) and sends those as they are; the log says
  `npu: the runtime takes N of 11 wider weight types as they are`. GenieX 0.13 takes all 11; an older runtime takes
  only the first three.
- Anything the NPU cannot take stays on the CPU, and the model still runs.
