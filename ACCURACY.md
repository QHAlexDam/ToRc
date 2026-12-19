# Accuracy

How close each quant of a model comes to the original BF16 weights, measured in ToRc and in llama.cpp on the same
file and the same tokens. The question it answers: how much a quant costs in quality, and whether ToRc's maths gives
the same answer as llama.cpp's on that quant.

## Qwen4-35B-A3B, every bartowski quant

One maker's static set ([bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)), so
the files are comparable: the label is the type of the experts, and each file's other tensors are chosen the same way.
KL is KL(BF16 || engine) in nats, lower is closer. Same top is how often the engine's most likely next token is BF16's.
BF16's own perplexity on this text is 9.91.

| Quant | KL ToRc | KL llama.cpp | Perplexity ToRc | Perplexity llama.cpp | Same top ToRc | Same top llama.cpp |
|---|---|---|---|---|---|---|
| IQ1_M | 0.982 | 0.960 | 16.06 | 15.83 | 57.84% | 58.72% |
| IQ2_XS | 0.680 | 0.684 | 12.98 | 13.20 | 65.17% | 65.22% |
| IQ2_S | 0.656 | 0.653 | 13.04 | 12.89 | 66.49% | 65.51% |
| IQ2_M | 0.592 | 0.569 | 12.37 | 12.27 | 67.37% | 68.49% |
| Q2_K | 0.586 | 0.578 | 12.42 | 12.54 | 69.61% | 69.27% |
| IQ3_XXS | 0.375 | 0.385 | 10.91 | 10.94 | 74.84% | 73.86% |
| IQ3_XS | 0.319 | 0.302 | 10.34 | 10.21 | 74.89% | 76.21% |
| Q3_K_S | 0.323 | 0.320 | 10.69 | 10.48 | 75.38% | 75.53% |
| Q3_K_M | 0.302 | 0.302 | 10.32 | 10.45 | 76.80% | 76.06% |
| IQ3_M | 0.273 | 0.266 | 10.46 | 10.33 | 77.23% | 76.70% |
| Q3_K_L | 0.271 | 0.274 | 10.10 | 10.19 | 78.26% | 78.36% |
| IQ4_XS | 0.170 | 0.173 | 10.24 | 10.27 | 81.63% | 81.78% |
| Q4_0 | 0.454 | 0.447 | 11.58 | 11.55 | 70.88% | 71.03% |

The two engines land within 0.023 of each other on every quant, sometimes one closer to BF16 and sometimes the other,
so the ranking between quants is the same in both. Q4_0 reads much further from BF16 than IQ4_XS of the same size in
both engines, so that is the file, not the engine. Rows for IQ4_NL, Q4_1, the Q4_K, Q5_K and Q6_K files and Q8_0 are
added as they are measured.

### How it was measured

- **Reference:** Qwen/Qwen4-35B-A3B in BF16 through transformers, float32 logits, on the first 4,096 tokens of
  Pride and Prejudice (the 13k bench prompt).
- **llama.cpp** b13019, CPU: `llama-perplexity -m <file>.gguf -f <text> -c 4096 --chunks 1 --kl-divergence-base
  base.kld`. The text tokenizes to exactly the reference's tokens (checked token by token).
- **ToRc** 0.1.17, CPU, default settings (bit-exact path, no NPU): the same GGUF converted to .torc (`torc
  convert-gguf`, then `torc check --against` the GGUF), logits written for the same 4,096 tokens in blocks of 2048.
- **Scoring:** llama-perplexity's own scored positions (2048 to 4094, 2,047 positions), the same for all three. KL
  is summed over the tokens within 16 nats of the reference's top token, as llama.cpp's base file keeps them. The
  llama.cpp perplexity computed this way equals llama-perplexity's own Final estimate (IQ1_M: 15.8337 both).
- Machine: Snapdragon X1-26-100, 32 GB. The NPU is not used here; with it on, a prompt's numbers move slightly (the
  NPU rounds differently), see [GUIDE.md](GUIDE.md).

## Which weight types the NPU takes

The Snapdragon NPU (Hexagon, through GenieX's ggml backend) gets each matrix in a type it can run. ToRc picks it in
[model/src/tiers/npu.rs](model/src/tiers/npu.rs) (`up_ty`):

- **As they are:** Q4_0, Q8_0, Q6_K.
- **Exact copies, no loss:** IQ3_XXS and IQ3_S as Q6_K (`iq3_to_q6k`, with a test that every value equals the IQ3
  dequantiser's); IQ4_NL and Q5_0 as Q8_0 (the same scale, each code as an int8).
- **Requantised Q8_0 copies, slightly lossy:** every other type.
- **Wider types on a newer runtime:** at load ToRc asks the backend which of Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K,
  Q5_K, IQ2_XXS, IQ4_NL, BF16 and MXFP4 it takes as they are (`takes` in
  [kernels/src/platform/npu/split.rs](kernels/src/platform/npu/split.rs)) and sends those as they are; the log says
  `npu: the runtime takes N of 11 wider weight types as they are`. GenieX 0.13 and llama.cpp's current Hexagon backend
  take them; an older runtime takes only the first three.
- Anything the NPU cannot take stays on the CPU, and the model still runs.
