# Third-party notices

ToRc is licensed under either of the MIT licence (LICENSE-MIT) or the Apache License 2.0 (LICENSE-APACHE), at your option. A few files carry data or definitions taken from other projects, under their own licences. The crates ToRc builds with, and their licence texts, are in [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md) (regenerate it with `tools/third_party.py`).

## ggml and llama.cpp (MIT)

Copyright (c) 2023-2026 The ggml authors. MIT licence: https://github.com/ggml-org/ggml/blob/master/LICENSE and https://github.com/ggml-org/llama.cpp/blob/master/LICENSE

- `kernels/src/quant/iq3s_grid.rs`, `iq2xxs_grid.rs`, `iq2xs_grid.rs`, `iq2s_grid.rs`, `iq3xxs_grid.rs`, `iq1s_grid.rs`
  and `ksigns.rs` - the grids and sign tables of IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M (from ggml's
  `ggml-common.h`), copied as data by `scripts/gen_ggml_tables.py`, since they define the formats.
- `model/src/chat/uniflags.rs` - the Unicode category ranges, generated from llama.cpp's `src/unicode-data.cpp` (itself generated from the Unicode Character Database).
- The quantised block layouts, their reference dequantisation and dot-product orders (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S, Q8_K, MXFP4, and Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M, whose portable kernels follow ggml's `ggml_vec_dot_*_q8_K` functions) and the GGUF file format are implemented from ggml's definitions, which the comments cite where they are used.
- `kernels/src/platform/cpu/x86mm.rs` - the AVX2 forms of the K-quant, IQ4_XS and IQ3_S products (the signed byte
  product as in `mul_sum_i8_pairs`, the scales applied by madd as in `ggml_vec_dot_q3_K_q8_K` and its siblings) follow
  ggml's.
- `model/src/vision/pixel.rs` - the image resize follows llama.cpp's `tools/mtmd` `resize_pillow` (itself after
  Pillow's resampling), and `model/src/vision/fixtures/test-1.jpeg` is llama.cpp's `tools/mtmd/test-1.jpeg`, used as
  test data.
- `model/src/models/qwen/dflash.rs` - the DFlash drafter takes llama.cpp's driver (`common/speculative.cpp`) as its
  reference.
- `kernels/src/platform/npu/ggml.rs` - declarations of ggml's C API (function signatures and enum values from `ggml.h`), used to call a ggml build at run time.
- `model/src/models/gemma/npu_gemma.rs` - Gemma 4's graph for the NPU follows llama.cpp's `src/models/gemma4.cpp` and its `build_moe_ffn`. `model/src/models/gemma/gemma_mtp.rs` - Gemma 4's draft model follows llama.cpp's `src/models/gemma4-assistant.cpp` and `common/speculative.cpp`.
- `model/src/models/qwen/hc.rs` `to_bf16` rounds as ggml's `ggml_compute_fp32_to_bf16`. The eight-lane horizontal sums in `kernels/src/platform/cpu/x86.rs`, `x86dot.rs` and `model/src/layers/moe.rs` add the lanes in the order of ggml's `hsum_float_8`.
- Where a model's maths has to match llama.cpp's to give the same answers, the code follows llama.cpp's and says so
  in its comments: MLA's absorbed attention (`model/src/layers/mla.rs`), LFM2's short convolution
  (`model/src/layers/rec.rs`, `build_shortconv_block`), the MoE's sigmoid gating and weight sums
  (`model/src/layers/moe.rs`, `build_moe_ffn`), ERNIE's rotary pairs (`model/src/layers/ops.rs`), gpt-oss's YaRN
  (`model/src/models/gptoss/gptoss.rs`, `rope_yarn`), and the tokenizer's SentencePiece rules, space prefix, BOS and Han
  ranges (`model/src/chat/tok.rs`, `llm_tokenizer_spm`). The code is ToRc's own.

ggml's MIT licence text:

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unicode data

`model/src/chat/uniflags.rs` holds Unicode general-category ranges, derived (through llama.cpp's tables, above) from the Unicode Character Database, under the Unicode License V3:

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## Pillow (MIT-CMU)

`model/src/vision/pixel.rs` - the image resize follows llama.cpp's `resize_pillow` (above), which is adapted from Pillow's
`src/libImaging/Resample.c` (https://github.com/python-pillow/Pillow). Pillow's licence text:

```
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

## LLVM runtime (Windows on ARM builds)

A Windows on ARM build made with llvm-mingw needs its `libunwind.dll` beside the executables. libunwind is part of the LLVM project, under the Apache License 2.0 with LLVM Exceptions (https://llvm.org/LICENSE.txt): if you pass your build on to others with that DLL, include that licence with it. The Windows on ARM zip does, in THIRD-PARTY-DLLS.md, with the licence of the WebView2Loader.dll beside it.

## Cephes

The `exp` used by attention and the MoE uses the polynomial coefficients of the Cephes `expf` with Cody-Waite range reduction (Stephen L. Moshier's Cephes Mathematical Library, distributed on Netlib), written afresh in Rust.

## Benchmark text

`tools/bench/lb_alice.txt`, `tools/bench/lb_p8192.txt` and `model/src/bin/tune_story.txt` are the opening of *Alice's Adventures in Wonderland* by Lewis Carroll, from Project Gutenberg eBook #11. `tools/bench/lb_p1k.txt`, `lb_p4k.txt`, `lb_p16k.txt` and `lb_p32k.txt` are the opening of *Pride and Prejudice* by Jane Austen, from Project Gutenberg eBook #1342. Both are in the public domain.

## Strata (MIT)

https://github.com/Niko1221/Strata

- `model/src/layers/moe.rs` `predict_block`: reading a prompt block's likely experts ahead by the next layer's router votes
  follows Strata's idea. The code is ToRc's own.

## Qwen4Snap35B (MIT)

https://github.com/abliter8-ai/Qwen4Snap35B, abliter8's fork of ik_llama.cpp for Qwen4 on the Snapdragon X.

- How ToRc drafts Qwen4's replies with the draft block in its own file was inspired by it.
- `kernels/src/lib.rs`, `model/src/layers/rec.rs` (`TORC_REC_SIGMA`): the delta-net state held scaled across a block.
- `model/src/tiers/npu.rs`: hot experts sent to the NPU by a memory budget, in their own types, and the dense products
  it sends there. The code is ToRc's own.

## Research credits

- `model/src/layers/moe.rs` `tail_skip` (fast mode, off by default): letting the experts already in RAM shape the routed
  set comes from A. Skliar et al., "Mixture of Cache-Conditional Experts for Efficient Mobile Device Inference",
  Transactions on Machine Learning Research, 2025 (arXiv:2412.00099). Their method reranks the router with a cache
  prior; ToRc's fast mode only drops low-ranked experts that would have to be read from disk.
- `model/src/models/qwen/forward.rs` `read_ahead` (TORC_READ_AHEAD, off by default): guessing a layer's experts by applying its
  gate to the previous layer's state is from A. Eliseev and D. Mazur, "Fast Inference of Mixture-of-Experts Language
  Models with Offloading", 2023 (arXiv:2312.17238).
- `model/src/runtime/ecache.rs` - keeping the experts a model uses most in memory, and warming the expert cache from
  a record of past use, are described by Eliseev and Mazur (above), by MoE-Infinity (Xue et al., 2024,
  arXiv:2401.14361) and by PowerInfer (Song et al., 2023, arXiv:2312.12456).
- `TORC_ATTN_FAST` (fattn.rs, off by default): attention scores as an exact integer product against the 8-bit keys,
  the query rounded to sixteen bits, is the technique of SageAttention (Zhang et al., 2024, arXiv:2410.02367), which
  quantises Q and K to int8.
- The attention cache's default format (TORC_KV), int8 with a scale per row: an 8-bit cache beside the 16-bit one, as
  llama.cpp has offered since its q8_0 cache (PR #4312).
- `TORC_NPU_MIN_N`: a smallest block before work goes to an accelerator, as llama.cpp's
  `GGML_OP_OFFLOAD_MIN_BATCH` (PR #18535).

## Qwen chat template

`model/src/models/qwen/chat.rs` `TOOL_CALL_RULES` is the tool-calling instruction text of the Qwen3.5 / Qwen3.6
chat template (the `tokenizer.chat_template` the Qwen models ship with), so that a request with tools is laid out as
the model was trained to see it. The same text is in Qwen's published `chat_template.jinja` for Qwen3-Coder
(huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct, Apache-2.0).

ERNIE 4.5's and Moonlight's chat templates have no tool format, so `model/src/chat/json_calls.rs` gives them the
tool instructions and the JSON call format of Qwen2.5's chat template (huggingface.co/Qwen/Qwen2.5-7B-Instruct,
Apache-2.0), which Qwen3-30B-A3B-Instruct-2507's template uses too.

## Other models' prompt formats

`model/src/models/gptoss/chat.rs` writes OpenAI's harmony format, its system line and its tool declarations as
gpt-oss's chat template does (github.com/openai/harmony and huggingface.co/openai/gpt-oss-20b, Apache-2.0).
`model/src/models/gemma/chat.rs` writes Gemma 4's turns, thinking channel and tool format as the chat template that
ships with Gemma 4 does. `model/src/models/glm/chat.rs` and `model/src/models/lfm2/chat.rs` write GLM-4.7's and
LFM2's turns and tool formats as the chat templates that ship with those models do. In each, the template is the
reference for every string, so the prompt is the one the model was trained on.

## At run time

The optional NPU tier loads a ggml build with the Hexagon backend (for example the one GenieX CLI installs) from the user's machine at run time. ToRc does not ship or link it.
