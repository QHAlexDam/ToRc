# Environment switches

ToRc runs well with none of these set: every default is chosen for the machine it finds. An environment variable
always wins over a tuned value ([AUTOTUNE.md](AUTOTUNE.md)). The bits a model produces never depend on the performance settings
below; the ones that do change output say so.

Most of what is listed here you will never need. Each switch is marked with its kind:

- **setting**: something you might set for your machine or your files. The guides cover the ones that matter.
- **diagnostic**: prints or writes something to look at.
- **development**: a code path, the off switch for one, or a threshold, left in from development. You can run ToRc
  without any of them. I kept them because each is working code that may earn its place on hardware I haven't tried,
  and switching a path off is how a default gets checked against what it replaced.

The switches are read once, when the program starts, so changing one means starting it again.

## Threads and the pool

| Switch | Kind | What it does |
|---|---|---|
| `TORC_POOL` | development | worker pool implementation |
| `TORC_QOS` | setting | macOS only: `0` leaves the engine's threads in the class macOS gives them; by default they are marked as work someone is waiting for (user-initiated), so macOS doesn't schedule them as background work |
| `TORC_PIN` | setting | `0` leaves worker threads unpinned, `1` pins them; pinned by default on Windows only (Linux and macOS leave it to the OS); `1` pins on Linux too (experimental there, though a user has measured it faster on a Snapdragon X under Ubuntu), and changes nothing on macOS, which has no way to pin a thread. Unset, on Windows, Auto-tune's measured choice for the model is used when there is one (AUTOTUNE.md) |
| `TORC_DECODE_THREADS` | setting | threads a reply step uses (the decode width; default: the tuned `decode_threads`, else all). On a part with two threads a core, one a core can write faster while the prompt still reads on all |
| `TORC_SPREAD` | development | `0` uses CPUs 0..n instead of spreading over the fastest cores |
| `TORC_SPIN_US` | development | microseconds a worker spins before it parks (default 200) |
| `TORC_TIMER_1MS` | development | asks Windows for a 1 ms timer so short waits are not rounded up to ~15.6 ms |
| `TORC_GUIDED` | development | `0` turns guided scheduling of work items off |
| `TORC_FLOW` | development | `0`: a fork-join per stage instead of flowing items between stages |
| `TORC_BLOCKED` | development | `0`/`1` overrides blocked item order (on by default on ARM64) |
| `TORC_DYN`, `TORC_MOE_DYN` | development | `0`/`1` overrides the dynamic work split (used where cores differ in speed) |

## Prompt blocks and batching

| Switch | Kind | What it does |
|---|---|---|
| `TORC_BLOCK` | setting | the prompt block size the server reads with (else the tuned value if it was measured from the same rule, else the rule: 512 on the CPU, 256 with the NPU, or 2048 with the NPU on the Qwen3.6-35B, the other Qwen3.5 / 3.6 MoE models and Qwen4 when the whole model is in memory, and 128 on two machines; Inkling 2: 512 on one machine, 256 on two; Gemma 4 and gpt-oss: 512) |
| `TORC_BLOCK_LONG` | setting | `b[,n]`: a prompt of n tokens or more (default 2048) is read in blocks of b. Without it, on two machines, torc-tune's long-prompt block is used if it found one (a prompt of four such blocks or more) |
| `TORC_CHECKPOINT`, `TORC_CHECKPOINT_MIN` | development: `TORC_CHECKPOINT`; the rest setting | state checkpoints while reading a prompt (retry granularity; the fewest tokens worth one) |
| `TORC_LARGE_LAYERS` | setting | `a-b`: TORC_EXPERTS_LARGE copies only layers a..b (a two-machine Inkling's share; the rest stay untouched in the mapping) |
| `TORC_INK_WAVE` | development | Inkling: `0` runs a prompt block's experts one at a time instead of as one wave (same bits) |
| `TORC_INK_RING` | development | Inkling: `0` keeps every position in the sliding-window layers' cache; by default they keep a ring of their window plus 5,120 positions (same bits; going back to a saved mark further than that reads the prompt again). Off with `TORC_GPU_ATTN` |
| `TORC_KV` | development | the attention cache's format: `f32`, `16` (sixteen-bit integers, a scale a row) or `8` (int8, a scale a row). Inkling (on the shared engine, fattn.rs, with its bias by distance and per-token sink): default `8` (`f32` keeps the numbers as computed, for a reference or a GPU path to match). The Qwen family: replaces its default (int8; sixteen bits for qwen4exp); not deepseek2. An f32 cache keeps attention on the CPU (the GPU tier takes 8 and 16) |
| `TORC_GEMM_MIN`, `TORC_PACKED_MIN`, `TORC_GEMM_IQ4`, `TORC_GEMM_Q45` | development | from how many vectors the packed matrix kernels take over; `TORC_GEMM_IQ4=0` keeps x86 IQ4_NL on the row kernels, `TORC_GEMM_Q45=0` keeps x86 Q4_1, Q5_0 and Q5_1 on them (same bits either way) |
| `TORC_X86_IQ8`, `TORC_X86_IQ8_MIN` | development | `TORC_X86_IQ8=0`: x86 IQ and Q3_K products over many vectors stay on the row kernels instead of the 8-rows-in-lanes kernel (needs VNNI; same bits either way); `TORC_X86_IQ8_MIN`: from how many vectors it takes over (default 16) |
| `TORC_MULTI`, `TORC_GROUPED`, `TORC_GROUPED_MAX` | development | multi-vector and grouped expert products |
| `TORC_RC`, `TORC_RC_WIDE` | development | rows per task in the row-split products |
| `TORC_FUSE` | development | fuses the down products into the gate/up sweep |
| `TORC_DENSE_DYN` | development | dynamic split of dense products |

## Kernels (per CPU)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_DOT`, `TORC_DOTN` | development | dot-product kernel variant for router and dense rows |
| `TORC_IQ4_ROWS` | development | IQ4_NL rows a pass for one vector on ARM (1, 2 the default, or 4; the same bits) |
| `TORC_KMM`, `TORC_KMM_MIN`, `TORC_KMM8_MIN`, `TORC_KMM_PANEL`, `TORC_KMM_X86_MIN` | development | K-quant matrix kernels and their thresholds |
| `TORC_MMLA`, `TORC_MMLA_MIN`, `TORC_MMLA8_MIN`, `TORC_MMLA_PANEL`, `TORC_VPANEL` | development | ARM i8mm (SMMLA) kernels and their thresholds |
| `TORC_MMLA_Q41` | development | `0`: Q4_1 products over many vectors stay on the dot kernels instead of SMMLA on ARM (the same bits either way; SMMLA is the default) |
| `TORC_MMLA_Q5` | development | `0`: Q5_0 and Q5_1 products over many vectors stay on the dot kernels instead of SMMLA on ARM (the same bits either way; SMMLA is the default) |
| `TORC_MMLA_MXFP4` | development | `0`: MXFP4 products over many vectors stay on the dot kernels instead of SMMLA on ARM (the same bits either way; SMMLA is the default) |
| `TORC_Q4X4`, `TORC_Q4X4_EXPERTS`, `TORC_Q4X4_HEAD`, `TORC_Q4X4_MIN`, `TORC_Q4X4_MAX` | setting: `TORC_Q4X4`; the rest development | repacked Q4_0 layout for i8mm machines |
| `TORC_Q6_MIN` | development | from how many vectors Q6_K uses the matrix kernel |
| `TORC_VNNI`, `TORC_X86_WIDE`, `TORC_X86_IQU`, `TORC_X86_PF_BLOCKS` | setting: `TORC_X86_PF_BLOCKS`; the rest development | x86 kernel choices (`TORC_VNNI=0`: no VNNI, in either its AVX or its AVX-512 form; `TORC_X86_IQU=0`: IQ2_XS, IQ3_XXS, IQ3_S and IQ1_M rows over more than 8 vectors make their groups again every 8 vectors instead of unpacking each row once; same bits); software prefetch distance in blocks (default 16, `0` off) |
| `TORC_IQG`, `TORC_IQG_MIN` | development | `TORC_IQG=0` keeps IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M weights on the portable kernels instead of the vector ones (ARM and x86; same bits); `TORC_IQG_MIN`: from how many vectors ARM with I8MM uses their matrix kernel, which IQ3_S and IQ4_XS weights take too (default 4; `TORC_IQG=0` leaves those on their dot kernels) |
| `TORC_GDN`, `TORC_REC_ROWS` | development | `0` uses the portable DeltaNet step; state rows per recurrence item |
| `TORC_GDN_CHUNK` | development | KDA chunked-recurrence chunk in tokens (`0`, off: the sequential step, which is what a run reads by default; 32 the measured chunk; not bit-identical) |
| `TORC_MOE_DRC`, `TORC_MOE_GRC`, `TORC_MOE_JG` | development | row chunking of the expert products |
| `TORC_HC_TILE`, `TORC_HC_FUSEQ`, `TORC_MIX`, `TORC_MIX_KB`, `TORC_MIX_SPLIT`, `TORC_MIX_MM`, `TORC_MIX_MM_MIN`, `TORC_MIX_PLANES`, `TORC_MIX_TOKEN_MAJOR`, `TORC_MIX_X86_ROWS` | setting: `TORC_MIX_MM`; the rest development | hyper-connection (Flash Next) mixer kernels and tiling; `TORC_MIX_MM=0`: a prompt's mixer products without SMMLA (on by default on ARM with i8mm, same bits); `TORC_MIX_TOKEN_MAJOR=0`: a prompt's mixer items row chunk first (the old order); `TORC_MIX_X86_ROWS=0`: one dot a (row, vector) on x86-64 instead of the rows kernel for a prompt (same bits); `TORC_MIX_MM_MIN`: the shortest block whose tokens are paired for the SMMLA products (default 32; 2 also pairs a draft-check block, same bits); `TORC_MIX_PLANES=1` (ARM): the mixer products read the input at 8 bits a block, as llama.cpp's Q8_0 activations are, instead of ToRc's 24 (a third of the integer work; changes the bits of prompts and replies) |
| `TORC_HC_X86` | development | `0` keeps qwen4exp's bf16 products (mixers, indexer, n-gram) on the portable loop on x86-64 instead of the AVX2 one (same bits) |
| `TORC_HC_X86_F64`, `TORC_HC_TILE23` | development | `0` turns off the f64 multiply-adds of a prompt's bf16 mixer products on x86-64 (the f32 products widened instead), or the two-rows-by-three-tokens tiles on ARM (one row by four tokens instead): same bits either way |
| `TORC_QSA_GATHER` | development | `0` turns the QSA gather of the attention off (decode tokens and prompt blocks) |
| `TORC_QSA_GATHER_BLOCK` | development | `0` keeps prompt blocks on the dense scores with the mask (the decode gather stays on) |
| `TORC_QSA_LIST` | development | `0` keeps the QSA gather a kernel call a run of picked positions (ARM; the list path gives the same bits) |
| `TORC_QSA_TOKEN` | development | `0` keeps a selected prompt block on the two-stage attention (ARM; the item per token and KV head gives the same bits) |
| `TORC_CPU_FAST` | setting | `1`: fast mode on the CPU. The default stays bit-identical; this turns on the changes that read faster for a rounding-level cost, today Qwen4's int8 indexer (`TORC_QSA_IX=i8`), int8 attention (`TORC_ATTN_Q8=1`, ARM) and its mixers' input on one 8-bit plane (`TORC_MIX_PLANES=1`, ARM), each still settable on its own (`TORC_MIX_PLANES=0` for the three planes). `TORC_NPU=1` turns the first two on, and `TORC_REC_SIGMA=1`; with both modes on the mixers' plane comes from this one |
| `TORC_ATTN_FAST` | setting | `1`: attention scores over each query rounded to sixteen bits, an exact integer sum against the keys: faster at long context, and no longer bit-identical to the default (the scores differ by about 3e-5 of the largest). Off by default. For models with an 8-bit cache and heads of up to 256 |
| `TORC_QSA_IX` | development | `i8`: qwen4exp's indexer scores its pooled keys in int8 (each query head and each pooled key rounded to int8 with a scale of its own, the products integer sums; SDOT on ARM): faster at long context, and not the default's bits, since a pick can flip at a near tie. Off by default |
| `TORC_ATTN_Q8` | setting | `1` (ARM with dotprod; qwen4exp's sixteen-bit cache, once its indexer is picking positions): a token with a selection attends over an int8 copy of the keys and values with a scale per 32 numbers, the queries rounded the same way, the scores integer sums a block at a time, in one pass over the positions it picked (no pages). Faster at long context, and no longer bit-identical to the default (int8 rounding); a token still gives the same bits alone or in any block. The copy adds a little over half the cache's size, made as positions are first read. Off by default |
| `TORC_ATTN_Q8_F16` | development | `0` keeps `TORC_ATTN_Q8`'s value sums in f32 (by default, on a processor with fp16, they run in half precision, eight numbers to an instruction, widened to f32 every 64 positions; the bits differ between the two) |
| `TORC_ATTN_SMMLA`, `TORC_ATTN_SMMLA_MIN` | setting: `TORC_ATTN_SMMLA`; the rest development | packed fast scores on ARM with i8mm (with `TORC_ATTN_FAST=1`): a page goes to matrix order once for the item and the scores run on the matrix units, the same sums and the same bits; `TORC_ATTN_SMMLA=0` takes the dot kernels; the minimum is the fewest slots an item needs for the pack to pay (default 64) |
| `TORC_ATTN_F32`, `TORC_ATTN_F32_MIN`, `TORC_ATTN_TILE`, `TORC_ATTN_TILE_MIN`, `TORC_ATTN_ROWS2` | setting: `TORC_ATTN_TILE`; the rest development | attention page conversion to f32 and tiling (the tiled path: ARM only, on by default for the Qwen3.6-35B's architecture, `TORC_ATTN_TILE=0` or `1` to choose) |
| `TORC_GGML_REF` | development | the kernel tests ask ggml itself as well: path to the harness `scripts/ggml_ref.sh` builds from a ggml checkout. Unset, those tests say so out loud and pass, so a machine without ggml still builds green |

## Memory and disk (models bigger than RAM)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_CACHE_MB` | setting | expert cache budget (`0` off; a size streams the experts through a cache of that size, even for a file that fits, never bigger than the experts themselves; by default on when the file does not fit in memory) |
| `TORC_MAPLESS` | setting | `0` keeps the model file mapped while the expert cache streams from it. By default the load copies the other tensors out and drops the mapping, because Windows slows every read of a file that is still mapped. A shard (`<model>.layers`) and `TORC_NPU=pure` keep the mapping. A mapless load doesn't warm the model first (`TORC_WARM` is ignored) |
| `TORC_ROW_CACHE` | setting | after a mapless load, how many rows of Flash Next's n-gram table are kept in memory once read from the file (default 1048576) |
| `TORC_CACHE_LAYERS` | setting | `a-b`: the layers this machine loads ahead (expert cache warm set, NPU hot experts); on two machines each one's own half by default ([TWO-BOX.md](TWO-BOX.md)) |
| `TORC_IO`, `TORC_IO_THREADS`, `TORC_IO_DEPTH`, `TORC_IO_PIECE_KB`, `TORC_IO_SORT`, `TORC_IO_BUFFERED` | development: `TORC_IO`, `TORC_IO_BUFFERED`; the rest setting | how expert reads are issued ([EXPERT-CACHE.md](EXPERT-CACHE.md)) |
| `TORC_OWN`, `TORC_OWN_LARGE`, `TORC_OWN_PREFETCH` | development: `TORC_OWN`; the rest setting | an owned copy of the weights that are always in memory; that copy on large pages (it turns the copy on too); `0` turns the expert cache's read-ahead off |
| `TORC_LARGE_PAGES`, `TORC_EXPERTS_LARGE`, `TORC_KLAY`, `TORC_KLAY_DENSE`, `TORC_KLAY_HEAD`, `TORC_KLAY_LARGE`, `TORC_KLAY_LAZY`, `TORC_KLAY_Q6` | setting: `TORC_LARGE_PAGES`, `TORC_EXPERTS_LARGE`, `TORC_KLAY_LARGE`; the rest development | large pages for the expert cache (on by default on Windows, `0` turns them off), for the experts of a model that fits, and for the laid-out copies of K-quant matrices (ARM) |
| `TORC_KLAY_IQ3` | setting | IQ3_S and IQ3_XXS expert matrices also held laid out as nibbles (ARM; the copy is 1.22x the IQ3_S source, 1.37x the IQ3_XXS), their products reading it (the same bits). Unset: IQ3_S on when the model file with the copies still fits in 80% of the installed memory (on a pipeline, each machine counts its own layers), IQ3_XXS off (on UD-IQ2_M its copy gave the same speed once warm and about 4 s more on the first prompt after a load); `1` forces both on, `0` both off |
| `TORC_WARM`, `TORC_WARM_PROFILE` | setting: `TORC_WARM`; the rest development | reading the file into memory at load: `0` skips it, `1` forces it, `wait` does it before requests are taken (default: when the model fits); `TORC_WARM_PROFILE=0` skips warming the expert cache from the usage file |
| `TORC_READ_AHEAD`, `TORC_READ_AHEAD_BLOCK` | development | read-ahead of the next layer's likely experts (off by default) |
| `TORC_TAIL_SKIP` | setting | FAST MODE, changes output: `r` skips an expert that every token ranks r or lower (from 1) and that is not in RAM (off by default) |

## Two machines

| Switch | Kind | What it does |
|---|---|---|
| `TORC_PIPE`, `TORC_PIPE_SPLIT`, `TORC_PIPE_PULL`, `TORC_PIPE_TIMEOUT`, `TORC_PIPE_FALLBACK`, `TORC_PIPE_TOPK` | development: `TORC_PIPE_TOPK`; the rest setting | the layer pipeline over two machines ([TWO-BOX.md](TWO-BOX.md)); for Inkling 2 the split counts layer passes (default 26 of 48) and the prompt is read in blocks of 256 (unless `TORC_BLOCK` or the tune file says otherwise). `TORC_PIPE_TIMEOUT` (seconds, default 90, 0 for none) is the longest the main machine waits for a reply, and the longest a worker waits for the rest of a request once its first bytes are in |
| `TORC_PIPE_BIND` | setting | on a worker: the address it listens on (default: every interface; a worker has no authentication) |
| `TORC_PIPE_DAMAGE` | diagnostic | two machines: `N` changes one byte of the Nth frame of rows this machine sends (a main machine's Nth request, a worker's Nth reply) after its check was made, to prove the frame check: the machine that reads it says the frame arrived damaged, and torc-server reconnects and goes on from its last checkpoint (a short prompt with none yet fails its request; torc-run stops) |
| `TORC_PIPE_TUNED` | development | on the main machine: `1` tunes both machines together (torc-tune tries each guided, pinning and reply-threads candidate on the worker too) and runs the worker with the values that tune chose, if they were measured with that worker; off by default until measured on every two-machine model ([TWO-BOX.md](TWO-BOX.md)) |
| `TORC_PIPESPEC` | development | `0` turns pipelined speculation off |
| `TORC_PIPE_BLOCKDRAFT` | setting | two machines, a Qwen4 file's drafts: checked several at a time as one block through both machines, in place of pipelined speculation's one token a pass. On by itself with `TORC_SLOTS` of 2 or more (two conversations then fill both machines: 58 to 61 tokens a second between them on two Snapdragon X boxes, 48 without it); `0` keeps speculation there, `1` uses blocks with one conversation too (37 against speculation's 45) |
| `TORC_EP`, `TORC_EP_MIN_N` | development | expert-parallel worker and the smallest block worth sending |
| `TORC_HEAD_SPLIT` | development | splits the output head across the machines |

## NPU (Snapdragon Hexagon, through a ggml build)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_NPU`, `TORC_NPU_DIR`, `TORC_GEMMA_NPU` | setting | turns the NPU tier on (changes output: not bit-exact, prompts only; `pure` runs Gemma 4 whole on the NPU); where the ggml build is; Gemma's NPU parts |
| `TORC_NPU_MIN_N`, `TORC_NPU_BLOCK`, `TORC_NPU_GROUP` | development | smallest block for the NPU; longest block per graph; layers per buffer (Gemma 4 whole on the NPU) |
| `TORC_NPU_DEV`, `TORC_NPU_BUF_MB` | development | the ggml device to open, by name (default `HTP0`); the largest NPU weight buffer in MiB (default 256 on Linux, `0` one buffer, the Windows default) |
| `TORC_NPU_MAX_MB` | development | the most weight bytes to put on the NPU, in MiB (default `0`, no limit): what is past it stays on the CPU. For a Linux driver that maps the NPU's buffers inside a small address window |
| `TORC_NPU_PROFILE`, `TORC_NPU_HOT`, `TORC_NPU_HOT_MIN`, `TORC_NPU_PAD` | setting: `TORC_NPU_PROFILE`, `TORC_NPU_HOT`; the rest development | hot experts on the NPU: a usage file to take them from (default: the one this machine keeps for the model, on one machine or two), how many a layer (16, or 32 on one machine with the Qwen3.6-35B and the other Qwen3.5 / 3.6 MoE models when the whole model fits with 8 GB to spare, or 24 with Qwen4 under the same condition; `0` none) |
| `TORC_NPU_ASYNC`, `TORC_NPU_GUIDED`, `TORC_NPU_WARM`, `TORC_NPU_Q8`, `TORC_NPU_HEAD`, `TORC_NPU_HELPER_PRIO` | development | scheduling and form of the NPU work |
| `TORC_NPU_TEST_MAP_MB` | test | treats the NPU as refusing to map more than this many MB, to test the fallback to fewer hot experts |
| `TORC_NPU_SHARED` | development | `0` keeps the shared expert on the CPU |
| `TORC_MOE_CACHE_SUB` | development | the tokens a piece holds when a block of more than 512 goes through the expert-cache path (default 256; `0`: the whole block at once); same bits |
| `TORC_NPU_PARCOPY` | development | `1`: a big NPU graph's copies in and out split over the pool (no gain measured; off) |
| `TORC_REC_SIGMA` | development | `1`: Qwen4's delta-net state held scaled across a block's tokens (the idea is abliter8's Qwen4Snap35B); faster recurrence, not bit-identical (against the model's BF16 original the CPU path moves from 0.372 to 0.389 nats). On by default with the NPU, where it is 5% of the read; `0` turns it off |
| `TORC_HC_NORM` | development | `f32`: a prompt block's mixer norms sum their squares in f32 over 16 lanes instead of f64 in index order (no gain measured; a rounding-level change) |
| `TORC_NPU_MIXG` | development | `0`: a Qwen4 mixer's products as two NPU calls with copies in and out, instead of one graph whose input and outputs the CPU writes and reads in place |
| `TORC_NPU_INJ` | development | `0`: a Qwen4 mixer's inject product stays on the CPU, on the quantised streams, while down and up go to the NPU (the path before the inject rode the down product's graph; it also turns the one-graph mixer off) |
| `TORC_NPU_ROUTER` | setting | whether the NPU tier holds the routers and gives a prompt block's router logits: on by default for Qwen4 (qwen4exp), where it read a 13K prompt 5.7% faster (the routing can differ from the CPU path's at near ties); `0` keeps them on the CPU, `1` turns it on for the other models too (not measured there) |
| `TORC_NPU_EXACT`, `TORC_NPU_HOT_MB` | development | `TORC_NPU_EXACT=0`: IQ3_XXS and IQ3_S hot experts go to the NPU as Q8_0 copies (lossy) instead of the exact Q6_K copies they get by default; `TORC_NPU_HOT_MB=N`: the hot experts chosen by a budget of N MiB of NPU memory across all layers, the most used per MiB first and at most 64 a layer, instead of the same count in every layer (the budget form is abliter8's Qwen4Snap35B; off by default) |
| `TORC_NPU_NATIVE` | development | dense weights in Q4_K, Q5_K, BF16 and the other types a newer NPU runtime takes (GenieX v0.13.0) go up as they are instead of as Q8_0 copies (exact, and smaller) when the runtime says it takes them; `0` keeps the copies, `1` sends them whatever the runtime said |

## GPU (Vulkan, through wgpu; in the release zips, or built with the `gpu` feature)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_GPU_ATTN` | setting | `1`: long prompt blocks' attention shared between the GPU and the CPU (not bit-exact, prompts only) |
| `TORC_GPU` | setting | the adapter, by a piece of its name (default: the first integrated GPU, else the first GPU) |
| `TORC_GPU_SHARE` | setting | the GPU's share of each block's work, 0..1 (default: learned per machine, GPU, kernel and attention shape, kept in the tune file) |
| `TORC_GPU_KERNEL` | development | `generic`: every shape on the generic kernel, to measure a shape's own kernel against it (default: the kernel `gpu.rs` lists for the shape) |
| `TORC_GPU_SLICE` | development | the most work (query heads x keys) in one GPU submission (default: about half a second of this GPU's measured speed) |
| `TORC_GPU_MIN`, `TORC_GPU_FROM` | development | smallest block it takes (32); fewest keys the block's last token must see (4096) |
| `TORC_GPU_SPLIT`, `TORC_GPU_WG` | development | a block's keys split into this many parts that run side by side (default: chosen per block, `1` no split); the workgroups the split aims for (64) |
| `TORC_GPU_CHECK` | setting | `1`: runs the GPU's tokens again on the CPU and prints the largest difference, the kernel and the slices |
| `TORC_GPU_STATS` | diagnostic | `1`: prints where the GPU tier's time went, every 256 blocks |

## Drafting (MTP) and serving

| Switch | Kind | What it does |
|---|---|---|
| `TORC_MTP`, `TORC_MTP_FILE`, `TORC_MTP_HEAD`, `TORC_MTP_FILL_FULL` | setting: `TORC_MTP`, `TORC_MTP_FILE`; the rest development | the most MTP drafts a pass (default 8, at most 16, `0` off); a separate MTP block file, or `self` for the block a Qwen4 (qwen4exp) file carries itself (a server takes that one without being asked and drafts with it, on one machine or as the main of two; `TORC_MTP=0` turns that off); draft head; full-block fill |
| `TORC_DRAFT`, `TORC_DRAFT_N`, `TORC_DRAFT_P`, `TORC_DRAFT_HEAD`, `TORC_DRAFTS` | setting: `TORC_DRAFT`; the rest development | Gemma's drafter (the path to its assistant model); drafts per pass; fixed threshold; its head; a file for the planner's calibration (torc-run only) |
| `TORC_STATUS` | setting | `1`: the server's own status page, at `/` on the server's port, and the numbers it draws at `/torc/status`: the model, how far the prompt being read has got, and the replies that went through it. This machine only, unless `TORC_STATUS_NET=1`. From this machine it answers only to localhost or a loopback address, so a reverse proxy on the same machine is refused |
| `TORC_STATUS_PORT` | setting | the status page on a port of its own, and not on the API's: on every network with `TORC_STATUS_NET=1`, this machine only otherwise, whatever `TORC_HOST` says. So the page can be open to the network while the API isn't |
| `TORC_STATUS_NET` | setting | `1`: other machines can open the status page too. On the API's port the server also has to listen on the network (`TORC_HOST`); on its own port (`TORC_STATUS_PORT`) this is all it takes |
| `TORC_STATUS_KEY` | setting | `1`: other machines need the API key to open the status page. A browser asks for it in its own login box (any user name, the key as the password); a client sends it as `Authorization: Bearer` or `x-api-key`. This machine never needs it, and with no `TORC_API_KEY` set other machines are refused |
| `TORC_STATUS_TEXT` | setting | `1`: the status page shows the end of each request, where the question usually is, and the start of its reply. The server says at start who can read them |
| `TORC_STATUS_CLIENT` | setting | `1`: the status page shows the address each request came from. The server says at start who can read them |
| `TORC_STATUS_NAMES` | setting | names for addresses on the status page, as `192.0.2.10=desk, 192.0.2.11=laptop`; an address not listed is shown as it is |
| `TORC_HOST` | setting | the address the server listens on (default: this machine only). Set `TORC_API_KEY` whenever it opens the server to a network |
| `TORC_API_KEY` | setting | the key another machine's requests must carry, as `Authorization: Bearer` or `x-api-key`. This machine's requests never need it |
| `TORC_CANCEL_ON_CLOSE` | setting | `0`: a request whose client closes the connection is served to the end anyway. By default the server looks between prompt blocks, and every few tokens of a reply, and stops once the client has gone (what is read of the prompt is kept for a request that comes back with it). As llama-server does, a client that closes only its sending side and waits for the reply looks gone too; such a client needs `0` |
| `TORC_SLOTS` | setting | the chats held at once on one loaded model (default 1). Each slot keeps its own chat (one context's keys and values more per slot) and the slots take turns, so on one machine two chats write at about half the speed each. A new request goes to the slot that already holds its chat, else to a free one, else to the one idle longest. With Qwen4 over two machines (`TORC_PIPE`) two chats write about 1.8 times as fast as one. `/slots` shows each slot |
| `TORC_SLOT_SLICE` | setting | with `TORC_SLOTS` over two machines: how long (ms, default 1000) a prompt is read before a waiting chat gets a turn. Shorter lets a new chat start sooner and reads long prompts slower |
| `TORC_IDLE_SAVE`, `TORC_IDLE_SAVE_MIN` | setting | seconds without a request before the current chat's state is saved (default 60, `0` never); the fewest prompt tokens a one-message chat needs to be saved then (default 8192) |
| `TORC_MARKS`, `TORC_MARK_DIR` | setting | saved conversation states kept per machine (default 16) |
| `TORC_TOKENIZER`, `TORC_VOCAB_MAP`, `TORC_NGRAM_IDMAP` | setting | a vocabulary-sliced model's original tokenizer and id maps |
| `TORC_HEAD` | setting | changes output: Gemma 4's output head at load (default `q4_0`; `q8_0`, or `file` for the file's own head) |
| `TORC_TUNE_LENS`, `TORC_TUNE_TEXT` | setting | torc-tune's prompt lengths and text |

## Pictures (the mmproj tower)

| Switch | Kind | What it does |
|---|---|---|
| `TORC_MMPROJ` | setting | the vision projector (`mmproj-*.gguf`) a `torc-server` loads beside its model: requests may then carry pictures, as an OpenAI `image_url` part holding a `data:` URL. Without it a request with a picture is answered with 400, and a text-only request is served exactly as before |
| `TORC_VIT_GELU` | development | the picture tower's gelu: `tanh` (what the reference graph runs) by default, `erf` to compare against the exact curve |
| `TORC_VIT_MAX_TOKENS` | setting | the most prompt tokens one picture may cost (1024 by default): the ceiling that shrinks a large upload before the tower sees it. Raise it on a server whose context can hold a document page or a wide screenshot at full size |
| `TORC_VIT_DEEPSTACK` | development | `0`: the tower's deepstack planes are left out of the language model's layers, so the same picture is answered from the merger's rows alone (Qwen3-VL: projectors at tower blocks 8/16/24, added after language layers 0/1/2) |

## Diagnostics

| Switch | Kind | What it does |
|---|---|---|
| `TORC_PROF` | diagnostic | `1`: where the time goes, per phase |
| `TORC_TRACE` | diagnostic | `1`: one line per layer about the hidden state (to see where two runs part) |
| `TORC_DUMP` | diagnostic | a folder: each layer's state written there as `<layer>.f32`, to compare with a reference |
| `TORC_TRACE_ROUTES` | diagnostic | `1`: each token's best six experts with their router logits |
| `TORC_DUMP_ROUTER` | diagnostic | a folder: each layer's router logits for a block written there as `router<layer>.f32` (rows of tokens), to compare expert choices with a reference |
| `TORC_ROUTER_F32` | development | `1`: router logits from an f32 copy of the router, in place of the fp16 copy's sums (qwen4exp: f64 sums); faster, changes the bits (checked by KL) |
| `TORC_BENCH_NT`, `TORC_BENCH_OFF` | diagnostic | the kernel benches in `kernels/tests`: threads, and the first CPU they are pinned from |
| `TORC_METRICS` | diagnostic | server per-request timings |
| `TORC_ROUTES`, `TORC_NPU_PROFILE_OUT` | diagnostic | write every call's expert routes; write a usage file of expert counts |
| `TORC_PLANLOG`, `TORC_DRAFT_LOG`, `TORC_NPU_VERBOSE` | diagnostic | drafting planner and drafter logs; NPU detail |
| `TORC_MTP_TAIL` | development | a Qwen4 (qwen4exp) file's draft block reads the whole prompt before it drafts. `TORC_MTP_TAIL=n` has it read the last n tokens only (never less than its indexer's budget and a pool): a long prompt reads a few percent faster, and the block keeps fewer drafts after it, so the reply is written slower (measured at 16k: 14% slower). Drafts are checked by the whole model, so this never changes the reply |
| `TORC_MTP_FILLHASH` | diagnostic | hash of the MTP fill, for checking it |
| `TORC_ATTN_EXACT` | diagnostic | `1`: prompt attention in f64, the reference the faster paths' rounding is judged against (slow; changes the bits) |
| `TORC_REC_F32`, `TORC_KV16` | diagnostic | `1`: DeltaNet state in f32; attention cache at sixteen bits: tests of the rounding (both change the bits) |
| `TORC_KL_BUCKET`, `TORC_KL_FROM` | diagnostic | torc-kl: mean KL per bucket of positions; score from a position on |
