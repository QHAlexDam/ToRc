# Changelog

## 0.1.17 (21 December 2026)

**Two boxes check every frame they send each other, and the NPU no longer takes the server down when the driver will
not map a buffer**

- **Two boxes: every frame between the machines carries a check.** On a USB4 link Windows hands TCP's checksum to the
  network adapter, and we measured such a link delivering one segment's bytes in another's place about once in 70 GB,
  with no error: a prompt block's rows changed, and 5 of 72 runs of one long prompt on two boxes gave a slightly
  different reply. Each request, reply and early frame now ends with a 64-bit check over its bytes and its number on the
  connection, so a frame that is changed, repeated, missing or out of place is refused. torc-server then reconnects and
  goes on from its last checkpoint, or a reply from its prompt's mark. With a frame damaged on purpose in each
  direction, in the prompt and in the reply, with and without drafts, every reply came out the same as an undamaged run.
  The checks cost no reading speed we could measure: two Snapdragon X boxes read a 16k prompt at 423 tokens a second
  with the NPU and 165 on the CPU, as before. Both machines need 0.1.17 (pipe protocol 15); an older one is refused at
  the hello.
- **Two boxes: a checkpoint is the same point on both machines.** A long prompt's checkpoint is now named by an id the
  worker keeps, with the one before it. Before, a checkpoint whose answer was lost left the worker at the newer point
  and the main machine at the older one, and the prompt went on from there with no error.
- **Two boxes: a reply with drafts goes on after a link error.** With block drafts (the default with TORC_SLOTS of 2 or
  more) a link error in the middle of a reply ended the request; it now goes on from the prompt's mark without drafts,
  as replies without drafts already did.
- **A refused NPU buffer map no longer ends the server.** On Linux the NPU driver can refuse to map a weight buffer
  (without 64-bit DMA it maps far less than Windows does), and a server that had kept a usage file put up all its hot
  experts at start and aborted. Every call that can reach the driver now catches the error. At start the server tries
  again with half of each layer's hot experts, the most used kept, halving until they fit, then the NPU's other weights
  alone, then the CPU alone. On a running server the pass that was on the NPU fails, and the CPU takes the NPU's work
  from the next pass. Reported by RainerSC, with a clean repro.
- **NPU: a first start says why it places no hot experts.** Hot experts come from this machine's usage file for the
  model (or TORC_NPU_PROFILE); with neither, the server now says so and names the path it looked in, instead of starting
  with none and no message.
- **Qwen4 files whose n-gram table is in Q4_1 or Q5_1 load.** bartowski's Q4_1, Q5_K_S and Q5_K_M files keep that
  table in those types and were refused at load (`per_layer_token_embd.weight missing or unexpected`). Found while
  measuring every quant of the model against its BF16 original.
- **IQ3 nibble copies:** the room check counts the layers' own IQ3 matrices too, and is made before large pages are set
  aside, so the blocks set aside match what the layers ask for.
- **TORC_CACHE_MB with something that is not a number** (such as `32GB`) now says so at start instead of being treated
  as unset.
- **Unsafe code:** the unsafe blocks now say why they are sound, and the ones that relied on their callers for a buffer's
  length now check it, so a short buffer stops with an error instead of being read past its end.
- Smaller: BF16 rows (the attention K and V of ISTA's GSQ files) no longer allocate a buffer on every call; x86 with
  VNNI skips widening the mixers' inputs it never reads; a reply that gives its own length is read as it arrives rather
  than allocated from that length; the expert-parallel development link (TORC_EP) carries the same check.

Every change above gives the same logits as 0.1.16 on a Snapdragon X box: Qwen4 GSQ-RCO IQ3_XXS, Qwen4 Q4_K_M and
Qwen3.6 UD-IQ2_M, in blocks of 512 and one token at a time.

## 0.1.16 (16 December 2026)

**Qwen4 on the Snapdragon X: prompts read about three times faster with the NPU, replies drafted on one box and on
two, and two boxes read over 400 tokens a second**

- **Qwen4-35B-A3B reads much faster with the NPU on.** On one Snapdragon X box ISTA's GSQ-RCO IQ3_XXS file reads a 4k
  prompt at 250 tok/s and a 16k prompt at 249 (0.1.14: 88 and 82). The NPU now takes far more of the model: dense
  weights in types it used to refuse, the mixers' products as one graph, the routers, and each layer's busiest experts
  by a memory budget. Prompts go through in blocks of 2,048 tokens, and with the NPU on, attention and its indexer
  score in int8 and the delta-net state is held scaled on blocks of 32 tokens or more. Against Qwen's own BF16 weights
  the GSQ file measures a KL divergence of 0.372 on the CPU and 0.378 with the NPU (one text, one file). Qwen4 Q4_K_M
  reads 178 at 4k and 172 at 16k with the NPU, Unsloth's UD-IQ2_XXS 244 at both (0.1.15: 85).
- **The CPU is faster too, with the same answers bit for bit.** The experts' gate and up matrices in the IQ types now
  go through SMMLA as down already did (2.6 times faster on those), the delta-net kernel keeps its sums in registers
  (1.85 times), and attention reads its picked rows as one list. The GSQ file on one box, on the CPU: 98 tok/s at 4k
  (0.1.14: 80). Every file in the regression gives the same logits as 0.1.15.
- **x86: the Qwen4 mixers run on VNNI** (AVX-VNNI or AVX512-VNNI), with the same bits. The GSQ file on a Core
  i9-13900K: 117 tok/s reading a 4k prompt and 29.5 writing (0.1.15: 106 to 107 and 19).
- **Fast mode** (a switch on the app's Load screen, `TORC_CPU_FAST=1`): the changes that are faster for a
  rounding-level cost. On ARM, Qwen4's attention and indexer score in int8 and its mixers read their input at 8 bits;
  on x86 only the indexer changes, and it measured no faster there. On one box the GSQ file reads 9 to 25% faster on
  the CPU (110 against 98 at 4k), Q4_K_M 4 to 16% and UD-IQ2_XXS up to 13%, more on long prompts. The GSQ file
  measures 0.382 against Qwen's weights in fast mode. Off unless you turn it on.
- **Qwen4 drafts its replies with its own draft block**, the one in its own file, on one box and on two. In the
  default mode the replies are the same text as without drafts. The draft block reads the prompt too, which costs a
  little reading: the GSQ file on one box with the NPU reads 263 at 4k with drafts off and 250 with them on, and
  writes 22 to 25 against 25 to 32. `TORC_MTP=0` turns drafts off.
- **Two boxes:** the GSQ file over USB4 with the NPU reads a 4k prompt at 397 tok/s, 16k at 423 and 32k at 414, and
  writes 40 at 4k (0.1.14, on the CPU: 150 and 24.6). On the CPU alone, bit-exact: 170 and 40. A prompt's checkpoint is
  taken every 16,384 tokens instead of 4,096, since each one emptied the pipeline.
- **Two conversations at once on two boxes** (`TORC_SLOTS=2`): a conversation's drafts are checked as one block
  through both machines while the other conversation's half runs on the first. Two 512-token code replies at once
  write 63 tok/s between them in fast mode and 57 in the default mode, timed from start to finish (67 and 61 adding
  each conversation's own speed), where 0.1.15 writes 51 in the same test.
- **Auto-tune is faster** (28 to 17 minutes on Qwen3.6 UD-IQ2_M, 20 to 11 on two boxes), tunes a second block size
  for long prompts on two boxes, and measures the NPU with the busy experts the server will have.
- **Qwen3.8 Flash Next reads faster on two boxes:** the 107 GB file reads a 4k prompt at 131 tok/s against 77 to 90 on
  0.1.15, 16k at 129 against 79 and 32k at 117 against 73, and writes at the same 14 to 18. PERFORMANCE.md has new
  rows for it on one box, a Core i9-13900K and a laptop.
- A newer Qualcomm runtime is used when it is there. GUIDE.md walks through the NPU on Linux, step by step.
- PERFORMANCE.md: each row says which ToRc version measured it, Qwen4 and Flash Next are at the top, and there are
  rows with drafts off beside the default.
- Thanks to abliter8, whose Qwen4Snap35B, a fork of ik_llama.cpp for Qwen4 on the Snapdragon X, inspired how ToRc
  handles Qwen4's drafts and putting more of the model on the NPU.

## 0.1.15 (13 December 2026)

**Two fixes: Unsloth's UD-IQ2_XXS Qwen4 runs, and the app finds a vision file the way a download leaves it**

- **Unsloth's Qwen4-35B-A3B UD-IQ2_XXS now runs.** 0.1.14 loaded it and then stopped at the first token with
  `mixer blk.0.hc_attn_inject.weight: quantized, not bf16`. In this file the mixer's down and up matrices are in a type
  ToRc has no mixer kernel for, so they were turned into BF16, but the inject matrix beside them was left in Q8_0 and
  the BF16 path could not read it. Now all three go to BF16. The answers match 0.1.14 run with `TORC_MIX=bf16`, which
  works round it on 0.1.14. On one Snapdragon X box the file reads a 1k-token prompt at 82 tokens a second and writes
  at 25.
- **The desktop app finds the vision file one folder up.** A Hugging Face repo keeps the mmproj file at the top and
  each quantisation in its own folder, and the app only looked beside the model. It now also looks in the folder
  above: a vision file named after the model, or, when that folder is named after the model and holds no model of its
  own, its vision file (F16 first). The load page says where it looked.
- PERFORMANCE.md has a section for Qwen4-35B-A3B UD-IQ2_XXS on a Snapdragon X box.
- Thanks to mirh on Reddit, who reported both.

## 0.1.14 (11 December 2026)

**Faster IQ models on ARM and x86, gpt-oss faster on ARM, and the GSQ-RCO Qwen4 now runs** :)

- **ISTA's GSQ-RCO Qwen4-35B-A3B (IQ3_XXS) now runs.** Its attention keeps K and V in BF16, which 0.1.13 had no
  kernel for, so it stopped on the first request. On one Snapdragon X box it reads a 1k prompt at 83 tok/s (90 with the
  NPU) and writes at 24.5, where llama.cpp b13019 reads 50 and writes 20.4.
- **IQ quantisations are much faster.** IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS now have vector
  kernels on ARM and x86, and on ARM long prompts go through SMMLA for the experts' down matrices and for dense
  matrices. Same results bit for bit. On one Snapdragon X box, Qwen3.6-35B-A3B UD-IQ2_M reads a 1k prompt at 162 tok/s (0.1.13: 83, llama.cpp b13019: 73) and
  writes at 40 (0.1.13: 15.5, llama.cpp: 26.5), and the dense Qwen3.8-27B GSQ-RCO IQ3_S reads at 14.6 and writes at
  6.2 (0.1.13: 7.6 and 1.7). On a Core i9-13900K UD-IQ2_M reads 287 tok/s at 1k against llama.cpp's 131.
- **IQ3_S experts are also kept as nibbles when there's room** (ARM): a lossless copy, about 1.2x the size of the IQ3_S
  experts, that they read faster from. On two boxes the GSQ-RCO Qwen4 writes about 7% faster with it. It switches
  itself on when the copy fits in 80% of memory (on two boxes, each box sizes it for its own layers), and each layer's
  copy is made the first time the layer is used, so the first prompt after loading takes a few seconds longer.
  IQ3_XXS experts can be kept the same way (1.4x), but on UD-IQ2_M that made no difference once warm, so it is off
  unless asked for. `TORC_KLAY_IQ3=1` turns both on, `0` both off.
- **gpt-oss-20b reads prompts much faster on ARM:** its MXFP4 experts now go through SMMLA. On one Snapdragon X box it
  reads a 1k prompt at 167 tok/s (0.1.13: 95, llama.cpp b13019: 111) and writes at 29. From 4k up it also writes
  faster than llama.cpp: 25 against 14 at 8k, 17.6 against 2.7 at 32k.
- **More SMMLA on ARM:** Q4_1, Q5_0 and Q5_1 matrices over long prompts (Qwen3.6 Q4_0's down experts are Q4_1).
- **x86 prompt kernels** for Q4_1, Q5_0 and Q5_1, and for Q3_K and every IQ type (eight rows at once, with VNNI). On
  a Core i9-13900K a 512-token prompt reads 3% faster on Qwen3.6 Q4_0, 12% on UD-IQ2_M and 74% on the 27B IQ3_S.
  Same results.
- **Dense K-quant matrices laid out at load** (the attention and DeltaNet matrices of files that keep them in
  Q4_K/Q5_K/Q6_K), as the experts already were: GSQ-RCO Qwen4 reads about 13% faster. `TORC_KLAY_DENSE=0` turns it off.
- `torc-server` and `torc-run` now print the `TORC_` switches they were started with, so a log or a bug report shows
  them. The API key's value is never printed, only that it is set. With an expert cache, `torc-server` also prints
  its hit rate after each reply, as `torc-run` does.
- **The expert cache can no longer starve the machine (issue #15).** A `TORC_CACHE_MB` bigger than the experts is cut
  to their size, and on large pages the cache locks no more than is free when it starts (less 4 GB), so memory
  another program holds, such as an integrated GPU's shared memory, is left alone. The warning about large pages
  now names both reasons they can be missing.
- Every new path has a `TORC_*` switch to turn it off (SWITCHES.md). KERNELS.md describes the speed tricks, where each
  one is used, and how to add a kernel.
- PERFORMANCE.md has new sections for the IQ models (Snapdragon X box and Core i9-13900K) and gpt-oss on a
  Snapdragon X box.

## 0.1.13 (9 December 2026)

**Several chats at once!** :)

- **Several chats at once (`TORC_SLOTS=N`).** The server holds N chats on one loaded model, each with its own state,
  and they take turns a token or a prompt block at a time. A new request goes to the slot that already holds its chat.
  On the CPU every reply is the same text as that chat on its own. `/slots` shows each slot.
- **Faster than one chat over two boxes.** Each chat has its own connection to the worker, so while the worker runs
  one chat's half of a token, the main box runs another's. With Qwen4-35B-A3B on two Snapdragon X boxes over USB4, one
  chat writes 23.5 tok/s and two at once write 43 between them. Three or four share about the same 43.
- **A new chat doesn't wait for someone else's long prompt.** A prompt being read over two boxes gives way to a
  waiting chat at most once a second (`TORC_SLOT_SLICE`, in ms, default 1000). A short question sent while a long
  prompt is being read starts answering in about a second; the long prompt reads a bit slower while that happens.
- One chat on its own runs exactly as in 0.1.12: same text, same speed.
- Two boxes: update the worker and the main box together.

## 0.1.12 (6 December 2026)

**Qwen4-35B-A3B now supported!!!** + speed increases for Flash Next :)
(Thank you to RainerSC for the initial Qwen4 pull request)

- **Qwen4-35B-A3B** (RainerSC, PR 12): convert the GGUF in the app or with `torc convert-gguf` and go. Its chat
  template is followed as released, with thinking on and off, and tool calls. Saved chats work with it on one machine
  and on two.
- **Ahead of llama.cpp on x86.** On a Core i9-13900K, both at 16 threads (the P-cores, ToRc's default there), Qwen4
  reads a short prompt at 123 tok/s against llama.cpp b13019's 96 and writes at 20.5 against 17.7. At 16k it reads 113
  against 83.
- **Flash Next is now optimised better and a lot faster on x86.** The hyper-connection mixers, the router and the
  products feeding the sparse attention's indexer and the n-gram embeddings now use AVX2, where before they were plain
  scalar code. Same results bit for bit. On the 13900K Flash Next now reads more than twice as fast as before (about
  54 tok/s at 4k).
- **Long prompts read faster** on Qwen4 and Flash Next: the sparse attention now reads only the positions each token
  picked, instead of scoring them all and masking the rest. Same results bit for bit.
- **Faster on ARM too:** tiled mixer products, and SMMLA on by default for the quantised mixers (`TORC_MIX_MM=0`
  turns it off). Same results. On one Snapdragon X box Qwen4 reads 91 tok/s at 1k and writes 24.8 (llama.cpp:
  87.7 / 19.8), and with the NPU it reads 101.
- **Two boxes:** Qwen4 reads about 156 tok/s at 1k on two Snapdragon X mini PCs over USB4, and 165 with the NPU.
- **The NPU now gets its hot experts on two boxes too.** Each box learns which experts its own layers use, the same
  way one box does, and puts the most used ones on its NPU from the next load on. Before, two boxes only gave the NPU
  the dense products. With Qwen4 that reads 6 to 10% faster than two boxes on CPU alone.
- **Auto-tune works with Qwen4**, on one machine and on two. On most machines the defaults were already the best it
  found; on a laptop (Ryzen 7840HS) it doubles writing (5.6 to 11.2 tok/s) and on two boxes it reads about 3% faster.
- Qwen4's MTP draft head comes as its own file (`mtp-Qwen4-35B-A3B-Q8_0.gguf`): point `TORC_MTP_FILE` at it and set
  `TORC_MTP`. It's off by default, as it didn't write any faster on the replies we tried.
- PERFORMANCE.md now has Qwen4-35B-A3B tables (13900K, laptop, one and two Snapdragon X boxes) and Flash Next
  figures for the 13900K.

Known: pull mode (`TORC_PIPE_PULL=1`, the reply on one machine) isn't there yet for Qwen4 and Flash Next; on two
machines they use both for the whole chat.

## 0.1.11 (5 December 2026)

Fixes for agent clients
(Thank you to salamzayed for a clear report, issue #13)

- `parallel_tool_calls: false` is now honoured: a reply makes one tool call at most, as OpenAI and llama-server do,
  and ends right after it. Anthropic's `disable_parallel_tool_use` works the same way.
- When a client disconnects while the server is still reading its prompt, the server now stops at the next block
  instead of reading the whole prompt for nobody. What it read is kept, so the same prompt sent again carries on
  from there.
- Non-streamed replies now stop when their client disconnects too (before, they ran on to `max_tokens`).
- In the app, Stop now also works while a long prompt is being read, instead of only once the reply has started.
- New switch `TORC_CANCEL_ON_CLOSE=0` turns this off, for scripts that close their side of the connection and then
  wait for the reply.

## 0.1.10 (1 December 2026)

Pictures and Ling 3.0 come to ToRc + substantive autotune improvements!!!
(Thank you to RainerSC for two pull requests)

- Pictures: Qwen3.6-35B-A3B now reads pictures with its vision file (the mmproj GGUF beside the model). Start the
  server with `TORC_MMPROJ=<file>` and send JPEG or PNG pictures in a chat request the OpenAI way (`image_url`).
  Paving the way for future vision models!!!
- Pictures in the app: a Vision option is now available when a vision file sits next to the model.
- Ling 3.0 (RainerSC): Ling-3.0-tiny (inclusionAI's Q4_K_M GGUF).
- **Auto-tune now works with every model.** Inkling 2, Gemma 4 and gpt-oss could not be tuned before; now they can.
  Each model still runs on known good /safe defaults without it. (Measured on the machines we have: Inkling writes
  about 7% faster on a laptop, and on two Snapdragon X boxes reads about 14% faster on short prompts and 8% at 1k;
  Gemma 4 writes about 10% faster and gpt-oss about 8%. PERFORMANCE.md will be updated later.)
- Auto-tune may take from about ten minutes to most of an hour, depending on the model and system in question; the
  README and the app now say so.
- Inkling's GPU attention now reads the same int8 attention cache as the CPU, instead of keeping a 16-bit copy of its
  own on the card.
- PERFORMANCE.md now names the Flash Next file the two-box figures were measured with: ggml-org's IQ4_NL GGUF, and
  has Ling-3.0-tiny figures.

## 0.1.9 (27 November 2026)

Inkling 2 Mini comes to ToRc!!!

- Inkling 2 Mini (ggml-org's IQ4_NL GGUF, converted in the app or with `torc convert-gguf`). On one Snapdragon X box it
  reads 74 tok/s and writes 17.9 at 1k (llama.cpp reads 52 and writes 12.1), and on a 13900K 82 / 15.5 (llama.cpp at
  its best: 80 / 12.0). **Two boxes read 123 at 8k.**
- Saved chats, reconnects and going back to an earlier point in a chat all work for Inkling as they do for the other
  models (saved chats on one machine for now, multi-box state saving will come in the next update).
- Faster prompt reading on x86 with VNNI for all IQ4_NL files: they now go through the packed VNNI matrix kernel, same
  results bit for bit. Inkling and Flash Next's IQ4_NL file both read faster on a 13900K.
- Attention cache now supports f32 format (in addition to int8 and 16-bit). The attention cache's format can be chosen
  with TORC_KV: 8 (int8), 16 or f32. I.e. Inkling's int8 cache writes faster at long contexts than f32, with the same
  text in our checks.
- The expert cache now leaves room for the NPU and the system, and locks no more than that in memory. Straight after a
  reboot, Flash Next on two boxes could lock its whole cache on the second box and leave Windows too little (about 1
  tok/s); it now writes at its usual speed.

## 0.1.8 (26 November 2026)

Thank you to RainerSC for two pull requests: a status page for the server, and attention scores on ARM's matrix units.
This release builds on those plus addresses some speed and drafting bugs + cleans up the UI experience a little making
things clearer for the user.

- A status page: ToRc now serves a Status page - Turn on in Settings under Status page or start the server with
  `TORC_STATUS=1`. Off by default, local only unless you let other machines see it (`TORC_STATUS_NET=1`). Port may be
  chosen to suit: (`TORC_STATUS_PORT`). It can be open to your network while the API isn't, or it can ask other machines
  for the API key (`TORC_STATUS_KEY=1`). What people asked and where from are shown only if you turn them on
  (`TORC_STATUS_TEXT`, `TORC_STATUS_CLIENT`).
- Attention scores on ARM's matrix units: with `TORC_ATTN_FAST=1` on a CPU with I8MM, long prompts' scores run on SMMLA,
  same results bit for bit.
- Faster on Windows when the experts don't fit in memory: with the expert cache streaming, the model file is no longer
  mapped as well, so the reads from the SSD go faster. Flash Next on the two Snapdragon boxes reads prompts up to 8k
  faster (1k: 73 tok/s vs 61, 4k: 80 vs 76, 8k: 62 vs 53); Qwen3.6-35B with a restricted (tiny) 3 GB cache on a 12600K
  writes at 9.5 tok/s up from 7.4.
- A saved system prompt now keeps its drafts: one loaded from disk after a restart had lost its MTP rows, so it drafted
  far less (about 80 tok/s down to 40 on a 13900K). The replies were the same either way, this just fixes the speed /
  MTP handling bug.
- Auto-tune now asks before using the NPU or the GPU: reading is faster, but round slightly differently from the CPU, so
  the results may not be bit-exact.
- Fixed a drafting bug

## 0.1.7 (20 November 2026)

Thank you to RainerSC for three pull requests: seven more weight types, so the smallest quants of the big models now
load, and faster two-bit kernels. And thank you to Practical-Trick3332 on Reddit for detailed Snapdragon measurements
and feedback which contributed to the commits in this release:

- Seven more weight types (RainerSC): Q2_K, Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M. Unsloth's smallest
  quants, the GSQ-RCO releases and the 2-bit GSQ-hybrid 35B now load. IQ1_S isn't supported yet.
- Faster two-bit weights (RainerSC on x86, ours on ARM), same results bit for bit: the GSQ-hybrid 35B writes at 29
  tok/s instead of 12.7 on a 13900K, and 30.5 instead of 17 on a Snapdragon X.
- `torc plan <file>` tells you in a second or two whether a model will run, and if not, why. Converting and the app
  check it first.
- The GPU attention tier switches itself off where it doesn't help (Gemma 4 on Snapdragon with the NPU), and
  remembers that between starts.
- ARM: Q3_K files read about 40% faster and write 20 to 50% faster on a Snapdragon X, same results bit for bit
  (needs I8MM: Snapdragon X, Apple M2 and later).
- gpt-oss gets an Effort button: low, medium or high.
- The app tells you when it couldn't save your settings, and a narrow window no longer hides the speeds.
- Docs: NPU memory on Windows, one machine against two, active parameters, the full list of quant types, and
  thinking and effort for API clients.
- CI: actions/checkout v5.

## 0.1.6 (19 November 2026)

Mostly for Mac users (Mac changes have not been tested fully on a Mac yet), plus monitoring fixes and a Thinking
switch in the app. A server that keeps answering monitors while the model is busy. Thanks to kilkonie on Reddit for
Mac M5 feedback and data.

- On a Mac with no Node, the app now fetches the macOS build from nodejs.org. Before, it fetched the Linux build,
  which doesn't run on a Mac, so ToolFunnel and the benchmark couldn't start.
- On a Mac the app also finds a Node that Homebrew installed. An app opened from the Finder doesn't get the PATH a
  terminal has, so before it missed it and fetched its own.
- On a Mac the engine's threads are marked as work someone is waiting for (macOS's user-initiated class), so macOS
  doesn't slow them down as background work. `TORC_QOS=0` turns it off.
- `hwscan` on a Mac reports the CPU's name and the memory.
- `GET /slots` and `GET /metrics`, in llama-server's formats: `/metrics` has its prompt, reply and request counts
  under the same names, so a monitor made for llama-server reads them. From another machine they need the API key.
- While a reply is being written, `/health`, `/slots`, `/metrics` and the model list are answered straight away.
  Before, every request waited for the reply to finish, so a monitor checking every second saw the server stall.
  Chat requests that come in meanwhile wait their turn, in the order they arrive in full, and `/metrics` counts them.
  Up to 128 connections can be open at once, as before; one more is told the server is busy. The request bodies
  held at once, being read or waiting, stop at 256 MB in all; past that a request is told the server is busy too. A
  waiting request whose client has gone by its turn is not started; a client that closed its sending side after its
  request (nc -N, some scripts) looks gone, so it gets its reply only when it didn't have to wait.
- PERFORMANCE.md: LFM2.5 on the Snapdragon mini PC with the NPU, faster than the CPU alone at every length.
- A Thinking button beside the message box: as the model's maker set it, on, or off. Before, the app always left it
  to the model, and Qwen3.6 thinks unless it is told not to. It works for the Qwen and GLM models that think; on a
  model that doesn't, it changes nothing. On gpt-oss, off is its lowest reasoning effort. ToRc runs Gemma 4 without
  thinking and LFM2 has no such switch, so the button isn't shown for them.
- The chat's Thinking folds open and close together: open one and they all open, the replies still to come too,
  and the app remembers it. Before, each had to be opened on its own.
- A model file with a weight of a type ToRc has no kernel for yet (an Unsloth IQ3_S file has IQ2_S experts, say) is
  refused when it loads, naming the weight and its type. Before, it loaded and then stopped in the middle of a reply.
- EXPERT-CACHE.md says what the cache does by default on a Mac.
- The checks every change has to pass now lint the ARM build too. The ARM-only code (the NEON kernels and the ARM
  paths around them) had 22 warnings that were never seen, now fixed, with the same bits.

## 0.1.5 (18 November 2026)

The desktop app made clearer for users, plus a couple of server additions. Thanks to RainerSC for his continued
feedback and contributions.

- Share on my network (Settings > Engine): other machines can use the engine's OpenAI and Anthropic APIs. Before,
  the app always kept its server to this machine, whatever `TORC_HOST` said. Sharing comes with an API key, made for
  you, with Copy and New key buttons: paste it where your app or agent asks for an API key. The side pane shows the
  address to use.
- API key for the server (`TORC_API_KEY`): when it is set, another machine's requests must carry it, as
  `Authorization: Bearer <key>` or `x-api-key: <key>`, the ways OpenAI and Anthropic clients send one. Requests from
  the same machine never need it. A wrong or missing key gets a clear error in that API's own shape, and another
  machine has 5 seconds to send its request's head, so one that connects and sends nothing holds the server for
  seconds, not two minutes.
- Model lists that more clients understand: `/v1/models` now gives the model a `created` time, `/v1/models/<name>`
  answers for the loaded model, `/models` (for a client that leaves out the `/v1`) and a trailing slash no longer
  get a "not found", and a model name with spaces is found when it comes %-escaped. Agent frameworks that check the
  model list before they start should now get past that check.
- `GET /health` answers {"status":"ok"}, with no key needed, for monitors and frameworks that check the server is up.
  Like every request, it is answered between replies, not during one.
- Settings are saved as you change them, and the app now informs the user which ones wait for the next Load. The
  Load screen informs the user at the top, and after a change the side pane declares what is waiting, with a Load
  again button (the terminal view's top bar notes it too). The side pane shows what the loaded model is running
  with, not a change that hasn't been loaded yet.
- When ToRc opens, the model you chose last is one press away in the side pane.
- "Listen on" on the Load screen is now "Wait for the first machine on", and only shows on the second of two
  machines, which is the only place it does anything. It was easy to take for the API's address.
- Settings > Model now says plainly that the context, threads, NPU and GPU are on the Load a model screen, and its
  button points there.

## 0.1.4 (18 November 2026)

- Snapdragon X NPU, Qwen3.6-35B (and the other Qwen3.5 / 3.6 MoE models built like it) on one machine: prompts now
  read in blocks of 1024 tokens with 32 of the most used experts a layer on the NPU, when the whole model sits in
  memory with room to spare. That reads faster with the same replies. Other models keep their settings, since a
  bigger block isn't faster on all of them. Thanks to RainerSC, whose tests on an identical box found it.
- NPU on ERNIE 4.5, GLM-4.7-Flash and LFM2.5: the NPU never got their most used experts, because their first layers
  have no experts and the usage file was read the wrong shape. The expert cache had the same mistake. Both are fixed.
- x86 (AVX2): replies on models without drafts write faster, from asking for the next weights earlier.
- Settings you can share: Settings > Share settings saves the settings a model runs with on your machine as a small
  file, and reads one back in, from a settings file or a benchmark result. Every benchmark row now keeps the settings
  it ran with.
- Advanced settings: fast attention (`TORC_ATTN_FAST`, faster long prompts, still in testing so off by default) and
  pinning (`TORC_PIN`) are near the top, each with a line on what it does.
- A cache size set by hand (`TORC_CACHE_MB`) now streams the model through that cache, even when the file would fit
  in memory. Before, it held the whole file as well.
- A usage file written with the 35B's draft layer counted is no longer refused by the NPU.
- Fixes: threads left out of a short piece of work now stay asleep, the fast attention option gives the same result
  in a block as alone, and Gemma 4 on the NPU frees the part that fails when it can't start.
- Linux NPU: the guide covers the NPU memory that is only given back on a restart, and checking free memory before
  loading a big model.

## 0.1.3 (17 November 2026)

- Linux and macOS: fixed a bug where the engine couldn't read how much RAM the machine has on these systems, which
  meant it streamed every model through a small cache. Models that fit in memory are now much faster.
  `TORC_CACHE_MB` can still be set by hand if you want to play.
- Linux on Snapdragon X: the NPU now works, with llama.cpp's Hexagon backend installed (`TORC_NPU=1`; GUIDE.md has
  the setup).
- An NPU that fails while loading is now turned off with a message, and the model carries on with the CPU, where
  before the program stopped.
- Windows: Auto-tune also measures whether pinning the threads is faster on your machine and keeps the better setting.
- Gemma 4 with a discrete GPU: long prompts now fit on an 8 GB card.
- Long prompts: replies are now faster.
- The server now announces when the context is set past the length the model was made and tested for.
- Building on Linux now needs a C++ compiler (g++), for the NPU's error guard.
- Mac (Apple Silicon): EXPERIMENTAL zip.

## 0.1.2 (16 November 2026)

- Linux and macOS: worker threads are left to the OS by default. On Windows the default is pinned. `TORC_PIN=1` pins
  them, `TORC_PIN=0` leaves them unpinned.
- The server says its replies are UTF-8, so every client shows the text right.

## 0.1.1 (16 November 2026)

- Gemma 4 and gpt-oss use their makers' sampling settings.
- Mac (Apple Silicon): EXPERIMENTAL zip.
- More machines and models in PERFORMANCE.md.
- A results template in Issues.
- SHA256SUMS for checking your download.

## 0.1.0 (16 November 2026)

The first release.
