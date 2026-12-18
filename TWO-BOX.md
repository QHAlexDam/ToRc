# Two machines as one: the layer pipeline

Two machines run one model: the main machine runs the first layers of every pass, the worker the rest and the
vocabulary head. Every layer runs the same code on the same inputs on whichever machine holds it, so the output is
bit for bit what one machine gives. Code: `model/src/runtime/pipe.rs`.

## Run it

Both machines need the same model file (any path). The model is split by layers, not by file: each machine maps the
whole file but only ever reads its own layers from it, so each one's memory holds its half. Where the split falls is
learned (half to start with, then whatever balanced the two machines on earlier runs of that model).

In the desktop app: on the worker, tick "This is the second machine" on the Load screen, pick the network the main
machine reaches it on under "Wait for the first machine on", which shows once that box is ticked (it waits on
that one only), and load the model; the status line shows its
address. On the main machine, put that address in the Second machine box and load the same model. From a terminal:

On the worker:

    torc-run <model.torc> serve-pipe=50052 ctx=16384

`ctx=` is the longest chat the worker will take (4096 if you leave it out). Make it at least the context the main
machine runs with, or longer chats fail on the worker. A worker reads no tokens, so it needs no tokens file, and it
runs on every core of the fastest class.

On the main machine, any torc-run command with:

    TORC_PIPE=<worker address>:50052 torc-run <model.torc> <tokens> <n> 8 block=64 ...

`torc-server` takes `TORC_PIPE` the same way, and that is how you'd normally use it: start the worker, then the
server on the main machine.

A worker has no authentication: whoever can reach its port can use it. Run it on a link you trust, and on a machine
with other networks attached set `TORC_PIPE_BIND=<the link's address on the worker>` so it listens there only.

Any address the main machine can reach will do; a fast direct link (USB4, 10 GbE) helps. The worker resets at each new
run, and serves each of a server's slots (`TORC_SLOTS`) on a connection of its own.

## Settings

| Setting | Default | What it does |
|---|---|---|
| `TORC_PIPE=host:port` | off | use the worker |
| `TORC_PIPE_BIND=address` (worker) | every interface | the address the worker listens on |
| `TORC_PIPE_SPLIT=S` | learned | the first layer the worker runs; otherwise the balance learned on earlier runs of a model of this shape (saved in ToRc's cache folder, %LOCALAPPDATA%\torc or ~/.cache/torc, running mean), else half |
| `block=N` (torc-run) | - | prompt block size: smaller blocks keep both machines busy |
| `TORC_PIPE_PULL=1` | off | gen mode: after the prompt, pull the worker's layer states back and reply on this machine alone |
| `TORC_CACHE_LAYERS=a-b` | this machine's half | the layers a machine loads ahead: its expert cache's warm set and its NPU's hot experts. By default the main machine takes 0 to S + 2 and the worker S - 2 to the end (S from `TORC_PIPE_SPLIT`, else half), so a split learned a layer or two off S is still covered; for two machines that differ, set `TORC_PIPE_SPLIT`. With `TORC_PIPE_PULL` or `TORC_PIPE_FALLBACK` the main machine loads every layer |
| `TORC_PIPE_TUNED=1` (main) | off | tune and run the pair as one: see below |
| `TORC_SLOTS=N` (main) | 1 | several chats at once: see below |
| `TORC_SLOT_SLICE=ms` (main) | 1000 | with slots, the least time a prompt is read before it gives way to a waiting chat |

## Several chats at once

With `TORC_SLOTS=N` the server holds N chats, each with its own state, and they take turns. Each chat has its own
connection to the worker, and with Qwen4 the worker runs one chat's half of a token while the main machine runs
another's. On two Snapdragon X boxes over USB4 with Qwen4-35B-A3B (Q4_K_M), one chat writes 23.5 tokens a second and
two at once about 43 between them. A long prompt gives a waiting chat a turn at least once a second
(`TORC_SLOT_SLICE`), so a new chat starts in about a second instead of waiting for the whole prompt. On the CPU every
reply is the same text as that chat alone.

## Tuning the pair

`torc-tune` runs on the main machine, with the worker up. By default it measures the pair but only changes the main
machine's settings: the worker keeps its own (its tune file's one-machine values, or the rules), whatever the main
machine tries. With `TORC_PIPE_TUNED=1` on the main machine, each candidate of the settings both halves read (guided,
pinning, the reply's threads) runs on the worker too, and the values chosen are kept in the main machine's tune file
together with the worker they were measured with (its machine and whether its NPU is on). A server started with
`TORC_PIPE_TUNED=1` then sends the worker those values when it connects, and only if it is that same worker; any other
worker keeps its own. The worker's prompt block is the main machine's anyway, and the split is learned as before. A
worker goes back to its own values at every new connection. Both machines need a build of the same protocol (an older
one is refused at the hello). The switch is off until it has been measured on every two-machine model.

## When to use which

- Model bigger than one machine: both machines for everything. Each machine caches only its half of the experts.
- Model that fits one machine: both machines for the prompt, then `TORC_PIPE_PULL=1` so the reply runs on one machine
  (no network hop per token).
- MTP drafts work over two machines (the worker returns the hidden rows with the logits). A qwen4exp file (Qwen4,
  Flash Next) drafts through the pipeline with its own draft block, or with the one `TORC_MTP_FILE` names when the
  file has none: the reply is the same text as on one machine, written faster. `TORC_MTP=0` turns it off.
- With several conversations (`TORC_SLOTS`) a Qwen4 file's drafts are checked several at a time as one block through
  both machines, and the conversations hand each other the machines mid-pass: two of them write at about one
  machine's speed each (`TORC_PIPE_BLOCKDRAFT=0` goes back to one token a pass).
- A long prompt's checkpoint is taken every 16,384 tokens (`TORC_CHECKPOINT`): each one waits for the pipeline to
  empty, so fewer of them reads faster.

## When the link drops or damages a frame

Every frame the two machines send each other ends with a check over its bytes and its number on the connection (pipe
protocol 15, ToRc 0.1.17). Windows has a USB4 network adapter check TCP's checksum itself, and a pair of Snapdragon X
boxes measured one segment's bytes delivered in another's place about once in 70 GB, with no error; the check makes
that an error like a dropped link. torc-server then connects to the worker again and goes on: a prompt from its last
checkpoint (taken at the start of every stretch of 512 tokens or more, `TORC_CHECKPOINT_MIN`, then every 16,384), a
reply from its prompt's mark, without drafts. A short prompt with no checkpoint yet fails its request and the next
request starts from zero; torc-run stops. The log says so each time ("arrived damaged or out of turn", with a count
since the start). `TORC_PIPE_DAMAGE=N` changes one byte of the Nth frame of rows a machine sends, to see it happen.

## Only the worker's half on the worker

The worker reads only its own layers, so it can hold only those: less to copy, and half the disk. Pick the split S
(the first layer the worker runs), then on the main machine:

    torc shard-plan <model.torc> S-999          (what that half holds, and its size)
    torc pack <model.torc> half.part S-999

Copy half.part to the worker and there run `torc unpack half.part <model.torc>` (a new file: it won't write over one
that exists). That writes a file of the model's full length holding only those layers' bytes (a sparse file, so the rest
takes no disk). Then, on the worker, `torc check <model.torc> --layers S-999` checks those layers against their hashes
and writes `<model.torc>.layers`, which tells the engine the file is a half and keeps the split where it was cut. Set
`TORC_PIPE_SPLIT=S` on the main machine as well. With the whole file on both machines none of this is needed, and the
app assumes the whole file.
