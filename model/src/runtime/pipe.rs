//! pipe.rs - two machines as a layer pipeline (qwen4exp, and the block-path architectures).
//!
//! The main machine runs layers 0..S of a block and sends the streams (or residual rows) to the worker - `torc-run
//! <model> serve-pipe=<port>` on the other machine, with the same file - which runs S..L and the head and sends back
//! the logits asked for. A prompt goes block by block, with the main machine already on block k while the worker does
//! block k-1 (Model::prefill_blocks); a token or a verify pass waits for its reply. Every layer runs the same code on
//! the same inputs on whichever machine holds it, so the bits are the same as on one machine. Each machine's expert
//! cache only sees its own layers' experts. The worker keeps the KV and DeltaNet states of its layers, so every pass of
//! a run goes through it - decode too, at one hop each way per token, against a round trip per layer for the expert
//! split (ep.rs).
//!
//! Set TORC_PIPE=host:port on the main machine, and TORC_PIPE_SPLIT=S (by default half the layers). A request is
//! "TPP1", S, pos0, n and want (0 for no logits, 1 for the last row's, 2 for every row's; with n = 0 it is a control
//! request, OP_BEGIN / OP_COMMIT), then n tokens (u32), then n x hc x dm f32 streams. The reply is the worker's compute
//! time for it (microseconds, u32), the count of f32s, then the logits.
//!
//! The hello (protocol 2, first on every connection) is "TPH1", VERSION, the model's identity (a u64 and two u32s:
//! FNV-1a of the file's length, layers, width, streams and tensor count) and the main machine's context. The worker
//! answers 0, or 1 if it has another model or protocol (and then hangs up), followed by its own context. The hello
//! catches a worker that was left running with a different file of the same shape, which would otherwise compute half
//! of every token with the wrong weights without any error. A worker too old to know the hello hangs up on it.
//!
//! Protocol 5: OP_SAVE and OP_LOAD name a mark slot (0 for the server's last prompt, 1 for its system prompt), and
//! "TPK1" asks the worker to save or load its layers' half of a state on its own disk (markfile.rs,
//! Model::worker_mark).
//!
//! Protocol 11: an accepted hello's answer also carries the worker's machine (tune::machine, two u32s) and whether its
//! NPU tier is on. "TPS1" sets the worker's tuned settings for the pair (guided, pinning, the reply's threads, each a
//! value or NONE for "your own"), so a two-machine tune can try each candidate on both halves and a server can run
//! the worker with the values that tune chose (TORC_PIPE_TUNED, tune.rs pair_value). A new connection that is not a
//! resume puts the worker back on its own values.
//!
//! Protocol 12: lanes, for a server holding several conversations (TORC_SLOTS). Each slot's thread talks to the worker
//! on a connection of its own (its lane, set_lane), and the hello's version word carries the lane in bits 16..24. A
//! worker whose model keeps its state as a sequence (Worker::seq_dup_any) serves each connection on a thread of its
//! own, keeps a sequence per lane and runs one request at a time, in the order they came (Lanes), so one slot's half
//! of a token runs on the worker while another slot's runs on the main machine. Any other worker serves one connection
//! at a time, lane 0 only.
//!
//! Protocol 14: every request, reply and early frame ends with a check (check64, 8 bytes) over all of its bytes, and
//! the machine that reads it compares. TCP's own checksum is not enough here: on a USB4 link with checksum offload
//! (Windows' default for its USB4 network adapter) nothing verifies it, and such a link was measured delivering one
//! segment's bytes in another's place about once in 70 GB, which changed a prompt block's rows without any error. A
//! frame that fails the check is an error like a dropped link: the worker hangs up and the main machine's read fails.
//! torc-server then reconnects (reconnect_resume) and goes on: a prompt from its last checkpoint, a reply from the
//! prompt's mark, in plain decode. A checkpoint is taken at the start of every piped stretch of TORC_CHECKPOINT_MIN
//! (512) new tokens or more and every TORC_CHECKPOINT (16384) inside it, so only a short prompt with no checkpoint yet
//! fails its request (the next request starts from zero); torc-run stops. The hello has no check, so that an older
//! machine still reads it and refuses.
//!
//! Protocol 15: a frame's check also covers its number on its connection, counted by both ends from the hello (Conn),
//! so a frame delivered in another's place, twice or not at all fails like a changed one. An OP_SAVE / OP_LOAD
//! carries the mark's id (MARK_ID_SHIFT) and the worker keeps a slot's last two marks: a save whose answer was lost
//! has still happened there, and the main machine's load names the mark it holds, so the two always go back to the
//! same point or fail.

use format::{Result, err};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Mutex, OnceLock};

const MAGIC: u32 = 0x3150_5054;
const HELLO: u32 = 0x3148_5054;
/// A saved-state request ("TPK1", protocol 5): l0 | op << 16 (KEY_SAVE or KEY_LOAD), the key's two halves, then the
/// positions. The worker saves or loads its layers l0.. at those positions (Model::worker_mark) and answers one f32: 1
/// if done (for a load, the file was there and matched), 0 if not.
const KEYOP: u32 = 0x314B_5054;
/// A head request ("THD1", protocol 8): r0, r1, the vector's block count, then its Q8 bytes (Q8s::bytes, k then g). The
/// worker answers with the output head's rows r0..r1 over that vector (Model::head_rows). This is for decoding with the
/// worker's layers pulled back (TORC_HEAD_SPLIT): the worker is idle then, and each row is the same dot product on
/// either machine.
const HEADOP: u32 = 0x3144_4854;
/// The most blocks a head request may carry (a model width of 64k).
const HEAD_MAX_BLOCKS: usize = 256;
pub const KEY_SAVE: u32 = 1;
pub const KEY_LOAD: u32 = 2;
/// A settings request ("TPS1", protocol 11): guided (0/1), pinning (0/1) and the reply's threads (0: all), each NONE
/// for the worker's own value, then a word kept at zero. The worker answers one f32, 1.
const SETOP: u32 = 0x3153_5054;
/// In a settings request: this setting stays the worker's own.
pub const NONE: u32 = u32::MAX;
/// The pipe protocol version. Both machines must run the same one: any change to what goes over the wire (a new op,
/// field or frame, or a different layout of the bytes) moves it on, so a mismatched pair refuses at the hello instead
/// of misreading each other.
const VERSION: u32 = 15;
/// The version's own bits in the hello's version word (above them: the lane, and RESUME).
const VERSION_MASK: u32 = 0xffff;
/// Protocol 12: the main machine's lane (TORC_SLOTS: its slot), in the hello's version word. Protocol 13: a block's
/// rows may come back as their top K (TOPK on a mode-2 request, an hc model's draft check).
const LANE_SHIFT: u32 = 16;
const LANE_MASK: u32 = 0xff;
/// In the hello's version word: the main machine is coming back after a broken connection, and the worker keeps its
/// layers' state and marks (so a cut prompt resumes from a checkpoint, see reconnect_resume). Without it, a connection
/// starts clean.
const RESUME: u32 = 1 << 31;

/// This process's model (from Model::load): its identity for the hello, its context, and its shape's hash
static IDENT: OnceLock<(u64, u32, u64)> = OnceLock::new();

/// This process's model identity (0 before Model::load), used as the key of its saved states (markfile).
pub fn ident() -> u64 {
    // mixed with the context, since a state saved under another context has a different indexer layout
    IDENT.get().map_or(0, |&(id, ctx, _)| id ^ (ctx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The loaded model's shape hash (0 before Model::load): the tune file's key, since a value tuned for a shape holds
/// for every file of that shape, at any context
pub fn model_id() -> u64 {
    IDENT.get().map_or(0, |&(_, _, shape)| shape)
}

/// Records the loaded model's identity (set by Model::load; the first model loaded is the one the pipe carries).
/// The identity is the file's model id (the hash of its contents), so two files of one shape and size are told
/// apart; the shape hash is kept beside it for the tune file.
pub fn set_ident(model: &[u8; 32], file_bytes: u64, n_layer: u32, d_model: u32, hc: u32, n_tensors: usize, n_ctx: u32) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in [file_bytes, n_layer as u64, d_model as u64, hc as u64, n_tensors as u64] {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    let id = u64::from_le_bytes(model[..8].try_into().unwrap());
    let _ = IDENT.set((id, n_ctx, h));
}

/// The worker's address and the connection to it (TORC_PIPE): made on first use, and made again by reconnect().
struct Link {
    addr: String,
    s: Mutex<Conn>,
}

static LINK: OnceLock<Option<Link>> = OnceLock::new();

/// Lanes 1.. (protocol 12): each made on first use by the thread that asks for it, and kept for the process's life.
static LANES: Mutex<Vec<Option<&'static Link>>> = Mutex::new(Vec::new());

thread_local! {
    /// The lane this thread's requests go on (set_lane; 0 unless set).
    static LANE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// TORC_SLOTS: this thread's requests go to the worker on lane `i`'s connection (slot i's own; lane 0 is the one a
/// server without slots uses).
pub fn set_lane(i: usize) {
    LANE.with(|l| l.set(i.min(LANE_MASK as usize)));
}

fn lane() -> usize {
    LANE.with(|l| l.get())
}

/// The connected worker's machine (tune::machine) and whether its NPU tier is on, from its answer to the hello.
static WORKER_HW: Mutex<Option<(u64, bool)>> = Mutex::new(None);

/// The connected worker's machine and NPU state (None before a connection).
pub fn worker_hw() -> Option<(u64, bool)> {
    *WORKER_HW.lock().unwrap_or_else(|p| p.into_inner())
}

/// TCP keepalive on a pipe connection: probes after 20 s of silence, every 5 s, giving up after 6. A long prompt over a
/// USB4 link can lose the connection on one side only: the worker gets a reset while the main machine's socket stays
/// ESTABLISHED, and its server would wait on it forever. With the probes, that side gets an error within about 50 s
/// (the usual "starting the next request from zero" and a reconnect) instead of hanging.
#[cfg(windows)]
fn keepalive(s: &TcpStream) {
    use std::os::windows::io::AsRawSocket;
    unsafe extern "system" {
        fn setsockopt(s: usize, level: i32, name: i32, val: *const i32, len: i32) -> i32;
    }
    const SOL_SOCKET: i32 = 0xffff;
    const SO_KEEPALIVE: i32 = 0x0008;
    const IPPROTO_TCP: i32 = 6;
    const TCP_KEEPIDLE: i32 = 3;
    const TCP_KEEPCNT: i32 = 16;
    const TCP_KEEPINTVL: i32 = 17;
    let h = s.as_raw_socket() as usize;
    for (level, name, v) in [
        (SOL_SOCKET, SO_KEEPALIVE, 1),
        (IPPROTO_TCP, TCP_KEEPIDLE, 20),
        (IPPROTO_TCP, TCP_KEEPINTVL, 5),
        (IPPROTO_TCP, TCP_KEEPCNT, 6),
    ] {
        // SAFETY: a live socket handle and an i32 option value
        if unsafe { setsockopt(h, level, name, &v, 4) } != 0 {
            eprintln!("two boxes (pipeline): keepalive option {name} not set");
        }
    }
}

/// The same on Linux, with Linux's numbers for the four options.
#[cfg(target_os = "linux")]
fn keepalive(s: &TcpStream) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn setsockopt(fd: i32, level: i32, name: i32, val: *const i32, len: u32) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_KEEPALIVE: i32 = 9;
    const IPPROTO_TCP: i32 = 6;
    const TCP_KEEPIDLE: i32 = 4;
    const TCP_KEEPINTVL: i32 = 5;
    const TCP_KEEPCNT: i32 = 6;
    let fd = s.as_raw_fd();
    for (level, name, v) in [
        (SOL_SOCKET, SO_KEEPALIVE, 1),
        (IPPROTO_TCP, TCP_KEEPIDLE, 20),
        (IPPROTO_TCP, TCP_KEEPINTVL, 5),
        (IPPROTO_TCP, TCP_KEEPCNT, 6),
    ] {
        // SAFETY: a live socket and an i32 option value
        if unsafe { setsockopt(fd, level, name, &v, 4) } != 0 {
            eprintln!("two boxes (pipeline): keepalive option {name} not set");
        }
    }
}

// Roadmap: keepalive on other systems (macOS numbers its options differently)
#[cfg(not(any(windows, target_os = "linux")))]
fn keepalive(_s: &TcpStream) {}

/// A connection to the worker at `a`, with its hello answered. Err((true, ..)) means the worker refused it (another
/// model, or another protocol version); Err((false, ..)) means there is no connection.
fn connect(a: &str, resume: bool, lane: usize) -> std::result::Result<Conn, (bool, String)> {
    let mut s = TcpStream::connect(a).map_err(|e| (false, format!("cannot reach {a}: {e}")))?;
    let _ = s.set_nodelay(true);
    keepalive(&s);
    let Some(&(id, ctx, _)) = IDENT.get() else { return Ok(Conn::new(s)) };
    let mut b = Vec::with_capacity(20);
    let word = VERSION | (lane as u32) << LANE_SHIFT | if resume { RESUME } else { 0 };
    for v in [HELLO, word, id as u32, (id >> 32) as u32, ctx] {
        b.extend(v.to_le_bytes());
    }
    let refused = |e: String| {
        (
            true,
            format!(
                "the worker at {a} refused this model: {e} (it serves another file, or runs another ToRc version: run \
                 the same version on both machines, with this model; this one speaks pipe protocol {VERSION})"
            ),
        )
    };
    s.write_all(&b).map_err(|e| refused(e.to_string()))?;
    // the answer must come within 30 s, else there is no connection (a worker can still be busy with an old one)
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let ok = read_u32(&mut s).map_err(|e| (false, format!("no answer from the worker at {a}: {e}")))?;
    let wctx = read_u32(&mut s).map_err(|e| (false, format!("no answer from the worker at {a}: {e}")))?;
    // every later read waits at most TORC_PIPE_TIMEOUT seconds (default 90; 0 = forever). Keepalive catches a dead
    // link in about 50 s, and this catches a link that is alive but stuck (USB4 with receive coalescing on: frames
    // still cross, a reply never arrives), so waits are not bounded only by TCP; the prompt and the reply then resume
    // from a mark (torc-server). It is generous: a worker's longest legitimate silence is one prompt block or a large
    // state saved to disk, a matter of seconds
    let t = crate::switches::num::<u64>("TORC_PIPE_TIMEOUT").unwrap_or(90);
    let _ = s.set_read_timeout((t > 0).then(|| std::time::Duration::from_secs(t)));
    if ok != 0 {
        return Err(refused("a different model or protocol".into()));
    }
    let mut hw = [0u32; 3];
    for v in &mut hw {
        *v = read_u32(&mut s).map_err(|e| (false, format!("no answer from the worker at {a}: {e}")))?;
    }
    *WORKER_HW.lock().unwrap_or_else(|p| p.into_inner()) = Some((hw[0] as u64 | (hw[1] as u64) << 32, hw[2] != 0));
    if wctx < ctx {
        eprintln!("two boxes (pipeline): the worker's context is {wctx}, ours {ctx}: longer chats will fail there");
    }
    // the frames are counted from here (Conn): the hello and its answer are not
    let mut s = Conn::new(s);
    if crate::switches::on("TORC_PIPE_TUNED") {
        let v = pair_values();
        if v != [NONE; 3] {
            send_pair_on(&mut s, v).map_err(|e| (false, format!("settings to the worker at {a}: {e}")))?;
            eprintln!("two boxes (pipeline): the worker runs this pair's tuned settings ({})", show_pair(v));
        }
    }
    Ok(s)
}

/// The tuned values this pair's worker should run with (TORC_PIPE_TUNED): guided, pinning and the reply's threads from
/// this machine's tune file, for its two-machine layout and only where they were measured with this worker (machine
/// and NPU state, tune::pair_value); NONE where there is no such value.
fn pair_values() -> [u32; 3] {
    let Some((machine, npu)) = worker_hw() else { return [NONE; 3] };
    ["guided", "pin", "decode_threads"].map(|n| crate::tune::pair_value(n, machine, npu).map_or(NONE, |v| v as u32))
}

/// A settings request's values, as the log shows them.
fn show_pair(v: [u32; 3]) -> String {
    let f = |x: u32| if x == NONE { "its own".to_string() } else { x.to_string() };
    format!("guided {}, pinned {}, reply threads {}", f(v[0]), f(v[1]), f(v[2]))
}

fn send_pair_on(s: &mut Conn, v: [u32; 3]) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(20);
    for x in [SETOP, v[0], v[1], v[2], 0] {
        b.extend(x.to_le_bytes());
    }
    s.send(Frame::new(b))?;
    let (us, k) = (read_u32(s)?, read_u32(s)?);
    let mut r = [0u8; 4];
    s.read_exact(&mut r)?;
    s.read_check("the worker's answer", &[&us.to_le_bytes(), &k.to_le_bytes(), &r])
        .map_err(|e| std::io::Error::other(e.0))?;
    if k != 1 || f32::from_le_bytes(r) != 1.0 {
        // what came back instead, to tell a refusal from a stream out of step
        return Err(std::io::Error::other(format!(
            "the worker did not take the settings (its answer: {us} us, {k} values, then {:?})",
            r
        )));
    }
    Ok(())
}

/// Sets the worker's tuned settings (guided, pinning, the reply's threads; NONE: the worker's own), for torc-tune's
/// candidates. Ok(false) when there is no worker.
pub fn send_pair(v: [u32; 3]) -> Result<bool> {
    let Some(cl) = client() else { return Ok(false) };
    let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
    send_pair_on(&mut s, v).map_err(io)?;
    Ok(true)
}

/// The connection to the worker (TORC_PIPE), made on first use. A worker that refuses the hello stops the process,
/// because half a model run against another file's other half gives garbage, and one machine may not hold the whole
/// model.
pub fn client() -> Option<&'static Mutex<Conn>> {
    let first = LINK
        .get_or_init(|| {
            let a = crate::switches::get("TORC_PIPE")?;
            match connect(&a, false, 0) {
                Ok(s) => {
                    eprintln!("two boxes (pipeline): worker at {a}");
                    Some(Link { addr: a, s: Mutex::new(s) })
                }
                Err((true, e)) => {
                    eprintln!("two boxes (pipeline): {e}");
                    std::process::exit(3)
                }
                // an unreachable worker stops the process too: with a per-machine file this machine holds zeros where
                // the worker's layers are, so carrying on alone would produce garbage. TORC_PIPE_FALLBACK=1 runs on one
                // machine instead, for a file that holds every layer
                Err((false, e)) if crate::switches::on("TORC_PIPE_FALLBACK") => {
                    eprintln!("two boxes (pipeline): {e}; one box (TORC_PIPE_FALLBACK=1)");
                    None
                }
                Err((false, e)) => {
                    eprintln!("two boxes (pipeline): {e}; stopping (TORC_PIPE_FALLBACK=1 runs one box)");
                    std::process::exit(3)
                }
            }
        })
        .as_ref()?;
    match lane() {
        0 => Some(&first.s),
        n => Some(&lane_link(n, &first.addr).s),
    }
}

/// Lane n's connection (n >= 1), made on first use. As for lane 0, a worker that refuses it or does not answer stops
/// the process.
fn lane_link(n: usize, addr: &str) -> &'static Link {
    let mut v = LANES.lock().unwrap_or_else(|p| p.into_inner());
    if v.len() <= n {
        v.resize(n + 1, None);
    }
    if let Some(l) = v[n] {
        return l;
    }
    match connect(addr, false, n) {
        Ok(s) => {
            eprintln!("two boxes (pipeline): lane {n} to the worker at {addr}");
            let l: &'static Link = Box::leak(Box::new(Link { addr: addr.to_string(), s: Mutex::new(s) }));
            v[n] = Some(l);
            l
        }
        Err((_, e)) => {
            eprintln!("two boxes (pipeline): lane {n}: {e}");
            std::process::exit(3)
        }
    }
}

/// A new connection to the worker after an error on the old one: no replies from an abandoned request are left to read,
/// and the worker's states go back to zero (a new connection is a new run there). The caller starts its sequence again
/// from zero too. With one machine there is nothing to do.
pub fn reconnect() -> Result<()> {
    reconnect_with(false)
}

/// reconnect, with the worker keeping its layers' state and marks (RESUME): the caller goes back to a mark of its own
/// sequence (Model::load_mark) and carries on.
pub fn reconnect_resume() -> Result<()> {
    reconnect_with(true)
}

fn reconnect_with(resume: bool) -> Result<()> {
    let n = lane();
    let l = if n == 0 {
        LINK.get().and_then(|o| o.as_ref())
    } else {
        LANES.lock().unwrap_or_else(|p| p.into_inner()).get(n).copied().flatten()
    };
    let Some(l) = l else { return Ok(()) };
    // the old connection is shut first, because the worker serves a lane on one connection at a time and only answers
    // the new hello once the old one has ended
    let _ = l.s.lock().unwrap_or_else(|p| p.into_inner()).shutdown(std::net::Shutdown::Both);
    // the empty replies control_later left unread were on the old connection: none will come on the new one
    LATER.with(|c| c.set(0));
    // a link that drops usually comes back within seconds to a minute, so keep trying for about a minute; a refusal
    // (another model or protocol) is final
    let mut tries = 0;
    let s = loop {
        match connect(&l.addr, resume, n) {
            Ok(s) => break s,
            Err((false, e)) if tries < 12 => {
                tries += 1;
                eprintln!("two boxes (pipeline): {e}; again in 5 s ({tries} of 12)");
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
            Err((_, e)) => return err(format!("two boxes (pipeline): {e}")),
        }
    };
    *l.s.lock().unwrap_or_else(|p| p.into_inner()) = s;
    eprintln!("two boxes (pipeline): connected to the worker again");
    Ok(())
}

/// A shard's layers (format's shard.rs): `<model>.layers` holds "a-b", written by `torc check --layers` once it has
/// verified them. Every other layer's bytes are holes (zeros), so the shards fix the split: the main machine (a = 0)
/// runs 0..b and the worker runs a..; any other split, a shift or a pull would run on zeros.
static SHARD: OnceLock<(usize, usize)> = OnceLock::new();

/// Reads `<model>.layers` if there is one (called from Model::load).
pub fn set_shard(model: &str) {
    let r = std::fs::read_to_string(format!("{model}.layers")).ok().and_then(|v| {
        let (a, b) = v.trim().split_once('-')?;
        Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
    });
    if let Some((a, b)) = r {
        eprintln!("shard: this file holds layers {a}..{b} only");
        let _ = SHARD.set((a, b));
    }
}

/// The shard's layers (a, b), if the model file is a shard.
pub fn shard() -> Option<(usize, usize)> {
    SHARD.get().copied()
}

/// Set by torc-run before it loads the model to serve a pipeline's later layers (serve-pipe=).
static WORKER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_worker() {
    WORKER.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Set by Model::load before the weights load, for a model that runs over the pipeline (other architectures ignore
/// TORC_PIPE and run every layer here).
static PIPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_piped() {
    PIPED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The layers this machine runs on a pipeline, for what it loads ahead of use: the expert cache's warm set and budget,
/// and the NPU's hot experts. TORC_CACHE_LAYERS=a-b when it is given. Otherwise a shard's layers, or, on the main
/// machine of a model that pipelines (TORC_PIPE, without TORC_PIPE_PULL or TORC_PIPE_FALLBACK, which can leave it
/// running every layer alone), 0..S + 2, and on the worker S - 2..L, S being TORC_PIPE_SPLIT or half the layers. The
/// two layers either side cover a split learned a layer or two off S; for two machines that differ, set
/// TORC_PIPE_SPLIT (or TORC_CACHE_LAYERS on each). None otherwise: the machine loads every layer, as one machine does.
pub fn own_layers(n_layer: usize) -> Option<(usize, usize)> {
    if let Some(v) = crate::switches::get("TORC_CACHE_LAYERS") {
        let (a, b) = v.split_once('-')?;
        let (a, b) = (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?.min(n_layer));
        return (a < b).then_some((a, b));
    }
    if let Some((a, b)) = shard() {
        return Some((a.min(n_layer), b.min(n_layer)));
    }
    let worker = WORKER.load(std::sync::atomic::Ordering::Relaxed);
    let main = PIPED.load(std::sync::atomic::Ordering::Relaxed)
        && crate::switches::given("TORC_PIPE")
        && !crate::switches::on("TORC_PIPE_PULL")
        && !crate::switches::on("TORC_PIPE_FALLBACK");
    if !worker && !main {
        return None;
    }
    let s = crate::switches::num::<usize>("TORC_PIPE_SPLIT").unwrap_or(n_layer / 2).min(n_layer);
    Some(if worker { (s.saturating_sub(2), n_layer) } else { (0, (s + 2).min(n_layer)) })
}

/// The first layer the worker runs: a shard's end on the main machine (TORC_PIPE_SPLIT must agree), else
/// TORC_PIPE_SPLIT, else the balance measured on an earlier run of a model of this shape (save_split), else half the
/// layers.
pub fn split(n_layer: usize) -> usize {
    if let Some((a, b)) = shard() {
        let env = crate::switches::num::<usize>("TORC_PIPE_SPLIT");
        if a != 0 || env.is_some_and(|s| s != b) {
            eprintln!(
                "shard: this file holds layers {a}..{b}, so the split must be {b} (TORC_PIPE_SPLIT {env:?}); stopping"
            );
            std::process::exit(2);
        }
        return b;
    }
    if let Some(s) = crate::switches::num::<usize>("TORC_PIPE_SPLIT") {
        return s.min(n_layer);
    }
    split_file(n_layer)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|v| v.trim().parse::<f64>().ok())
        .map(|v| v.round() as usize)
        .filter(|&s| s > 0 && s < n_layer)
        .unwrap_or(n_layer / 2)
}

/// The loaded model's shape (layers, width, streams), set at load. The saved split is kept per model shape, not per
/// depth alone, since the 80B and Flash Next both have 48 layers.
static SHAPE: OnceLock<String> = OnceLock::new();

pub fn set_shape(n_layer: u32, d_model: u32, hc: u32) {
    let _ = SHAPE.set(format!("{n_layer}-{d_model}-{hc}"));
}

fn split_file(n_layer: usize) -> Option<std::path::PathBuf> {
    let d = crate::tune::cache_dir()?;
    std::fs::create_dir_all(&d).ok()?;
    let key = SHAPE.get().cloned().unwrap_or_else(|| n_layer.to_string());
    Some(d.join(format!("pipe-split-{key}.txt")))
}

/// The saved split's text, if any (torc-tune puts it back after its runs, so its candidates cannot move it).
pub fn saved_split(n_layer: usize) -> Option<String> {
    split_file(n_layer).and_then(|p| std::fs::read_to_string(p).ok())
}

/// Puts the saved split back to `v` (None: no file, as before).
pub fn restore_split(n_layer: usize, v: Option<String>) {
    if let Some(p) = split_file(n_layer) {
        let _ = match v {
            Some(v) => std::fs::write(p, v),
            None => std::fs::remove_file(p),
        };
    }
}

/// After a prompt: this machine's seconds over layers 0..s and the worker's over s..n_layer (its compute time, from the
/// replies) give each machine's time per layer, and the split that balances them is kept for the next run (and
/// printed).
pub fn save_split(n_layer: usize, s: usize, ours: f64) {
    let theirs = WORKER_US.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    if s == 0 || s >= n_layer || ours <= 0.0 || theirs <= 0.0 {
        return;
    }
    let (m, w) = (ours / s as f64, theirs / (n_layer - s) as f64);
    let best = n_layer as f64 * w / (m + w);
    // kept as a running mean with the saved value: one run's balance depends on its block size and its cache, so a
    // single run's answer jumps around
    let p = split_file(n_layer);
    let old = p.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|v| v.trim().parse::<f64>().ok());
    let keep = old.map_or(best, |o| (o + best) / 2.0).clamp(1.0, (n_layer - 1) as f64);
    eprintln!(
        "two boxes (pipeline): split {s}: ours {ours:.2} s, worker {theirs:.2} s -> balanced {best:.1}, kept {keep:.1}"
    );
    if let Some(p) = p {
        let _ = std::fs::write(p, format!("{keep:.2}\n"));
    }
}

/// The worker's compute time, summed from its replies (microseconds).
static WORKER_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Starts the worker's compute time from zero at a prompt's first block, so save_split weighs this prompt alone and not
/// the last reply's decode passes.
pub fn worker_time_reset() {
    WORKER_US.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Profile counters (TORC_PROF): a pass's round trip as the main machine sees it (from writing the request to reading
/// the reply), the worker's compute time for it, and the count, in microseconds; reset with the other profile tables.
pub static TRIP: [std::sync::atomic::AtomicU64; 3] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

pub fn trip_add(wall_us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    TRIP[0].fetch_add(wall_us, Relaxed);
    TRIP[2].fetch_add(1, Relaxed);
}

/// Control requests (n = 0, in `want`): the worker's DeltaNet layers begin a verify block, or keep the first `want >>
/// KEPT_SHIFT` tokens of it.
pub const OP_BEGIN: u32 = 16;
/// Where OP_COMMIT carries the count kept: from bit 16 up, clear of every op bit (OP_LOAD is 256, so a field starting
/// at bit 8 would turn odd counts into loads). It shares bits 16.. with TOPK_SHIFT: KEPT only rides on OP_COMMIT (which
/// has no tokens) and TOPK only on a one-token logits request (mode 1) or an hc model's block with every row's logits
/// (mode 2); the worker refuses a TOPK on anything else (Model::hc_back).
pub const KEPT_SHIFT: u32 = 16;
pub const OP_COMMIT: u32 = 8;
/// Control request: send back the states of the worker's layers (KV and DeltaNet), packed in f32 words.
pub const OP_PULL: u32 = 32;
/// Control request: the worker's layers go back to a zero state (the main machine is starting a new sequence).
pub const OP_RESET: u32 = 64;
/// Control requests: the worker keeps its DeltaNet states as its mark (at the end of a server's prompt), or goes back
/// to it (the chat's next turn resumes there; attention needs nothing, since past the mark every position is rewritten
/// before it is read).
pub const OP_SAVE: u32 = 128;
pub const OP_LOAD: u32 = 256;
/// The worker's mark slots: on the qwen engine 0 for the server's last prompt, 1 for its system prompt, and 2 for a
/// long prompt's checkpoint; Inkling keeps the ends of its last four prompts in 0..4. The slot rides in bits 16..18 of
/// an OP_SAVE / OP_LOAD, which have no tokens, so KEPT and TOPK never ride on them.
pub const MARK_SLOTS: usize = 4;
/// Protocol 15: the mark's id rides in bits 18.. of an OP_SAVE / OP_LOAD (qwen engine; Inkling sends 0). The worker
/// keeps the last two marks of each slot and goes back only to the one with the id asked for. The id is what keeps the
/// two machines at the same point: a save whose reply is lost has still happened on the worker, so a slot alone would
/// send the worker to the newer mark while the main machine goes back to the older one.
pub const MARK_ID_SHIFT: u32 = 18;
const MARK_ID_MASK: u32 = (1 << (32 - MARK_ID_SHIFT)) - 1;
const _: () = assert!(MARK_SLOTS.is_power_of_two() && MARK_SLOTS << 16 <= 1 << MARK_ID_SHIFT);

pub fn slot_bits(slot: usize) -> u32 {
    (slot.min(MARK_SLOTS - 1) as u32) << 16
}

pub fn slot_of(want: u32) -> usize {
    (want >> 16) as usize & (MARK_SLOTS - 1)
}

/// The slot and id bits of an OP_SAVE / OP_LOAD.
pub fn mark_bits(slot: usize, id: u32) -> u32 {
    slot_bits(slot) | (id & MARK_ID_MASK) << MARK_ID_SHIFT
}

/// The mark id an OP_SAVE / OP_LOAD carries.
pub fn mark_id_of(want: u32) -> u32 {
    want >> MARK_ID_SHIFT & MARK_ID_MASK
}

/// A pipeline worker's marks (protocol 15, the qwen engine): by slot, the last two, oldest first, each under the id
/// the main machine gave it. Two, because the main machine goes back to the older one when the newer one's save was
/// not answered.
#[derive(Clone)]
pub struct MarkStore<T>([Vec<(u32, T)>; MARK_SLOTS]);

impl<T> Default for MarkStore<T> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Vec::new()))
    }
}

impl<T: Default> MarkStore<T> {
    /// Keeps `st` as the mark an OP_SAVE names (its slot and id), dropping the slot's oldest when it holds two.
    pub fn keep(&mut self, want: u32, st: T) {
        let s = &mut self.0[slot_of(want)];
        if s.len() == 2 {
            s.remove(0);
        }
        s.push((mark_id_of(want), st));
    }

    /// Takes out the state of the mark an OP_LOAD names, to be loaded and given back (give_back). An error when the
    /// slot does not hold exactly one mark of that id: the two machines must go back to the same point or not at all.
    pub fn take(&mut self, want: u32) -> Result<T> {
        let (k, id) = (slot_of(want), mark_id_of(want));
        let at: Vec<usize> = (0..self.0[k].len()).filter(|&i| self.0[k][i].0 == id).collect();
        let [i] = at[..] else { return err(format!("no single mark {id} in slot {k}")) };
        Ok(std::mem::take(&mut self.0[k][i].1))
    }

    /// Puts back what take took out.
    pub fn give_back(&mut self, want: u32, st: T) {
        let (k, id) = (slot_of(want), mark_id_of(want));
        if let Some(m) = self.0[k].iter_mut().find(|m| m.0 == id) {
            m.1 = st;
        }
    }
}

static MARK_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A new mark id (1..=MARK_ID_MASK, then round again; never 0). After a wrap a slot's two marks could carry the same
/// id; the worker refuses to choose between them (Model::hc_back), which costs a read from zero, never a wrong state.
pub fn next_mark_id() -> u32 {
    loop {
        let v = MARK_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1) & MARK_ID_MASK;
        if v != 0 {
            return v;
        }
    }
}

/// Sends a control request to the worker (for its layers from `split`), if there is one, and reads its empty reply.
pub fn control(split: usize, op: u32) -> Result<()> {
    let Some(cl) = client() else { return Ok(()) };
    let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
    s.send(request(split, 0, &[], op, &[])).map_err(io)?;
    recv(&mut s, &mut [])
}

thread_local! {
    /// The empty replies control_later has left unread on this thread's lane.
    static LATER: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The worker's compute time for the last reply this thread read (recv, recv_with_hidden), in microseconds.
    static LAST_US: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The worker's time for the control_later requests whose replies this thread has read since later_us.
    static LATER_US: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// How long recv_with_hidden waited for its replies' first bytes on this thread, since first_us (microseconds).
    static FIRST_US: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// This thread's wait for the first bytes of its recv_with_hidden replies since the last call, in microseconds.
pub fn first_us() -> u32 {
    FIRST_US.with(|l| l.replace(0))
}

/// The worker's time for this thread's control_later requests read since the last call, in microseconds.
pub fn later_us() -> u32 {
    LATER_US.with(|l| l.replace(0))
}

/// The worker's compute time for the last reply this thread read, in microseconds.
pub fn last_us() -> u32 {
    LAST_US.with(|l| l.get())
}

/// `control` without waiting for the worker's empty reply, which the next read on this thread's lane takes first
/// (recv and its kin, or settle). The worker runs a lane's requests in the order they came, so the op still takes
/// effect before whatever this lane sends next. For a slot that must not hold the turn while the worker is busy with
/// another slot's block (TORC_SLOTS on two machines: OP_BEGIN before a draft check, OP_COMMIT after it).
pub fn control_later(split: usize, op: u32) -> Result<()> {
    let Some(cl) = client() else { return Ok(()) };
    let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
    s.send(request(split, 0, &[], op, &[])).map_err(io)?;
    LATER.with(|l| l.set(l.get() + 1));
    Ok(())
}

/// Reads the empty replies control_later left on this lane, oldest first.
fn drain(s: &mut Conn) -> Result<()> {
    for _ in 0..LATER.with(|l| l.replace(0)) {
        let us = read_u32(s).map_err(io)?;
        WORKER_US.fetch_add(us as u64, std::sync::atomic::Ordering::Relaxed);
        LATER_US.with(|l| l.set(l.get() + us));
        let k = read_u32(s).map_err(io)?;
        if k != 0 {
            return err(format!("two boxes (pipeline): {k} values where an empty reply was due"));
        }
        s.read_check("a reply", &[&us.to_le_bytes(), &k.to_le_bytes()])?;
    }
    Ok(())
}

/// Reads what control_later left unread on this thread's lane, before a read that does not go through recv.
pub fn settle() -> Result<()> {
    let Some(cl) = client() else { return Ok(()) };
    let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
    drain(&mut s)
}

/// Sends a saved-state request to the worker (KEYOP): its layers from `split` at `npos` positions, saved (KEY_SAVE) or
/// loaded (KEY_LOAD) under `key`. Ok(false) means it was not done (no worker, or no such file there).
pub fn mark_op(split: usize, op: u32, key: u64, npos: usize) -> Result<bool> {
    let Some(cl) = client() else { return Ok(false) };
    let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
    let mut b = Vec::with_capacity(20);
    for v in [KEYOP, split as u32 | op << 16, key as u32, (key >> 32) as u32, npos as u32] {
        b.extend(v.to_le_bytes());
    }
    s.send(Frame::new(b)).map_err(io)?;
    let mut r = [0.0f32];
    recv(&mut s, &mut r)?;
    Ok(r[0] == 1.0)
}

/// HEADOP from the main machine: asks the worker for rows r0..r1 of the head over xq, runs `local` (this machine's
/// rows) in the meantime, then reads the worker's rows into out (r1 - r0 of them).
pub fn head_split(xq: kernels::Q8s, r0: usize, r1: usize, out: &mut [f32], local: &mut dyn FnMut()) -> Result<()> {
    let Some(cl) = client() else { return err("two boxes (pipeline): no worker for the head") };
    let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
    let (kb, gb) = xq.bytes();
    let mut b = Vec::with_capacity(20 + kb.len() + gb.len());
    for v in [HEADOP, r0 as u32, r1 as u32, xq.len() as u32, 0] {
        b.extend(v.to_le_bytes());
    }
    b.extend_from_slice(kb);
    b.extend_from_slice(gb);
    s.send(Frame::new(b)).map_err(io)?;
    local();
    recv(&mut s, &mut out[..r1 - r0])
}

/// The frame check (protocol 14): a 64-bit hash of the parts' bytes in order, four lanes of 8 bytes a step. It is
/// for a link's accidents (bytes changed, missing or out of place), not for an adversary.
pub fn check64(parts: &[&[u8]]) -> u64 {
    let mut c = Check64::new();
    for p in parts {
        c.add(p);
    }
    c.finish()
}

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;

fn round64(v: u64, x: u64) -> u64 {
    v.wrapping_add(x.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

fn word64(c: &[u8]) -> u64 {
    u64::from_le_bytes(c.try_into().unwrap())
}

/// The check over one byte stream, fed in pieces: four lanes of 8 bytes per 32-byte stripe, a stripe cut across two
/// pieces waits in `buf`, so the value depends only on the bytes and their order, never on where they were cut.
struct Check64 {
    v: [u64; 4],
    buf: [u8; 32],
    held: usize,
    len: u64,
}

impl Check64 {
    fn new() -> Self {
        Check64 { v: [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1)], buf: [0; 32], held: 0, len: 0 }
    }

    fn stripe(&mut self, c: &[u8]) {
        for (i, v) in self.v.iter_mut().enumerate() {
            *v = round64(*v, word64(&c[8 * i..8 * i + 8]));
        }
    }

    fn add(&mut self, mut p: &[u8]) {
        self.len += p.len() as u64;
        if self.held > 0 {
            let k = (32 - self.held).min(p.len());
            self.buf[self.held..self.held + k].copy_from_slice(&p[..k]);
            self.held += k;
            p = &p[k..];
            if self.held < 32 {
                return;
            }
            let b = self.buf;
            self.stripe(&b);
            self.held = 0;
        }
        let mut st = p.chunks_exact(32);
        for c in &mut st {
            self.stripe(c);
        }
        let r = st.remainder();
        self.buf[..r.len()].copy_from_slice(r);
        self.held = r.len();
    }

    fn finish(&self) -> u64 {
        let v = &self.v;
        let mut h = v[0].rotate_left(1) ^ v[1].rotate_left(7) ^ v[2].rotate_left(12) ^ v[3].rotate_left(18);
        h = h.wrapping_add(self.len);
        let mut t = self.buf[..self.held].chunks_exact(8);
        for c in &mut t {
            h = (h ^ round64(0, word64(c))).rotate_left(27).wrapping_mul(P1).wrapping_add(P3);
        }
        for &b in t.remainder() {
            h = (h ^ (b as u64).wrapping_mul(P3)).rotate_left(11).wrapping_mul(P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(P2);
        h ^= h >> 29;
        h = h.wrapping_mul(P3);
        h ^ (h >> 32)
    }
}

/// The frames that failed their check on this machine since it started.
static DAMAGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A frame's bytes did not match its check: counted and said, and an error for the caller.
fn damaged(what: &str, bytes: usize) -> format::Error {
    let n = DAMAGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let e = format!(
        "two boxes (pipeline): {what} of {bytes} bytes arrived damaged or out of turn (the link changed or misplaced it \
         on the way; number {n} since this start)"
    );
    eprintln!("{e}");
    format::Error(e)
}

/// One end of a connection between the two machines, with the frames it has sent and read since its hello. Protocol
/// 15: a frame's check also covers its number on the connection (sent first, then 1, 2, ..., each way on its own), so
/// a frame the link delivers in another's place, twice or not at all fails its check like a changed byte. The number
/// is not sent: both ends count. The hello and its answer are not counted.
pub struct Conn {
    s: TcpStream,
    sent: u64,
    read: u64,
}

impl Conn {
    pub fn new(s: TcpStream) -> Self {
        Conn { s, sent: 0, read: 0 }
    }

    /// The check of the next frame this end sends, over its parts (for a frame written in pieces).
    pub(crate) fn check_next(&mut self, parts: &[&[u8]]) -> u64 {
        let n = self.sent.to_le_bytes();
        self.sent += 1;
        let mut all = Vec::with_capacity(parts.len() + 1);
        all.push(&n[..]);
        all.extend_from_slice(parts);
        check64(&all)
    }

    /// A frame's bytes with its check appended, as the next frame this end sends. The bytes must go out in the order
    /// they were sealed (a writer thread may send them).
    pub fn seal(&mut self, f: Frame) -> Vec<u8> {
        let mut b = f.b;
        let c = self.check_next(&[&b]);
        b.extend(c.to_le_bytes());
        if let Some(head) = f.rows_at {
            test_damage(&mut b, head);
        }
        b
    }

    /// Seals a frame and writes it.
    pub fn send(&mut self, f: Frame) -> std::io::Result<()> {
        let b = self.seal(f);
        self.s.write_all(&b)
    }

    /// Reads the check that ends a frame and compares it with the frame's parts as they were read, under the number
    /// this frame should have.
    pub fn read_check(&mut self, what: &str, parts: &[&[u8]]) -> Result<()> {
        let mut c = [0u8; 8];
        self.s.read_exact(&mut c).map_err(io)?;
        let n = self.read.to_le_bytes();
        self.read += 1;
        let mut all = Vec::with_capacity(parts.len() + 1);
        all.push(&n[..]);
        all.extend_from_slice(parts);
        if u64::from_le_bytes(c) != check64(&all) {
            return Err(damaged(what, parts.iter().map(|p| p.len()).sum()));
        }
        Ok(())
    }
}

impl std::ops::Deref for Conn {
    type Target = TcpStream;
    fn deref(&self) -> &TcpStream {
        &self.s
    }
}

impl std::ops::DerefMut for Conn {
    fn deref_mut(&mut self) -> &mut TcpStream {
        &mut self.s
    }
}

/// A frame's bytes before its check (Conn::seal), and where its rows start if it carries rows (for TORC_PIPE_DAMAGE).
pub struct Frame {
    b: Vec<u8>,
    rows_at: Option<usize>,
}

impl Frame {
    fn new(b: Vec<u8>) -> Self {
        Frame { b, rows_at: None }
    }
}

/// Reads exactly `n` bytes into a new buffer, growing it as the bytes arrive (64 MB at a time), so a length word the
/// link changed cannot make this machine allocate more than it has been sent.
pub fn read_grown(s: &mut TcpStream, n: usize) -> std::io::Result<Vec<u8>> {
    const STEP: usize = 64 << 20;
    let mut b = Vec::with_capacity(n.min(STEP));
    while b.len() < n {
        let at = b.len();
        b.resize(at + (n - at).min(STEP), 0);
        s.read_exact(&mut b[at..])?;
    }
    Ok(b)
}

/// read_grown for `n` f32s.
fn read_grown_f32(s: &mut TcpStream, n: usize) -> std::io::Result<Vec<f32>> {
    const STEP: usize = 16 << 20;
    let mut v = Vec::with_capacity(n.min(STEP));
    while v.len() < n {
        let at = v.len();
        v.resize(at + (n - at).min(STEP), 0.0);
        s.read_exact(f32_bytes_mut(&mut v[at..]))?;
    }
    Ok(v)
}

/// TORC_PIPE_DAMAGE=N (a test switch): this process changes one byte of the Nth frame of rows it sends (a main
/// machine's Nth request with rows, a worker's Nth reply with values), after its check was made, as the link would.
fn test_damage(b: &mut [u8], head: usize) {
    static N: std::sync::LazyLock<u64> =
        std::sync::LazyLock::new(|| crate::switches::num::<u64>("TORC_PIPE_DAMAGE").unwrap_or(0));
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if *N > 0 && b.len() > head + 8 && SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == *N {
        let at = head + (b.len() - head - 8) / 2;
        b[at] ^= 0x10;
        eprintln!("two boxes (pipeline): TORC_PIPE_DAMAGE: changed byte {at} of a frame of {} bytes", b.len());
    }
}

/// A request (Conn::send, or Conn::seal for a writer thread).
pub fn request(s: usize, pos0: u32, tokens: &[u32], want: u32, res: &[f32]) -> Frame {
    let mut b = Vec::with_capacity(28 + tokens.len() * 4 + res.len() * 4);
    for v in [MAGIC, s as u32, pos0, tokens.len() as u32, want] {
        b.extend(v.to_le_bytes());
    }
    for t in tokens {
        b.extend(t.to_le_bytes());
    }
    b.extend_from_slice(f32_bytes(res));
    Frame { b, rows_at: (!res.is_empty()).then_some(20 + tokens.len() * 4) }
}

/// f32s viewed as their bytes.
pub(crate) fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding, u8 has no alignment, and the byte slice covers exactly the f32s and borrows them
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// f32s viewed as their bytes, to read into.
pub(crate) fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: as f32_bytes, and every bit pattern is a valid f32, so any bytes written leave valid values
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

fn io(e: std::io::Error) -> format::Error {
    format::Error(format!("two boxes (pipeline): {e}"))
}

fn read_u32(s: &mut TcpStream) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    s.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// Reads a reply's logits into `out` (which must be exactly its length).
pub fn recv(s: &mut Conn, out: &mut [f32]) -> Result<()> {
    drain(s)?;
    let us = read_u32(s).map_err(io)?;
    LAST_US.with(|l| l.set(us));
    WORKER_US.fetch_add(us as u64, std::sync::atomic::Ordering::Relaxed);
    TRIP[1].fetch_add(us as u64, std::sync::atomic::Ordering::Relaxed);
    let k = read_u32(s).map_err(io)? as usize;
    if k != out.len() {
        return err(format!("two boxes (pipeline): {k} logits back, {} asked", out.len()));
    }
    let b = f32_bytes_mut(out);
    s.read_exact(b).map_err(io)?;
    s.read_check("a reply", &[&us.to_le_bytes(), &(k as u32).to_le_bytes(), b])
}

/// The most f32s a reply that gives its own length (recv_any) may claim. A whole-context state pull is well under it
/// (Flash Next's worker half at 139k positions is about 1 GB). The reply is read as it arrives (read_grown), so a
/// length the link changed is not allocated ahead of the bytes; its check then fails.
const ANY_MAX: usize = 1 << 30;

/// A reply of whatever length it says (a state pull, see Model::pull_range), up to ANY_MAX values.
pub fn recv_any(s: &mut Conn) -> Result<Vec<f32>> {
    drain(s)?;
    let us = read_u32(s).map_err(io)?;
    WORKER_US.fetch_add(us as u64, std::sync::atomic::Ordering::Relaxed);
    let k = read_u32(s).map_err(io)? as usize;
    if k > ANY_MAX {
        return err(format!("two boxes (pipeline): a reply of {k} values (out of step with the worker?)"));
    }
    let out = read_grown_f32(s, k).map_err(io)?;
    s.read_check("a reply", &[&us.to_le_bytes(), &(k as u32).to_le_bytes(), f32_bytes(&out)])?;
    Ok(out)
}

/// A reply that also carries the out-normed hidden rows after the logits (want | WANT_HIDDEN): the logits go into `out`
/// and the rest into `hidden` (whose length the caller sets).
pub fn recv_with_hidden(s: &mut Conn, out: &mut [f32], hidden: &mut [f32]) -> Result<()> {
    let t0 = std::time::Instant::now();
    drain(s)?;
    let us = read_u32(s).map_err(io)?;
    FIRST_US.with(|l| l.set(l.get() + t0.elapsed().as_micros() as u32));
    LAST_US.with(|l| l.set(us));
    WORKER_US.fetch_add(us as u64, std::sync::atomic::Ordering::Relaxed);
    TRIP[1].fetch_add(us as u64, std::sync::atomic::Ordering::Relaxed);
    let k = read_u32(s).map_err(io)? as usize;
    if k != out.len() + hidden.len() {
        return err(format!("two boxes (pipeline): {k} floats back, {} asked", out.len() + hidden.len()));
    }
    let (ob, hb) = (f32_bytes_mut(out), f32_bytes_mut(hidden));
    s.read_exact(ob).map_err(io)?;
    s.read_exact(hb).map_err(io)?;
    s.read_check("a reply", &[&us.to_le_bytes(), &(k as u32).to_le_bytes(), ob, hb])
}

/// In `want`: also send the out-normed hidden rows after the logits (the main machine's MTP block drafts from them).
pub const WANT_HIDDEN: u32 = 4;

/// In `want` (a prompt block's request, the prompt's last before a pull): as each of the worker's layers finishes this
/// block, its state at positions 0..pos0 + n goes out as an early frame (a u32 byte count, then that layer's
/// layer_states bytes), one frame a layer in order, before the reply. The transfer then runs while the worker's later
/// layers compute, instead of after the prompt (Model::pull_states).
pub const WANT_STATES: u32 = 512;

/// In `want` (a token's request, mode 1): bits 16.. = K > 0 means only the top K logits come back, as K values (highest
/// first, equal values by the lower id) followed by their K ids (u32 bits in f32 slots). Greedy needs K = 1 and top-k
/// sampling needs K >= top_k: the main machine puts them in a row of -inf (half_recv) and picks exactly as it would
/// from the full row. It shares bits 16.. with KEPT_SHIFT (see there).
pub const TOPK_SHIFT: u32 = 16;

/// In want (a top-K token request, mode 1), bits 10..15 = v > 0 split the head's rows between the machines. The worker
/// sends an early frame (a u32 byte count, then the head's input: the last row's Q8 blocks) as soon as its layers and
/// the head's mixer are done, and then the top K of rows split_rows(V, v).. only (the ids are the row numbers). The
/// main machine computes rows 0..split_rows(V, v) itself in the meantime, by the same per-row dot product, so the bits
/// are the same, and the whole row's top K lies within its rows plus the worker's K. Opt-in.
pub const HEAD_SPLIT_SHIFT: u32 = 10;
pub const HEAD_SPLIT_MASK: u32 = 63;

/// The first row the worker computes for split v (in 64ths of the vocabulary, rounded down to 64 rows).
pub fn split_rows(rows: usize, v: u32) -> usize {
    (rows * v as usize / 64) / 64 * 64
}

/// The top k of a row (value descending, then id ascending, so argmax's first maximum comes first; see ops::top_k): the
/// values, then the ids.
pub fn topk(l: &[f32], k: usize) -> Vec<f32> {
    let c = crate::ops::top_k(l, k);
    let mut out: Vec<f32> = c.iter().map(|x| x.1).collect();
    out.extend(c.iter().map(|x| f32::from_bits(x.0)));
    out
}

/// The address a worker listens on: TORC_PIPE_BIND, else every interface. A worker has no authentication, so on a
/// machine that other networks can reach, name the link's own address.
pub fn bind_host() -> String {
    crate::switches::get("TORC_PIPE_BIND").unwrap_or_else(|| "0.0.0.0".into())
}

/// What a pipeline worker runs (serve): the qwen engine's Model and Inkling's Ink each fill this in, so both serve the
/// same protocol. Everything past the hello goes through these.
pub trait Worker {
    /// The context it was loaded with (a request's row limit).
    fn n_ctx(&self) -> usize;
    /// The f32s a request of n rows for layers l0.. carries after its tokens (the qwen engine: n streams).
    fn res_len(&self, l0: usize, n: usize) -> usize;
    /// A new run: every layer's state back to zero.
    fn clear_states(&mut self);
    /// A new run: no marks kept.
    fn clear_marks(&mut self);
    /// A saved-state request (KEYOP): Ok(false) when not done.
    fn worker_mark(&mut self, op: u32, key: u64, l0: usize, npos: usize) -> Result<bool>;
    /// The head's rows r0..r1 over xq (HEADOP, TORC_HEAD_SPLIT).
    fn head_rows(&self, xq: kernels::Q8s, r0: usize, r1: usize) -> Result<Vec<f32>>;
    /// The worker's half of a pass: layers l0.. on `res`, then what `want` asks for (or a control request when there
    /// are no tokens). `early` sends a frame ahead of the reply.
    fn hc_back(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        l0: usize,
        res: Vec<f32>,
        want: u32,
        early: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<Vec<f32>>;
    /// TORC_PROF: the per-part times since the last reset, for a model that keeps them.
    fn prof(&self) -> Option<crate::forward::Prof> {
        None
    }
    fn prof_reset(&mut self) {}
    /// The expert cache's counters, for a model that streams its experts.
    fn cache_stats(&self) -> Option<crate::ecache::Stats> {
        None
    }
    /// Writes the experts this run used into the machine's usage file.
    fn usage_flush(&self) {}
    /// Protocol 12 (lanes): the live sequence state (the qwen engine's Seq), boxed, so the worker can keep one per
    /// lane. None (the default) for a model without one, which then serves one connection at a time.
    fn seq_dup_any(&self) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
    /// Swaps the live sequence state with `s` (one that seq_dup_any gave).
    fn seq_swap_any(&mut self, _s: &mut Box<dyn std::any::Any + Send>) {}
    /// Whether seq_dup_any gives a sequence (a cheap check, without copying one).
    fn has_seqs(&self) -> bool {
        false
    }
}

/// The worker's model as its connections' threads reach it (serve_on): a fresh reference at each use, and with lanes
/// only inside a turn (Lanes), so no two threads use it at once.
struct Mp<M>(*mut M);

impl<M> std::ops::Deref for Mp<M> {
    type Target = M;
    fn deref(&self) -> &M {
        // SAFETY: the model outlives serve_on, and is used by one connection at a time (Lanes, or one connection)
        unsafe { &*self.0 }
    }
}

impl<M> std::ops::DerefMut for Mp<M> {
    fn deref_mut(&mut self) -> &mut M {
        // SAFETY: as deref
        unsafe { &mut *self.0 }
    }
}

// SAFETY: a connection's thread uses the model only in its turn (Lanes)
unsafe impl<M> Send for Mp<M> {}

/// Microseconds since the worker's first request, for the draft blocks' timing in the hang-up line.
fn trace_us() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// When the last block on any lane finished computing (trace_us).
static TRACE_END: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The largest reply the worker writes while still holding its turn (Lanes): far below a socket's buffers, so the
/// write cannot block. A bigger one (a whole logits row, a head split's rows) is written after the turn goes back.
const REPLY_IN_TURN: usize = 64 * 1024;

/// The worker's turn between its connections (protocol 12): a request runs only in its turn, given in the order the
/// requests came. The model holds the sequence of the lane that ran last (`owner`); the other lanes' wait here, and a
/// lane's first turn starts from a copy of the live one, cleared at once (its states and marks), so a lane never
/// sees another lane's chat, even when its hello asks to resume.
struct Lanes {
    st: Mutex<LanesIn>,
    cv: std::sync::Condvar,
    /// the lanes a connection holds (claim), and a signal when one is let go
    live: Mutex<std::collections::HashSet<usize>>,
    freed: std::sync::Condvar,
}

/// A connection's hold on its lane (Lanes::claim), let go when dropped.
struct LaneClaim<'a>(&'a Lanes, usize);

impl Drop for LaneClaim<'_> {
    fn drop(&mut self) {
        self.0.live.lock().unwrap_or_else(|p| p.into_inner()).remove(&self.1);
        self.0.freed.notify_all();
    }
}

struct LanesIn {
    next: u64,
    serving: u64,
    owner: usize,
    parked: std::collections::HashMap<usize, Box<dyn std::any::Any + Send>>,
}

/// A turn held (Lanes::take): the next in line goes when it is dropped.
struct LaneTurn<'a>(&'a Lanes);

impl Lanes {
    fn new() -> Lanes {
        Lanes {
            st: Mutex::new(LanesIn { next: 0, serving: 0, owner: 0, parked: Default::default() }),
            cv: Default::default(),
            live: Default::default(),
            freed: Default::default(),
        }
    }

    /// Holds `lane` for this connection, waiting up to 30 s for another connection on it to end (a main machine that
    /// reconnects shuts its old one first); None if it is still held then.
    fn claim(&self, lane: usize) -> Option<LaneClaim<'_>> {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut live = self.live.lock().unwrap_or_else(|p| p.into_inner());
        while live.contains(&lane) {
            let left = end.checked_duration_since(std::time::Instant::now())?;
            live = self.freed.wait_timeout(live, left).unwrap_or_else(|p| p.into_inner()).0;
        }
        live.insert(lane);
        Some(LaneClaim(self, lane))
    }

    /// Waits for this connection's turn; with Some(lane), that lane's sequence goes into the model first.
    fn take<M: Worker>(&self, lane: Option<usize>, m: &mut Mp<M>) -> LaneTurn<'_> {
        let mut g = self.st.lock().unwrap_or_else(|p| p.into_inner());
        let t = g.next;
        g.next += 1;
        while g.serving != t {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        if let Some(lane) = lane
            && lane != g.owner
        {
            let (mut s, new) = match g.parked.remove(&lane) {
                Some(s) => (s, false),
                None => (m.seq_dup_any().expect("a model with sequences"), true),
            };
            m.seq_swap_any(&mut s);
            if new {
                m.clear_states();
                m.clear_marks();
            }
            let old = std::mem::replace(&mut g.owner, lane);
            g.parked.insert(old, s);
        }
        LaneTurn(self)
    }
}

impl Drop for LaneTurn<'_> {
    fn drop(&mut self) {
        let mut g = self.0.st.lock().unwrap_or_else(|p| p.into_inner());
        g.serving += 1;
        self.0.cv.notify_all();
    }
}

/// The worker's settings from a main machine (SETOP): guided, pinning and the reply's threads, each NONE for this
/// machine's own (`own`: its guided and pinning when it started serving; its reply threads are its own unforced).
fn set_pair(v: [u32; 3], own: (bool, bool)) {
    crate::moe::set_guided(if v[0] == NONE { own.0 } else { v[0] == 1 });
    let pin = if v[1] == NONE { own.1 } else { v[1] == 1 };
    if pin != crate::pool::pinned() {
        crate::pool::set_pin(pin);
    }
    crate::pool::force_decode_width(if v[2] == NONE { usize::MAX } else { v[2] as usize });
}

/// Back to this machine's own settings (a new run).
fn set_own(own: (bool, bool)) {
    set_pair([NONE; 3], own);
}

/// The worker: serves requests in turn until the main machine hangs up, then takes the next connection (a new run,
/// whose states start again from zero).
pub fn serve<M: Worker>(m: &mut M, port: u16) -> Result<()> {
    let host = bind_host();
    let l = TcpListener::bind((host.as_str(), port)).map_err(io)?;
    eprintln!("two boxes (pipeline): serving layers on {host}:{port} (no authentication: a trusted link only)");
    serve_on(m, l)
}

/// serve, on a listener already bound.
fn serve_on<M: Worker>(m: &mut M, l: TcpListener) -> Result<()> {
    // this machine's own values of the settings a main machine may set (SETOP), put back at every new run
    let own = (crate::moe::guided(), crate::pool::pinned());
    let npu = crate::switches::on("TORC_NPU");
    let machine = u64::from_str_radix(&crate::tune::machine(), 16).unwrap_or(0);
    let mp = Mp(m as *mut M);
    // a model that keeps its state as a sequence serves each lane (protocol 12) on a thread of its own, taking turns;
    // any other serves one connection at a time
    let lanes = mp.has_seqs().then(Lanes::new);
    match &lanes {
        None => {
            for conn in l.incoming() {
                let Ok(s) = conn else { continue };
                serve_conn(Mp(mp.0), s, own, npu, machine, None);
            }
        }
        Some(ln) => std::thread::scope(|sc| {
            for conn in l.incoming() {
                let Ok(s) = conn else { continue };
                let p = Mp(mp.0);
                let r =
                    std::thread::Builder::new().name("lane".into()).stack_size(8 << 20).spawn_scoped(sc, move || {
                        // the compute pool's caller share, as the main thread had it
                        crate::pool::adopt_caller();
                        // a panic stops the worker, as it did when connections were served on the main thread:
                        // carrying on could leave the model half way through a pass for the next lane
                        let go = std::panic::AssertUnwindSafe(|| serve_conn(p, s, own, npu, machine, Some(ln)));
                        if std::panic::catch_unwind(go).is_err() {
                            std::process::exit(101);
                        }
                    });
                if let Err(e) = r {
                    eprintln!("two boxes (pipeline): cannot serve a connection: {e}");
                }
            }
        }),
    }
    Ok(())
}

/// One main machine's connection (serve_on): its requests in order until it hangs up. With lanes, each request takes
/// the worker's turn first, with this connection's lane's sequence in the model.
fn serve_conn<M: Worker>(
    mut m: Mp<M>,
    s: TcpStream,
    own: (bool, bool),
    npu: bool,
    machine: u64,
    lanes: Option<&Lanes>,
) {
    {
        let _ = s.set_nodelay(true);
        keepalive(&s);
        // the frames after the hello are counted (Conn)
        let mut s = Conn::new(s);
        eprintln!("two boxes (pipeline): main box connected");
        // a new run starts clean, unless the hello says the main machine is resuming (RESUME); this is cleared at the
        // first message
        let mut fresh = true;
        let (mut nreq, mut comp) = (0usize, 0f64);
        // the draft blocks of this connection: how many, and the microseconds each spent waiting for the turn, idle
        // after it could have started, reading its rows, and writing its reply
        let mut tr = [0u64; 5];
        // TORC_PROF: the worker's own profile of the decode passes since the last reset (a warm-up's replay starts
        // again from a zero state), printed when the main machine hangs up
        let prof = crate::switches::given("TORC_PROF");
        let (mut armed, mut ndec, mut tdec, mut c0) = (true, 0usize, 0f64, None);
        // the prompt rows' compute time since the last decode pass (a server run prints its prompt's profile there)
        let mut tprompt = 0f64;
        let mut pf0 = page_faults();
        // the prompt rows this connection carried (a prompt-only run's profile is per prompt token)
        let mut nrows = 0usize;
        if prof {
            let _turn = lanes.map(|ln| ln.take(None, &mut m));
            // this connection's own profile (the decode one resets again at its first pass)
            m.prof_reset();
            for (_, _, table) in crate::phase_tables() {
                for a in table {
                    a.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            c0 = m.cache_stats();
        }
        // a connection that says nothing in its first 30 s is dropped, so it can't hold the worker (or its lane) while
        // the real main machine waits. After that a quiet link is a main machine between chats
        let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
        let mut first = true;
        // protocol 12: this connection's lane, from its hello, and its hold on that lane (Lanes::claim)
        let mut lane = 0usize;
        let mut _claim: Option<LaneClaim> = None;
        // once a request's first bytes are in, the rest must follow within TORC_PIPE_TIMEOUT seconds (default 90, 0 =
        // no limit), so a length the link changed cannot hold the worker, and its lane's turn, for bytes that never
        // come. Between requests the link may stay quiet as long as the main machine likes (a chat's pause)
        let wait = crate::switches::num::<u64>("TORC_PIPE_TIMEOUT").unwrap_or(90);
        let body_wait = (wait > 0).then(|| std::time::Duration::from_secs(wait));
        loop {
            let mut h = [0u8; 20];
            if !first {
                let _ = s.set_read_timeout(None);
            }
            match s.read_exact(&mut h) {
                Ok(()) => {
                    first = false;
                    let _ = s.set_read_timeout(body_wait);
                }
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => {
                    eprintln!("two boxes (pipeline): {e}");
                    break;
                }
            }
            let g = |i: usize| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
            if fresh && g(0) == HELLO {
                lane = (g(1) >> LANE_SHIFT & LANE_MASK) as usize;
            }
            // a lane is served on one connection at a time: a second one waits for the first to end (at most 30 s,
            // as a worker serving one connection at a time made it wait), else it is refused
            if fresh && let Some(ln) = lanes {
                match ln.claim(lane) {
                    Some(c) => _claim = Some(c),
                    None => {
                        eprintln!("two boxes (pipeline): lane {lane} is busy with another connection: refused");
                        break;
                    }
                }
            }
            // with lanes, every request runs in the worker's turn, on this lane's sequence (Lanes). The turn is given
            // back before the reply is written: the main machine may read it only after a turn of its own (half_step),
            // and a reply bigger than the socket's buffers would hold the worker's turn meanwhile
            let th = trace_us();
            let turn = lanes.map(|ln| ln.take(Some(lane), &mut m));
            let tt = trace_us();
            if fresh {
                // a connection starts with the hello, which checks the model and the protocol
                if g(0) != HELLO {
                    eprintln!("two boxes (pipeline): no hello: refused");
                    break;
                }
                fresh = false;
                if g(1) & RESUME != 0 {
                    eprintln!("two boxes (pipeline): main box resumes (state kept)");
                } else {
                    m.clear_states();
                    m.clear_marks();
                    // a new run starts on this machine's own settings: a main machine that sets none gets them
                    set_own(own);
                }
            }
            if g(0) == HELLO {
                let (id, ctx) = (g(2) as u64 | (g(3) as u64) << 32, g(4));
                // a lane past 0 needs a worker that keeps a sequence per lane
                let ok = g(1) & VERSION_MASK == VERSION
                    && (lanes.is_some() || lane == 0)
                    && IDENT.get().is_none_or(|&(me, _, _)| me == id);
                let mut b = Vec::with_capacity(20);
                let nctx = m.n_ctx();
                b.extend((!ok as u32).to_le_bytes());
                b.extend((nctx as u32).to_le_bytes());
                if ok {
                    // protocol 11: this machine and its NPU state, so the main machine only sends the values a tune
                    // measured with this worker
                    for v in [machine as u32, (machine >> 32) as u32, npu as u32] {
                        b.extend(v.to_le_bytes());
                    }
                }
                let _ = s.write_all(&b).and_then(|_| s.flush());
                if !ok {
                    eprintln!(
                        "two boxes (pipeline): the main box runs another model or protocol ({}, ours {VERSION}): refused",
                        g(1) & VERSION_MASK
                    );
                    break;
                }
                eprintln!("two boxes (pipeline): main box runs this model (context {ctx}, ours {nctx})");
                continue;
            }
            if (g(0) == KEYOP || g(0) == SETOP) && s.read_check("a request", &[&h]).is_err() {
                break;
            }
            if g(0) == KEYOP {
                let (l0, op, key, npos) =
                    ((g(1) & 0xffff) as usize, g(1) >> 16, g(2) as u64 | (g(3) as u64) << 32, g(4));
                let t = std::time::Instant::now();
                let ok = match m.worker_mark(op, key, l0, npos as usize) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("two boxes (pipeline): {e}");
                        false
                    }
                };
                let mut b = Vec::with_capacity(12);
                b.extend(((t.elapsed().as_secs_f64() * 1e6) as u32).to_le_bytes());
                b.extend(1u32.to_le_bytes());
                b.extend((ok as u32 as f32).to_le_bytes());
                if let Err(e) = s.send(Frame::new(b)).and_then(|_| s.flush()) {
                    eprintln!("two boxes (pipeline): {e}");
                    break;
                }
                continue;
            }
            if g(0) == SETOP {
                // between requests, so no pool work is running while the settings change
                let v = [g(1), g(2), g(3)];
                eprintln!("two boxes (pipeline): settings from the main box: {}", show_pair(v));
                set_pair(v, own);
                let mut b = Vec::with_capacity(12);
                b.extend(0u32.to_le_bytes());
                b.extend(1u32.to_le_bytes());
                b.extend(1.0f32.to_le_bytes());
                if let Err(e) = s.send(Frame::new(b)).and_then(|_| s.flush()) {
                    eprintln!("two boxes (pipeline): {e}");
                    break;
                }
                continue;
            }
            if g(0) == HEADOP {
                let (r0, r1, nb) = (g(1) as usize, g(2) as usize, g(3) as usize);
                if nb == 0 || nb > HEAD_MAX_BLOCKS {
                    eprintln!("two boxes (pipeline): bad head request ({nb} blocks)");
                    break;
                }
                let t = std::time::Instant::now();
                let mut xq = kernels::Q8::new(nb);
                let mut xm = xq.view_mut();
                let (kb, gb) = xm.bytes_mut();
                if let Err(e) = s.read_exact(kb).and_then(|_| s.read_exact(gb)) {
                    eprintln!("two boxes (pipeline): {e}");
                    break;
                }
                if s.read_check("a request", &[&h, kb, gb]).is_err() {
                    break;
                }
                let y = match m.head_rows(xq.view(), r0, r1) {
                    Ok(y) => y,
                    Err(e) => {
                        eprintln!("two boxes (pipeline): {e}");
                        break;
                    }
                };
                let mut b = Vec::with_capacity(8 + y.len() * 4);
                b.extend(((t.elapsed().as_secs_f64() * 1e6) as u32).to_le_bytes());
                b.extend((y.len() as u32).to_le_bytes());
                b.extend_from_slice(f32_bytes(&y));
                let b = s.seal(Frame::new(b));
                if b.len() > REPLY_IN_TURN {
                    drop(turn);
                }
                if let Err(e) = s.write_all(&b).and_then(|_| s.flush()) {
                    eprintln!("two boxes (pipeline): {e}");
                    break;
                }
                continue;
            }
            if g(0) != MAGIC {
                eprintln!("two boxes (pipeline): bad request");
                break;
            }
            let (l0, pos0, n, want) = (g(1) as usize, g(2), g(3) as usize, g(4));
            if let Some((a, _)) = shard().filter(|&(a, _)| a != l0) {
                eprintln!(
                    "two boxes (pipeline): the main box splits at {l0}, but this shard starts at layer {a}: refused"
                );
                break;
            }
            if n > m.n_ctx() {
                // before allocating n rows: a mismatched main machine (or a corrupt header) is refused
                eprintln!("two boxes (pipeline): bad request ({n} rows, ctx {})", m.n_ctx());
                break;
            }
            let mut tb = vec![0u8; n * 4];
            let len = m.res_len(l0, n);
            let mut res = vec![0.0f32; len];
            // SAFETY: f32 has no invalid bit patterns
            let rb = unsafe { std::slice::from_raw_parts_mut(res.as_mut_ptr() as *mut u8, len * 4) };
            if let Err(e) = s.read_exact(&mut tb).and_then(|_| s.read_exact(rb)) {
                eprintln!("two boxes (pipeline): {e}");
                break;
            }
            // a request the link changed is not run: the connection ends, and the main machine reads again from its
            // last mark on a new one (its read of this request's reply fails)
            if s.read_check("a request", &[&h, &tb, rb]).is_err() {
                break;
            }
            let tokens: Vec<u32> = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            if prof && n == 0 && want & OP_RESET != 0 {
                armed = true;
                // a new prompt starts its profile from zero (not from the last reply's decode passes)
                m.prof_reset();
                for (_, _, table) in crate::phase_tables() {
                    for a in table {
                        a.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                (nrows, tprompt) = (0, 0.0);
                pf0 = page_faults();
            }
            if prof && n == 1 && armed {
                armed = false;
                // the prompt just served: where this machine's share of it went (a server prints one per request)
                if nrows > 0 {
                    let k = 1e3 / nrows as f64;
                    match m.prof() {
                        Some(p) => eprintln!(
                            "worker, {nrows} prompt rows: {tprompt:.2} s computing, {} page faults; ms a row: deltanet {:.3} attention {:.3} moe {:.3} output {:.3} norms {:.3}",
                            page_faults() - pf0,
                            p.rec * k,
                            p.attn * k,
                            p.moe * k,
                            p.out * k,
                            p.norm * k
                        ),
                        None => eprintln!(
                            "worker, {nrows} prompt rows: {tprompt:.2} s computing, {} page faults",
                            page_faults() - pf0
                        ),
                    }
                    for (name, phases, table) in crate::phase_tables() {
                        let parts: Vec<String> = phases
                            .iter()
                            .zip(table.iter())
                            .filter(|(_, v)| v.load(std::sync::atomic::Ordering::Relaxed) > 0)
                            .map(|(ph, v)| {
                                format!(
                                    "{ph} {:.3}",
                                    v.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / nrows as f64
                                )
                            })
                            .collect();
                        if !parts.is_empty() {
                            eprintln!("worker {name} ms/row: {}", parts.join(", "));
                        }
                    }
                    (nrows, tprompt) = (0, 0.0);
                }
                (ndec, tdec) = (0, 0.0);
                m.prof_reset();
                for (_, _, table) in crate::phase_tables() {
                    for a in table {
                        a.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                c0 = m.cache_stats();
            }
            let ts = trace_us();
            let idle = ts.saturating_sub(th.max(TRACE_END.load(std::sync::atomic::Ordering::Relaxed)));
            let t = std::time::Instant::now();
            let r = if n > 0 && want & WANT_STATES != 0 {
                // the layers' state frames go out through a thread of their own, so the next layer computes while the
                // last one's state is on the wire; the reply follows once they are all written
                let ws = match s.try_clone() {
                    Ok(w) => w,
                    Err(e) => {
                        eprintln!("two boxes (pipeline): {e}");
                        break;
                    }
                };
                std::thread::scope(|sc| {
                    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
                    let wr = sc.spawn(move || -> std::io::Result<()> {
                        let mut ws = ws;
                        for f in rx {
                            ws.write_all(&f)?;
                        }
                        ws.flush()
                    });
                    let r = {
                        let mut early = |b: &[u8]| -> std::io::Result<()> {
                            let mut f = Vec::with_capacity(12 + b.len());
                            f.extend((b.len() as u32).to_le_bytes());
                            f.extend_from_slice(b);
                            tx.send(s.seal(Frame::new(f)))
                                .map_err(|_| std::io::Error::other("the state frames' writer stopped"))
                        };
                        m.hc_back(&tokens, pos0, l0, res, want, &mut early)
                    };
                    drop(tx);
                    let w =
                        wr.join().unwrap_or_else(|_| Err(std::io::Error::other("the state frames' writer panicked")));
                    r.and_then(|o| w.map(|_| o).map_err(io))
                })
            } else {
                // the head split's early frame goes out from inside hc_back, before the worker's share of the head
                let mut early = |b: &[u8]| -> std::io::Result<()> {
                    let len = (b.len() as u32).to_le_bytes();
                    s.write_all(&len)?;
                    s.write_all(b)?;
                    let c = s.check_next(&[&len, b]);
                    s.write_all(&c.to_le_bytes())?;
                    s.flush()
                };
                m.hc_back(&tokens, pos0, l0, res, want, &mut early)
            };
            let out = match r {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("two boxes (pipeline): {e}");
                    break;
                }
            };
            let dt = t.elapsed().as_secs_f64();
            let te = trace_us();
            TRACE_END.store(te, std::sync::atomic::Ordering::Relaxed);
            comp += dt;
            nreq += 1;
            if n > 1 {
                nrows += n;
                tprompt += dt;
            }
            if n == 1 {
                ndec += 1;
                tdec += dt;
            }
            let mut b = Vec::with_capacity(8 + out.len() * 4);
            b.extend(((dt * 1e6) as u32).to_le_bytes());
            b.extend((out.len() as u32).to_le_bytes());
            b.extend_from_slice(f32_bytes(&out));
            let b = s.seal(Frame { b, rows_at: (!out.is_empty()).then_some(8) });
            // a reply too big for the socket's buffers could block until the main machine reads it, which it may
            // do only after a turn of its own (half_step): the turn goes back first. A small one goes out at once,
            // and inside the turn, so the next lane's pass does not start ahead of it and hold it up
            if b.len() > REPLY_IN_TURN {
                drop(turn);
            }
            if let Err(e) = s.write_all(&b).and_then(|_| s.flush()) {
                eprintln!("two boxes (pipeline): {e}");
                break;
            }
            if (2..=crate::rec::LOG_MAX).contains(&n) && want & OP_LOAD == 0 {
                for (a, v) in tr.iter_mut().zip([1, tt - th, idle, ts - tt, trace_us() - te]) {
                    *a += v;
                }
            }
        }
        let _turn = lanes.map(|ln| ln.take(None, &mut m));
        eprintln!("two boxes (pipeline): main box gone (lane {lane}) after {nreq} requests, {comp:.2} s computing");
        if tr[0] > 0 {
            let k = 1e-3 / tr[0] as f64;
            eprintln!(
                "two boxes (pipeline): lane {lane}, {} blocks of 2 to {} rows: each waited {:.1} ms for the turn, started \
                 {:.1} ms after it could have, read its rows in {:.1} ms, wrote its reply in {:.1} ms",
                tr[0],
                crate::rec::LOG_MAX,
                tr[1] as f64 * k,
                tr[2] as f64 * k,
                tr[3] as f64 * k,
                tr[4] as f64 * k
            );
        }
        // the experts this run used go into the machine's usage file (a worker is stopped rather than exiting)
        m.usage_flush();
        if prof && ndec == 0 && nrows > 0 {
            // a prompt-only run (torc-run nologits, prefill tests): where this machine's share of the prompt went
            let k = 1e3 / nrows as f64;
            match m.prof() {
                Some(p) => eprintln!(
                    "worker, {nrows} prompt rows: {:.2} s computing; ms a row: deltanet {:.3} attention {:.3} moe {:.3} output {:.3} norms {:.3}",
                    comp,
                    p.rec * k,
                    p.attn * k,
                    p.moe * k,
                    p.out * k,
                    p.norm * k
                ),
                None => eprintln!("worker, {nrows} prompt rows: {comp:.2} s computing"),
            }
            for (name, phases, table) in crate::phase_tables() {
                let ns: Vec<u64> = table.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                if ns.iter().any(|&v| v > 0) {
                    let parts: Vec<String> = phases
                        .iter()
                        .zip(&ns)
                        .filter(|(n, _)| **n != "-")
                        .map(|(n, &v)| format!("{n} {:.3}", v as f64 / 1e6 / nrows as f64))
                        .collect();
                    eprintln!("worker {name} ms/row: {}", parts.join(", "));
                }
            }
            if let (Some(s), Some(a)) = (m.cache_stats(), c0) {
                let (rq, h) = (s.asked - a.asked, s.resident - a.resident);
                eprintln!(
                    "worker expert cache over the prompt: {rq} requests, {:.1}% hits, {:.0} MB read, waited {:.2} s",
                    100.0 * h as f64 / rq.max(1) as f64,
                    (s.loaded_bytes - a.loaded_bytes) as f64 / 1e6,
                    s.blocked - a.blocked
                );
            }
        }
        if prof && ndec > 0 {
            let k = 1e3 / ndec as f64;
            match m.prof() {
                Some(p) => eprintln!(
                    "worker, {ndec} decode passes: {:.2} ms a pass; deltanet {:.2} attention {:.2} moe {:.2} output {:.2} norms {:.2}",
                    tdec * k,
                    p.rec * k,
                    p.attn * k,
                    p.moe * k,
                    p.out * k,
                    p.norm * k
                ),
                None => eprintln!("worker, {ndec} decode passes: {:.2} ms a pass", tdec * k),
            }
            for (name, phases, table) in crate::phase_tables() {
                let ns: Vec<u64> = table.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                if ns.iter().any(|&v| v > 0) {
                    let parts: Vec<String> = phases
                        .iter()
                        .zip(&ns)
                        .filter(|(n, _)| **n != "-")
                        .map(|(n, &v)| format!("{n} {:.2}", v as f64 / 1e6 / ndec as f64))
                        .collect();
                    eprintln!("worker {name} ms/pass: {}", parts.join(", "));
                }
            }
            if let (Some(s), Some(a)) = (m.cache_stats(), c0) {
                let (rq, h) = (s.asked - a.asked, s.resident - a.resident);
                eprintln!(
                    "worker expert cache over them: {rq} requests, {:.1}% hits, {:.0} MB read, waited {:.2} s",
                    100.0 * h as f64 / rq.max(1) as f64,
                    (s.loaded_bytes - a.loaded_bytes) as f64 / 1e6,
                    s.blocked - a.blocked
                );
            }
        }
    }
}

/// The process's page faults so far (Windows; 0 elsewhere). The worker prints them per prompt (TORC_PROF).
pub fn page_faults() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            rest: [usize; 8],
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(p: *mut std::ffi::c_void, c: *mut Counters, cb: u32) -> i32;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
        // SAFETY: a plain Win32 call on this process, with a correctly sized struct
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.page_fault_count as u64;
        }
    }
    0
}

#[cfg(test)]
mod settings_tests {
    use super::*;

    /// A worker that holds no layers: enough to answer the hello and a settings request.
    struct Stub;

    impl Worker for Stub {
        fn n_ctx(&self) -> usize {
            4096
        }
        fn res_len(&self, _l0: usize, _n: usize) -> usize {
            0
        }
        fn clear_states(&mut self) {}
        fn clear_marks(&mut self) {}
        fn worker_mark(&mut self, _op: u32, _key: u64, _l0: usize, _npos: usize) -> Result<bool> {
            Ok(false)
        }
        fn head_rows(&self, _xq: kernels::Q8s, _r0: usize, _r1: usize) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn hc_back(
            &mut self,
            _tokens: &[u32],
            _pos0: u32,
            _l0: usize,
            _res: Vec<f32>,
            _want: u32,
            _early: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
        ) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
    }

    /// Protocol 11 end to end over a local socket: the hello's answer names the worker's machine and NPU state, a
    /// settings request reaches the worker (here the same process, so its guided flag is the one this test reads), and
    /// NONE puts the worker's own value back.
    #[test]
    fn hello_names_the_worker_and_settings_reach_it() {
        let _ = IDENT.set((0x1234_5678_9abc_def0, 4096, 7));
        // this machine only, and bound before the worker starts, so the connection cannot come too early
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let a = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let _ = serve_on(&mut Stub, l);
        });
        let mut s = connect(&a, false, 0).expect("the worker answers the hello");
        let me = u64::from_str_radix(&crate::tune::machine(), 16).unwrap();
        assert_eq!(worker_hw(), Some((me, false)));
        let own = crate::moe::guided();
        send_pair_on(&mut s, [!own as u32, NONE, NONE]).unwrap();
        assert_eq!(crate::moe::guided(), !own);
        send_pair_on(&mut s, [NONE; 3]).unwrap();
        assert_eq!(crate::moe::guided(), own);
    }

    /// A worker whose layers hand a request's rows straight back, so a round trip shows both checks.
    struct Echo;

    impl Worker for Echo {
        fn n_ctx(&self) -> usize {
            4096
        }
        fn res_len(&self, _l0: usize, n: usize) -> usize {
            n * 4
        }
        fn clear_states(&mut self) {}
        fn clear_marks(&mut self) {}
        fn worker_mark(&mut self, _op: u32, _key: u64, _l0: usize, _npos: usize) -> Result<bool> {
            Ok(false)
        }
        fn head_rows(&self, _xq: kernels::Q8s, _r0: usize, _r1: usize) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn hc_back(
            &mut self,
            _tokens: &[u32],
            _pos0: u32,
            _l0: usize,
            res: Vec<f32>,
            _want: u32,
            _early: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
        ) -> Result<Vec<f32>> {
            Ok(res)
        }
    }

    /// The check tells a changed byte, a missing byte and two segments that changed places.
    #[test]
    fn check64_tells_a_links_accidents() {
        let a: Vec<u8> = (0..8000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let c = check64(&[&a]);
        assert_eq!(c, check64(&[&a]));
        for at in [0, 1, 31, 32, 4000, 7992, 7999] {
            let mut b = a.clone();
            b[at] ^= 1;
            assert_ne!(c, check64(&[&b]), "a changed byte at {at}");
        }
        assert_ne!(c, check64(&[&a[..7999]]));
        let mut b = a.clone();
        let (x, y) = b.split_at_mut(4000);
        x[1000..2460].swap_with_slice(&mut y[..1460]);
        assert_ne!(c, check64(&[&b]), "two segments changed places");
        // the sender seals a frame as one piece and the receiver checks it in several: the same bytes, the same check
        for cuts in [&[20usize][..], &[24], &[1, 2, 3], &[31, 32, 33], &[20, 7000], &[4000, 4001, 7999]] {
            let mut parts: Vec<&[u8]> = Vec::new();
            let mut at = 0;
            for &k in cuts {
                parts.push(&a[at..k]);
                at = k;
            }
            parts.push(&a[at..]);
            assert_eq!(c, check64(&parts), "cut at {cuts:?}");
        }
    }

    /// Protocol 14 end to end over a local socket: a request and its reply pass their checks; a request with one byte
    /// changed on the way is not run (the worker hangs up, so the read of its reply fails); a reply with one byte
    /// changed is refused by the machine that reads it.
    #[test]
    fn frames_carry_a_check() {
        let _ = IDENT.set((0x1234_5678_9abc_def0, 4096, 7));
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let a = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let _ = serve_on(&mut Echo, l);
        });
        let rows: Vec<f32> = (0..8).map(|i| i as f32 * 0.37 - 1.0).collect();
        let mut s = connect(&a, false, 0).expect("the worker answers the hello");
        s.send(request(0, 0, &[5, 6], 2, &rows)).unwrap();
        let mut out = vec![0.0f32; 8];
        recv(&mut s, &mut out).unwrap();
        assert_eq!(out, rows);
        let mut rq = s.seal(request(0, 2, &[7, 8], 2, &rows));
        rq[40] ^= 0x10;
        s.write_all(&rq).unwrap();
        assert!(recv(&mut s, &mut out).is_err(), "a damaged request must not be answered");

        // a reply damaged on the way to the main machine
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let a = l.local_addr().unwrap();
        let rows2 = rows.clone();
        std::thread::spawn(move || {
            let (c, _) = l.accept().unwrap();
            let mut c = Conn::new(c);
            let mut b = Vec::new();
            b.extend(7u32.to_le_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend_from_slice(f32_bytes(&rows2));
            let mut b = c.seal(Frame::new(b));
            b[20] ^= 0x10;
            c.write_all(&b).unwrap();
        });
        let mut s = Conn::new(TcpStream::connect(a).unwrap());
        let e = recv(&mut s, &mut out).expect_err("a damaged reply is refused");
        assert!(e.0.contains("arrived damaged"), "{}", e.0);
    }

    /// Protocol 15: frames that each pass their own check are still refused when they arrive out of turn (two in each
    /// other's place, or one twice), because a frame's check covers its number on the connection.
    #[test]
    fn frames_out_of_turn_are_refused() {
        let reply = |v: f32| {
            let mut b = Vec::new();
            b.extend(0u32.to_le_bytes());
            b.extend(1u32.to_le_bytes());
            b.extend(v.to_le_bytes());
            Frame::new(b)
        };
        for order in [[0usize, 1], [1, 0], [0, 0]] {
            let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let a = l.local_addr().unwrap();
            std::thread::spawn(move || {
                let (c, _) = l.accept().unwrap();
                let mut c = Conn::new(c);
                let f = [c.seal(reply(1.0)), c.seal(reply(2.0))];
                for i in order {
                    c.write_all(&f[i]).unwrap();
                }
            });
            let mut s = Conn::new(TcpStream::connect(a).unwrap());
            let mut got = Vec::new();
            for _ in 0..2 {
                let mut v = [0.0f32];
                got.push(recv(&mut s, &mut v).ok().map(|_| v[0]));
            }
            let want = match order {
                [0, 1] => [Some(1.0), Some(2.0)],
                [1, 0] => [None, None],
                _ => [Some(1.0), None],
            };
            assert_eq!(got, want, "frames sent in the order {order:?}");
        }
    }

    /// Protocol 15: a slot keeps its last two marks and a load names one by its id. A save whose answer the main
    /// machine never read has still happened on the worker, and going back to the mark before it still works; an id
    /// the slot does not hold is an error, never another point's state.
    #[test]
    fn marks_are_found_by_id() {
        let save = |slot, id| OP_SAVE | mark_bits(slot, id);
        let load = |slot, id| OP_LOAD | mark_bits(slot, id);
        let mut m = MarkStore::<Vec<u8>>::default();
        m.keep(save(2, 7), vec![7]);
        m.keep(save(2, 8), vec![8]);
        for id in [7u32, 8] {
            let st = m.take(load(2, id)).expect("a mark the slot holds");
            assert_eq!(st, vec![id as u8]);
            m.give_back(load(2, id), st);
        }
        m.keep(save(2, 9), vec![9]);
        assert!(m.take(load(2, 7)).is_err(), "the oldest of three is gone");
        assert!(m.take(load(1, 8)).is_err(), "a mark is found in its own slot only");
        assert_eq!(m.take(load(2, 9)).unwrap(), vec![9]);
        // after a wrap a slot can hold one id twice: refused rather than guessed
        m.keep(save(3, 5), vec![1]);
        m.keep(save(3, 5), vec![2]);
        assert!(m.take(load(3, 5)).is_err());
        // the slot, the id and the op bits never spill into each other
        for slot in 0..MARK_SLOTS {
            for id in [1u32, 2, MARK_ID_MASK, MARK_ID_MASK + 1] {
                let w = save(slot, id);
                assert_eq!((slot_of(w), mark_id_of(w), w & 0xffff), (slot, id & MARK_ID_MASK, OP_SAVE));
            }
        }
        assert!((0..40_000).all(|_| next_mark_id() != 0));
    }

    /// A worker whose whole state is one number: a request with tokens sets it to its first token and answers with
    /// it; OP_SAVE and OP_LOAD keep and restore it through a MarkStore, as the qwen engine's worker does.
    struct Marks {
        cur: u32,
        marks: MarkStore<Vec<u32>>,
    }

    impl Worker for Marks {
        fn n_ctx(&self) -> usize {
            4096
        }
        fn res_len(&self, _l0: usize, _n: usize) -> usize {
            0
        }
        fn clear_states(&mut self) {
            self.cur = 0;
        }
        fn clear_marks(&mut self) {
            self.marks = MarkStore::default();
        }
        fn worker_mark(&mut self, _op: u32, _key: u64, _l0: usize, _npos: usize) -> Result<bool> {
            Ok(false)
        }
        fn head_rows(&self, _xq: kernels::Q8s, _r0: usize, _r1: usize) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn hc_back(
            &mut self,
            tokens: &[u32],
            _pos0: u32,
            _l0: usize,
            _res: Vec<f32>,
            want: u32,
            _early: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
        ) -> Result<Vec<f32>> {
            if tokens.is_empty() && want & OP_SAVE != 0 {
                self.marks.keep(want, vec![self.cur]);
            } else if tokens.is_empty() && want & OP_LOAD != 0 {
                let st = self.marks.take(want)?;
                self.cur = st[0];
                self.marks.give_back(want, st);
            } else if let Some(&t) = tokens.first() {
                self.cur = t;
                return Ok(vec![t as f32]);
            }
            Ok(Vec::new())
        }
    }

    /// The resume path end to end over a local socket. A save whose answer the main machine never read (the
    /// connection dropped) has still happened on the worker; on a resuming connection the main machine can go back to
    /// the mark before it, or to it; a third save pushes the first out; a connection that does not resume starts with
    /// no marks; and a worker that hung up on a damaged frame serves the next connection.
    #[test]
    fn a_lost_save_answer_resumes_at_the_same_point() {
        let _ = IDENT.set((0x1234_5678_9abc_def0, 4096, 7));
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let a = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let _ = serve_on(&mut Marks { cur: 0, marks: MarkStore::default() }, l);
        });
        let set = |s: &mut Conn, v: u32| {
            s.send(request(1, 0, &[v], 1, &[])).unwrap();
            let mut o = [0.0f32];
            recv(s, &mut o).map(|_| o[0] as u32)
        };
        let op = |s: &mut Conn, op: u32, id: u32| {
            s.send(request(1, 0, &[], op | mark_bits(2, id), &[])).unwrap();
            recv(s, &mut [])
        };
        let mut s = connect(&a, false, 0).unwrap();
        assert_eq!(set(&mut s, 11).unwrap(), 11);
        op(&mut s, OP_SAVE, 1).unwrap();
        assert_eq!(set(&mut s, 22).unwrap(), 22);
        // the save of 22 goes out, and the connection drops before its answer is read
        s.send(request(1, 0, &[], OP_SAVE | mark_bits(2, 2), &[])).unwrap();
        let _ = s.shutdown(std::net::Shutdown::Both);
        drop(s);
        let mut s = connect(&a, true, 0).unwrap();
        assert_eq!(set(&mut s, 33).unwrap(), 33);
        op(&mut s, OP_LOAD, 1).expect("the mark before the lost answer");
        assert_eq!(set(&mut s, 0).unwrap(), 0);
        op(&mut s, OP_LOAD, 2).expect("the mark whose answer was lost");
        op(&mut s, OP_SAVE, 3).unwrap();
        assert!(op(&mut s, OP_LOAD, 1).is_err(), "a slot keeps two marks");
        // the worker hung up on that refused load; a damaged request is refused the same way, and the next connection
        // is served
        let mut s = connect(&a, true, 0).unwrap();
        op(&mut s, OP_LOAD, 3).expect("the newest mark");
        let mut rq = s.seal(request(1, 0, &[44], 1, &[]));
        rq[22] ^= 0x10;
        s.write_all(&rq).unwrap();
        assert!(recv(&mut s, &mut [0.0f32]).is_err(), "a damaged request is not answered");
        let mut s = connect(&a, false, 0).unwrap();
        assert!(op(&mut s, OP_LOAD, 3).is_err(), "a connection that does not resume starts with no marks");
    }
}
