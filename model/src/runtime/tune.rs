//! tune.rs - the settings measured best on this machine for this model (AUTOTUNE.md, torc-tune): where they live and
//! how a setting reads them. An environment variable always wins over a tuned value, and no file (or no entry) means
//! the built-in rules.
//!
//! There is one JSON file per machine and model: tune\<machine>\<model>.json in ToRc's cache folder (cache_dir). Inside
//! it there is one object per layout (one machine or two, NPU or CPU, since the best block changes with both), each
//! holding every setting's chosen value with the scores it was chosen on.

use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::OnceLock;

/// This machine: FNV-1a of the CPU's identifier, the CPU count and the memory installed, as a hex string. A new CPU or
/// more memory means re-tuning; a new engine build does not (the model key covers the file, not yet the kernels).
pub fn machine() -> String {
    let cpu = std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_default();
    let n = std::thread::available_parallelism().map_or(0, |n| n.get());
    let mem = crate::weights::total_phys().unwrap_or(0) >> 30;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in format!("{cpu}|{n}|{mem}").bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// The layout a tuned value is for: "one-npu", "one-cpu", "two-npu" or "two-cpu" (from TORC_PIPE and TORC_NPU, as the
/// server runs).
pub fn layout() -> String {
    let two = crate::switches::given("TORC_PIPE");
    let npu = crate::switches::on("TORC_NPU");
    format!("{}-{}", if two { "two" } else { "one" }, if npu { "npu" } else { "cpu" })
}

/// The tune file for the loaded model on this machine (None before Model::load, or when there is no cache directory).
/// Keyed by the model alone, not the context: torc-tune loads at 8192 and a server at its own context, and when the
/// key held the context (pipe::ident) a server never found what torc-tune chose.
pub fn file() -> Option<PathBuf> {
    let id = crate::pipe::model_id();
    if id == 0 {
        return None;
    }
    Some(cache_dir()?.join("tune").join(machine()).join(format!("{id:016x}.json")))
}

/// The folder where ToRc keeps what it learns on this machine (the tune files, the expert usage, the two-machine
/// split): %LOCALAPPDATA%\torc, else $XDG_CACHE_HOME/torc, else ~/.cache/torc. None when none of those is set.
pub fn cache_dir() -> Option<PathBuf> {
    // an empty or relative value is not a place: it would put the files wherever the program happened to start
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from).filter(|p| p.is_absolute());
    var("LOCALAPPDATA")
        .or_else(|| var("XDG_CACHE_HOME"))
        .or_else(|| var("HOME").map(|h| h.join(".cache")))
        .map(|b| b.join("torc"))
}

fn read() -> Value {
    file()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}))
}

/// The tuned value of `name` for this layout, if torc-tune chose one. It is read once per process, so after tuning
/// again the server must be restarted.
pub fn get(name: &str) -> Option<u64> {
    static T: OnceLock<Value> = OnceLock::new();
    T.get_or_init(read).get(layout())?.get(name)?.get("value")?.as_u64()
}

/// The value of `name` a two-machine tune chose for the pair's worker: only an entry that names the worker it was
/// measured with (its "worker" object: machine, as tune::machine gives it, and NPU state) matching `machine` and
/// `npu`, so a worker never runs a number measured with another machine. None otherwise.
pub fn pair_value(name: &str, machine: u64, npu: bool) -> Option<u64> {
    static T: OnceLock<Value> = OnceLock::new();
    pair_value_in(T.get_or_init(read), &layout(), name, machine, npu)
}

/// pair_value over a tune file's contents `v`, for the layout `lay`.
fn pair_value_in(v: &Value, lay: &str, name: &str, machine: u64, npu: bool) -> Option<u64> {
    let e = v.get(lay)?.get(name)?;
    let w = e.get("worker")?;
    let same = w.get("machine")?.as_str()? == format!("{machine:016x}") && w.get("npu")?.as_bool()? == npu;
    if same { e.get("value")?.as_u64() } else { None }
}

/// The "worker" object a two-machine tune keeps beside each value it measured on both halves (pair_value).
pub fn worker_tag(machine: u64, npu: bool) -> Value {
    json!({"machine": format!("{machine:016x}"), "npu": npu})
}

/// Stores `entry` (the value and its evidence) as `name`'s value for this layout, keeping the rest of the file.
pub fn put(name: &str, entry: Value) -> std::io::Result<PathBuf> {
    put_in(&layout(), name, entry)
}

/// put, for a given layout ("one-npu" and so on) rather than the one this process runs.
pub fn put_in(lay: &str, name: &str, entry: Value) -> std::io::Result<PathBuf> {
    let p = file().ok_or_else(|| std::io::Error::other("no model loaded or no cache directory"))?;
    let mut v = read();
    if !v.is_object() {
        v = json!({});
    }
    let l = v.as_object_mut().unwrap().entry(lay).or_insert_with(|| json!({}));
    if !l.is_object() {
        *l = json!({});
    }
    l.as_object_mut().unwrap().insert(name.to_string(), entry);
    std::fs::create_dir_all(p.parent().unwrap())?;
    // written beside the file and renamed over it, so a crash half way never leaves it unreadable
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&v).unwrap())?;
    std::fs::rename(&tmp, &p)?;
    Ok(p)
}

/// The loaded model's architecture (general.architecture), for the defaults that differ by model.
static ARCH: OnceLock<String> = OnceLock::new();

/// Records the loaded model's architecture (Model::load).
pub fn set_arch(arch: &str) {
    let _ = ARCH.set(arch.to_string());
}

/// The loaded model's architecture, or "" before a load.
pub fn arch() -> &'static str {
    ARCH.get().map_or("", String::as_str)
}

/// Whether the loaded model sits whole in memory (no expert cache), set by Model::load.
static RESIDENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records whether the loaded model sits whole in memory (Model::load).
pub fn set_resident(on: bool) {
    RESIDENT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the loaded model reads its prompt block from the tune file: each engine's load says so (Model::load, and
/// Inkling 2's, Gemma 4's and gpt-oss's).
static READS_BLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records that the loaded model reads its prompt block from the tune file (Model::load).
pub fn set_reads_block() {
    READS_BLOCK.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the loaded model reads its prompt block from the tune file.
pub fn reads_block() -> bool {
    READS_BLOCK.load(std::sync::atomic::Ordering::Relaxed)
}

/// The NPU's prompt block and hot experts a layer on one machine, by architecture, with the whole model in memory.
/// The Qwen3.6-35B was measured reading faster with these than with the general 256 and 16, writing as fast and giving
/// the same replies, and the other Qwen3.5 / 3.6 MoE models share its build. Qwen4 (GSQ IQ3_XXS, a 16K prompt on a
/// Snapdragon X) read 145.6 tokens/s at 256, 163 at 512, 177 at 1024 and 181 at 2048 with 24 hot experts a layer,
/// writing the same: in a bigger block each cold expert gets more tokens per pass over its weights. The Qwen3.6-35B
/// (UD-Q4_K_XL) then read the same 16K prompt at 149 tokens/s in its earlier 1024-token blocks and 183 to 187 at 2048,
/// writing the same, so it reads in 2048s too. Every other model keeps the general values, since neither is better
/// on every model, and so does a model read from disk through the expert cache.
fn npu_defaults() -> Option<(usize, usize)> {
    if !RESIDENT.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    match arch() {
        "qwen35moe" => Some((2048, 32)),
        "qwen4exp" => Some((2048, 24)),
        _ => None,
    }
}

/// The hot experts a layer the NPU tier takes when TORC_NPU_HOT and the tune file say nothing: the model's own
/// default (npu_defaults), or 16.
pub fn npu_hot_default() -> usize {
    npu_defaults().map_or(16, |d| d.1)
}

/// An engine's own block rule, when it has one (set_block_rule); 0: the qwen engine's (block_rule).
static OWN_RULE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Records the loaded engine's own block rule (Inkling 2: 512 on one machine, 256 on two), for block() and torc-tune.
pub fn set_block_rule(b: usize) {
    OWN_RULE.store(b, std::sync::atomic::Ordering::Relaxed);
}

/// The prompt block by rule: the loaded engine's own when it set one (set_block_rule). Else the qwen engine's: 128 on
/// the two-machine pipeline, with the NPU or not; with the NPU tier on one machine the model's own default
/// (npu_defaults), else 256; and 512 on one machine's CPU.
pub fn block_rule() -> usize {
    let own = OWN_RULE.load(std::sync::atomic::Ordering::Relaxed);
    if own > 0 {
        own
    } else if crate::switches::given("TORC_PIPE") {
        128
    } else if crate::switches::on("TORC_NPU") {
        npu_defaults().map_or(256, |d| d.0)
    } else {
        512
    }
}

/// The tuned block in a tune file's contents `v` for the layout `lay`, if it still stands: torc-tune keeps the rule it
/// climbed from beside the value, and a value measured from another rule is from an engine that read differently
/// (the Qwen4 block tuned as 256 on 0.1.15's NPU set held a later build at 256 when it read 24% faster at 2048), so
/// it is passed over until torc-tune runs again. An entry without a rule (read in from another machine) stands.
fn tuned_block_in(v: &Value, lay: &str, rule: usize) -> Option<usize> {
    let e = v.get(lay)?.get("block")?;
    let b = e.get("value")?.as_u64().filter(|&b| b > 0)? as usize;
    match e.get("rule").and_then(Value::as_u64) {
        Some(r) if r as usize != rule => None,
        _ => Some(b),
    }
}

/// The prompt block a server reads with: TORC_BLOCK, else the tuned value if it was measured from today's rule
/// (tuned_block_in), else the rule.
pub fn block() -> usize {
    crate::switches::num("TORC_BLOCK").filter(|&b: &usize| b > 0).or_else(tuned_block).unwrap_or_else(block_rule)
}

/// The tuned block that stands for this layout and today's rule, if any (tuned_block_in), for block() and for the
/// settings report's "what chose it".
pub fn tuned_block() -> Option<usize> {
    static T: OnceLock<Value> = OnceLock::new();
    tuned_block_in(T.get_or_init(read), &layout(), block_rule())
}

/// The tuned long-prompt block in a tune file's contents `v` for the layout `lay`: (block, from), a prompt of `from`
/// tokens or more being read in blocks of `block`. torc-tune measures it on two machines, where the best block for
/// a long prompt is bigger than the best for a short one (Qwen4 GSQ, two Snapdragon X with the NPU, 15 Dec 2026: 128
/// reads a 584-token prompt 5% faster than 512, and 512 reads 4K and 16K 27% faster than 128). It stands only beside
/// the short block it was raced against (`block`): after TORC_BLOCK or a new tune it is passed over.
fn long_block_in(v: &Value, lay: &str, block: usize) -> Option<(usize, usize)> {
    let e = v.get(lay)?.get("block_long")?;
    let b = e.get("value")?.as_u64().filter(|&b| b > 0)? as usize;
    let from = e.get("from")?.as_u64().filter(|&n| n > 0)? as usize;
    (e.get("block")?.as_u64()? as usize == block).then_some((b, from))
}

/// The tuned long-prompt block for this layout beside the short block `block`, if any (long_block_in). TORC_BLOCK_LONG
/// comes first (serve.rs).
pub fn long_block(block: usize) -> Option<(usize, usize)> {
    static T: OnceLock<Value> = OnceLock::new();
    long_block_in(T.get_or_init(read), &layout(), block)
}

#[cfg(test)]
mod pair_tests {
    use super::*;

    /// A value reaches the worker only from an entry measured with that same worker and NPU state.
    #[test]
    fn only_the_worker_it_was_measured_with() {
        let mc = 0x43eb_bfbc_f93c_a1d5u64;
        let v = json!({
            "two-npu": {
                "guided": {"value": 1, "worker": worker_tag(mc, true)},
                "pin": {"value": 0},
            },
            "one-npu": {"guided": {"value": 1, "worker": worker_tag(mc, true)}},
        });
        assert_eq!(pair_value_in(&v, "two-npu", "guided", mc, true), Some(1));
        // another machine, or the same one with its NPU off
        assert_eq!(pair_value_in(&v, "two-npu", "guided", mc + 1, true), None);
        assert_eq!(pair_value_in(&v, "two-npu", "guided", mc, false), None);
        // an entry from before (no worker named), a value never tuned, another layout
        assert_eq!(pair_value_in(&v, "two-npu", "pin", mc, true), None);
        assert_eq!(pair_value_in(&v, "two-npu", "decode_threads", mc, true), None);
        assert_eq!(pair_value_in(&v, "two-cpu", "guided", mc, true), None);
    }

    /// A tuned block stands only against the rule it was measured from.
    #[test]
    fn a_block_tuned_from_another_rule_is_passed_over() {
        let v = json!({
            "one-npu": {"block": {"value": 256, "rule": 256}},
            "one-cpu": {"block": {"value": 1024, "rule": 512}},
            "two-cpu": {"block": {"value": 128}},
            "two-npu": {"block": {"value": 0, "rule": 128}},
        });
        assert_eq!(tuned_block_in(&v, "one-npu", 256), Some(256));
        assert_eq!(tuned_block_in(&v, "one-npu", 2048), None);
        assert_eq!(tuned_block_in(&v, "one-cpu", 512), Some(1024));
        // no rule kept (read in from another machine): it stands; a zero or a missing entry is none
        assert_eq!(tuned_block_in(&v, "two-cpu", 512), Some(128));
        assert_eq!(tuned_block_in(&v, "two-npu", 128), None);
        assert_eq!(tuned_block_in(&v, "one-gpu", 512), None);
    }

    /// A long-prompt block stands only beside the short block it was raced against; a zero is none.
    #[test]
    fn a_long_block_stands_beside_its_short_block() {
        let v = json!({
            "two-npu": {"block_long": {"value": 512, "from": 2048, "block": 128}},
            "two-cpu": {"block_long": {"value": 0, "from": 0, "block": 128}},
        });
        assert_eq!(long_block_in(&v, "two-npu", 128), Some((512, 2048)));
        assert_eq!(long_block_in(&v, "two-npu", 256), None);
        assert_eq!(long_block_in(&v, "two-cpu", 128), None);
        assert_eq!(long_block_in(&v, "one-cpu", 128), None);
    }
}
