//! split.rs - the Snapdragon NPU for chosen products of a model that the CPU runs. The weights are uploaded once; then
//! each block's products, and optionally a gated feed-forward, run as one ggml graph on GenieX's HTP backend
//! ([`super::ggml`]). The graph is started while the CPU carries on, and its outputs are written when the caller asks
//! for them. This is the device layer only: it holds no model state.
//!
//! Settings: TORC_NPU (> 0 turns it on), TORC_NPU_DIR (where GenieX's ggml is), TORC_NPU_MIN_N (the fewest tokens a
//! block needs, 32), TORC_NPU_Q8 (Q4_0 weights given to the NPU as Q8_0) and TORC_NPU_VERBOSE.
//!
//! The NPU's products are not bit-identical to the CPU's (f32 activations, and the HTP's own sums), so a tier built on
//! it is checked against the CPU path by tolerance, never by bytes.

use super::ggml::{self, Alloc, Buffer, Ctx, Ggml, T};
use std::sync::mpsc;

/// Types a newer Hexagon runtime takes as they are (llama.cpp's backend at 56354d, GenieX v0.13.0): Q4_1, Q5_0, Q5_1,
/// Q2_K..Q5_K, IQ2_XXS, IQ4_NL, BF16, MXFP4. The caller only hands them over with TORC_NPU_NATIVE=1
/// (model/tiers/npu.rs); an older runtime refuses them at the upload and they stay on the CPU.
pub const NATIVE_EXT: [i32; 11] = [3, 6, 7, 10, 11, 12, 13, 16, 20, 30, 39];
use std::time::Instant;

/// One product of a group: weight id w, with the output rows written at y[t * y_stride ..] for token t (a y_stride of 0
/// means rows).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NpuMm {
    pub w: i32,
    pub y: *mut f32,
    pub y_stride: usize,
}

/// A group: n f32 input rows of cols at x, its products mm, and optionally a gated feed-forward (gate, up and down ids)
/// writing into ffn_y ([n][rows of down]; null for none).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NpuGroup {
    pub x: *const f32,
    pub cols: usize,
    pub n: usize,
    pub mm: *const NpuMm,
    pub n_mm: usize,
    pub ffn: [i32; 3],
    pub ffn_y: *mut f32,
}

#[cfg(windows)]
#[allow(non_snake_case)]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut std::ffi::c_void;
    fn SetThreadPriority(h: *mut std::ffi::c_void, priority: i32) -> i32;
}
#[cfg(windows)]
const THREAD_PRIORITY_HIGHEST: i32 = 2;

/// A parallel for over the caller's pool (set_par): item i of n, each on one of the pool's threads.
pub type ParFor = fn(usize, &(dyn Fn(usize) + Sync));

/// The bytes a piece of a parallel copy moves (set_par), and the fewest bytes a graph's copies need to be split at all.
const PIECE: usize = 256 << 10;
const PAR_MIN: usize = 1 << 20;

/// The nodes a graph may hold (per group: an input, its products, and four for a feed-forward).
const GRAPH: usize = 400;

/// Whether TORC_NPU asks for the NPU (> 0).
pub fn configure() -> bool {
    crate::switches::num::<i32>("TORC_NPU").unwrap_or(0) > 0
}

fn env_on(name: &str) -> bool {
    crate::switches::num::<i64>(name).unwrap_or(0) > 0
}

/// A weight matrix as recorded, and then as uploaded.
struct Weight {
    ty: i32,
    /// a Q4_0 matrix given to the NPU as Q8_0 (TORC_NPU_Q8)
    from_q4: bool,
    src: *const u8,
    rows: usize,
    cols: usize,
    t: T,
    ok: bool,
}

/// An output of the graph in flight, and where it goes.
struct Out {
    t: T,
    y: *mut f32,
    rows: usize,
    n: usize,
    stride: usize,
}

/// The backend pointer and its synchronize function, for the helper thread.
struct Syncer(ggml::Backend, unsafe extern "C-unwind" fn(ggml::Backend));
// SAFETY: ggml_backend_synchronize may be called from a thread other than the one that queued the graph; only this
// helper calls it while a graph is in flight, and the caller waits for it before doing anything else
unsafe impl Send for Syncer {}

pub struct Npu {
    g: Ggml,
    min_tokens: usize,
    q8: bool,
    verbose: bool,
    w: Vec<Weight>,
    /// the weights' contexts and buffers: one of each unless TORC_NPU_BUF_MB caps a buffer's size (see upload)
    wctx: Vec<Ctx>,
    wbuf: Vec<Buffer>,
    galloc: Alloc,
    /// the graph in flight: its context and outputs
    gctx: Ctx,
    out: Vec<Out>,
    busy: bool,
    stage: Vec<f32>,
    /// the feed-forward's activation: GEGLU (gemma4) once set_geglu has found that the backend takes it, else SwiGLU
    geglu: bool,
    /// Inkling's SITU instead (set_situ): beta x tanh(g / beta) x sigmoid(g) x lb x tanh(u / lb) (u alone when lb = 0)
    situ: Option<(f32, f32)>,
    /// the helper that flushes a started graph to the DSP and waits for it, so the caller's thread is free in the
    /// meantime
    go: Option<mpsc::Sender<()>>,
    /// the helper's answer for each graph: Err with ggml's message when the wait threw (a buffer the driver would
    /// not map, say)
    done: mpsc::Receiver<Result<(), String>>,
    helper: Option<std::thread::JoinHandle<()>>,
    /// set once a call into ggml has thrown: the session is not trusted after that, so begin and mix_open refuse
    /// and the engine does the work on the CPU (Linux, where the guard catches the exception; see ggml::guarded)
    broken: Option<String>,
    /// bytes of weights uploaded, and (a test of the fallback on a machine whose driver maps it all) a size past
    /// which a graph is treated as a refused map: TORC_NPU_TEST_MAP_MB
    uploaded: usize,
    test_map: Option<usize>,
    wait_s: f64,
    graphs: u64,
    /// seconds spent copying inputs in (begin) and outputs out (finish), and building graphs (TORC_NPU_VERBOSE prints)
    copy_in_s: f64,
    copy_out_s: f64,
    build_s: f64,
    /// the caller's pool, for the copies in and out of a big graph (set_par); None copies on the calling thread
    par: Option<ParFor>,
    /// a mixer graph opened and not yet closed (mix_open): its graph, to compute
    mix_gf: ggml::Graph,
    /// whether the backend takes the mixer graph's ops (asked once)
    mix_ok: Option<bool>,
}

/// A mixer graph's tensors at their host addresses (mix_open): the input the caller fills (n x cols), and the outputs
/// to read in place once mix_compute has returned true: g (n x cols) and, with an inject, inj (n x its rows; else
/// null). Valid until mix_close.
#[derive(Clone, Copy)]
pub struct MixIo {
    pub x: *mut f32,
    pub g: *const f32,
    pub inj: *const f32,
}

// SAFETY: one engine owns it and drives it from one thread (load, begin, finish: model/src/tiers/npu.rs), and &mut self
// gives exclusion. The raw pointers are the caller's buffers, valid by the contracts of begin and weight.
unsafe impl Send for Npu {}

impl Npu {
    /// Ok(None) when TORC_NPU is not set above 0; Err (with the reason) when it was asked for but cannot be used.
    pub fn create() -> Result<Option<Npu>, String> {
        if !configure() {
            return Ok(None);
        }
        let g = Ggml::open()?;
        let min_tokens = crate::switches::num("TORC_NPU_MIN_N").filter(|&n: &usize| n > 0).unwrap_or(32);
        // SAFETY: plain calls on the open session
        let galloc = unsafe { (g.f.ggml_gallocr_new)(g.buft) };
        if galloc.is_null() {
            return Err("NPU setup failed".into());
        }
        let (go, go_rx) = mpsc::channel::<()>();
        let (done_tx, done) = mpsc::channel::<Result<(), String>>();
        let s = Syncer(g.be, g.f.ggml_backend_synchronize);
        let helper = std::thread::Builder::new()
            .name("torc-npu".into())
            .spawn(move || {
                let s = s;
                // above the compute pool's threads: those are pinned one per core and spin for a while after each job,
                // so a flush waiting for one of their cores at equal priority waits for a time slice to end
                // (TORC_NPU_HELPER_PRIO=1; opt-in, Windows only so far)
                #[cfg(windows)]
                if crate::switches::on("TORC_NPU_HELPER_PRIO") {
                    // SAFETY: plain Win32 calls on this thread
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
                }
                while go_rx.recv().is_ok() {
                    // SAFETY: a graph was started on this backend, and nothing else touches it until it is done.
                    // Guarded: the driver maps a weight buffer the first time a graph uses it, and a refused map
                    // throws here, on this thread
                    let r = ggml::guarded(|| unsafe { (s.1)(s.0) });
                    if done_tx.send(r).is_err() {
                        break;
                    }
                }
            })
            .map_err(|_| "no NPU helper thread".to_string())?;
        Ok(Some(Npu {
            g,
            min_tokens,
            q8: env_on("TORC_NPU_Q8"),
            verbose: env_on("TORC_NPU_VERBOSE"),
            w: Vec::new(),
            wctx: Vec::new(),
            wbuf: Vec::new(),
            galloc,
            gctx: std::ptr::null_mut(),
            out: Vec::new(),
            busy: false,
            stage: Vec::new(),
            geglu: false,
            situ: None,
            go: Some(go),
            done,
            helper: Some(helper),
            broken: None,
            uploaded: 0,
            test_map: crate::switches::num::<usize>("TORC_NPU_TEST_MAP_MB").map(|mb| mb << 20),
            wait_s: 0.0,
            graphs: 0,
            copy_in_s: 0.0,
            copy_out_s: 0.0,
            build_s: 0.0,
            par: None,
            mix_gf: std::ptr::null_mut(),
            mix_ok: None,
        }))
    }

    /// Splits a big graph's input and output copies over the caller's pool: each tensor's bytes in pieces of 256 KiB,
    /// each piece one ggml_backend_tensor_set / _get at its offset (a plain copy for the graph's own tensors), so the
    /// bytes land as one call would put them. The caller must only use the NPU from the thread that runs the pool, and
    /// never from inside one of its jobs.
    pub fn set_par(&mut self, p: ParFor) {
        self.par = Some(p);
    }

    /// The fewest tokens a block needs to use the NPU (TORC_NPU_MIN_N, 32).
    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    /// Records a weight (ggml type 0 F32, 1 F16, 2 Q4_0, 8 Q8_0 or 14 Q6_K, or one of NATIVE_EXT; rows = outputs) and
    /// returns its id, or None. Whether the runtime really takes a type is asked at the upload (supports).
    ///
    /// # Safety
    /// w must hold the matrix and stay valid and unchanged until [`Npu::upload`] returns.
    pub unsafe fn weight(&mut self, ty: u32, w: *const u8, rows: usize, cols: usize) -> Option<i32> {
        let ty = ty as i32;
        if !self.wctx.is_empty()
            || w.is_null()
            || ![ggml::F32, ggml::F16, ggml::Q4_0, ggml::Q8_0, ggml::Q6_K].contains(&ty) && !NATIVE_EXT.contains(&ty)
        {
            return None;
        }
        // TORC_NPU_Q8: Q4_0 goes in as Q8_0 with the same numbers (a Q4_0 weight is d (q - 8) with q in 0..15, and Q8_0
        // holds d and q - 8 exactly)
        let from_q4 = ty == ggml::Q4_0 && self.q8 && cols.is_multiple_of(32);
        self.w.push(Weight {
            ty: if from_q4 { ggml::Q8_0 } else { ty },
            from_q4,
            src: w,
            rows,
            cols,
            t: std::ptr::null_mut(),
            ok: false,
        });
        Some(self.w.len() as i32 - 1)
    }

    /// Whether the runtime takes a product whose weight is held in ggml type `ty`, asked on metadata tensors before
    /// anything is uploaded (the tier asks for each of NATIVE_EXT's types, to send a weight as it is instead of as a
    /// Q8_0 copy only where the runtime really takes it).
    pub fn takes(&self, ty: i32) -> bool {
        let f = &self.g.f;
        let c = self.g.meta_ctx(4, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here; 256 columns are whole blocks of every quantised type
        unsafe {
            let w = (f.ggml_new_tensor_2d)(c, ty, 256, 32);
            let x = (f.ggml_new_tensor_2d)(c, ggml::F32, 256, 32);
            let ok = !w.is_null() && !x.is_null() && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_mul_mat)(c, w, x));
            (f.ggml_free)(c);
            ok
        }
    }

    /// Whether the backend takes a product of weight i by n vectors.
    fn supports(&self, i: usize, n: usize) -> bool {
        let f = &self.g.f;
        let c = self.g.meta_ctx(4, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here, and the uploaded weight's tensor
        unsafe {
            let x = (f.ggml_new_tensor_2d)(c, ggml::F32, self.w[i].cols as i64, n as i64);
            let y = (f.ggml_mul_mat)(c, self.w[i].t, x);
            let ok = (f.ggml_backend_supports_op)(self.g.be, y);
            (f.ggml_free)(c);
            ok
        }
    }

    /// Uploads every recorded weight, once, and returns (bytes, seconds).
    #[allow(clippy::result_unit_err)]
    pub fn upload(&mut self) -> Result<(usize, f64), ()> {
        let t0 = Instant::now();
        if self.w.is_empty() || !self.wctx.is_empty() {
            return Err(());
        }
        let f = &self.g.f;
        // TORC_NPU_BUF_MB: the largest weight buffer, in MiB (0: one buffer for all). The Linux fastrpc driver refuses
        // to map one buffer of a whole model's dense products (~900 MiB on a 35B), so there the default is 256.
        let cap_mb = crate::switches::num::<usize>("TORC_NPU_BUF_MB").unwrap_or(if cfg!(windows) { 0 } else { 256 });
        let cap = if cap_mb == 0 { usize::MAX } else { cap_mb << 20 };
        // consecutive weights, in pieces of at most cap bytes (a weight larger than cap gets a piece of its own)
        let mut pieces: Vec<std::ops::Range<usize>> = Vec::new();
        let (mut start, mut sum) = (0, 0usize);
        for (i, w) in self.w.iter().enumerate() {
            // SAFETY: a plain call
            let nb = unsafe { (f.ggml_row_size)(w.ty, w.cols as i64) } * w.rows;
            if i > start && sum + nb > cap {
                pieces.push(start..i);
                (start, sum) = (i, 0);
            }
            sum += nb;
        }
        pieces.push(start..self.w.len());
        // TORC_NPU_MAX_MB: the most weight bytes to put on the NPU at all, in MiB (0, the default: no limit). The
        // weights go up in the order they were recorded (the dense products, then the hot experts), and the pieces
        // past the limit are left out: their weights stay on the CPU. For a driver that maps every buffer inside a
        // small address window (the Linux fastrpc driver's is 32 bits on some chips), where one buffer too many
        // fails and takes the session with it.
        let max_mb = crate::switches::num::<usize>("TORC_NPU_MAX_MB").unwrap_or(0);
        if max_mb > 0 {
            let mut used = 0usize;
            let mut keep = 0;
            for r in &pieces {
                let nb: usize = self.w[r.clone()]
                    .iter()
                    // SAFETY: a plain call
                    .map(|w| unsafe { (f.ggml_row_size)(w.ty, w.cols as i64) } * w.rows)
                    .sum();
                if keep > 0 && used + nb > max_mb << 20 {
                    break;
                }
                used += nb;
                keep += 1;
            }
            if keep < pieces.len() {
                let left = self.w.len() - pieces[keep].start;
                eprintln!("npu: TORC_NPU_MAX_MB={max_mb}: {left} of {} weights stay on the CPU", self.w.len());
                pieces.truncate(keep);
            }
        }
        for r in pieces {
            let ctx = self.g.meta_ctx(r.len() + 1, false);
            if ctx.is_null() {
                return Err(());
            }
            self.wctx.push(ctx);
            // SAFETY: tensors of this context; the sources hold their matrices (by weight's contract)
            unsafe {
                for w in &mut self.w[r] {
                    w.t = (f.ggml_new_tensor_2d)(ctx, w.ty, w.cols as i64, w.rows as i64);
                }
                // an exception here (a buffer the driver will not map) means no NPU, not the end of the run
                let buft = self.g.buft;
                let buf = ggml::guarded(|| (f.ggml_backend_alloc_ctx_tensors_from_buft)(ctx, buft))
                    .map_err(|e| eprintln!("npu: weight buffer refused: {e}"))?;
                if buf.is_null() {
                    return Err(());
                }
                self.wbuf.push(buf);
                // before the copies, because the HTP repacks weights as they go in
                (f.ggml_backend_buffer_set_usage)(buf, ggml::USAGE_WEIGHTS);
            }
        }
        if self.verbose && self.wbuf.len() > 1 {
            eprintln!("npu: weights in {} buffers of at most {cap_mb} MiB", self.wbuf.len());
        }
        let mut bytes = 0;
        for i in 0..self.w.len() {
            // left out by TORC_NPU_MAX_MB: no tensor, so not on the NPU
            if self.w[i].t.is_null() {
                self.w[i].ok = false;
                continue;
            }
            let ok = [64, 256, 512].iter().all(|&n| self.supports(i, n));
            self.w[i].ok = ok;
            let w = &self.w[i];
            if !ok {
                if self.verbose {
                    eprintln!("npu: weight {i} (type {}, {}x{}) not supported, stays on the CPU", w.ty, w.rows, w.cols);
                }
                continue;
            }
            // SAFETY: the tensor is in the weights' buffer, and src holds nbytes of its type (or the Q4_0 it comes
            // from)
            unsafe {
                let nb = (f.ggml_nbytes)(w.t);
                if w.from_q4 {
                    let blocks = w.rows * (w.cols / 32);
                    let q = std::slice::from_raw_parts(w.src, blocks * 18);
                    let mut tmp = vec![0u8; blocks * 34];
                    for (o, i) in tmp.chunks_exact_mut(34).zip(q.chunks_exact(18)) {
                        o[..2].copy_from_slice(&i[..2]);
                        for k in 0..16 {
                            o[2 + k] = ((i[2 + k] & 15) as i8 - 8) as u8;
                            o[18 + k] = ((i[2 + k] >> 4) as i8 - 8) as u8;
                        }
                    }
                    let src = tmp.as_ptr().cast();
                    ggml::guarded(|| (f.ggml_backend_tensor_set)(w.t, src, 0, nb))
                        .map_err(|e| eprintln!("npu: weight upload: {e}"))?;
                } else {
                    ggml::guarded(|| (f.ggml_backend_tensor_set)(w.t, w.src.cast(), 0, nb))
                        .map_err(|e| eprintln!("npu: weight upload: {e}"))?;
                }
                bytes += nb;
            }
        }
        self.uploaded = bytes;
        Ok((bytes, t0.elapsed().as_secs_f64()))
    }

    /// Whether weight id made it onto the NPU (the backend supports its type and shape).
    pub fn ok(&self, id: i32) -> bool {
        id >= 0 && (id as usize) < self.w.len() && self.w[id as usize].ok
    }

    /// The feed-forward groups' activation: GEGLU (gemma4) when on, SwiGLU when off. Returns false when the backend
    /// does not take GEGLU, and SwiGLU stays.
    pub fn set_geglu(&mut self, on: bool) -> bool {
        if !on {
            self.geglu = false;
            return true;
        }
        let f = &self.g.f;
        let c = self.g.meta_ctx(4, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here
        let ok = unsafe {
            let a = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let b = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let ok = (f.ggml_backend_supports_op)(self.g.be, (f.ggml_geglu_split)(c, a, b));
            (f.ggml_free)(c);
            ok
        };
        self.geglu = ok;
        ok
    }

    /// The feed-forward groups' activation as Inkling's SITU with these constants. Returns false, leaving the
    /// activation as it was, when the backend does not take tanh or mul.
    pub fn set_situ(&mut self, beta: f32, lb: f32) -> bool {
        let f = &self.g.f;
        // room for the five objects below (a context too small for them aborts in ggml)
        let c = self.g.meta_ctx(8, false);
        if c.is_null() {
            return false;
        }
        // SAFETY: a metadata context made here
        let ok = unsafe {
            let a = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let b = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
            let ok = (f.ggml_backend_supports_op)(self.g.be, (f.ggml_tanh)(c, a))
                && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_mul)(c, a, b))
                && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_add)(c, a, b));
            (f.ggml_free)(c);
            ok
        };
        if ok {
            self.situ = Some((beta, lb));
        }
        ok
    }

    /// Starts the groups as one graph, so the NPU works while the caller does; [`Npu::finish`] waits and writes the
    /// outputs. Returns false, with nothing started, when the graph cannot be made (the caller then computes on the
    /// CPU).
    ///
    /// # Safety
    /// The inputs may be freed after this returns, but every output pointer must stay valid, and untouched by anything
    /// else, until finish returns.
    pub unsafe fn begin(&mut self, g: &[NpuGroup]) -> bool {
        if self.busy || g.is_empty() || self.broken.is_some() {
            return false;
        }
        let ffn_nodes = if self.situ.is_some() { 14 } else { 4 };
        let nodes: usize = g.iter().map(|x| 1 + x.n_mm + if x.ffn_y.is_null() { 0 } else { ffn_nodes }).sum();
        if nodes > GRAPH {
            return false;
        }
        // SAFETY: the caller's groups (by this function's contract)
        let mms = |x: &NpuGroup| unsafe { std::slice::from_raw_parts(x.mm, x.n_mm) };
        for x in g {
            if mms(x).iter().any(|m| !self.ok(m.w)) || !x.ffn_y.is_null() && x.ffn.iter().any(|&id| !self.ok(id)) {
                return false;
            }
        }
        let f = &self.g.f;
        let tb = Instant::now();
        let c = self.g.meta_ctx(GRAPH, true);
        if c.is_null() {
            return false;
        }
        self.out.clear();
        let mut xs = Vec::with_capacity(g.len());
        // SAFETY: tensors of this context over the uploaded weights; the inputs hold n x cols floats
        unsafe {
            let gf = (f.ggml_new_graph_custom)(c, GRAPH, false);
            for x in g {
                let xt = (f.ggml_new_tensor_2d)(c, ggml::F32, x.cols as i64, x.n as i64);
                (f.ggml_set_input)(xt);
                xs.push(xt);
                for m in mms(x) {
                    let w = &self.w[m.w as usize];
                    let y = (f.ggml_mul_mat)(c, w.t, xt);
                    (f.ggml_set_output)(y);
                    (f.ggml_build_forward_expand)(gf, y);
                    self.out.push(Out {
                        t: y,
                        y: m.y,
                        rows: w.rows,
                        n: x.n,
                        stride: if m.y_stride == 0 { w.rows } else { m.y_stride },
                    });
                }
                if !x.ffn_y.is_null() {
                    let gate = (f.ggml_mul_mat)(c, self.w[x.ffn[0] as usize].t, xt);
                    let up = (f.ggml_mul_mat)(c, self.w[x.ffn[1] as usize].t, xt);
                    let h = if let Some((beta, lb)) = self.situ {
                        // SITU from tanh alone: sigmoid(g) = (1 + tanh(g / 2)) / 2, so with A = tanh(g / beta) x
                        // tanh(u / lb) the activation is (beta lb / 2) (A + A tanh(g / 2)) (lb = 0: u in place of lb
                        // tanh(u / lb), and beta / 2 outside)
                        let tg = (f.ggml_tanh)(c, (f.ggml_scale)(c, gate, 1.0 / beta));
                        let tu = if lb > 0.0 { (f.ggml_tanh)(c, (f.ggml_scale)(c, up, 1.0 / lb)) } else { up };
                        let a = (f.ggml_mul)(c, tg, tu);
                        let s = (f.ggml_tanh)(c, (f.ggml_scale)(c, gate, 0.5));
                        let both = (f.ggml_add)(c, a, (f.ggml_mul)(c, a, s));
                        (f.ggml_scale)(c, both, 0.5 * beta * if lb > 0.0 { lb } else { 1.0 })
                    } else if self.geglu {
                        (f.ggml_geglu_split)(c, gate, up)
                    } else {
                        (f.ggml_swiglu_split)(c, gate, up)
                    };
                    let d = &self.w[x.ffn[2] as usize];
                    let y = (f.ggml_mul_mat)(c, d.t, h);
                    (f.ggml_set_output)(y);
                    (f.ggml_build_forward_expand)(gf, y);
                    self.out.push(Out { t: y, y: x.ffn_y, rows: d.rows, n: x.n, stride: d.rows });
                }
            }
            let galloc = self.galloc;
            match ggml::guarded(|| (f.ggml_gallocr_alloc_graph)(galloc, gf)) {
                Ok(true) => {}
                Ok(false) => {
                    (f.ggml_free)(c);
                    return false;
                }
                Err(e) => {
                    (f.ggml_free)(c);
                    self.fail(e);
                    return false;
                }
            }
            let tc = Instant::now();
            self.build_s += (tc - tb).as_secs_f64();
            // (tensor, source, bytes); with the pool (set_par) and ggml_get_data, the graph's own tensors (gallocr's,
            // never tiled weights) are written straight at their host addresses in pieces over the pool: what
            // ggml_backend_tensor_set does for them is one memcpy, but it is not safe to call from several threads
            // (heap corruption on GenieX 0.13)
            let jobs: Vec<(usize, usize, usize)> =
                g.iter().zip(&xs).map(|(x, &xt)| (xt as usize, x.x as usize, (f.ggml_nbytes)(xt))).collect();
            let total: usize = jobs.iter().map(|j| j.2).sum();
            match (self.par.filter(|_| total >= PAR_MIN), self.g.get_data) {
                (Some(par), Some(gd)) => {
                    let pieces: Vec<(usize, usize, usize)> = pieces_of(&jobs)
                        .into_iter()
                        .map(|(t, src, off, len)| (gd(t as T) as usize + off, src + off, len))
                        .collect();
                    // SAFETY: each piece is a distinct byte range of a tensor of this graph (allocated above), from
                    // the caller's input
                    par(pieces.len(), &|i| {
                        let (dst, src, len) = pieces[i];
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
                    });
                }
                _ => {
                    let set = ggml::guarded(|| {
                        for &(t, src, len) in &jobs {
                            (f.ggml_backend_tensor_set)(t as T, src as *const std::ffi::c_void, 0, len);
                        }
                    });
                    if let Err(e) = set {
                        (f.ggml_free)(c);
                        self.fail(e);
                        return false;
                    }
                }
            }
            self.copy_in_s += tc.elapsed().as_secs_f64();
            // guarded: a weight buffer is mapped to the DSP when a graph first uses it, and a refused map throws
            let be = self.g.be;
            match ggml::guarded(|| (f.ggml_backend_graph_compute_async)(be, gf)) {
                Ok(0) => {}
                r => {
                    let _ = ggml::guarded(|| (f.ggml_backend_synchronize)(be));
                    (f.ggml_free)(c);
                    if let Err(e) = r {
                        self.fail(e);
                    }
                    return false;
                }
            }
        }
        self.gctx = c;
        self.busy = true;
        self.graphs += 1;
        // the backend only queues the graph; the helper flushes it to the DSP and waits
        self.go.as_ref().is_some_and(|go| go.send(()).is_ok())
    }

    /// Waits for the graph begin started and writes its outputs. Returns false when nothing was started (or a copy
    /// failed).
    pub fn finish(&mut self) -> bool {
        if !self.busy {
            return false;
        }
        if !self.mix_gf.is_null() {
            // a mixer graph left open is not begin's: nothing is in flight to wait for
            self.mix_close();
            return false;
        }
        let t0 = Instant::now();
        let over = self.test_map.is_some_and(|cap| self.uploaded > cap);
        let synced = match self.done.recv() {
            Ok(Ok(())) if over => {
                self.fail("buffer mapping refused (the TORC_NPU_TEST_MAP_MB test)".into());
                false
            }
            Ok(Ok(())) => true,
            Ok(Err(e)) => {
                self.fail(e);
                false
            }
            Err(_) => false,
        };
        self.wait_s += t0.elapsed().as_secs_f64();
        if !synced {
            // nothing to read: the graph did not run (its outputs are not written, so the caller must not read them)
            // SAFETY: the graph's context, no longer in flight
            unsafe { (self.g.f.ggml_free)(self.gctx) };
            self.gctx = std::ptr::null_mut();
            self.busy = false;
            return false;
        }
        let tc = Instant::now();
        let f = &self.g.f;
        let mut got = Ok(());
        let total: usize = self.out.iter().map(|o| o.rows * o.n * 4).sum();
        if let (Some(par), Some(gd)) = (self.par.filter(|_| total >= PAR_MIN), self.g.get_data) {
            // pieces of whole token rows, read straight from the outputs' host addresses (see begin) into y
            let mut pieces: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
            for o in &self.out {
                // SAFETY: an output tensor of the graph, allocated
                let src = unsafe { gd(o.t) } as usize;
                let per = (PIECE / (o.rows * 4)).max(1);
                let mut v = 0;
                while v < o.n {
                    let k = per.min(o.n - v);
                    pieces.push((src, o.y as usize, o.rows, o.stride, v, k));
                    v += k;
                }
            }
            // SAFETY: the graph is computed (the helper synchronised); each piece writes its own token rows of y, which
            // holds n rows at stride (begin's contract)
            par(pieces.len(), &|i| unsafe {
                let (src, y, rows, stride, v0, k) = pieces[i];
                let (src, y) = (src as *const f32, y as *mut f32);
                if stride == rows {
                    std::ptr::copy_nonoverlapping(src.add(v0 * rows), y.add(v0 * rows), k * rows);
                } else {
                    for v in v0..v0 + k {
                        std::ptr::copy_nonoverlapping(src.add(v * rows), y.add(v * stride), rows);
                    }
                }
            });
        } else {
            let (out, stage) = (&self.out, &mut self.stage);
            got = ggml::guarded(|| {
                for o in out {
                    // SAFETY: the outputs are the graph's, and computed (the helper synchronised); y holds n rows at
                    // stride (by begin's contract)
                    unsafe {
                        if o.stride == o.rows {
                            (f.ggml_backend_tensor_get)(o.t, o.y.cast(), 0, o.rows * o.n * 4);
                            continue;
                        }
                        let need = o.rows * o.n;
                        if stage.len() < need {
                            stage.resize(need, 0.0);
                        }
                        (f.ggml_backend_tensor_get)(o.t, stage.as_mut_ptr().cast(), 0, need * 4);
                        for v in 0..o.n {
                            std::ptr::copy_nonoverlapping(
                                stage.as_ptr().add(v * o.rows),
                                o.y.add(v * o.stride),
                                o.rows,
                            );
                        }
                    }
                }
            });
        }
        self.copy_out_s += tc.elapsed().as_secs_f64();
        // SAFETY: the graph's context, no longer in flight
        unsafe { (f.ggml_free)(self.gctx) };
        self.gctx = std::ptr::null_mut();
        self.busy = false;
        if let Err(e) = got {
            self.fail(e);
            return false;
        }
        true
    }

    /// Marks the session as not to be used again: a call into ggml threw (msg is its message). Said once.
    fn fail(&mut self, msg: String) {
        if self.broken.is_none() {
            eprintln!("npu: stopped using the NPU (the work already on it fails; later work goes to the CPU): {msg}");
            self.broken = Some(msg);
        }
    }

    /// Why the NPU is no longer used, once a call into ggml has thrown (see fail).
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// A hyper-connection mixer as one graph, with its input and outputs used in place (no copy in or out):
    /// g = up silu(inv down x), with silu from tanh (z (1 + tanh(z / 2)) / 2: the ops the backend takes), and
    /// inj = inject x when inj >= 0. Nothing is computed yet: the caller writes the n x cols input at the returned x,
    /// calls mix_compute, reads g and inj (and x again) in place, then calls mix_close. None, with nothing opened, when
    /// a graph is in flight, the library gives no host addresses, the backend does not take the ops or the graph cannot
    /// be made.
    /// (Product tensors used in place in the NPU's buffer is abliter8's Qwen4Snap35B, IP-549 step 12; MIT.)
    ///
    /// # Safety
    /// The returned pointers are only valid until mix_close, and x must be written before mix_compute.
    pub unsafe fn mix_open(&mut self, down: i32, up: i32, inj: i32, cols: usize, n: usize, inv: f32) -> Option<MixIo> {
        let gd = self.g.get_data?;
        if self.busy || self.broken.is_some() || !self.ok(down) || !self.ok(up) || (inj >= 0 && !self.ok(inj)) {
            return None;
        }
        let f = &self.g.f;
        if self.mix_ok.is_none() {
            let c = self.g.meta_ctx(8, false);
            if c.is_null() {
                return None;
            }
            // SAFETY: a metadata context made here
            let ok = unsafe {
                let a = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
                let b = (f.ggml_new_tensor_2d)(c, ggml::F32, 768, 64);
                let ok = (f.ggml_backend_supports_op)(self.g.be, (f.ggml_tanh)(c, a))
                    && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_mul)(c, a, b))
                    && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_add)(c, a, b))
                    && (f.ggml_backend_supports_op)(self.g.be, (f.ggml_scale)(c, a, 0.5));
                (f.ggml_free)(c);
                ok
            };
            self.mix_ok = Some(ok);
        }
        if self.mix_ok != Some(true) {
            return None;
        }
        let tb = Instant::now();
        let c = self.g.meta_ctx(GRAPH, true);
        if c.is_null() {
            return None;
        }
        // SAFETY: tensors of this context over the uploaded weights
        let io = unsafe {
            let gf = (f.ggml_new_graph_custom)(c, GRAPH, false);
            let xt = (f.ggml_new_tensor_2d)(c, ggml::F32, cols as i64, n as i64);
            (f.ggml_set_input)(xt);
            // an output too, so that the allocator never gives its memory to a later node: the caller reads it back
            (f.ggml_set_output)(xt);
            let z = (f.ggml_scale)(c, (f.ggml_mul_mat)(c, self.w[down as usize].t, xt), inv);
            let t = (f.ggml_tanh)(c, (f.ggml_scale)(c, z, 0.5));
            let act = (f.ggml_scale)(c, (f.ggml_add)(c, z, (f.ggml_mul)(c, z, t)), 0.5);
            let g = (f.ggml_mul_mat)(c, self.w[up as usize].t, act);
            (f.ggml_set_output)(g);
            (f.ggml_build_forward_expand)(gf, g);
            let ij = if inj >= 0 {
                let ij = (f.ggml_mul_mat)(c, self.w[inj as usize].t, xt);
                (f.ggml_set_output)(ij);
                (f.ggml_build_forward_expand)(gf, ij);
                ij
            } else {
                std::ptr::null_mut()
            };
            let galloc = self.galloc;
            match ggml::guarded(|| (f.ggml_gallocr_alloc_graph)(galloc, gf)) {
                Ok(true) => {}
                Ok(false) => {
                    (f.ggml_free)(c);
                    return None;
                }
                Err(e) => {
                    (f.ggml_free)(c);
                    self.fail(e);
                    return None;
                }
            }
            let at = |t: T| if t.is_null() { std::ptr::null_mut() } else { gd(t) as *mut f32 };
            let io = MixIo { x: at(xt), g: at(g), inj: at(ij) };
            if io.x.is_null() || io.g.is_null() || (inj >= 0 && io.inj.is_null()) {
                (f.ggml_free)(c);
                return None;
            }
            self.mix_gf = gf;
            io
        };
        self.build_s += tb.elapsed().as_secs_f64();
        self.gctx = c;
        self.busy = true;
        Some(io)
    }

    /// Computes the mixer graph mix_open made and waits for it. False when it could not be run (its outputs are then
    /// not to be read; the input is as the caller wrote it).
    pub fn mix_compute(&mut self) -> bool {
        if !self.busy || self.mix_gf.is_null() {
            return false;
        }
        let (f, be, gf) = (&self.g.f, self.g.be, self.mix_gf);
        // SAFETY: the graph of mix_open, allocated, its input written by the caller (guarded as in begin)
        match ggml::guarded(|| unsafe { (f.ggml_backend_graph_compute_async)(be, gf) }) {
            Ok(0) => {}
            r => {
                // SAFETY: the same backend
                let _ = ggml::guarded(|| unsafe { (f.ggml_backend_synchronize)(be) });
                if let Err(e) = r {
                    self.fail(e);
                }
                return false;
            }
        }
        self.graphs += 1;
        let t0 = Instant::now();
        let sent = self.go.as_ref().is_some_and(|go| go.send(()).is_ok());
        let ok = match sent.then(|| self.done.recv()) {
            Some(Ok(Ok(()))) => true,
            Some(Ok(Err(e))) => {
                self.fail(e);
                false
            }
            _ => false,
        };
        self.wait_s += t0.elapsed().as_secs_f64();
        ok
    }

    /// Ends the mixer graph: its tensors' addresses are no longer valid.
    pub fn mix_close(&mut self) {
        if self.busy && !self.mix_gf.is_null() {
            // SAFETY: the graph's context, not in flight (mix_compute waited)
            unsafe { (self.g.f.ggml_free)(self.gctx) };
            self.gctx = std::ptr::null_mut();
            self.mix_gf = std::ptr::null_mut();
            self.busy = false;
        }
    }

    /// Runs the groups and waits for them.
    ///
    /// # Safety
    /// Every pointer in the groups must be valid for its use (inputs read, outputs written) until this returns.
    pub unsafe fn run(&mut self, g: &[NpuGroup]) -> bool {
        // SAFETY: within this function's contract (its # Safety section above)
        let started = unsafe { self.begin(g) };
        started && self.finish()
    }

    /// (seconds waited for the NPU, graphs run).
    pub fn stats(&self) -> (f64, u64) {
        (self.wait_s, self.graphs)
    }

    /// (seconds building graphs, copying inputs in, copying outputs out).
    pub fn copy_stats(&self) -> (f64, f64, f64) {
        (self.build_s, self.copy_in_s, self.copy_out_s)
    }
}

/// A graph's input copies as pieces of at most PIECE bytes: (tensor, source, offset, bytes).
fn pieces_of(jobs: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize, usize)> {
    let mut v = Vec::new();
    for &(t, src, len) in jobs {
        let mut off = 0;
        while off < len {
            let k = PIECE.min(len - off);
            v.push((t, src, off, k));
            off += k;
        }
    }
    v
}

impl Drop for Npu {
    fn drop(&mut self) {
        if self.busy {
            self.finish();
        }
        if self.verbose {
            eprintln!(
                "npu: {} graphs, {:.3} s waited for; building {:.3} s, inputs in {:.3} s, outputs out {:.3} s",
                self.graphs, self.wait_s, self.build_s, self.copy_in_s, self.copy_out_s
            );
        }
        // the helper ends when its channel closes
        drop(self.go.take());
        if let Some(h) = self.helper.take() {
            let _ = h.join();
        }
        let f = &self.g.f;
        // SAFETY: what this object made, freed once; the session itself goes with self.g. Guarded: after a refused
        // map the driver may throw again while buffers are let go, and that must not end the process either
        let _ = ggml::guarded(|| unsafe {
            (f.ggml_gallocr_free)(self.galloc);
            for &b in &self.wbuf {
                (f.ggml_backend_buffer_free)(b);
            }
            for &c in &self.wctx {
                (f.ggml_free)(c);
            }
        });
    }
}
