//! hc.rs - Qwen3.8 Flash Next (arch qwen4exp): hyper-connections and the n-gram embeddings.
//!
//! The residual is hc (4) streams of d_model. Where other models read the normed residual, each block (the token mixer,
//! then the FFN) reads a mix of the streams: every stream is RMS-normed with its own weights (the squares summed in
//! f64), gated by the sigmoid of a low-rank product of all of them (down to hc_rank, SiLU, then up again), and the
//! gated streams are averaged. The block's output goes back into every stream, scaled by 2 sigmoid(inject . streams /
//! hc). There are no other norms; the head is one more mixer, without the scatter.
//!
//! The bf16 products are summed in f64 as ggml's CPU code does it: each product is exact in f32, the products are
//! summed in f64 in a fixed lane order (on ARM, NEON lanes into float64x2 accumulators), and the result is rounded once
//! to f32.
//!
//! Layer 1 first adds the n-gram embeddings. The token and the one or two before it are hashed into 16 rows of a 28.8
//! GB table (read in place from the mapping, one row each), giving a key per stream and a value. Each stream's normed
//! key meets the stream in a gate (the sigmoid of the signed square root of their scaled dot product); the gated value
//! is added to the stream, along with a causal convolution of its normed form over the positions 3, 6 and 9 back,
//! passed through SiLU.

use crate::hparams::Hparams;
use crate::pool::SyncPtr;
use crate::weights::Weights;
use format::meta::Meta;
use format::{Result, err};
use kernels::{Q8m, QK, ops as kops};

/// The positions the n-gram rings hold: one block (64) more than the convolution reaches back, so a draft that is taken
/// back never overwrites something a later token reads.
pub const NG_RING: usize = 128;
/// The n-gram layer's chunk size, in tokens.
const NG_CHUNK: usize = 64;

/// Rounds to bf16, to nearest even; a NaN stays as it is. The same rounding as ggml's ggml_compute_fp32_to_bf16 (MIT),
/// so the bits match a model rounded there.
pub fn to_bf16(f: f32) -> f32 {
    let u = f.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return f;
    }
    f32::from_bits(u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

fn bf(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

/// bf16 weights times inputs, with each product in f32 and the sum in f64. On ARM: 8 at a time into four float64x2
/// accumulators (element i + k into lane k % 2 of accumulator k / 2), then ((s0 + s1) + (s2 + s3)), lane 0 + lane 1,
/// then the tail in order. Elsewhere: in order.
pub fn dot_bf16_dbl(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_bf16_dbl_n::<1>(w, [x])[0]
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_bf16_dbl_scalar(w, x)
}

/// dot_bf16_dbl for T vectors against one row (ARM NEON: USHLL/USHLL2 to f32, FMUL, FCVTL/FCVTL2, FADD into four
/// float64x2 per vector). Each row is loaded a single time and serves all T vectors, and each vector's sum is exactly
/// dot_bf16_dbl's.
#[cfg(target_arch = "aarch64")]
pub fn dot_bf16_dbl_n<const T: usize>(w: &[u16], x: [&[f32]; T]) -> [f32; T] {
    use core::arch::aarch64::*;
    let n = x[0].len();
    assert!(w.len() >= n && x.iter().all(|v| v.len() == n));
    let mut out = [0.0f32; T];
    // SAFETY: NEON is baseline on aarch64, and the loads stay inside w and the x rows (i + 8 <= n)
    unsafe {
        let z = vdupq_n_f64(0.0);
        let mut s = [[z; 4]; T];
        let mut i = 0;
        while i + 8 <= n {
            let h = vld1q_u16(w.as_ptr().add(i));
            let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
            let w1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(h));
            for t in 0..T {
                let p0 = vmulq_f32(w0, vld1q_f32(x[t].as_ptr().add(i)));
                let p1 = vmulq_f32(w1, vld1q_f32(x[t].as_ptr().add(i + 4)));
                s[t][0] = vaddq_f64(s[t][0], vcvt_f64_f32(vget_low_f32(p0)));
                s[t][1] = vaddq_f64(s[t][1], vcvt_high_f64_f32(p0));
                s[t][2] = vaddq_f64(s[t][2], vcvt_f64_f32(vget_low_f32(p1)));
                s[t][3] = vaddq_f64(s[t][3], vcvt_high_f64_f32(p1));
            }
            i += 8;
        }
        for t in 0..T {
            let mut r = vaddvq_f64(vaddq_f64(vaddq_f64(s[t][0], s[t][1]), vaddq_f64(s[t][2], s[t][3])));
            for k in i..n {
                r += (bf(w[k]) * x[t][k]) as f64;
            }
            out[t] = r as f32;
        }
    }
    out
}

/// The middle part of dot_bf16_dbl_n::<4> over columns i0..i1, from inputs already in f64 (wd is the row's
/// columns widened, xd the four vectors'), with the accumulators carried in `acc` between calls. Both
/// factors are bf16 values, so their product is exact in f32 and in f64, and an f32 product widened and added is the
/// same as one fused f64 multiply-add, on the same lanes in the same order.
#[cfg(target_arch = "aarch64")]
fn dot_bf16_dbl_seg4_f64(wd: &[f64], xd: [&[f64]; 4], acc: &mut [[f64; 8]; 4]) {
    use core::arch::aarch64::*;
    let len = wd.len();
    assert!(len.is_multiple_of(8) && xd.iter().all(|v| v.len() >= len));
    // SAFETY: NEON is baseline on aarch64, and the loads stay inside wd and the xd rows (i + 8 <= len)
    unsafe {
        let mut s = [[vdupq_n_f64(0.0); 4]; 4];
        for t in 0..4 {
            for q in 0..4 {
                s[t][q] = vld1q_f64(acc[t].as_ptr().add(2 * q));
            }
        }
        let mut i = 0;
        while i < len {
            let w: [float64x2_t; 4] = std::array::from_fn(|q| vld1q_f64(wd.as_ptr().add(i + 2 * q)));
            for t in 0..4 {
                for q in 0..4 {
                    s[t][q] = vfmaq_f64(s[t][q], w[q], vld1q_f64(xd[t].as_ptr().add(i + 2 * q)));
                }
            }
            i += 8;
        }
        for t in 0..4 {
            for q in 0..4 {
                vst1q_f64(acc[t].as_mut_ptr().add(2 * q), s[t][q]);
            }
        }
    }
}

/// dot_bf16_dbl_seg4_f64 for two rows by three vectors: six dot products, each with its four accumulators kept as
/// dot_bf16_dbl_n keeps them (the same lanes, added to in column order), so every one has the same bits. A row's
/// columns serve three vectors and a vector's serve two rows, from registers: 20 loads for 24 multiply-adds, against
/// 20 for 16 four vectors to one row. acc[r][t] carries row r and vector t between calls.
#[cfg(target_arch = "aarch64")]
fn dot_bf16_dbl_tile23(wd: [&[f64]; 2], xd: [&[f64]; 3], acc: &mut [[[f64; 8]; 3]; 2]) {
    use core::arch::aarch64::*;
    let len = wd[0].len();
    assert!(len.is_multiple_of(8) && wd[1].len() == len && xd.iter().all(|v| v.len() >= len));
    // SAFETY: NEON is baseline on aarch64, and the loads stay inside the wd and xd rows (i + 8 <= len)
    unsafe {
        let mut s = [[[vdupq_n_f64(0.0); 4]; 3]; 2];
        for r in 0..2 {
            for t in 0..3 {
                for q in 0..4 {
                    s[r][t][q] = vld1q_f64(acc[r][t].as_ptr().add(2 * q));
                }
            }
        }
        let (w0, w1) = (wd[0].as_ptr(), wd[1].as_ptr());
        let (x0, x1, x2) = (xd[0].as_ptr(), xd[1].as_ptr(), xd[2].as_ptr());
        let mut i = 0;
        while i < len {
            for q in 0..4 {
                let o = i + 2 * q;
                let (a, b) = (vld1q_f64(w0.add(o)), vld1q_f64(w1.add(o)));
                let (u, v, w) = (vld1q_f64(x0.add(o)), vld1q_f64(x1.add(o)), vld1q_f64(x2.add(o)));
                s[0][0][q] = vfmaq_f64(s[0][0][q], a, u);
                s[0][1][q] = vfmaq_f64(s[0][1][q], a, v);
                s[0][2][q] = vfmaq_f64(s[0][2][q], a, w);
                s[1][0][q] = vfmaq_f64(s[1][0][q], b, u);
                s[1][1][q] = vfmaq_f64(s[1][1][q], b, v);
                s[1][2][q] = vfmaq_f64(s[1][2][q], b, w);
            }
            i += 8;
        }
        for r in 0..2 {
            for t in 0..3 {
                for q in 0..4 {
                    vst1q_f64(acc[r][t].as_mut_ptr().add(2 * q), s[r][t][q]);
                }
            }
        }
    }
}

/// Whether a block's bf16 mixer products go two rows by three tokens to the step (dot_bf16_dbl_tile23) instead of one
/// row by four tokens: the same sums either way. TORC_HC_TILE23=0 turns it off.
#[cfg(target_arch = "aarch64")]
fn tile23() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_HC_TILE23", "0"));
    *ON
}

/// The end of a cut dot product: ((s0 + s1) + (s2 + s3)), lane 0 + lane 1, then the tail columns in order.
#[cfg(target_arch = "aarch64")]
fn dot_bf16_dbl_fin(acc: &[f64; 8], w: &[u16], x: &[f32], i: usize) -> f32 {
    // lanes: s_q = (acc[2q], acc[2q + 1])
    let l0 = (acc[0] + acc[2]) + (acc[4] + acc[6]);
    let l1 = (acc[1] + acc[3]) + (acc[5] + acc[7]);
    let mut r = l0 + l1;
    for k in i..x.len() {
        r += (bf(w[k]) * x[k]) as f64;
    }
    r as f32
}

#[allow(dead_code)]
fn dot_bf16_dbl_scalar(w: &[u16], x: &[f32]) -> f32 {
    let n = x.len();
    let mut i = 0;
    let mut s = 0.0f64;
    if cfg!(target_arch = "aarch64") {
        let mut a = [0.0f64; 8];
        while i + 8 <= n {
            for k in 0..8 {
                a[k] += (bf(w[i + k]) * x[i + k]) as f64;
            }
            i += 8;
        }
        let l0 = (a[0] + a[2]) + (a[4] + a[6]);
        let l1 = (a[1] + a[3]) + (a[5] + a[7]);
        s = l0 + l1;
    }
    while i < n {
        s += (bf(w[i]) * x[i]) as f64;
        i += 1;
    }
    s as f32
}

/// f32 x f32, with each product in f32 and the sum in f64. On ARM: 4 at a time into two float64x2 accumulators, then
/// (s0 + s1), lane 0 + lane 1, then the tail.
pub fn dot_dbl(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut s = 0.0f64;
    if cfg!(target_arch = "aarch64") {
        let mut acc = [0.0f64; 4];
        while i + 4 <= n {
            for k in 0..4 {
                acc[k] += (a[i + k] * b[i + k]) as f64;
            }
            i += 4;
        }
        s = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    }
    while i < n {
        s += (a[i] * b[i]) as f64;
        i += 1;
    }
    s as f32
}

/// dot_dbl with fp16 weights (the router: bf16 values held exactly in fp16).
pub fn dot_dbl_f16(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_dbl_f16_n::<1>(w, [x])[0]
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_dbl_f16_scalar(w, x)
}

/// dot_dbl_f16 for T vectors against one row (ARM NEON: FCVTL of four fp16, FMUL, FCVTL / FCVTL2 to f64, FADD into two
/// float64x2 per vector). The row is read once, and each sum is exactly dot_dbl_f16's.
#[cfg(target_arch = "aarch64")]
pub fn dot_dbl_f16_n<const T: usize>(w: &[u16], x: [&[f32]; T]) -> [f32; T] {
    use core::arch::aarch64::*;
    let n = x[0].len();
    assert!(w.len() >= n && x.iter().all(|v| v.len() == n));
    let mut out = [0.0f32; T];
    // SAFETY: NEON is baseline on aarch64, and the loads stay inside w and the x rows (i + 4 <= n)
    unsafe {
        let z = vdupq_n_f64(0.0);
        let mut s = [[z; 2]; T];
        let mut i = 0;
        while i + 4 <= n {
            let h = vld1_u16(w.as_ptr().add(i));
            let wf: float32x4_t;
            // FCVTL: four fp16 values (raw bits) widened exactly to f32 (float16x4_t is unstable in core::arch)
            core::arch::asm!("fcvtl {o:v}.4s, {h:v}.4h", o = out(vreg) wf, h = in(vreg) h,
                options(pure, nomem, nostack));
            for t in 0..T {
                let p = vmulq_f32(wf, vld1q_f32(x[t].as_ptr().add(i)));
                s[t][0] = vaddq_f64(s[t][0], vcvt_f64_f32(vget_low_f32(p)));
                s[t][1] = vaddq_f64(s[t][1], vcvt_high_f64_f32(p));
            }
            i += 4;
        }
        for t in 0..T {
            let mut r = vaddvq_f64(vaddq_f64(s[t][0], s[t][1]));
            for k in i..n {
                r += (kernels::f16_to_f32(w[k]) * x[t][k]) as f64;
            }
            out[t] = r as f32;
        }
    }
    out
}

#[allow(dead_code)]
fn dot_dbl_f16_scalar(w: &[u16], x: &[f32]) -> f32 {
    let n = x.len();
    let mut i = 0;
    let mut s = 0.0f64;
    if cfg!(target_arch = "aarch64") {
        let mut acc = [0.0f64; 4];
        while i + 4 <= n {
            for k in 0..4 {
                acc[k] += (kernels::f16_to_f32(w[i + k]) * x[i + k]) as f64;
            }
            i += 4;
        }
        s = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    }
    while i < n {
        s += (kernels::f16_to_f32(w[i]) * x[i]) as f64;
        i += 1;
    }
    s as f32
}

/// RMS norm as ggml computes it: the squares in f32, summed in f64, in order.
pub(crate) fn norm_gg(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v * v) as f64;
    }
    let scale = 1.0f32 / ((ss / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// sigmoid on four floats: 1 / (1 + exp(-x)) with Cephes' expf (x / ln 2 rounded, the remainder in two parts, a
/// degree-5 polynomial), within 3e-7 of the scalar one. For a mixer whose products came from the NPU (hc_mix).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sigmoid4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64
    unsafe {
        let x = vminq_f32(vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-87.0)), vdupq_n_f32(87.0));
        let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        let r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693_359_4), n, -2.121_944_4e-4);
        let mut p = vdupq_n_f32(1.987_569_1e-4);
        for c in [1.398_2e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
            p = vfmaq_f32(vdupq_n_f32(c), p, r);
        }
        let e = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0));
        let pow = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127))));
        vdivq_f32(vdupq_n_f32(1.0), vfmaq_f32(vdupq_n_f32(1.0), e, pow))
    }
}

/// A bf16 matrix: the file's own (by name, read in place), or one made here (the MTP block's Q8_0 mixers, converted).
pub struct Bf16 {
    name: String,
    own: Vec<u16>,
    pub rows: usize,
    pub cols: usize,
}

impl Bf16 {
    /// A d0 x d1 matrix in bf16: BF16 in the file, or Q8_0 (the MTP block's) converted to bf16 at load.
    pub fn load(w: &Weights, name: &str, d0: usize, d1: usize) -> Result<Bf16> {
        let t = w.need(name)?;
        if t.t.dims[0] as usize != d0 || t.t.n_dims < 2 || t.t.dims[1] as usize != d1 {
            return err(format!("tensor {name}: unexpected shape"));
        }
        let own = match t.t.ty {
            30 => {
                if !(t.data.as_ptr() as usize).is_multiple_of(2) {
                    return err(format!("tensor {name}: misaligned"));
                }
                Vec::new()
            }
            // Q8_0 (the MTP block's), and any other quantised type (ggml-org's IQ4_NL file keeps the mixers in IQ4_NL):
            // dequantised, then rounded to bf16
            ty if ty != 0 && kops::block_size(ty).is_some() => {
                let rb = t.row_bytes();
                let mut own = vec![0u16; d0 * d1];
                let mut row = vec![0.0f32; d0];
                for r in 0..d1 {
                    kops::dequantize(ty, &t.data[r * rb..(r + 1) * rb], &mut row);
                    for i in 0..d0 {
                        own[r * d0 + i] = (to_bf16(row[i]).to_bits() >> 16) as u16;
                    }
                }
                own
            }
            // F32 (unsloth's UD-Q4_K_XL keeps the inject matrices in F32): rounded to bf16 like the Q8_0 mixers, since
            // those are the numbers the mixer's bf16 products read either way
            0 => t.f32s()?.iter().map(|&v| (to_bf16(v).to_bits() >> 16) as u16).collect(),
            ty => return err(format!("tensor {name}: type {ty}, BF16, F32 or a quantised type expected")),
        };
        Ok(Bf16 { name: name.to_string(), own, rows: d1, cols: d0 })
    }

    /// The file's tensor this matrix is (or was made from).
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn get<'a>(&'a self, w: &'a Weights) -> &'a [u16] {
        if !self.own.is_empty() {
            return &self.own;
        }
        let d = w.need(&self.name).expect("bf16 tensor").data;
        // SAFETY: checked to be 2-aligned at load, and the mapping lives as long as w
        unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u16, d.len() / 2) }
    }
}

/// A mixer matrix: bf16, or a Q8_0 / IQ4_NL matrix kept as the file stores it and multiplied by kernels::mix (exact
/// weights and roughly 24-bit inputs, which means fewer bytes and arithmetic closer to exact than bf16 x bf16).
/// TORC_MIX=bf16 selects bf16 for every mixer.
pub enum MixW {
    Bf16(Bf16),
    Q { name: String, ty: u32, rows: usize, cols: usize, rb: usize },
}

/// Whether to use the quantised mixers (yes, unless TORC_MIX says bf16).
pub fn mix_native() -> bool {
    static N: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_MIX", "bf16"));
    *N
}

/// TORC_MIX=exact: the quantised mixers in f64 on the unquantised inputs. Slow; it is the reference for the quantised
/// and bf16 products.
pub fn mix_exact() -> bool {
    static E: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| crate::switches::is("TORC_MIX", "exact"));
    *E
}

/// q_mm's reference: f32 inputs (n x cols) and f64 sums, over the pool.
pub fn q_mm_exact(w: &Weights, m: &MixW, x: &[f32], y: &mut [f32], n: usize) {
    let MixW::Q { name, ty, rows, cols, rb } = m else { panic!("q_mm_exact on a bf16 mixer") };
    let (ty, rows, cols, rb) = (*ty, *rows, *cols, *rb);
    let data = w.need(name).expect("mixer tensor").data;
    let yp = SyncPtr::new(y);
    crate::pool::par_for(rows.div_ceil(16), &|ci| {
        for r in ci * 16..((ci + 1) * 16).min(rows) {
            for j in 0..n {
                let v = kernels::mix::dot_exact(ty, &data[r * rb..(r + 1) * rb], &x[j * cols..(j + 1) * cols]);
                // SAFETY: chunk ci owns rows ci * 16.. of every vector's output
                unsafe { *yp.at(j * rows + r) = v as f32 };
            }
        }
    });
}

impl MixW {
    pub fn load(w: &Weights, name: &str, d0: usize, d1: usize) -> Result<MixW> {
        let t = w.need(name)?;
        let ty = t.t.ty;
        #[cfg(target_arch = "aarch64")]
        let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let dotprod = true;
        if mix_native() && dotprod && kernels::mix::block_bytes(ty).is_some() && d0.is_multiple_of(32) {
            if t.t.dims[0] as usize != d0 || t.t.n_dims < 2 || t.t.dims[1] as usize != d1 {
                return err(format!("tensor {name}: unexpected shape"));
            }
            let rb = t.row_bytes();
            if rb != d0 / 32 * kernels::mix::block_bytes(ty).unwrap() {
                return err(format!("tensor {name}: unexpected row bytes"));
            }
            return Ok(MixW::Q { name: name.to_string(), ty, rows: d1, cols: d0, rb });
        }
        Ok(MixW::Bf16(Bf16::load(w, name, d0, d1)?))
    }

    pub fn is_q(&self) -> bool {
        matches!(self, MixW::Q { .. })
    }

    fn bf16(&self) -> &Bf16 {
        match self {
            MixW::Bf16(b) => b,
            MixW::Q { name, .. } => panic!("mixer {name}: quantized, not bf16"),
        }
    }
}

/// Whether a prompt's mixer products hand out their items token group first (the threads running at one time share a
/// group of tokens, whose inputs then stay in cache while the matrix, a few MB, is read from L2 by each), instead of
/// row chunk first (where they share rows, and every row chunk streams all the block's inputs again: tens of MB a
/// chunk). Every item is the same call either way, so the bits are the same. TORC_MIX_TOKEN_MAJOR=0 turns it off.
fn token_major() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_MIX_TOKEN_MAJOR", "0"));
    *ON
}

/// y[j][r] = row r . x[j] for n quantised input vectors (x is n x cols / 32 blocks) against a quantised mixer matrix,
/// with the rows claimed in chunks over the pool.
pub fn q_mm(w: &Weights, m: &MixW, x: &[kernels::mix::BlockX], y: &mut [f32], n: usize) {
    let MixW::Q { name, ty, rows, cols, rb } = m else { panic!("q_mm on a bf16 mixer") };
    q_mm_on(w.need(name).expect("mixer tensor").data, *ty, *rows, *cols, *rb, x, y, n)
}

/// TORC_NPU: y = the quantised mixer m against n f32 rows x on the NPU (crate::npu::apply, by the mapped tensor's
/// address). False, with y untouched, when the NPU does not take this block (the tier off, a block under its minimum,
/// a decode token) or does not hold the matrix: the caller then runs the CPU path as before.
fn npu_mix(w: &Weights, m: &MixW, x: &[f32], y: &mut [f32], n: usize) -> bool {
    let MixW::Q { name, .. } = m else { return false };
    let Ok(t) = w.need(name) else { return false };
    let mut jobs = [(crate::moe::Mat::of(&t), y)];
    crate::npu::apply(&mut jobs, x, n)
}

/// q_mm on the matrix's bytes.
#[allow(clippy::too_many_arguments)]
fn q_mm_on(
    data: &[u8],
    ty: u32,
    rows: usize,
    cols: usize,
    rb: usize,
    x: &[kernels::mix::BlockX],
    y: &mut [f32],
    n: usize,
) {
    let nb = cols / 32;
    let th = crate::pool::get().threads.max(1);
    // a decode token's rows as one contiguous run per thread rather than about 4 chunks per thread. On by default on
    // ARM; TORC_MIX_SPLIT=0/1 overrides it
    static SPLIT: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| match crate::switches::get("TORC_MIX_SPLIT") {
            Some(v) => v != "0",
            None => cfg!(target_arch = "aarch64"),
        });
    let chunk = if *SPLIT && n == 1 {
        rows.div_ceil(th).div_ceil(4) * 4
    } else {
        rows.div_ceil(4 * th).clamp(4, if cols <= 1024 { 64 } else { 16 })
    };
    // a prompt's tokens go in groups of TB, so a task's inputs stay in cache across its rows (all of a prompt's inputs
    // to a long row run to megabytes, and would otherwise be re-read from memory for every row)
    const TB: usize = 16;
    let nt = n.div_ceil(TB);
    // and each task's rows are walked in pieces of KB blocks against its TB inputs (kernels::mix::neon::rows), so the
    // inputs stay close in cache instead of being re-read from L2 for every row. TORC_MIX_KB=0 turns it off
    static KB: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_MIX_KB").unwrap_or(16));
    // ARM with FEAT_I8MM (TORC_MIX_MM=0 turns it off): a prompt's products with SMMLA, two rows and two tokens at a
    // time, with the same bits (kernels::mix::neon::rows_mm). The tokens are paired up once here, over the pool, for
    // every task. Not for a matrix of a few rows (the inject's 4) or a short block (an MTP check of 2 tokens), where
    // pairing the inputs would cost more than the products (TORC_MIX_MM_MIN: the shortest block paired, default 32)
    #[cfg(target_arch = "aarch64")]
    static MM: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !crate::switches::is("TORC_MIX_MM", "0") && std::arch::is_aarch64_feature_detected!("i8mm")
    });
    #[cfg(target_arch = "aarch64")]
    static MM_MIN: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num("TORC_MIX_MM_MIN").unwrap_or(32).max(2));
    #[cfg(target_arch = "aarch64")]
    let xi = (*MM && n >= *MM_MIN && rows >= 64 && !kernels::mix::one_plane()).then(|| {
        let pb = nb * kernels::mix::neon::PAIR_BLOCK;
        let mut xi = crate::scratch::buf::<i8>("hc.mixpair", n / 2 * pb);
        let xp = SyncPtr::new(&mut xi[..]);
        crate::pool::par_for(n / 2, &|p| {
            // SAFETY: item p owns pair p's bytes
            let o = unsafe { xp.slice(p * pb, pb) };
            kernels::mix::neon::interleave_pair(
                &x[2 * p * nb..(2 * p + 1) * nb],
                &x[(2 * p + 1) * nb..(2 * p + 2) * nb],
                o,
            );
        });
        xi
    });
    // x86-64 with AVX2: a block's products by the rows kernels, which load each row's block once for all of a task's
    // vectors. A lone token (a written one) keeps one dot a row, where there is nothing to share. TORC_MIX_X86_ROWS=0
    // keeps one dot a (row, vector) for a block too. With VNNI (kernels::x86mm::vnni; TORC_VNNI=0 turns it off) the
    // products are VPDPBUSD on the planes as they are (kernels::mix::x86::rows_vnni, the same bits), which wants each
    // input block's lane sums; without it, x86::rows, which wants every input's planes widened to 16 bits once
    // (kernels::mix::x86::widen). Only the form that runs gets its inputs made
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    let (rows_on, vn) = {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| !crate::switches::is("TORC_MIX_X86_ROWS", "0"));
        let on = *ON && n > 1;
        (on, if on { kernels::x86mm::vnni() } else { 0 })
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    let xw = (rows_on && vn == 0).then(|| {
        use kernels::mix::x86::WIDE;
        let mut xw = crate::scratch::buf::<i16>("hc.mixwide", n * nb * WIDE);
        let wp = SyncPtr::new(&mut xw[..]);
        let one = |j: usize| {
            // SAFETY: item j owns vector j's widened blocks
            let o = unsafe { wp.slice(j * nb * WIDE, nb * WIDE) };
            kernels::mix::x86::widen(&x[j * nb..(j + 1) * nb], o);
        };
        if n < 2 {
            (0..n).for_each(one);
        } else {
            crate::pool::par_for(n, &one);
        }
        xw
    });
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    let xs = {
        use kernels::mix::x86::SUMS;
        let mut xs = crate::scratch::buf::<i32>("hc.mixsums", if vn > 0 { n * nb * SUMS } else { 0 });
        if vn > 0 {
            let sp = SyncPtr::new(&mut xs[..]);
            crate::pool::par_for(n, &|j| {
                // SAFETY: item j owns vector j's sums
                let o = unsafe { sp.slice(j * nb * SUMS, nb * SUMS) };
                kernels::mix::x86::lane_sums(&x[j * nb..(j + 1) * nb], o);
            });
        }
        xs
    };
    let yp = SyncPtr::new(y);
    let nrc = rows.div_ceil(chunk);
    let tm = token_major();
    let one = |i: usize| {
        let (ci, tj) = if tm { (i % nrc, i / nrc) } else { (i / nt, i % nt) };
        let (r0, r1) = (ci * chunk, ((ci + 1) * chunk).min(rows));
        let (j0, j1) = (tj * TB, ((tj + 1) * TB).min(n));
        #[cfg(target_arch = "aarch64")]
        // SAFETY: FEAT_DotProd (MixW::load only makes a quantised matrix when it is present), and FEAT_I8MM whenever
        // xi is made; item i owns rows r0..r1 of vectors j0..j1's outputs; j0 is a multiple of TB, so even
        unsafe {
            let kb = if j1 - j0 > 1 { *KB } else { 0 };
            match &xi {
                Some(xi) => kernels::mix::neon::rows_mm(
                    ty,
                    data,
                    rb,
                    r0,
                    r1,
                    &x[j0 * nb..j1 * nb],
                    &xi[j0 / 2 * nb * kernels::mix::neon::PAIR_BLOCK..],
                    nb,
                    j1 - j0,
                    yp.at(j0 * rows),
                    rows,
                    kb,
                ),
                None => kernels::mix::neon::rows(
                    ty,
                    data,
                    rb,
                    r0,
                    r1,
                    &x[j0 * nb..j1 * nb],
                    nb,
                    j1 - j0,
                    yp.at(j0 * rows),
                    rows,
                    kb,
                ),
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if vn > 0 {
            // SAFETY: AVX2 and FMA are compiled in and the CPU has the VNNI form vn names; item i owns rows r0..r1 of
            // vectors j0..j1's outputs
            unsafe {
                kernels::mix::x86::rows_vnni(
                    vn,
                    ty,
                    data,
                    rb,
                    r0,
                    r1,
                    &x[j0 * nb..j1 * nb],
                    &xs[j0 * nb * kernels::mix::x86::SUMS..j1 * nb * kernels::mix::x86::SUMS],
                    nb,
                    j1 - j0,
                    yp.at(j0 * rows),
                    rows,
                    if j1 - j0 > 1 { *KB } else { 0 },
                )
            };
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if let Some(xw) = &xw {
            // SAFETY: AVX2 and FMA are compiled in; item i owns rows r0..r1 of vectors j0..j1's outputs
            unsafe {
                kernels::mix::x86::rows(
                    ty,
                    data,
                    rb,
                    r0,
                    r1,
                    &x[j0 * nb..j1 * nb],
                    &xw[j0 * nb * kernels::mix::x86::WIDE..j1 * nb * kernels::mix::x86::WIDE],
                    nb,
                    j1 - j0,
                    yp.at(j0 * rows),
                    rows,
                    if j1 - j0 > 1 { *KB } else { 0 },
                )
            };
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        for r in r0..r1 {
            for j in j0..j1 {
                // SAFETY: as above
                unsafe {
                    *yp.at(j * rows + r) = kernels::mix::dot(ty, &data[r * rb..(r + 1) * rb], &x[j * nb..(j + 1) * nb])
                };
            }
        }
    };
    let ni = nrc * nt;
    if ni < 2 {
        (0..ni).for_each(one);
    } else {
        crate::pool::par_for(ni, &one);
    }
}

/// y[j][r] = dot_bf16_dbl(row r, x[j]) for n vectors x (n x cols) into y (n x rows), with the rows claimed in chunks
/// over the pool; each value is the same call on any thread.
pub fn bf16_mm(m: &[u16], rows: usize, cols: usize, x: &[f32], y: &mut [f32], n: usize) {
    // x86-64 with AVX2: the same in-order sums, one dot product to a lane (TORC_HC_X86=0 keeps the portable loop)
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_HC_X86", "0"));
        if *ON {
            return x86::bf16_mm(m, rows, cols, x, y, n);
        }
    }
    // a block of tokens (a prompt) is tiled so each item's rows and tokens stay in cache (TORC_HC_TILE=0 turns it off)
    #[cfg(target_arch = "aarch64")]
    {
        static TILE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_HC_TILE", "0"));
        if n >= 8 && *TILE {
            // long rows (the mixers' down and inject, the n-gram projections) go by column blocks; short rows (up, 320)
            // go row by row, each row widened once for all the tokens
            return if cols > 1024 {
                bf16_mm_tiled(m, rows, cols, x, y, n)
            } else {
                bf16_mm_rows_f64(m, rows, cols, x, y, n)
            };
        }
    }
    // about four chunks per thread, so a short matrix (the mixers' down, 320 rows) does not run as three uneven waves
    let th = crate::pool::get().threads.max(1);
    let chunk = rows.div_ceil(4 * th).clamp(4, if cols <= 1024 { 64 } else { 16 });
    let yp = SyncPtr::new(y);
    let one = |ci: usize| {
        let r0 = ci * chunk;
        for r in r0..(r0 + chunk).min(rows) {
            let wr = &m[r * cols..(r + 1) * cols];
            #[allow(unused_mut)]
            let mut j0 = 0;
            // four vectors for each read of the row (each sum is dot_bf16_dbl's own)
            #[cfg(target_arch = "aarch64")]
            while j0 + 4 <= n {
                let xs = std::array::from_fn(|t| &x[(j0 + t) * cols..(j0 + t + 1) * cols]);
                for (t, v) in dot_bf16_dbl_n::<4>(wr, xs).into_iter().enumerate() {
                    // SAFETY: chunk ci owns rows r0..r0 + chunk of every vector's output
                    unsafe { *yp.at((j0 + t) * rows + r) = v };
                }
                j0 += 4;
            }
            for j in j0..n {
                // SAFETY: chunk ci owns rows r0..r0 + chunk of every vector's output
                unsafe { *yp.at(j * rows + r) = dot_bf16_dbl(wr, &x[j * cols..(j + 1) * cols]) };
            }
        }
    };
    let nc = rows.div_ceil(chunk);
    if nc < 2 {
        (0..nc).for_each(one);
    } else {
        crate::pool::par_for(nc, &one);
    }
}

/// bf16_mm for a block of tokens over short rows (the inputs are bf16 values): the inputs are widened to f64 once and
/// each row once, then four tokens at a time go through dot_bf16_dbl_seg4_f64, with the same bits.
#[cfg(target_arch = "aarch64")]
fn bf16_mm_rows_f64(m: &[u16], rows: usize, cols: usize, x: &[f32], y: &mut [f32], n: usize) {
    let kmain = cols / 8 * 8;
    let mut xd = crate::scratch::buf::<f64>("hc.xd", n * cols);
    for (d, &v) in xd.iter_mut().zip(&x[..n * cols]) {
        *d = v as f64;
    }
    let xd = &xd[..];
    let yp = SyncPtr::new(y);
    const CH: usize = 64;
    let t23 = tile23();
    crate::pool::par_for(rows.div_ceil(CH), &|ci| {
        let rend = ((ci + 1) * CH).min(rows);
        let mut r = ci * CH;
        // two rows at a time by three tokens (dot_bf16_dbl_tile23), the last tokens one by one
        if t23 {
            let mut w2 = vec![0.0f64; 2 * kmain];
            while r + 2 <= rend {
                let wr: [&[u16]; 2] = std::array::from_fn(|k| &m[(r + k) * cols..(r + k + 1) * cols]);
                for k in 0..2 {
                    for (d, &h) in w2[k * kmain..(k + 1) * kmain].iter_mut().zip(wr[k]) {
                        *d = bf(h) as f64;
                    }
                }
                let wds = [&w2[..kmain], &w2[kmain..]];
                let mut j = 0;
                while j + 3 <= n {
                    let mut acc = [[[0.0f64; 8]; 3]; 2];
                    let xs: [&[f64]; 3] = std::array::from_fn(|t| &xd[(j + t) * cols..(j + t) * cols + kmain]);
                    dot_bf16_dbl_tile23(wds, xs, &mut acc);
                    for k in 0..2 {
                        for t in 0..3 {
                            let v = dot_bf16_dbl_fin(&acc[k][t], wr[k], &x[(j + t) * cols..(j + t + 1) * cols], kmain);
                            // SAFETY: chunk ci owns these rows of every token's output
                            unsafe { *yp.at((j + t) * rows + r + k) = v };
                        }
                    }
                    j += 3;
                }
                for j in j..n {
                    for k in 0..2 {
                        // SAFETY: as above
                        unsafe { *yp.at(j * rows + r + k) = dot_bf16_dbl(wr[k], &x[j * cols..(j + 1) * cols]) };
                    }
                }
                r += 2;
            }
        }
        let mut wd = vec![0.0f64; kmain];
        for r in r..rend {
            let wr = &m[r * cols..(r + 1) * cols];
            for (d, &h) in wd.iter_mut().zip(wr) {
                *d = bf(h) as f64;
            }
            let mut j = 0;
            while j + 4 <= n {
                let mut acc = [[0.0f64; 8]; 4];
                let xs: [&[f64]; 4] = std::array::from_fn(|t| &xd[(j + t) * cols..(j + t) * cols + kmain]);
                dot_bf16_dbl_seg4_f64(&wd, xs, &mut acc);
                for t in 0..4 {
                    let v = dot_bf16_dbl_fin(&acc[t], wr, &x[(j + t) * cols..(j + t + 1) * cols], kmain);
                    // SAFETY: chunk ci owns these rows of every token's output
                    unsafe { *yp.at((j + t) * rows + r) = v };
                }
                j += 4;
            }
            for j in j..n {
                // SAFETY: as above
                unsafe { *yp.at(j * rows + r) = dot_bf16_dbl(wr, &x[j * cols..(j + 1) * cols]) };
            }
        }
    });
}

/// bf16_mm for a block of tokens (the inputs are bf16 values, as every caller's are). Items of (8 rows, 32 tokens) each
/// walk the columns in blocks of 1024, keeping the four-token accumulators between blocks (dot_bf16_dbl_seg4_f64), so a
/// row's columns are read once per 32 tokens and a token's once per 8 rows, from cache. Every dot product adds the same
/// products in the same order as dot_bf16_dbl, so the bits are the same.
#[cfg(target_arch = "aarch64")]
fn bf16_mm_tiled(m: &[u16], rows: usize, cols: usize, x: &[f32], y: &mut [f32], n: usize) {
    const RC: usize = 8;
    const TB: usize = 32;
    const KB: usize = 1024;
    let kmain = cols / 8 * 8;
    let (nr, nt) = (rows.div_ceil(RC), n.div_ceil(TB));
    // the inputs are widened to f64 once (every caller's inputs are bf16 values: see dot_bf16_dbl_seg4_f64)
    let mut xd = crate::scratch::buf::<f64>("hc.xd", n * cols);
    {
        let xp = SyncPtr::new(&mut xd);
        crate::pool::par_for(n, &|j| {
            // SAFETY: item j owns row j of xd
            let o = unsafe { xp.slice(j * cols, cols) };
            for (d, &v) in o.iter_mut().zip(&x[j * cols..(j + 1) * cols]) {
                *d = v as f64;
            }
        });
    }
    let xd = &xd[..];
    let tm = token_major();
    if tile23() {
        return bf16_mm_tiled23(m, rows, cols, x, xd, y, n, tm);
    }
    let yp = SyncPtr::new(y);
    crate::pool::par_for(nr * nt, &|it| {
        let (r0, j0) = if tm { (it % nr * RC, it / nr * TB) } else { (it / nt * RC, it % nt * TB) };
        let (r1, j1) = ((r0 + RC).min(rows), (j0 + TB).min(n));
        let ng = (j1 - j0) / 4;
        let mut acc = vec![[[0.0f64; 8]; 4]; (r1 - r0) * ng];
        let mut wd = vec![0.0f64; RC * KB];
        for kb in (0..kmain).step_by(KB) {
            let ke = (kb + KB).min(kmain);
            let kl = ke - kb;
            for r in r0..r1 {
                for (d, &h) in wd[(r - r0) * KB..(r - r0) * KB + kl].iter_mut().zip(&m[r * cols + kb..r * cols + ke]) {
                    *d = bf(h) as f64;
                }
            }
            for g in 0..ng {
                let jg = j0 + 4 * g;
                let xs: [&[f64]; 4] = std::array::from_fn(|t| &xd[(jg + t) * cols + kb..(jg + t) * cols + ke]);
                for r in r0..r1 {
                    dot_bf16_dbl_seg4_f64(&wd[(r - r0) * KB..(r - r0) * KB + kl], xs, &mut acc[(r - r0) * ng + g]);
                }
            }
        }
        for r in r0..r1 {
            let wr = &m[r * cols..(r + 1) * cols];
            for g in 0..ng {
                for t in 0..4 {
                    let j = j0 + 4 * g + t;
                    let v = dot_bf16_dbl_fin(&acc[(r - r0) * ng + g][t], wr, &x[j * cols..(j + 1) * cols], kmain);
                    // SAFETY: item it owns rows r0..r1 of tokens j0..j1's outputs
                    unsafe { *yp.at(j * rows + r) = v };
                }
            }
            for j in j0 + 4 * ng..j1 {
                // SAFETY: as above
                unsafe { *yp.at(j * rows + r) = dot_bf16_dbl(wr, &x[j * cols..(j + 1) * cols]) };
            }
        }
    });
}

/// bf16_mm_tiled's items with dot_bf16_dbl_tile23: (8 rows, 48 tokens) an item, columns in blocks of 1024, the six
/// accumulators of each (row pair, token triple) carried between blocks; tokens past the last triple, and a row
/// without a partner, go through dot_bf16_dbl. The same sums as bf16_mm_tiled, so the same bits.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn bf16_mm_tiled23(m: &[u16], rows: usize, cols: usize, x: &[f32], xd: &[f64], y: &mut [f32], n: usize, tm: bool) {
    const RC: usize = 8;
    const TB: usize = 48;
    const KB: usize = 1024;
    let kmain = cols / 8 * 8;
    let (nr, nt) = (rows.div_ceil(RC), n.div_ceil(TB));
    let yp = SyncPtr::new(y);
    crate::pool::par_for(nr * nt, &|it| {
        let (r0, j0) = if tm { (it % nr * RC, it / nr * TB) } else { (it / nt * RC, it % nt * TB) };
        let (r1, j1) = ((r0 + RC).min(rows), (j0 + TB).min(n));
        let (np, ng) = ((r1 - r0) / 2, (j1 - j0) / 3);
        let mut acc = vec![[[[0.0f64; 8]; 3]; 2]; np * ng];
        let mut wd = vec![0.0f64; RC * KB];
        for kb in (0..kmain).step_by(KB) {
            let ke = (kb + KB).min(kmain);
            let kl = ke - kb;
            for r in r0..r0 + 2 * np {
                for (d, &h) in wd[(r - r0) * KB..(r - r0) * KB + kl].iter_mut().zip(&m[r * cols + kb..r * cols + ke]) {
                    *d = bf(h) as f64;
                }
            }
            for g in 0..ng {
                let jg = j0 + 3 * g;
                let xs: [&[f64]; 3] = std::array::from_fn(|t| &xd[(jg + t) * cols + kb..(jg + t) * cols + ke]);
                for p in 0..np {
                    let ws = [&wd[2 * p * KB..2 * p * KB + kl], &wd[(2 * p + 1) * KB..(2 * p + 1) * KB + kl]];
                    dot_bf16_dbl_tile23(ws, xs, &mut acc[p * ng + g]);
                }
            }
        }
        for p in 0..np {
            for k in 0..2 {
                let r = r0 + 2 * p + k;
                let wr = &m[r * cols..(r + 1) * cols];
                for g in 0..ng {
                    for t in 0..3 {
                        let j = j0 + 3 * g + t;
                        let v = dot_bf16_dbl_fin(&acc[p * ng + g][k][t], wr, &x[j * cols..(j + 1) * cols], kmain);
                        // SAFETY: item it owns rows r0..r1 of tokens j0..j1's outputs
                        unsafe { *yp.at(j * rows + r) = v };
                    }
                }
                for j in j0 + 3 * ng..j1 {
                    // SAFETY: as above
                    unsafe { *yp.at(j * rows + r) = dot_bf16_dbl(wr, &x[j * cols..(j + 1) * cols]) };
                }
            }
        }
        // a row without a partner: every token on its own
        for r in r0 + 2 * np..r1 {
            let wr = &m[r * cols..(r + 1) * cols];
            for j in j0..j1 {
                // SAFETY: as above
                unsafe { *yp.at(j * rows + r) = dot_bf16_dbl(wr, &x[j * cols..(j + 1) * cols]) };
            }
        }
    });
}

/// One mixer: the streams' norms, the low-rank gate (down and up) and, except for the head's mixer, the scatter
/// weights.
pub struct Mixer {
    norm: Vec<f32>,
    down: MixW,
    up: MixW,
    inj: Option<MixW>,
}

impl Mixer {
    fn load(w: &Weights, h: &Hparams, norm: &str, down: &str, up: &str, inj: Option<&str>) -> Result<Mixer> {
        let (dm, hc, rank) = (h.d_model as usize, h.hc as usize, h.hc_rank as usize);
        let d = hc * dm;
        let norm = w.need(norm)?.f32s()?;
        if norm.len() != d {
            return err("hyper-connection norm: unexpected size");
        }
        let mut m = Mixer {
            norm,
            down: MixW::load(w, down, d, rank)?,
            up: MixW::load(w, up, rank, d)?,
            inj: inj.map(|n| MixW::load(w, n, d, hc)).transpose()?,
        };
        // the quantised path only runs when all of a mixer's matrices are quantised (hc_mix's qpath): a file that mixes
        // a native type with one the kernels lack (UD-Q4_K_XL) takes the bf16 path for all three
        // the inject matrix may be either: UD-Q4_K_XL keeps it in F32 (bf16 here) alongside Q8_0 down and up, and since
        // it is only 4 rows it is done beside the quantised pair (hc_mix)
        let all_q = m.down.is_q() && m.up.is_q();
        if !all_q {
            if m.down.is_q() {
                m.down = MixW::Bf16(Bf16::load(w, down, d, rank)?);
            }
            if m.up.is_q() {
                m.up = MixW::Bf16(Bf16::load(w, up, rank, d)?);
            }
            // and a quantised inject with them: the bf16 path reads all three as bf16 (a UD-IQ2_XXS file keeps the
            // inject in Q8_0 beside down and up the kernels lack, and the bf16 path panicked on it, Reddit 12 Dec)
            if let Some(n) = inj
                && m.inj.as_ref().is_some_and(MixW::is_q)
            {
                m.inj = Some(MixW::Bf16(Bf16::load(w, n, d, hc)?));
            }
        }
        Ok(m)
    }

    /// The MTP block's own final mixer (blk.<l>.nextn.hc_head_*, see mtp_hc.rs).
    pub fn nextn_head(w: &Weights, h: &Hparams, l: u32) -> Result<Mixer> {
        let n = |p: &str| format!("blk.{l}.nextn.hc_head_{p}.weight");
        Mixer::load(w, h, &n("norm"), &n("down"), &n("up"), None)
    }
}

/// A layer's two mixers: one before its token mixer (attn) and one before its FFN.
pub struct LayerHc {
    pub mix: [Mixer; 2],
}

impl LayerHc {
    pub fn load(w: &Weights, h: &Hparams, l: u32) -> Result<LayerHc> {
        let m = |p: &str| {
            Mixer::load(
                w,
                h,
                &format!("blk.{l}.hc_{p}_norm.weight"),
                &format!("blk.{l}.hc_{p}_down.weight"),
                &format!("blk.{l}.hc_{p}_up.weight"),
                Some(&format!("blk.{l}.hc_{p}_inject.weight")),
            )
        };
        Ok(LayerHc { mix: [m("attn")?, m("ffn")?] })
    }
}

/// The n-gram embeddings (one layer's): the hash constants, the table, its projections, norms and convolution, and the
/// rings of the sequence's tokens and normed gated values (a recurrent state, with position p at row p % NG_RING).
pub struct Ngram {
    pub layer: u32,
    n: usize,
    per: usize,
    kern: usize,
    eos: u32,
    dim: usize,
    mult: Vec<u64>,
    off: Vec<u32>,
    voc: Vec<u32>,
    key: Bf16,
    val: Bf16,
    nkey: Vec<f32>,
    nq: Vec<f32>,
    nconv: Vec<f32>,
    /// tap k of channel c is at k x D + c
    conv: Vec<f32>,
    hist: Vec<f32>,
    tok: Vec<i32>,
    /// a vocabulary-sliced file's ids mapped back to the original model's (TORC_NGRAM_IDMAP: a u32 per new id). The
    /// table was trained on hashes of the original ids, which a slice renumbers (nearly every id moves), so without the
    /// map every n-gram reads the wrong rows
    idmap: Vec<u32>,
}

impl Ngram {
    /// The rings, which are a recurrent state (a server's mark keeps them, see save_rec): the values, and the tokens as
    /// u16 pairs.
    pub fn ring(&self) -> (Vec<f32>, Vec<u16>) {
        (self.hist.clone(), self.tok.iter().flat_map(|&t| [t as u32 as u16, (t as u32 >> 16) as u16]).collect())
    }

    /// The rings' lengths as ring() gives them (values, and the u16 halves of the tokens); a saved state's must match.
    pub fn ring_lens(&self) -> (usize, usize) {
        (self.hist.len(), self.tok.len() * 2)
    }

    pub fn set_ring(&mut self, h: &[f32], t: &[u16]) {
        self.hist.copy_from_slice(h);
        for (d, c) in self.tok.iter_mut().zip(t.chunks_exact(2)) {
            *d = (c[0] as u32 | (c[1] as u32) << 16) as i32;
        }
    }

    /// The rings themselves (values, tokens): a server's slots (TORC_SLOTS) swap them in and out with the rest of a
    /// sequence's state.
    pub(crate) fn rings_mut(&mut self) -> (&mut Vec<f32>, &mut Vec<i32>) {
        (&mut self.hist, &mut self.tok)
    }

    /// Returns None when the file has no n-gram embeddings.
    pub fn load(w: &Weights, h: &Hparams) -> Result<Option<Ngram>> {
        let m = Meta::parse(&w.file.metadata)?;
        let ak = |k: &str| m.arch_key(k);
        let Some(layers) = m.ints(&ak("ple.layers")) else { return Ok(None) };
        if layers.is_empty() {
            return Ok(None);
        }
        let need = |k: &str| m.arch_u32(k).ok_or_else(|| format::Error(format!("n-gram embeddings: missing {k}")));
        let (dm, hc) = (h.d_model as usize, h.hc as usize);
        let d = hc * dm;
        let ngl = layers[0];
        let n = need("ple.ngram_size")? as usize;
        let per = need("ple.heads_per_ngram")? as usize;
        let kern = need("ple.conv_kernel")? as usize;
        let eos = need("ple.eos_token_id")?;
        let dim = need("embedding_length_per_layer_input")? as usize;
        if layers.len() != 1
            || ngl < 0
            || ngl as u32 >= h.n_layer
            || dm > 4096
            || !(2..=8).contains(&n)
            || per == 0
            || kern == 0
            || kern > 8
            || !dim.is_multiple_of(32)
            || (n - 1) * per > 64
            || (n - 1) * per * dim != dm
            || (kern - 1) * n + NG_CHUNK > NG_RING
        {
            return err("n-gram embeddings: inconsistent");
        }
        let heads = (n - 1) * per;
        let u64s = |k: &str, c: usize| -> Result<Vec<u64>> {
            let v = m.ints(&ak(k)).ok_or_else(|| format::Error(format!("n-gram embeddings: missing {k}")))?;
            if v.len() < c {
                return err("n-gram embeddings: hash constants");
            }
            Ok(v[..c].iter().map(|&x| x as u64).collect())
        };
        let mult = u64s("ple.layer_multipliers", n)?;
        let (off, voc) = (u64s("ple.head_offsets", heads)?, u64s("ple.head_vocab_sizes", heads)?);
        let mut rows = 0u64;
        for hh in 0..heads {
            if voc[hh] == 0 || off[hh] + voc[hh] > i32::MAX as u64 {
                return err(format!("n-gram embeddings: head {hh} range"));
            }
            rows = rows.max(off[hh] + voc[hh]);
        }
        // the entry only: a mapless load reads this table's rows from the file (Weights::table_rows)
        let t = w
            .entry("per_layer_token_embd.weight")
            .ok_or_else(|| format::Error("missing per_layer_token_embd".into()))?;
        // IQ4_NL, Q8_0, Q4_0, Q5_0, Q4_1, Q5_1: rows of 32-weight blocks that dequantize() reads one row at a time
        // (bartowski's Q4_1 file holds the table in Q4_1, his Q5_K_S / Q5_K_M in Q5_1)
        if t.n_dims != 2 || t.dims[0] as usize != dim || t.dims[1] < rows || ![20, 8, 2, 6, 3, 7].contains(&t.ty) {
            return err(format!(
                "per_layer_token_embd.weight missing or unexpected: dims {}x{} ty {2} want dim {dim} rows {rows}",
                t.dims[0], t.dims[1], t.ty
            ));
        }
        let l = ngl as u32;
        let f = |s: &str| -> Result<Vec<f32>> {
            let v = w.layer(l, s)?.f32s()?;
            if v.len() != d {
                return err(format!("blk.{l}.{s}: unexpected size"));
            }
            Ok(v)
        };
        let cw = w.layer(l, "ple_conv1d.weight")?;
        // F32 as in the earlier checkpoints, BF16 as the release's quantized files keep it
        if !matches!(cw.t.ty, 0 | 1 | 30) || cw.t.dims[0] as usize != kern || cw.t.dims[1] as usize != d {
            return err("ple_conv1d.weight unexpected");
        }
        let cwv = cw.f32s()?;
        let mut conv = vec![0.0f32; kern * d];
        for ch in 0..d {
            for k in 0..kern {
                conv[k * d + ch] = cwv[ch * kern + k];
            }
        }
        let idmap: Vec<u32> = match crate::switches::get("TORC_NGRAM_IDMAP") {
            Some(p) if !p.is_empty() => {
                let b = std::fs::read(&p).map_err(|e| format::Error(format!("TORC_NGRAM_IDMAP {p}: {e}")))?;
                let m: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                eprintln!("n-gram layer: ids mapped back to the original vocabulary ({} ids, {p})", m.len());
                m
            }
            _ => Vec::new(),
        };
        // the end-of-sequence id the windows cut at is in the file's (sliced) numbering too
        let eos = if (eos as usize) < idmap.len() { idmap[eos as usize] } else { eos };
        Ok(Some(Ngram {
            layer: l,
            n,
            per,
            kern,
            eos,
            dim,
            mult,
            off: off.iter().map(|&v| v as u32).collect(),
            voc: voc.iter().map(|&v| v as u32).collect(),
            key: Bf16::load(w, &format!("blk.{l}.ple_key.weight"), dm, d)?,
            val: Bf16::load(w, &format!("blk.{l}.ple_value.weight"), dm, dm)?,
            nkey: f("ple_norm_key.weight")?,
            nq: f("ple_norm_query.weight")?,
            nconv: f("ple_norm_conv.weight")?,
            conv,
            hist: vec![0.0; NG_RING * d],
            tok: vec![0; NG_RING],
            idmap,
        }))
    }

    /// The table rows for the token at position p, one row per head. The window walks back from the token; a position
    /// before the first, or an end-of-sequence token, cuts it there, and that position and everything older read as
    /// that token (the token's own end-of-sequence does not cut its window).
    fn rows(&self, p: usize, rows: &mut [u32]) {
        let mut cc = [0i64; 8];
        cc[0] = self.tok[p % NG_RING] as i64;
        let mut cut = false;
        for s in 1..self.n {
            let t = if s <= p { self.tok[(p - s) % NG_RING] } else { -1 };
            cut = cut || t < 0 || t as u32 == self.eos;
            cc[s] = if cut { self.eos as i64 } else { t as i64 };
        }
        for g in 2..=self.n {
            let mut mixed = (cc[0] as u64).wrapping_mul(self.mult[0]);
            for k in 1..g {
                mixed ^= (cc[k] as u64).wrapping_mul(self.mult[k]);
            }
            for i in 0..self.per {
                let hh = (g - 2) * self.per + i;
                rows[hh] = (mixed % self.voc[hh] as u64 + self.off[hh] as u64) as u32;
            }
        }
    }

    /// Runs the layer over the residual streams of n consecutive tokens starting at position pos0 (res is n x hc
    /// d_model), a chunk of NG_CHUNK at a time, so the rings never lose a position a later token of the call reads.
    pub fn apply(&mut self, w: &Weights, h: &Hparams, tokens: &[u32], pos0: usize, res: &mut [f32]) -> Result<()> {
        let mut prof = crate::Laps::start(&HC_NS);
        let (dm, hc) = (h.d_model as usize, h.hc as usize);
        let d = hc * dm;
        let n = tokens.len();
        const TAB: &str = "per_layer_token_embd.weight";
        // in memory (the mapping), or after a mapless load only its entry, the rows read from the file per chunk
        let tab = w.tensor(TAB);
        let te = w.entry(TAB).ok_or_else(|| format::Error("missing per_layer_token_embd".into()))?;
        let (ty, rb) = (te.ty, (te.bytes / te.dims[1].max(1)) as usize);
        let heads = (self.n - 1) * self.per;
        let (wk, wv) = (self.key.get(w), self.val.get(w));
        let mut emb = vec![0.0f32; NG_CHUNK * dm];
        let mut key = vec![0.0f32; NG_CHUNK * d];
        let mut val = vec![0.0f32; NG_CHUNK * dm];
        for c0 in (0..n).step_by(NG_CHUNK) {
            let c1 = (c0 + NG_CHUNK).min(n);
            let cn = c1 - c0;
            for j in c0..c1 {
                let t = tokens[j];
                self.tok[(pos0 + j) % NG_RING] = self.idmap.get(t as usize).copied().unwrap_or(t) as i32;
            }
            {
                // each token's rows of the table (they page-fault on the mapping, so they are spread over the pool, one
                // row per item)
                let mut rows = vec![0u32; cn * heads];
                for j in 0..cn {
                    let mut r = [0u32; 64];
                    self.rows(pos0 + c0 + j, &mut r);
                    rows[j * heads..(j + 1) * heads].copy_from_slice(&r[..heads]);
                }
                // mapless: the rows' bytes read from the file first, in the order of `rows`
                let got = match &tab {
                    Some(_) => Vec::new(),
                    None => w.table_rows(TAB, &rows)?,
                };
                let ep = SyncPtr::new(&mut emb);
                let dim = self.dim;
                crate::pool::par_for(cn * heads, &|i| {
                    let (j, hh) = (i / heads, i % heads);
                    let r = rows[i] as usize;
                    // SAFETY: item i owns head hh's slice of token j's row
                    let e = unsafe { ep.slice(j * dm + hh * dim, dim) };
                    let src = match &tab {
                        Some(t) => &t.data[r * rb..(r + 1) * rb],
                        None => &got[i * rb..(i + 1) * rb],
                    };
                    kops::dequantize(ty, src, e);
                    for v in e.iter_mut() {
                        *v = to_bf16(*v);
                    }
                });
            }
            // TORC_NPU: both projections of a chunk on the NPU in one graph (they go up with the dense set,
            // tiers/npu.rs; abliter8's Qwen4Snap35B sends ple_key / ple_value there too, MIT), else the f64-summed
            // bf16 products here
            let on_npu = match (w.tensor(&self.key.name), w.tensor(&self.val.name)) {
                (Some(tk), Some(tv)) => crate::npu::apply(
                    &mut [
                        (crate::moe::Mat::of(&tk), &mut key[..cn * d]),
                        (crate::moe::Mat::of(&tv), &mut val[..cn * dm]),
                    ],
                    &emb[..cn * dm],
                    cn,
                ),
                _ => false,
            };
            if !on_npu {
                bf16_mm(wk, d, dm, &emb[..cn * dm], &mut key[..cn * d], cn);
                bf16_mm(wv, dm, dm, &emb[..cn * dm], &mut val[..cn * dm], cn);
            }
            // the gates and the convolution's inputs, token by token (each token's on one thread)
            let sd = 1.0f32 / (dm as f32).sqrt();
            let eps = h.eps;
            {
                let (kp, hp) = (SyncPtr::new(&mut key), SyncPtr::new(&mut self.hist));
                let (res_r, val_r) = (&*res, &val);
                let (nkey, nq, nconv) = (&self.nkey, &self.nq, &self.nconv);
                let gate = |j: usize| {
                    let mut kn = vec![0.0f32; dm];
                    let mut qn = vec![0.0f32; dm];
                    // SAFETY: token j owns its key row and its ring row (the positions of a chunk are distinct mod
                    // RING)
                    let k = unsafe { kp.slice(j * d, d) };
                    // SAFETY: as above, the ring row of token j's position
                    let hist = unsafe { hp.slice(((pos0 + c0 + j) % NG_RING) * d, d) };
                    let vr = &val_r[j * dm..(j + 1) * dm];
                    for s in 0..hc {
                        let r = &res_r[(c0 + j) * d + s * dm..(c0 + j) * d + (s + 1) * dm];
                        norm_gg(&mut kn, &k[s * dm..(s + 1) * dm], &nkey[s * dm..(s + 1) * dm], eps);
                        norm_gg(&mut qn, r, &nq[s * dm..(s + 1) * dm], eps);
                        let mut dot = 0.0f64;
                        for i in 0..dm {
                            dot += (kn[i] * qn[i]) as f64;
                        }
                        let sc = dot as f32 * sd;
                        let mag = sc.abs().max(1e-6).sqrt();
                        let sg = if sc > 0.0 {
                            1.0
                        } else if sc < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        let g = sigmoid(sg * mag);
                        let gv = &mut k[s * dm..(s + 1) * dm];
                        for i in 0..dm {
                            gv[i] = vr[i] * g;
                        }
                        norm_gg(&mut hist[s * dm..(s + 1) * dm], gv, &nconv[s * dm..(s + 1) * dm], eps);
                    }
                };
                if cn < 2 { (0..cn).for_each(gate) } else { crate::pool::par_for(cn, &gate) }
            }
            // the convolution, its SiLU, and the two additions to the streams
            {
                let rp = SyncPtr::new(res);
                let (hist, conv, key_r) = (&self.hist, &self.conv, &key);
                let (kern, dil) = (self.kern, self.n);
                let cv = |j: usize| {
                    let p = pos0 + c0 + j;
                    let tap: Vec<Option<&[f32]>> = (0..kern)
                        .map(|k| {
                            let back = (kern - 1 - k) * dil;
                            (back <= p).then(|| &hist[((p - back) % NG_RING) * d..][..d])
                        })
                        .collect();
                    // SAFETY: token j owns its streams
                    let r = unsafe { rp.slice((c0 + j) * d, d) };
                    let gv = &key_r[j * d..(j + 1) * d];
                    for ch in 0..d {
                        let mut acc = 0.0f32;
                        for (k, t) in tap.iter().enumerate() {
                            let xv = t.map_or(0.0, |t| t[ch]);
                            let tv = xv * conv[k * d + ch];
                            acc = if k > 0 { acc + tv } else { tv };
                        }
                        let co = silu(acc);
                        let add = gv[ch] + co;
                        r[ch] += add;
                    }
                };
                if cn < 2 { (0..cn).for_each(cv) } else { crate::pool::par_for(cn, &cv) }
            }
        }
        prof.lap(7);
        Ok(())
    }
}

/// The time spent in each step of the mixers and the n-gram layer (TORC_PROF=1; torc-run prints them).
pub static HC_NS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub const HC_PHASES: [&str; 8] = ["norm", "down", "lo", "up", "inject", "mix", "combine+prep", "ngram"];

/// The streams' scratch space for a pass of up to n tokens.
#[derive(Default)]
pub struct HcBufs {
    xn: Vec<f32>,
    b: Vec<f32>,
    g: Vec<f32>,
    lo: Vec<f32>,
    pub inj: Vec<f32>,
}

/// The mixer for tokens t0..n: the streams in res (n x hc d_model) go into mix (rows t0..n of n x d_model), and, when
/// there is an inject matrix, the scatter weights' logits go into bufs.inj (n x hc).
// from_npu is read by the aarch64 gate only
#[cfg_attr(not(target_arch = "aarch64"), allow(unused_assignments))]
pub fn hc_mix(
    w: &Weights,
    h: &Hparams,
    mx: &Mixer,
    res: &[f32],
    t0: usize,
    n: usize,
    mix: &mut [f32],
    bufs: &mut HcBufs,
) {
    let (dm, hc, rank) = (h.d_model as usize, h.hc as usize, h.hc_rank as usize);
    let d = hc * dm;
    let nt = n - t0;
    for v in [&mut bufs.xn, &mut bufs.b, &mut bufs.g] {
        v.resize(n * d, 0.0);
    }
    bufs.lo.resize(n * rank, 0.0);
    bufs.inj.resize(n * hc, 0.0);
    let eps = h.eps;
    let mut prof = crate::Laps::start(&HC_NS);
    // whether this block's up product came from the NPU: its gate then runs the vector sigmoid (the block is already
    // off the CPU path's bits)
    #[allow(unused_mut, unused_variables, unused_assignments)]
    let mut from_npu = false;
    // the quantised mixers (not TORC_MIX=exact): each stream's blocks for down are made in the norm's own item, giving
    // one pool sweep instead of two, and there is no bf16 copy (only the bf16 mixers read b). TORC_HC_FUSEQ=0 keeps the
    // two sweeps
    static FUSEQ: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_HC_FUSEQ", "0"));
    let qpath = mx.down.is_q() && mx.up.is_q();
    // TORC_NPU: whether the NPU takes this block's products (down, up and a quantised inject, uploaded with the dense
    // set, tiers/npu.rs). The streams are then not quantised on the CPU at all: the inject's 4 rows ride the down
    // product's graph, on the same f32 input
    // (a bf16 mixer too: the NPU holds the file's own matrix, whatever its type, and multiplies the f32 streams by it)
    let at = |m: &MixW| {
        let name = match m {
            MixW::Q { name, .. } => name.as_str(),
            MixW::Bf16(b) => b.name(),
        };
        w.need(name).ok().map(|t| t.data.as_ptr() as usize)
    };
    let inj_at = mx.inj.as_ref().map(&at);
    // TORC_NPU_INJ=0: the inject stays on the CPU, on the quantised streams (the path before 0.1.16)
    static NPU_INJ: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_NPU_INJ", "0"));
    let npu_all = *NPU_INJ && !mix_exact() && {
        let mut ps = vec![at(&mx.down), at(&mx.up)];
        ps.extend(inj_at);
        ps.iter().all(Option::is_some) && crate::npu::takes(&ps.into_iter().flatten().collect::<Vec<_>>(), nt)
    };
    let fuseq = *FUSEQ && qpath && !mix_exact() && !npu_all;
    let inv = 1.0f32 / hc as f32;
    // and as one graph with its tensors used in place (npu::mix_open; TORC_NPU_MIXG=0 keeps the two copied calls):
    // the norm below writes the streams straight into the NPU's input, and the gate reads them and the up product
    // back from there, so a block's streams are never copied in or out
    static MIXG: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| !crate::switches::is("TORC_NPU_MIXG", "0"));
    let mut io = match (npu_all && t0 == 0 && *MIXG, at(&mx.down), at(&mx.up)) {
        // SAFETY: all n x d of x is written by the norm below before mix_compute, g and inj are read after it returned
        // true, and mix_close is called before this function returns (nothing else uses the tier in between)
        (true, Some(dn), Some(up)) => unsafe { crate::npu::mix_open(dn, up, inj_at.flatten(), d, nt, inv) },
        _ => None,
    };
    let mut xq_fused = fuseq.then(|| crate::scratch::buf::<kernels::mix::BlockX>("hc.mixq", nt * (d / 32)));
    // each stream normed with its weights (xn), and also at bf16 (b): one item per (token, stream)
    {
        let xn_dst: &mut [f32] = match &io {
            // SAFETY: the open graph's input, n x d floats (t0 is 0), this function's until mix_close
            Some(m) => unsafe { std::slice::from_raw_parts_mut(m.x, n * d) },
            None => &mut bufs.xn[..],
        };
        // with the graph open nothing reads the bf16 copy
        let in_place = io.is_some();
        let (xp, bp) = (SyncPtr::new(xn_dst), SyncPtr::new(&mut bufs.b));
        let qp = xq_fused.as_mut().map(|q| SyncPtr::new(&mut q[..]));
        let norm = |i: usize| {
            let (j, s) = (t0 + i / hc, i % hc);
            let o = j * d + s * dm;
            // SAFETY: item i owns stream s of token j in xn and in b
            let (xr, br) = unsafe { (xp.slice(o, dm), bp.slice(o, dm)) };
            norm_gg(xr, &res[o..o + dm], &mx.norm[s * dm..(s + 1) * dm], eps);
            if let Some(qp) = &qp {
                let sb = dm / 32;
                // SAFETY: item i owns stream s of token j - t0's blocks
                let q = unsafe { qp.slice((j - t0) * (d / 32) + s * sb, sb) };
                kernels::mix::quantize(xr, q);
                return;
            }
            if !qpath && !in_place {
                for k in 0..dm {
                    br[k] = to_bf16(xr[k]);
                }
            }
        };
        // a short block (a draft check of 2 to 8 tokens) keeps one item per (token, stream) below: with one item per
        // token it would use only as many threads as it has tokens (measured 3.3 ms a pass against 1.0 for one token)
        if hc <= 8 && nt >= crate::pool::get().threads.max(2) {
            // a prompt block: one item per token, its streams' sums of squares run side by side. norm_gg's f64 sum is
            // one long chain of dependent adds (about 4 cycles each), so a single stream waits on itself; hc chains at
            // once hide that latency. Each stream's sum is still its own, in index order, so the bits are norm_gg's
            // TORC_HC_NORM=f32: each stream's sum of squares in f32 over 16 independent lanes (vectorises; a
            // rounding-level change, checked by KL), instead of ggml's f64 sum in index order
            static F32: std::sync::LazyLock<bool> =
                std::sync::LazyLock::new(|| crate::switches::is("TORC_HC_NORM", "f32"));
            let tok = |jj: usize| {
                let base = (t0 + jj) * d;
                let mut ss = [0.0f64; 8];
                if *F32 && dm.is_multiple_of(16) {
                    for (s, acc) in ss.iter_mut().enumerate().take(hc) {
                        let r = &res[base + s * dm..base + (s + 1) * dm];
                        let mut l = [0.0f32; 16];
                        for c in r.chunks_exact(16) {
                            for i in 0..16 {
                                l[i] = c[i].mul_add(c[i], l[i]);
                            }
                        }
                        *acc = l.iter().sum::<f32>() as f64;
                    }
                } else {
                    for k in 0..dm {
                        for (s, acc) in ss.iter_mut().enumerate().take(hc) {
                            let v = res[base + s * dm + k];
                            *acc += (v * v) as f64;
                        }
                    }
                }
                for (s, &acc) in ss.iter().enumerate().take(hc) {
                    let o = base + s * dm;
                    // SAFETY: item jj owns token t0 + jj's streams in xn and in b
                    let (xr, br) = unsafe { (xp.slice(o, dm), bp.slice(o, dm)) };
                    let scale = 1.0f32 / ((acc / dm as f64) as f32 + eps).sqrt();
                    let wn = &mx.norm[s * dm..(s + 1) * dm];
                    for k in 0..dm {
                        xr[k] = res[o + k] * scale * wn[k];
                    }
                    if let Some(qp) = &qp {
                        let sb = dm / 32;
                        // SAFETY: item jj owns token jj's blocks
                        kernels::mix::quantize(xr, unsafe { qp.slice(jj * (d / 32) + s * sb, sb) });
                    } else if !qpath && !in_place {
                        for k in 0..dm {
                            br[k] = to_bf16(xr[k]);
                        }
                    }
                }
            };
            crate::pool::par_for(nt, &tok);
        } else {
            crate::pool::par_for(nt * hc, &norm);
        }
    }
    prof.lap(0);
    if let Some(m) = io {
        if crate::npu::mix_compute() {
            from_npu = true;
            // SAFETY: the computed graph's inject output, n x hc floats, and its input, n x d
            unsafe {
                if !m.inj.is_null() {
                    bufs.inj[..n * hc].copy_from_slice(std::slice::from_raw_parts(m.inj, n * hc));
                } else if let Some(inj) = &mx.inj {
                    // an F32 inject: its 4 rows at bf16 on the normed streams, as below
                    let x = std::slice::from_raw_parts(m.x, n * d);
                    bf16_mm(inj.bf16().get(w), hc, d, x, &mut bufs.inj[..n * hc], nt);
                }
            }
        } else {
            // the CPU path below reads the streams from xn
            // SAFETY: the graph's input as the norm wrote it, n x d floats
            bufs.xn[..n * d].copy_from_slice(unsafe { std::slice::from_raw_parts(m.x, n * d) });
            if !qpath {
                // and the bf16 mixers read their bf16 copy, which the norm left out
                for i in 0..n * d {
                    bufs.b[i] = to_bf16(bufs.xn[i]);
                }
            }
            crate::npu::mix_close();
            io = None;
        }
    }
    if io.is_some() {
        prof.lap(4);
    } else if qpath {
        // the quantised mixers (MixW): the normed streams go in without rounding to bf16, and so does lo
        use kernels::mix::{BlockX, quantize};
        if mix_exact() {
            q_mm_exact(w, &mx.down, &bufs.xn[t0 * d..n * d], &mut bufs.lo[t0 * rank..n * rank], nt);
            for v in bufs.lo[t0 * rank..n * rank].iter_mut() {
                *v = silu(*v * inv);
            }
            q_mm_exact(w, &mx.up, &bufs.lo[t0 * rank..n * rank], &mut bufs.g[t0 * d..n * d], nt);
            match &mx.inj {
                Some(inj) if inj.is_q() => {
                    q_mm_exact(w, inj, &bufs.xn[t0 * d..n * d], &mut bufs.inj[t0 * hc..n * hc], nt)
                }
                Some(inj) => {
                    bf16_mm(inj.bf16().get(w), hc, d, &bufs.xn[t0 * d..n * d], &mut bufs.inj[t0 * hc..n * hc], nt)
                }
                None => {}
            }
            prof.lap(4);
        } else {
            let (nbd, nbr) = (d / 32, rank / 32);
            // TORC_NPU: a prompt block's down product on the NPU (the mixers go up at load with the dense set, see
            // tiers/npu.rs), from the normed streams in f32, and a quantised inject with it in the same graph
            let inj_q = mx.inj.as_ref().filter(|i| i.is_q());
            let (npu_down, npu_inj) = match (npu_all && *NPU_INJ, inj_q) {
                (true, Some(MixW::Q { name: dn, .. })) => {
                    let MixW::Q { name, .. } = &mx.down else { unreachable!("npu_all: a quantised down") };
                    match (w.need(name), w.need(dn)) {
                        (Ok(td), Ok(ti)) => {
                            let (lo, ij) = (&mut bufs.lo[t0 * rank..n * rank], &mut bufs.inj[t0 * hc..n * hc]);
                            let mut jobs = [(crate::moe::Mat::of(&td), lo), (crate::moe::Mat::of(&ti), ij)];
                            let ok = crate::npu::apply(&mut jobs, &bufs.xn[t0 * d..n * d], nt);
                            (ok, ok)
                        }
                        _ => (false, false),
                    }
                }
                _ => (npu_mix(w, &mx.down, &bufs.xn[t0 * d..n * d], &mut bufs.lo[t0 * rank..n * rank], nt), false),
            };
            // the CPU's quantised streams: for a down product or an inject the NPU did not take
            let need_xq = !npu_down || (inj_q.is_some() && !npu_inj);
            let fused = xq_fused.is_some();
            let mut xq = xq_fused
                .take()
                .unwrap_or_else(|| crate::scratch::buf::<BlockX>("hc.mixq", if need_xq { nt * nbd } else { 0 }));
            if need_xq && !fused {
                let qp = SyncPtr::new(&mut xq);
                let sb = dm / 32;
                // one item per (token, stream), a decode token's included
                crate::pool::par_for(nt * hc, &|i| {
                    let (j, s) = (i / hc, i % hc);
                    // SAFETY: item i owns stream s of token j's blocks
                    let o = unsafe { qp.slice(j * nbd + s * sb, sb) };
                    let r0 = (t0 + j) * d + s * dm;
                    quantize(&bufs.xn[r0..r0 + dm], o);
                });
            }
            if !npu_down {
                q_mm(w, &mx.down, &xq, &mut bufs.lo[t0 * rank..n * rank], nt);
            }
            prof.lap(1);
            for v in bufs.lo[t0 * rank..n * rank].iter_mut() {
                *v = silu(*v * inv);
            }
            // the up product on the NPU too when the down went there (lo in f32, not requantised)
            let npu_up = npu_down && npu_mix(w, &mx.up, &bufs.lo[t0 * rank..n * rank], &mut bufs.g[t0 * d..n * d], nt);
            from_npu = npu_up;
            if !npu_up {
                let mut lq = crate::scratch::buf::<BlockX>("hc.mixlo", nt * nbr);
                quantize(&bufs.lo[t0 * rank..n * rank], &mut lq);
                prof.lap(2);
                q_mm(w, &mx.up, &lq, &mut bufs.g[t0 * d..n * d], nt);
            }
            prof.lap(3);
            match &mx.inj {
                Some(_) if npu_inj => {}
                Some(inj) if inj.is_q() => q_mm(w, inj, &xq, &mut bufs.inj[t0 * hc..n * hc], nt),
                // an F32 inject (UD-Q4_K_XL): its 4 rows run at bf16 on the normed streams
                Some(inj) => {
                    bf16_mm(inj.bf16().get(w), hc, d, &bufs.xn[t0 * d..n * d], &mut bufs.inj[t0 * hc..n * hc], nt)
                }
                None => {}
            }
            prof.lap(4);
        }
    } else {
        let (down, up) = (mx.down.bf16().get(w), mx.up.bf16().get(w));
        bf16_mm(down, rank, d, &bufs.b[t0 * d..n * d], &mut bufs.lo[t0 * rank..n * rank], nt);
        prof.lap(1);
        for v in bufs.lo[t0 * rank..n * rank].iter_mut() {
            *v = to_bf16(silu(*v * inv));
        }
        prof.lap(2);
        bf16_mm(up, d, rank, &bufs.lo[t0 * rank..n * rank], &mut bufs.g[t0 * d..n * d], nt);
        prof.lap(3);
        if let Some(inj) = &mx.inj {
            bf16_mm(inj.bf16().get(w), hc, d, &bufs.b[t0 * d..n * d], &mut bufs.inj[t0 * hc..n * hc], nt);
        }
        prof.lap(4);
    }
    // the gated streams' mean, stream after stream, then the scale: one item per (token, 256 positions)
    let (xn, g): (&[f32], &[f32]) = match &io {
        // SAFETY: the computed graph's input and its up product, n x d floats each, until mix_close below
        Some(m) => unsafe { (std::slice::from_raw_parts(m.x, n * d), std::slice::from_raw_parts(m.g, n * d)) },
        None => (&bufs.xn, &bufs.g),
    };
    let mp = SyncPtr::new(mix);
    let pieces = dm.div_ceil(256);
    crate::pool::par_for(nt * pieces, &|i| {
        let (j, c0) = (t0 + i / pieces, i % pieces * 256);
        let c1 = (c0 + 256).min(dm);
        // SAFETY: item i owns positions c0..c1 of token j's row
        let o = unsafe { mp.slice(j * dm + c0, c1 - c0) };
        let (xj, gj) = (&xn[j * d..(j + 1) * d], &g[j * d..(j + 1) * d]);
        #[cfg(target_arch = "aarch64")]
        if from_npu && (c1 - c0).is_multiple_of(4) {
            // SAFETY: NEON is baseline on aarch64; every load and store is inside the slices indexed just below
            unsafe {
                use std::arch::aarch64::*;
                for k in (c0..c1).step_by(4) {
                    let mut acc = vmulq_f32(vld1q_f32(xj[k..].as_ptr()), sigmoid4(vld1q_f32(gj[k..].as_ptr())));
                    for s in 1..hc {
                        let (x, gg) = (&xj[s * dm + k..s * dm + k + 4], &gj[s * dm + k..s * dm + k + 4]);
                        acc = vfmaq_f32(acc, vld1q_f32(x.as_ptr()), sigmoid4(vld1q_f32(gg.as_ptr())));
                    }
                    vst1q_f32(o[k - c0..k - c0 + 4].as_mut_ptr(), vmulq_n_f32(acc, inv));
                }
            }
            return;
        }
        for k in c0..c1 {
            let mut acc = xj[k] * sigmoid(gj[k]);
            for s in 1..hc {
                let p = xj[s * dm + k] * sigmoid(gj[s * dm + k]);
                acc += p;
            }
            o[k - c0] = acc * inv;
        }
    });
    if io.is_some() {
        crate::npu::mix_close();
    }
    prof.lap(5);
}

/// res[j][s] += out[j] * 2 sigmoid(inj[j][s] / hc), for tokens 0..n.
pub fn combine(h: &Hparams, res: &mut [f32], out: &[f32], inj: &[f32], n: usize) {
    let mut prof = crate::Laps::start(&HC_NS);
    let (dm, hc) = (h.d_model as usize, h.hc as usize);
    let d = hc * dm;
    let inv = 1.0f32 / hc as f32;
    let rp = SyncPtr::new(res);
    crate::pool::par_for(n * hc, &|i| {
        let (j, s) = (i / hc, i % hc);
        let wt = 2.0f32 * sigmoid(inj[j * hc + s] * inv);
        // SAFETY: item i owns stream s of token j
        let r = unsafe { rp.slice(j * d + s * dm, dm) };
        let b = &out[j * dm..(j + 1) * dm];
        for k in 0..dm {
            let p = b[k] * wt;
            r[k] += p;
        }
    });
    prof.lap(6);
}

/// A block's input from the mix: xq = Q8 as ggml quantises it, then xn rounded to bf16.
pub fn prep(dm: usize, xn: &mut [f32], xq: Q8m, n: usize) {
    let mut prof = crate::Laps::start(&HC_NS);
    let nb = dm / QK;
    let (xp, qp) = (SyncPtr::new(xn), crate::pool::Q8Ptr::new(xq));
    let one = |j: usize| {
        // SAFETY: item j owns row j of xn and of xq
        let (x, q) = unsafe { (xp.slice(j * dm, dm), qp.slice(j * nb, nb)) };
        kops::q8k_quantize_gg(x, q);
        for v in x.iter_mut() {
            *v = to_bf16(*v);
        }
    };
    if n < 2 {
        (0..n).for_each(one)
    } else {
        crate::pool::par_for(n, &one)
    }
    prof.lap(6);
}

/// The model-wide parts: the head's mixer, the n-gram layer and the streams.
pub struct HcModel {
    pub head: Mixer,
    pub ng: Option<Ngram>,
    pub res: Vec<f32>,
    pub bufs: HcBufs,
}

impl HcModel {
    pub fn load(w: &Weights, h: &Hparams) -> Result<HcModel> {
        Ok(HcModel {
            head: Mixer::load(w, h, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", None)?,
            ng: Ngram::load(w, h)?,
            res: Vec::new(),
            bufs: HcBufs::default(),
        })
    }
}

/// x86-64 with AVX2: bf16_mm with one dot product to a lane. Each lane adds its own products, (bf16 weight x input in
/// f32) widened to f64, column after column from the first: dot_bf16_dbl_scalar's order, so the bits are x86's as
/// before. A block of tokens goes eight tokens to a register (the inputs interleaved once), four rows at a time; a lone
/// token goes eight rows to a register.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub(crate) mod x86 {
    use super::{SyncPtr, bf, dot_bf16_dbl};
    use core::arch::x86_64::*;

    /// dot_dbl_f16 of eight rows (rows r0..r0 + 8 of w, dm wide) against one token, a row to a lane: each lane's sum
    /// is dot_dbl_f16_scalar's (the one-token router).
    pub fn dot_dbl_f16_rows8(w: &[u16], dm: usize, r0: usize, x: &[f32]) -> [f32; 8] {
        assert!(w.len() >= (r0 + 8) * dm && x.len() >= dm);
        // SAFETY: AVX2 and FMA are compiled in; the assert bounds every load
        unsafe {
            let wp = w.as_ptr().add(r0 * dm);
            let h = |r: usize, i: usize| kernels::f16_to_f32(*wp.add(r * dm + i));
            let (mut lo, mut hi) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            for i in 0..dm {
                let wv = _mm256_setr_ps(h(0, i), h(1, i), h(2, i), h(3, i), h(4, i), h(5, i), h(6, i), h(7, i));
                let p = _mm256_mul_ps(wv, _mm256_set1_ps(*x.get_unchecked(i)));
                lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
                hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(p)));
            }
            let mut out = [0.0f32; 8];
            _mm_storeu_ps(out.as_mut_ptr(), _mm256_cvtpd_ps(lo));
            _mm_storeu_ps(out.as_mut_ptr().add(4), _mm256_cvtpd_ps(hi));
            out
        }
    }

    /// dot_dbl_f16 of one row against eight tokens, a token to a lane: each lane's sum is dot_dbl_f16_scalar's.
    pub fn dot_dbl_f16_x8(w: &[u16], xs: [&[f32]; 8]) -> [f32; 8] {
        let n = w.len();
        assert!(xs.iter().all(|x| x.len() >= n));
        // SAFETY: AVX2 and FMA are compiled in; i < n bounds every load
        unsafe {
            let (mut lo, mut hi) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            for i in 0..n {
                let wv = _mm256_set1_ps(kernels::f16_to_f32(*w.get_unchecked(i)));
                let xv = _mm256_setr_ps(
                    *xs[0].get_unchecked(i),
                    *xs[1].get_unchecked(i),
                    *xs[2].get_unchecked(i),
                    *xs[3].get_unchecked(i),
                    *xs[4].get_unchecked(i),
                    *xs[5].get_unchecked(i),
                    *xs[6].get_unchecked(i),
                    *xs[7].get_unchecked(i),
                );
                let p = _mm256_mul_ps(wv, xv);
                lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
                hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(p)));
            }
            let mut out = [0.0f32; 8];
            _mm_storeu_ps(out.as_mut_ptr(), _mm256_cvtpd_ps(lo));
            _mm_storeu_ps(out.as_mut_ptr().add(4), _mm256_cvtpd_ps(hi));
            out
        }
    }

    /// Rows r0..r0 + R of m against the eight tokens interleaved in xp (xp[i 8 + t] = token t's column i).
    #[inline(always)]
    unsafe fn rows_x8<const R: usize>(m: &[u16], r0: usize, cols: usize, xp: &[f32]) -> [[f32; 8]; R] {
        unsafe {
            let mut lo = [_mm256_setzero_pd(); R];
            let mut hi = [_mm256_setzero_pd(); R];
            let mp = m.as_ptr().add(r0 * cols);
            let xpp = xp.as_ptr();
            for i in 0..cols {
                let xv = _mm256_loadu_ps(xpp.add(i * 8));
                for r in 0..R {
                    let w = _mm256_set1_ps(bf(*mp.add(r * cols + i)));
                    let p = _mm256_mul_ps(w, xv);
                    lo[r] = _mm256_add_pd(lo[r], _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
                    hi[r] = _mm256_add_pd(hi[r], _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(p)));
                }
            }
            let mut out = [[0.0f32; 8]; R];
            for r in 0..R {
                _mm_storeu_ps(out[r].as_mut_ptr(), _mm256_cvtpd_ps(lo[r]));
                _mm_storeu_ps(out[r].as_mut_ptr().add(4), _mm256_cvtpd_ps(hi[r]));
            }
            out
        }
    }

    /// rows_x8 with the eight tokens already widened to f64 (xd[i 8 + t]), each weight widened once and multiplied in
    /// f64 with one fused multiply-add per four tokens. Every input is a bf16 value (as for the ARM tiles), so the
    /// product of a weight and an input is exact in f32 and in f64, and the fused f64 multiply-add rounds once, as
    /// rows_x8's f32 product widened and added does: the same bits, without the two conversions per product.
    #[inline(always)]
    unsafe fn rows_x8_f64<const R: usize>(m: &[u16], r0: usize, cols: usize, xd: &[f64]) -> [[f32; 8]; R] {
        unsafe {
            let mut lo = [_mm256_setzero_pd(); R];
            let mut hi = [_mm256_setzero_pd(); R];
            let mp = m.as_ptr().add(r0 * cols);
            let xp = xd.as_ptr();
            for i in 0..cols {
                let (xl, xh) = (_mm256_loadu_pd(xp.add(i * 8)), _mm256_loadu_pd(xp.add(i * 8 + 4)));
                for r in 0..R {
                    let w = _mm256_set1_pd(bf(*mp.add(r * cols + i)) as f64);
                    lo[r] = _mm256_fmadd_pd(w, xl, lo[r]);
                    hi[r] = _mm256_fmadd_pd(w, xh, hi[r]);
                }
            }
            let mut out = [[0.0f32; 8]; R];
            for r in 0..R {
                _mm_storeu_ps(out[r].as_mut_ptr(), _mm256_cvtpd_ps(lo[r]));
                _mm_storeu_ps(out[r].as_mut_ptr().add(4), _mm256_cvtpd_ps(hi[r]));
            }
            out
        }
    }

    /// Rows r0..r0 + 8 of m against one token x.
    #[inline(always)]
    unsafe fn rows8_one(m: &[u16], r0: usize, cols: usize, x: &[f32]) -> [f32; 8] {
        unsafe {
            let (mut lo, mut hi) = (_mm256_setzero_pd(), _mm256_setzero_pd());
            let mp = m.as_ptr().add(r0 * cols);
            for i in 0..cols {
                let w = _mm256_setr_ps(
                    bf(*mp.add(i)),
                    bf(*mp.add(cols + i)),
                    bf(*mp.add(2 * cols + i)),
                    bf(*mp.add(3 * cols + i)),
                    bf(*mp.add(4 * cols + i)),
                    bf(*mp.add(5 * cols + i)),
                    bf(*mp.add(6 * cols + i)),
                    bf(*mp.add(7 * cols + i)),
                );
                let p = _mm256_mul_ps(w, _mm256_set1_ps(*x.get_unchecked(i)));
                lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
                hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(p)));
            }
            let mut out = [0.0f32; 8];
            _mm_storeu_ps(out.as_mut_ptr(), _mm256_cvtpd_ps(lo));
            _mm_storeu_ps(out.as_mut_ptr().add(4), _mm256_cvtpd_ps(hi));
            out
        }
    }

    pub fn bf16_mm(m: &[u16], rows: usize, cols: usize, x: &[f32], y: &mut [f32], n: usize) {
        assert!(m.len() >= rows * cols && x.len() >= n * cols && y.len() >= n * rows);
        let yp = SyncPtr::new(y);
        let ng = n / 8;
        // TORC_HC_X86_F64=0: the f32 products widened (rows_x8) instead of f64 multiply-adds (rows_x8_f64)
        static F64: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| !crate::switches::is("TORC_HC_X86_F64", "0"));
        if ng > 0 && *F64 {
            // the full groups of eight tokens, interleaved and widened: group g's column i is xd[g][i 8..i 8 + 8]
            let mut xd = crate::scratch::buf::<f64>("hc.x86xd", ng * cols * 8);
            {
                let pp = SyncPtr::new(&mut xd[..]);
                crate::pool::par_for(ng, &|g| {
                    // SAFETY: item g owns group g's slice
                    let o = unsafe { pp.slice(g * cols * 8, cols * 8) };
                    for t in 0..8 {
                        let xr = &x[(g * 8 + t) * cols..(g * 8 + t + 1) * cols];
                        for i in 0..cols {
                            o[i * 8 + t] = xr[i] as f64;
                        }
                    }
                });
            }
            let xd = &xd[..];
            // items: six rows x one group; consecutive items share a group
            let nq = rows.div_ceil(6);
            crate::pool::par_for(ng * nq, &|it| {
                let (g, q) = (it / nq, it % nq);
                let (r0, nr) = (q * 6, (rows - q * 6).min(6));
                let xg = &xd[g * cols * 8..(g + 1) * cols * 8];
                macro_rules! put {
                    ($R:literal) => {{
                        // SAFETY: AVX2 and FMA are compiled in; rows r0..r0 + R exist
                        let v = unsafe { rows_x8_f64::<$R>(m, r0, cols, xg) };
                        for r in 0..$R {
                            for t in 0..8 {
                                // SAFETY: item it owns rows r0..r0 + nr of group g's tokens
                                unsafe { *yp.at((g * 8 + t) * rows + r0 + r) = v[r][t] };
                            }
                        }
                    }};
                }
                match nr {
                    6 => put!(6),
                    5 => put!(5),
                    4 => put!(4),
                    3 => put!(3),
                    2 => put!(2),
                    _ => put!(1),
                }
            });
        } else if ng > 0 {
            // the full groups of eight tokens, interleaved: group g's column i is xp[g][i 8..i 8 + 8]
            let mut xp = crate::scratch::buf::<f32>("hc.x86xp", ng * cols * 8);
            {
                let pp = SyncPtr::new(&mut xp[..]);
                crate::pool::par_for(ng, &|g| {
                    // SAFETY: item g owns group g's slice
                    let o = unsafe { pp.slice(g * cols * 8, cols * 8) };
                    for t in 0..8 {
                        let xr = &x[(g * 8 + t) * cols..(g * 8 + t + 1) * cols];
                        for i in 0..cols {
                            o[i * 8 + t] = xr[i];
                        }
                    }
                });
            }
            let xp = &xp[..];
            // items: four rows x one group; consecutive items share a group
            let nq = rows.div_ceil(4);
            crate::pool::par_for(ng * nq, &|it| {
                let (g, q) = (it / nq, it % nq);
                let (r0, nr) = (q * 4, (rows - q * 4).min(4));
                let xg = &xp[g * cols * 8..(g + 1) * cols * 8];
                macro_rules! put {
                    ($R:literal) => {{
                        // SAFETY: AVX2 and FMA are compiled in; rows r0..r0 + R exist
                        let v = unsafe { rows_x8::<$R>(m, r0, cols, xg) };
                        for r in 0..$R {
                            for t in 0..8 {
                                // SAFETY: item it owns rows r0..r0 + nr of group g's tokens
                                unsafe { *yp.at((g * 8 + t) * rows + r0 + r) = v[r][t] };
                            }
                        }
                    }};
                }
                match nr {
                    4 => put!(4),
                    3 => put!(3),
                    2 => put!(2),
                    _ => put!(1),
                }
            });
        }
        // the tokens left over (and a lone decode token): eight rows to a register, the last rows one by one
        let j0 = ng * 8;
        if j0 < n {
            let n8 = rows / 8;
            let items = n8 + !rows.is_multiple_of(8) as usize;
            crate::pool::par_for(items * (n - j0), &|it| {
                let (j, c) = (j0 + it / items, it % items);
                let xj = &x[j * cols..(j + 1) * cols];
                if c < n8 {
                    // SAFETY: AVX2 and FMA are compiled in; rows c 8..c 8 + 8 exist
                    let v = unsafe { rows8_one(m, c * 8, cols, xj) };
                    for (k, &v) in v.iter().enumerate() {
                        // SAFETY: item it owns these rows of token j
                        unsafe { *yp.at(j * rows + c * 8 + k) = v };
                    }
                } else {
                    for r in n8 * 8..rows {
                        // SAFETY: as above
                        unsafe { *yp.at(j * rows + r) = dot_bf16_dbl(&m[r * cols..(r + 1) * cols], xj) };
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ARM: the vector sigmoid stays within 3e-7 of the scalar one, from deep saturation to deep saturation.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sigmoid4_is_close() {
        use std::arch::aarch64::*;
        let mut worst = 0.0f32;
        let mut x = -100.0f32;
        while x < 100.0 {
            let xs = [x, x + 0.013, x + 0.029, x + 0.041];
            let mut got = [0.0f32; 4];
            // SAFETY: NEON is baseline on aarch64; four floats in, four out
            unsafe { vst1q_f32(got.as_mut_ptr(), sigmoid4(vld1q_f32(xs.as_ptr()))) };
            for i in 0..4 {
                worst = worst.max((got[i] - sigmoid(xs[i])).abs());
            }
            x += 0.0537;
        }
        assert!(worst < 3e-7, "worst {worst}");
    }

    /// ARM: a block through bf16_mm (tiled long rows, two-by-three tiles, short rows by pairs) gives every (row, token)
    /// dot_bf16_dbl's bits: leftover tokens, a row without a partner, columns past the last 8, the mixer shapes.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn bf16_mm_same_bits() {
        let _one = crate::pool::one_caller();
        let mut s = 0x2323_2026_1205u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for &(rows, cols, n) in &[
            (260, 8192, 50),
            (8192, 256, 17),
            (7, 2048, 11),
            (9, 256, 10),
            (6, 1030, 9),
            (5, 100, 9),
            (260, 8192, 8),
            (64, 256, 3),
        ] {
            let m: Vec<u16> = (0..rows * cols).map(|_| (to_bf16(rnd() * 0.05).to_bits() >> 16) as u16).collect();
            let x: Vec<f32> = (0..n * cols).map(|_| to_bf16(rnd() * 3.0)).collect();
            let mut y = vec![0.0f32; n * rows];
            bf16_mm(&m, rows, cols, &x, &mut y, n);
            for j in 0..n {
                for r in 0..rows {
                    let want = dot_bf16_dbl(&m[r * cols..(r + 1) * cols], &x[j * cols..(j + 1) * cols]);
                    assert_eq!(
                        y[j * rows + r].to_bits(),
                        want.to_bits(),
                        "rows {rows} cols {cols} n {n}: row {r} token {j}"
                    );
                }
            }
        }
    }

    /// The x86 bf16_mm gives every (row, token) the bits of dot_bf16_dbl, for blocks with and without leftover tokens,
    /// lone tokens, row counts that are not multiples of 4 or 8, and the mixer shapes.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[test]
    fn x86_bf16_mm_same_bits() {
        let _one = crate::pool::one_caller();
        let mut s = 0x77aa_2026_1205u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for &(rows, cols, n) in
            &[(260, 8192, 19), (8192, 256, 16), (13, 100, 1), (7, 33, 9), (260, 8192, 1), (128, 2048, 8)]
        {
            let m: Vec<u16> = (0..rows * cols).map(|_| (to_bf16(rnd() * 0.05).to_bits() >> 16) as u16).collect();
            let x: Vec<f32> = (0..n * cols).map(|_| to_bf16(rnd() * 3.0)).collect();
            let mut y = vec![0.0f32; n * rows];
            x86::bf16_mm(&m, rows, cols, &x, &mut y, n);
            for j in 0..n {
                for r in 0..rows {
                    let want = dot_bf16_dbl(&m[r * cols..(r + 1) * cols], &x[j * cols..(j + 1) * cols]);
                    assert_eq!(
                        y[j * rows + r].to_bits(),
                        want.to_bits(),
                        "rows {rows} cols {cols} n {n}: row {r} token {j}"
                    );
                }
            }
        }
    }

    /// The x86 router dot (eight tokens to a register) gives each token dot_dbl_f16's bits.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[test]
    fn x86_router_same_bits() {
        let mut s = 0x5eed_2026_1205u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for n in [2048usize, 7, 1] {
            for _ in 0..20 {
                let w: Vec<u16> = (0..n).map(|_| kernels::ops::fp32_to_fp16(to_bf16(rnd() * 0.1))).collect();
                let xs: Vec<Vec<f32>> = (0..8).map(|_| (0..n).map(|_| rnd() * 2.0).collect()).collect();
                let got = x86::dot_dbl_f16_x8(&w, std::array::from_fn(|t| &xs[t][..]));
                for t in 0..8 {
                    assert_eq!(got[t].to_bits(), dot_dbl_f16(&w, &xs[t]).to_bits(), "n {n} token {t}");
                }
            }
        }
    }

    /// The one-token x86 router (eight rows to a register) gives each row dot_dbl_f16's bits.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[test]
    fn x86_router_rows_same_bits() {
        let mut s = 0x0a0b_2026_1205u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for dm in [2048usize, 5, 1] {
            let rows = 24;
            let w: Vec<u16> = (0..rows * dm).map(|_| kernels::ops::fp32_to_fp16(to_bf16(rnd() * 0.1))).collect();
            let x: Vec<f32> = (0..dm).map(|_| rnd() * 2.0).collect();
            for r0 in [0usize, 8, 16] {
                let got = x86::dot_dbl_f16_rows8(&w, dm, r0, &x);
                for k in 0..8 {
                    let want = dot_dbl_f16(&w[(r0 + k) * dm..(r0 + k + 1) * dm], &x);
                    assert_eq!(got[k].to_bits(), want.to_bits(), "dm {dm} row {}", r0 + k);
                }
            }
        }
    }

    #[test]
    fn bf16_rounding() {
        assert_eq!(to_bf16(1.0), 1.0);
        // 1 + 2^-8 is a tie between 1 and 1 + 2^-7, and rounds to even (1)
        assert_eq!(to_bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(to_bf16(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
        assert!(to_bf16(f32::NAN).is_nan());
    }

    #[test]
    fn double_dots_agree_with_plain_sums() {
        let x: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let y: Vec<f32> = (0..37).map(|i| (i as f32 * 0.11).cos()).collect();
        let r: f64 = x.iter().zip(&y).map(|(a, b)| (a * b) as f64).sum();
        assert!((dot_dbl(&x, &y) as f64 - r).abs() < 1e-6);
    }
}
