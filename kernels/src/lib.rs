//! torc-kernels - the quantised kernels.
//!
//! Every path for a quant type (one vector or many, any rows a pass, SMMLA, VNNI) gives the same bits. The integer
//! parts are exact in any order, and the float parts keep a fixed order of operations, with fused multiply-adds only
//! where that order names them. The parity tests (tests/parity.rs) hold the paths to the same bits, and each product
//! to within float rounding of the type's definition.

/// The first len entries of an uninitialised stack buffer, zeroed. This lets a kernel keep its accumulators on the
/// stack without zeroing the whole buffer on every call - zeroing SMMLA's 16 KB array for each 16-row task cost more
/// than reading the weights the task needed at 2-3 vectors. All-zero bits are 0.0 in every lane of the vector types.
///
/// # Safety
/// len <= N, and T must be a plain vector type for which all-zero bits are a valid value.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn zeroed_prefix<T, const N: usize>(s: &mut core::mem::MaybeUninit<[T; N]>, len: usize) -> &mut [T] {
    assert!(len <= N);
    let p = s.as_mut_ptr().cast::<T>();
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe {
        core::ptr::write_bytes(p, 0, len);
        core::slice::from_raw_parts_mut(p, len)
    }
}

pub mod ops;
pub mod platform;
pub mod quant;
pub mod switches;

// short paths for the model crate (kernels::neon, kernels::x86mm, kernels::q8k, ...)
pub use platform::cpu::{fvec, mix};
#[cfg(target_arch = "aarch64")]
pub use platform::cpu::{neon, neon_mm};
#[cfg(target_arch = "x86_64")]
pub use platform::cpu::{x86, x86_gemm};
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
pub use platform::cpu::{x86dot, x86mm};
pub use quant::bf16::*;
pub use quant::f16::*;
pub use quant::iq1_m::*;
pub use quant::iq2_s::*;
pub use quant::iq2_xs::*;
pub use quant::iq2_xxs::*;
pub use quant::iq3_s::*;
pub use quant::iq3_xxs::*;
pub use quant::iq4::*;
pub use quant::iqgrid::*;
pub use quant::mxfp4::*;
pub use quant::q2_0::*;
pub use quant::q2_k::*;
pub use quant::q3_k::*;
pub use quant::q4_0::*;
pub use quant::q4_k::*;
pub use quant::q8_k::*;
pub use quant::{dequant, iq1s_grid, iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid, iq3xxs_grid, ksigns, lay, q8k};

/// A Q4_0 dot product, using the fastest kernel this CPU has.
pub fn q4_0_dot(w: &[u8], x: &[Groups32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: FEAT_DotProd was just detected; the kernel asserts w's length itself
        return unsafe { neon::q4_0_dot(w, x) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: AVX2, FMA and F16C were just detected; the kernel asserts w's length itself
        return unsafe { x86::q4_0_dot(w, x) };
    }
    q4_0_dot_scalar(w, x)
}

/// Q4_0 matrix times one vector: y[r] is the dot product of weight row r (row_bytes bytes from w[r * row_bytes]) with
/// x.
pub fn q4_0_dot_rows(w: &[u8], row_bytes: usize, x: &[Groups32], y: &mut [f32]) {
    for (r, out) in y.iter_mut().enumerate() {
        *out = q4_0_dot(&w[r * row_bytes..(r + 1) * row_bytes], x);
    }
}

#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
pub use platform::npu::ggml;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
pub use platform::npu::split as npu;

/// One token of the gated delta rule with the state held as sigma x S' (TORC_REC_SIGMA; the idea is abliter8's
/// Qwen4Snap35B, IP-549 step 13, MIT): a token's decay alpha only changes sigma, so a row costs one pass of a load, one
/// fused multiply-add for the previous token's update, two for this token's products and a store, where the plain
/// step (delta_rule_f32) makes two passes. For each of rows = v.len() rows j: x = S'_j + cp[j] kp (the previous token's
/// pending update; cp is zero for none), times `fold` when it is not 1 (sigma folded into S', so sigma restarts at 1),
/// stored; then with ak = x . k and aq = x . q: d = (v[j] - sigma ak) beta, c[j] = d / sigma (this token's pending
/// update) and o[j] = (sigma aq + d kq) q_scale, kq = k . q. The state is read from src when one is given. Plain Rust;
/// on ARM64 the NEON kernel below. Not bit-identical to delta_rule_f32 (rounding level): checked by KL.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_f32_sigma(
    src: Option<&[f32]>,
    state: &mut [f32],
    kp: &[f32],
    cp: &[f32],
    fold: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    sigma: f32,
    kq: f32,
    q_scale: f32,
    o: &mut [f32],
    c: &mut [f32],
    dim: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if dim.is_multiple_of(16) {
        neon::delta_rule_f32_sigma(src, state, kp, cp, fold, q, k, v, beta, sigma, kq, q_scale, o, c, dim);
        return;
    }
    for j in 0..v.len() {
        let r = &mut state[j * dim..(j + 1) * dim];
        if let Some(s) = src {
            r.copy_from_slice(&s[j * dim..(j + 1) * dim]);
        }
        let (mut ak, mut aq) = (0.0f32, 0.0f32);
        for p in 0..dim {
            let mut x = cp[j].mul_add(kp[p], r[p]);
            if fold != 1.0 {
                x *= fold;
            }
            r[p] = x;
            ak = x.mul_add(k[p], ak);
            aq = x.mul_add(q[p], aq);
        }
        let d = (v[j] - sigma * ak) * beta;
        c[j] = d / sigma;
        o[j] = sigma.mul_add(aq, d * kq) * q_scale;
    }
}

/// The end of a block in delta_rule_f32_sigma's form: each row's pending update, then sigma folded in, so the state is
/// the plain S again.
pub fn delta_rule_f32_sigma_end(state: &mut [f32], kp: &[f32], cp: &[f32], sigma: f32, dim: usize) {
    for (j, r) in state.chunks_exact_mut(dim).take(cp.len()).enumerate() {
        for p in 0..dim {
            r[p] = cp[j].mul_add(kp[p], r[p]) * sigma;
        }
    }
}

/// One step of the gated DeltaNet recurrence over rows = v.len() rows of an f32 state (qwen4exp's), in the NEON
/// kernel's lane order. For each row, 16 elements are handled per step in four 4-lane accumulators (lane l holds
/// elements i + 4l to i + 4l + 3, and an 8-element tail uses l = 0 and 1): r = r * alpha, then a[l] = fma(r, k, a[l]).
/// The lanes are summed as hsum4x2 does, (0 + 2) + (1 + 3), to give sk; then d = (v - sk) * beta, r = fma(d, k, r) and
/// a[l] = fma(r, q, a[l]), and the output is the lane sum of a[l] times q_scale. The state is read from `src` when one
/// is given (a revertible block's base) and written to `state`; otherwise it is updated in place. This is plain Rust
/// that matches the NEON kernel lane for lane.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_f32_scalar(
    src: Option<&[f32]>,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    assert!(dim.is_multiple_of(8));
    // hsum4x2(a, b): s = a + b lane by lane, then (s0 + s2) + (s1 + s3)
    let hsum = |a: &[[f32; 4]; 4]| {
        let x = [a[0][0] + a[2][0], a[0][1] + a[2][1], a[0][2] + a[2][2], a[0][3] + a[2][3]];
        let y = [a[1][0] + a[3][0], a[1][1] + a[3][1], a[1][2] + a[3][2], a[1][3] + a[3][3]];
        let s = [x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3]];
        (s[0] + s[2]) + (s[1] + s[3])
    };
    let steps = |dim: usize| {
        let full = dim / 16 * 16;
        let mut v: Vec<(usize, usize)> = (0..full).step_by(16).flat_map(|i| (0..4).map(move |l| (i, l))).collect();
        for i in (full..dim).step_by(8) {
            v.push((i, 0));
            v.push((i, 1));
        }
        v
    };
    let st = steps(dim);
    for j in 0..v.len() {
        let r = &mut state[j * dim..(j + 1) * dim];
        if let Some(s) = src {
            r.copy_from_slice(&s[j * dim..(j + 1) * dim]);
        }
        let mut a = [[0.0f32; 4]; 4];
        for &(i, l) in &st {
            for e in 0..4 {
                let p = i + 4 * l + e;
                r[p] *= alpha;
                a[l][e] = r[p].mul_add(k[p], a[l][e]);
            }
        }
        let sk = hsum(&a);
        let d = (v[j] - sk) * beta;
        let mut a = [[0.0f32; 4]; 4];
        for &(i, l) in &st {
            for e in 0..4 {
                let p = i + 4 * l + e;
                r[p] = d.mul_add(k[p], r[p]);
                a[l][e] = r[p].mul_add(q[p], a[l][e]);
            }
        }
        o[j] = hsum(&a) * q_scale;
    }
}

/// The decode-step kernel on arm64: hand-written NEON mirroring `delta_rule_h_kda_portable`
/// BIT-EXACTLY, not just within tolerance. The portable buckets a[h][l] are indexed by
/// h=(i/8)%2 and l=i%8; feeding i ascending in 16-element blocks means bucket (h,l) accumulates
/// exactly the elements i = 8h+l (mod 16) in ascending order — which is what lane l of NEON
/// accumulator A(h,l) sees when each block updates the four accumulators whole. `vfma` and
/// `mul_add` are both single-rounded; `fcvtl` is exact and `fcvtn` matches the manual RTNE of
/// `q8k::f32_to_f16` (pinned by fuzz tests in `kda_bitexact_tests`, since portable x86 uses the
/// manual converter). The scalar build pays for this kernel as libm `fma` calls — this is the
/// decode path's `conv+gdn+norm` phase.
#[cfg(target_arch = "aarch64")]
pub fn delta_rule_h_kda(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    use core::arch::aarch64::*;
    assert!(dim.is_multiple_of(16) && state.len() >= v.len() * dim && o.len() >= v.len() && alpha.len() >= dim);
    assert!(q.len() >= dim && k.len() >= dim);
    let mut r = vec![0.0f32; dim];
    for j in 0..v.len() {
        let row = &mut state[j * dim..(j + 1) * dim];
        // SAFETY: NEON is baseline on aarch64; every load and store covers i..i + 16 <= dim (dim a multiple of 16),
        // inside row (dim long), r (dim), and q, k and alpha (at least dim, asserted above)
        unsafe {
            // A(h,l): buckets a[h][0..4] and a[h][4..8] as one vector pair each
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            for i in (0..dim).step_by(16) {
                let h = vld1q_u16(row.as_ptr().add(i));
                let (h0, h1) = (gdn_vec::fcvtl(vget_low_u16(h)), gdn_vec::fcvtl(vget_high_u16(h)));
                let h = vld1q_u16(row.as_ptr().add(i + 8));
                let (h2, h3) = (gdn_vec::fcvtl(vget_low_u16(h)), gdn_vec::fcvtl(vget_high_u16(h)));
                let (k0, k1) = (vld1q_f32(k.as_ptr().add(i)), vld1q_f32(k.as_ptr().add(i + 4)));
                let (k2, k3) = (vld1q_f32(k.as_ptr().add(i + 8)), vld1q_f32(k.as_ptr().add(i + 12)));
                let (g0, g1) = (vld1q_f32(alpha.as_ptr().add(i)), vld1q_f32(alpha.as_ptr().add(i + 4)));
                let (g2, g3) = (vld1q_f32(alpha.as_ptr().add(i + 8)), vld1q_f32(alpha.as_ptr().add(i + 12)));
                // r = f16(h) * alpha, kept for the second sweep (same order as the portable r[i])
                let (r0, r1) = (vmulq_f32(h0, g0), vmulq_f32(h1, g1));
                let (r2, r3) = (vmulq_f32(h2, g2), vmulq_f32(h3, g3));
                vst1q_f32(r.as_mut_ptr().add(i), r0);
                vst1q_f32(r.as_mut_ptr().add(i + 4), r1);
                vst1q_f32(r.as_mut_ptr().add(i + 8), r2);
                vst1q_f32(r.as_mut_ptr().add(i + 12), r3);
                a0 = vfmaq_f32(a0, r0, k0);
                a1 = vfmaq_f32(a1, r1, k1);
                a2 = vfmaq_f32(a2, r2, k2);
                a3 = vfmaq_f32(a3, r3, k3);
            }
            // hsum: s[l] = a[0][l] + a[1][l]; t[l] = s[l] + s[l + 4]; (t0 + t2) + (t1 + t3)
            let s = vaddq_f32(vaddq_f32(a0, a2), vaddq_f32(a1, a3));
            let (t0, t1) = (vgetq_lane_f32(s, 0), vgetq_lane_f32(s, 1));
            let (t2, t3) = (vgetq_lane_f32(s, 2), vgetq_lane_f32(s, 3));
            let d = (v[j] - ((t0 + t2) + (t1 + t3))) * beta;
            let bd = vdupq_n_f32(d);
            let (mut b0, mut b1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b2, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            for i in (0..dim).step_by(16) {
                let (k0, k1) = (vld1q_f32(k.as_ptr().add(i)), vld1q_f32(k.as_ptr().add(i + 4)));
                let (k2, k3) = (vld1q_f32(k.as_ptr().add(i + 8)), vld1q_f32(k.as_ptr().add(i + 12)));
                let (r0, r1) = (vld1q_f32(r.as_ptr().add(i)), vld1q_f32(r.as_ptr().add(i + 4)));
                let (r2, r3) = (vld1q_f32(r.as_ptr().add(i + 8)), vld1q_f32(r.as_ptr().add(i + 12)));
                // x = d*k + r: vfmaq(acc, b, c) = acc + b*c, so the accumulator slot must hold r
                let (x0, x1) = (vfmaq_f32(r0, bd, k0), vfmaq_f32(r1, bd, k1));
                let (x2, x3) = (vfmaq_f32(r2, bd, k2), vfmaq_f32(r3, bd, k3));
                vst1_u16(row.as_mut_ptr().add(i), gdn_vec::fcvtn(x0));
                vst1_u16(row.as_mut_ptr().add(i + 4), gdn_vec::fcvtn(x1));
                vst1_u16(row.as_mut_ptr().add(i + 8), gdn_vec::fcvtn(x2));
                vst1_u16(row.as_mut_ptr().add(i + 12), gdn_vec::fcvtn(x3));
                let (q0, q1) = (vld1q_f32(q.as_ptr().add(i)), vld1q_f32(q.as_ptr().add(i + 4)));
                let (q2, q3) = (vld1q_f32(q.as_ptr().add(i + 8)), vld1q_f32(q.as_ptr().add(i + 12)));
                b0 = vfmaq_f32(b0, x0, q0);
                b1 = vfmaq_f32(b1, x1, q1);
                b2 = vfmaq_f32(b2, x2, q2);
                b3 = vfmaq_f32(b3, x3, q3);
            }
            let s = vaddq_f32(vaddq_f32(b0, b2), vaddq_f32(b1, b3));
            let (t0, t1) = (vgetq_lane_f32(s, 0), vgetq_lane_f32(s, 1));
            let (t2, t3) = (vgetq_lane_f32(s, 2), vgetq_lane_f32(s, 3));
            o[j] = ((t0 + t2) + (t1 + t3)) * q_scale;
        }
    }
}

// Aarch64's delta_rule_h_kda is the NEON fn above; on x86-64 an AVX2 twin mirrors the portable
// bucket order bit for bit (kda_x86_bitexact_tests pins it), with the portable loop as fallback
// on a CPU without FMA/F16C.
#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_h_kda(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if dim.is_multiple_of(16)
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: the if above checked the features
        unsafe { delta_rule_h_kda_avx2(state, q, k, v, alpha, beta, q_scale, o, dim) };
        return;
    }
    delta_rule_h_kda_portable(state, q, k, v, alpha, beta, q_scale, o, dim)
}

/// delta_rule_f32_scalar using the fastest kernel this CPU has: NEON on ARM64 (four rows a pass) and AVX2 on x86-64,
/// both giving the same bits.
#[allow(clippy::too_many_arguments, unused_mut)]
pub fn delta_rule_f32(
    src: Option<&[f32]>,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if dim.is_multiple_of(16) {
        neon::delta_rule_f32(src, state, q, k, v, alpha, beta, q_scale, o, dim);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if dim.is_multiple_of(16)
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: the if above checked the features
        unsafe { x86::delta_rule_f32(src, state, q, k, v, alpha, beta, q_scale, o, dim) };
        return;
    }
    delta_rule_f32_scalar(src, state, q, k, v, alpha, beta, q_scale, o, dim)
}

/// One step of the KDA recurrence (bailingmoe3 / Ling): the same delta rule as delta_rule_h_scalar, but the decay is a
/// vector over the state's columns: column i of every row decays by alpha[i] (ggml's gated_delta_net with a per-channel
/// gate, exp(g) precomputed). Portable Rust; no native kernel takes it yet.
#[allow(clippy::too_many_arguments)]
// Semantics: mul_add lowers to a correctly-rounded FMA on both reference targets (x86-64-v3
// vfmadd; aarch64 scalar fmadd is in the v8.0 base), so this twin is the bit reference on either
// ISA — the NEON twin below must match it bit for bit (kda_bitexact_tests pins exactly that).
pub fn delta_rule_h_kda_portable(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    assert!(dim.is_multiple_of(16) && state.len() >= v.len() * dim && o.len() >= v.len() && alpha.len() >= dim);
    // hsum8(a0 + a1): lanes l and l + 4 of the 8-lane sum, then (0 + 2) + (1 + 3)
    let hsum = |a: &[[f32; 8]; 2]| {
        let s: [f32; 8] = std::array::from_fn(|l| a[0][l] + a[1][l]);
        let t: [f32; 4] = std::array::from_fn(|l| s[l] + s[l + 4]);
        (t[0] + t[2]) + (t[1] + t[3])
    };
    let mut r = vec![0.0f32; dim];
    for j in 0..v.len() {
        let row = &mut state[j * dim..(j + 1) * dim];
        let mut a = [[0.0f32; 8]; 2];
        for i in 0..dim {
            r[i] = f16_to_f32(row[i]) * alpha[i];
            let (h, l) = ((i / 8) % 2, i % 8);
            a[h][l] = r[i].mul_add(k[i], a[h][l]);
        }
        let d = (v[j] - hsum(&a)) * beta;
        let mut a = [[0.0f32; 8]; 2];
        for i in 0..dim {
            let x = d.mul_add(k[i], r[i]);
            row[i] = q8k::f32_to_f16(x);
            let (h, l) = ((i / 8) % 2, i % 8);
            a[h][l] = x.mul_add(q[i], a[h][l]);
        }
        o[j] = hsum(&a) * q_scale;
    }
}

// x86-64 twin of the portable step. Two 8-lane accumulator chains in AVX2 registers with the
// portable bucket order: row element i rides accumulator (i / 16) % 2, lane i % 8, accumulated in
// ascending i; the fold is lanes (l, l + 4) then (0 + 2) + (1 + 3). mul_add lowers to a
// single-rounded vfmadd and the f16 load/store to F16C exact-expand / RTNE-pack, so this is
// bit-identical to delta_rule_h_kda_portable — kda_x86_bitexact_tests pins exactly that.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,sse3")]
#[allow(unsafe_op_in_unsafe_fn)] // whole-kernel body is one unsafe contract; calls read bare
unsafe fn delta_rule_h_kda_avx2(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    use core::arch::x86_64::*;
    assert!(dim.is_multiple_of(16) && state.len() >= v.len() * dim && o.len() >= v.len() && alpha.len() >= dim);
    // _MM_SHUFFLE(1, 0, 3, 2): swap the 128-bit halves; not a stable const fn, so spelled out
    const SHUF_LOHI: i32 = (1 << 6) | (3 << 2) | 2; // = _MM_SHUFFLE(1, 0, 3, 2) = 78
    // fold an 8-lane register exactly like the portable hsum: s = lo + hi halves, then (0 + 2) + (1 + 3)
    #[inline(always)]
    unsafe fn hsum8(a0: __m256, a1: __m256) -> f32 {
        let s = _mm256_add_ps(a0, a1);
        let t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
        let sh = _mm_shuffle_ps(t, t, SHUF_LOHI);
        let u = _mm_add_ps(t, sh);
        _mm_cvtss_f32(_mm_add_ss(u, _mm_movehdup_ps(u)))
    }
    const RTNE: i32 = _MM_FROUND_TO_NEAREST_INT; // 0: this stdarch only accepts the 0..3 rounding encodings
    let mut r = vec![0.0f32; dim];
    for j in 0..v.len() {
        let row = &mut state[j * dim..(j + 1) * dim];
        // pass 1: r = row * alpha; a0/a1 accumulate (r * k) by bucket
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for i in (0..dim).step_by(16) {
            let h0 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
            let h1 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i + 8) as *const __m128i));
            let r0 = _mm256_mul_ps(h0, _mm256_loadu_ps(alpha.as_ptr().add(i)));
            let r1 = _mm256_mul_ps(h1, _mm256_loadu_ps(alpha.as_ptr().add(i + 8)));
            _mm256_storeu_ps(r.as_mut_ptr().add(i), r0);
            _mm256_storeu_ps(r.as_mut_ptr().add(i + 8), r1);
            a0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(k.as_ptr().add(i)), a0);
            a1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(k.as_ptr().add(i + 8)), a1);
        }
        let d = _mm256_set1_ps((v[j] - hsum8(a0, a1)) * beta);
        // pass 2: row = f16(d * k + r); b0/b1 accumulate (x * q) by bucket
        let (mut b0, mut b1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for i in (0..dim).step_by(16) {
            let r0 = _mm256_loadu_ps(r.as_ptr().add(i));
            let r1 = _mm256_loadu_ps(r.as_ptr().add(i + 8));
            let x0 = _mm256_fmadd_ps(d, _mm256_loadu_ps(k.as_ptr().add(i)), r0);
            let x1 = _mm256_fmadd_ps(d, _mm256_loadu_ps(k.as_ptr().add(i + 8)), r1);
            _mm_storeu_si128(row.as_mut_ptr().add(i) as *mut __m128i, _mm256_cvtps_ph(x0, RTNE));
            _mm_storeu_si128(row.as_mut_ptr().add(i + 8) as *mut __m128i, _mm256_cvtps_ph(x1, RTNE));
            b0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(q.as_ptr().add(i)), b0);
            b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(q.as_ptr().add(i + 8)), b1);
        }
        o[j] = hsum8(b0, b1) * q_scale;
    }
}

// Vector primitives for the chunked KDA kernel: a portable and a NEON implementation of each, same names, selected
// by target. The NEON helpers fix their lane grouping and combine order so one run is bit-stable across threads and
// chunk groupings (the house parity rule); the sums reassociate against the scalar form, which is allowed here
// because the chunked path is already not bit-identical to the sequential kernel — the contract is the tolerance
// test gdn_tests::gdn_chunk_kda_matches_sequential against a float64 golden.
mod gdn_vec {
    #![allow(unsafe_op_in_unsafe_fn)] // whole-kernel bodies are one unsafe contract; calls read bare
    use crate::{f16_to_f32, q8k::f32_to_f16};

    // ---- portable (fallback for anything that is neither NEON baseline nor x86-64 v3)
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn mulv(a: &[f32], b: &[f32], out: &mut [f32]) {
        for i in 0..out.len() {
            out[i] = a[i] * b[i];
        }
    }
    /// acc[i] *= b[i] in place
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn mulmev(acc: &mut [f32], b: &[f32]) {
        for i in 0..acc.len() {
            acc[i] *= b[i];
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn dotv(a: &[f32], b: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for i in 0..a.len() {
            s = a[i].mul_add(b[i], s);
        }
        s
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn dot3v(a: &[f32], b: &[f32], r: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for i in 0..a.len() {
            s = (a[i] * b[i]).mul_add(r[i], s);
        }
        s
    }
    /// fp16 row against an f32 row
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn dothv(row: &[u16], b: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for i in 0..row.len() {
            s = f16_to_f32(row[i]).mul_add(b[i], s);
        }
        s
    }
    /// dst[i] += a * src[i]
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn axpyv(dst: &mut [f32], src: &[f32], a: f32) {
        for i in 0..dst.len() {
            dst[i] = a.mul_add(src[i], dst[i]);
        }
    }
    /// state row close: row[i] = f16(f32(row[i]) * glast[i] + sum_t dv[t * dv_pitch + j] * tail[t * dv_pitch + i])
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline]
    pub fn closev(row: &mut [u16], glast: &[f32], dv: &[f32], dv_pitch: usize, j: usize, tail: &[f32], c: usize) {
        for i in 0..row.len() {
            let mut x = f16_to_f32(row[i]) * glast[i];
            for t in 0..c {
                x = dv[t * dv_pitch + j].mul_add(tail[t * dv_pitch + i], x);
            }
            row[i] = f32_to_f16(x);
        }
    }

    // ---- x86-64 (AVX2/FMA/F16C). The dot primitives keep 16 accumulator chains — row element
    // i rides chain i % 16, ascending — and fold them with one fixed tree: (c_l + c_(l+8)) for
    // l in 0..8, then (s_l + s_(l+4)) for l in 0..4, then (t0 + t2) + (t1 + t3). That is the
    // same bucket shape the decode kernel and its bit-exactness fuzz use, but it is NOT the
    // order the single-chain portable fallback or the NEON chunk dots use: chunk results may
    // drift by ULPs across ISA/build paths exactly as they always have, which is why the chunk
    // kernels carry the documented tolerance contract (gdn_chunk_*_matches_sequential pin the
    // bound). Decode (delta_rule_h_kda_avx2) stays bit-exact to the portable reference.
    // The .cargo baseline enables avx2+fma+f16c for every x86 build; detect() in the dispatchers
    // keeps a hand-built binary without them from faulting.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn hsum16(c0: core::arch::x86_64::__m256, c1: core::arch::x86_64::__m256) -> f32 {
        use core::arch::x86_64::*;
        // _MM_SHUFFLE(1, 0, 3, 2): swap the 64-bit halves; not a stable const fn, so spelled out
        const SHUF_LOHI: i32 = (1 << 6) | (3 << 2) | 2; // = 78
        unsafe {
            let s = _mm256_add_ps(c0, c1); // c_l + c_(l+8), l in 0..8
            let t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s)); // s_l + s_(l+4)
            let sh = _mm_shuffle_ps(t, t, SHUF_LOHI);
            let a = _mm_add_ps(t, sh);
            _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)))
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn mulv(a: &[f32], b: &[f32], out: &mut [f32]) {
        use core::arch::x86_64::*;
        let n = out.len();
        assert!(a.len() >= n && b.len() >= n);
        // SAFETY: the build targets x86-64-v3 (.cargo/config.toml: AVX2, FMA, F16C); every vector load and store
        // covers i..i + 8 <= n or i..i + 4 <= n, inside a, b and out (asserted above)
        unsafe {
            let (mut i, ap, bp, op) = (0usize, a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
            while i + 8 <= n {
                _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))));
                i += 8;
            }
            while i + 4 <= n {
                _mm_storeu_ps(op.add(i), _mm_mul_ps(_mm_loadu_ps(ap.add(i)), _mm_loadu_ps(bp.add(i))));
                i += 4;
            }
            while i < n {
                out[i] = a[i] * b[i];
                i += 1;
            }
        }
    }
    /// acc[i] *= b[i] in place
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn mulmev(acc: &mut [f32], b: &[f32]) {
        use core::arch::x86_64::*;
        assert!(b.len() >= acc.len());
        // SAFETY: x86-64-v3 build (see mulv); every vector load and store covers i..i + 8 <= n, inside acc and b
        unsafe {
            let n = acc.len();
            let mut i = 0usize;
            while i + 8 <= n {
                _mm256_storeu_ps(
                    acc.as_mut_ptr().add(i),
                    _mm256_mul_ps(_mm256_loadu_ps(acc.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i))),
                );
                i += 8;
            }
            while i < n {
                acc[i] *= b[i];
                i += 1;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn dotv(a: &[f32], b: &[f32]) -> f32 {
        assert!(b.len() >= a.len());
        // SAFETY: dot_common's contract: b holds at least a's length (asserted)
        unsafe { dot_common(a, b, None) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn dot3v(a: &[f32], b: &[f32], r: &[f32]) -> f32 {
        assert!(b.len() >= a.len() && r.len() >= a.len());
        // SAFETY: dot_common's contract: b and r hold at least a's length (asserted)
        unsafe { dot_common(a, b, Some(r)) }
    }
    /// The two dot shapes share one walk: 16 chain accumulators, row element i riding chain
    /// i % 16 in ascending order (c0 = chains 0..8, c1 = chains 8..16). dotv FMAs a * b into
    /// the chain; dot3v forms the roundable product a * b first and FMAs that with r — exactly
    /// the portable loops' mul_add placement, so each chain accumulates the same rounded
    /// addends in the same order. The sub-16 tail (only reachable for lengths that are not
    /// multiples of 16; the chunk kernels always use multiples of 16) continues each chain
    /// through a stack array, keeping the ascending order per chain.
    ///
    /// # Safety
    /// b, and r when given, hold at least a.len() values (the vector loads read them by pointer up to a.len()).
    #[cfg(target_arch = "x86_64")]
    unsafe fn dot_common(a: &[f32], b: &[f32], r: Option<&[f32]>) -> f32 {
        use core::arch::x86_64::*;
        let n = a.len();
        let (mut c0, mut c1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0usize;
        while i + 16 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let av2 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let bv2 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            match r {
                None => {
                    c0 = _mm256_fmadd_ps(av, bv, c0);
                    c1 = _mm256_fmadd_ps(av2, bv2, c1);
                }
                Some(rr) => {
                    c0 = _mm256_fmadd_ps(_mm256_mul_ps(av, bv), _mm256_loadu_ps(rr.as_ptr().add(i)), c0);
                    c1 = _mm256_fmadd_ps(_mm256_mul_ps(av2, bv2), _mm256_loadu_ps(rr.as_ptr().add(i + 8)), c1);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            match r {
                None => c0 = _mm256_fmadd_ps(av, bv, c0),
                Some(rr) => c0 = _mm256_fmadd_ps(_mm256_mul_ps(av, bv), _mm256_loadu_ps(rr.as_ptr().add(i)), c0),
            }
            i += 8;
        }
        if i < n {
            let mut acc = [0.0f32; 16];
            _mm256_storeu_ps(acc.as_mut_ptr(), c0);
            _mm256_storeu_ps(acc.as_mut_ptr().add(8), c1);
            while i < n {
                let j = i % 16;
                acc[j] = match r {
                    None => a[i].mul_add(b[i], acc[j]),
                    Some(rr) => (a[i] * b[i]).mul_add(rr[i], acc[j]),
                };
                i += 1;
            }
            c0 = _mm256_loadu_ps(acc.as_ptr());
            c1 = _mm256_loadu_ps(acc.as_ptr().add(8));
        }
        hsum16(c0, c1)
    }
    /// fp16 row against an f32 row: same 16-chain walk, f16 lanes expand exactly through F16C.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn dothv(row: &[u16], b: &[f32]) -> f32 {
        use core::arch::x86_64::*;
        let n = row.len();
        assert!(b.len() >= n);
        // SAFETY: x86-64-v3 build (see mulv); the vector loads cover i..i + 16 or i..i + 8 <= n of row and b, and the
        // tail is read by index
        unsafe {
            let (mut c0, mut c1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut i = 0usize;
            while i + 16 <= n {
                let h0 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
                let h1 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i + 8) as *const __m128i));
                c0 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(b.as_ptr().add(i)), c0);
                c1 = _mm256_fmadd_ps(h1, _mm256_loadu_ps(b.as_ptr().add(i + 8)), c1);
                i += 16;
            }
            if i + 8 <= n {
                let h0 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i) as *const __m128i));
                c0 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(b.as_ptr().add(i)), c0);
                i += 8;
            }
            if i < n {
                let mut acc = [0.0f32; 16];
                _mm256_storeu_ps(acc.as_mut_ptr(), c0);
                _mm256_storeu_ps(acc.as_mut_ptr().add(8), c1);
                while i < n {
                    let j = i % 16;
                    acc[j] = f16_to_f32(row[i]).mul_add(b[i], acc[j]);
                    i += 1;
                }
                c0 = _mm256_loadu_ps(acc.as_ptr());
                c1 = _mm256_loadu_ps(acc.as_ptr().add(8));
            }
            hsum16(c0, c1)
        }
    }
    /// dst[i] += a * src[i]
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn axpyv(dst: &mut [f32], src: &[f32], a: f32) {
        use core::arch::x86_64::*;
        assert!(src.len() >= dst.len());
        // SAFETY: x86-64-v3 build (see mulv); every vector load and store covers i..i + 8 <= n, inside dst and src
        unsafe {
            let n = dst.len();
            let (va, mut i) = (_mm256_set1_ps(a), 0usize);
            while i + 8 <= n {
                _mm256_storeu_ps(
                    dst.as_mut_ptr().add(i),
                    _mm256_fmadd_ps(va, _mm256_loadu_ps(src.as_ptr().add(i)), _mm256_loadu_ps(dst.as_ptr().add(i))),
                );
                i += 8;
            }
            while i < n {
                dst[i] = a.mul_add(src[i], dst[i]);
                i += 1;
            }
        }
    }
    /// state row close: row[i] = f16(f32(row[i]) * glast[i] + sum_t dv[t * dv_pitch + j] * tail[t * dv_pitch + i])
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn closev(row: &mut [u16], glast: &[f32], dv: &[f32], dv_pitch: usize, j: usize, tail: &[f32], c: usize) {
        use core::arch::x86_64::*;
        let dim = row.len();
        assert!(
            glast.len() >= dim
                && (c == 0 || (tail.len() >= (c - 1) * dv_pitch + dim && dv.len() > (c - 1) * dv_pitch + j))
        );
        // SAFETY: x86-64-v3 build (see mulv); the loads and stores cover i..i + 4 <= dim of row and glast, and
        // t * dv_pitch + i..+ 4 of tail with t < c; dv's element t * dv_pitch + j is in range (all asserted above)
        unsafe {
            let mut i = 0usize;
            while i + 4 <= dim {
                let h = _mm_loadl_epi64(row.as_ptr().add(i) as *const __m128i);
                let mut x = _mm_mul_ps(_mm_cvtph_ps(h), _mm_loadu_ps(glast.as_ptr().add(i)));
                for t in 0..c {
                    x = _mm_fmadd_ps(
                        _mm_set1_ps(*dv.get_unchecked(t * dv_pitch + j)),
                        _mm_loadu_ps(tail.as_ptr().add(t * dv_pitch + i)),
                        x,
                    );
                }
                _mm_storel_epi64(row.as_mut_ptr().add(i) as *mut __m128i, fcvtn_ps(x));
                i += 4;
            }
            while i < dim {
                let mut x = f16_to_f32(row[i]) * glast[i];
                for t in 0..c {
                    x = dv[t * dv_pitch + j].mul_add(tail[t * dv_pitch + i], x);
                }
                row[i] = f32_to_f16(x);
                i += 1;
            }
        }
    }
    /// f32 -> f16 round-to-nearest-even
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn fcvtn_ps(x: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128i {
        use core::arch::x86_64::*;
        unsafe { _mm_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT) }
    }

    // ---- NEON (aarch64 baseline; the fcvt pairs follow the house asm pattern in platform/cpu/neon.rs)
    /// # Safety
    /// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(super) unsafe fn fcvtl(h: core::arch::aarch64::uint16x4_t) -> core::arch::aarch64::float32x4_t {
        use core::arch::asm;
        let o;
        // SAFETY: registers only, on the CPU features this function requires
        unsafe {
            asm!("fcvtl {o:v}.4s, {h:v}.4h", o = out(vreg) o, h = in(vreg) h, options(pure, nomem, nostack));
        }
        o
    }
    /// # Safety
    /// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(super) unsafe fn fcvtn(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::uint16x4_t {
        use core::arch::asm;
        let o;
        // SAFETY: registers only, on the CPU features this function requires
        unsafe {
            asm!("fcvtn {o:v}.4h, {x:v}.4s", o = out(vreg) o, x = in(vreg) x, options(pure, nomem, nostack));
        }
        o
    }
    /// fixed-order horizontal add: (0 + 2) then (1 + 3), then add the pair sums
    ///
    /// # Safety
    /// None beyond its arguments: it works on registers only (unsafe for the intrinsics it calls).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn hsumq(v: core::arch::aarch64::float32x4_t) -> f32 {
        use core::arch::aarch64::*;
        // SAFETY: registers only, on the CPU features this function requires
        unsafe {
            let a = vadd_f32(vget_low_f32(v), vget_high_f32(v));
            let b = vext_f32::<1>(a, a);
            vget_lane_f32::<0>(vadd_f32(a, b))
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn mulv(a: &[f32], b: &[f32], out: &mut [f32]) {
        use core::arch::aarch64::*;
        let n = out.len();
        assert!(a.len() >= n && b.len() >= n);
        // SAFETY: NEON is baseline on aarch64; every vector load and store covers i..i + 4 with i + 8 <= n, inside a,
        // b and out (asserted above)
        unsafe {
            let (mut i, ap, bp, op) = (0usize, a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
            while i + 8 <= n {
                vst1q_f32(op.add(i), vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))));
                vst1q_f32(op.add(i + 4), vmulq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4))));
                i += 8;
            }
            while i < n {
                out[i] = a[i] * b[i];
                i += 1;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn mulmev(acc: &mut [f32], b: &[f32]) {
        use core::arch::aarch64::*;
        assert!(b.len() >= acc.len());
        // SAFETY: NEON is baseline on aarch64; every vector load and store covers i..i + 8 <= n, inside acc and b
        unsafe {
            let n = acc.len();
            let mut i = 0usize;
            while i + 8 <= n {
                vst1q_f32(
                    acc.as_mut_ptr().add(i),
                    vmulq_f32(vld1q_f32(acc.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i))),
                );
                vst1q_f32(
                    acc.as_mut_ptr().add(i + 4),
                    vmulq_f32(vld1q_f32(acc.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4))),
                );
                i += 8;
            }
            while i < n {
                acc[i] *= b[i];
                i += 1;
            }
        }
    }
    /// s[i..n] then zeros, as one group of 4 (the tail of a vector walk, so no load reads past n).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn pad4<T: Copy + Default>(s: &[T], i: usize, n: usize) -> [T; 4] {
        let mut t = [T::default(); 4];
        t[..n - i].copy_from_slice(&s[i..n]);
        t
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn dotv(a: &[f32], b: &[f32]) -> f32 {
        use core::arch::aarch64::*;
        let n = a.len();
        assert!(b.len() >= n);
        // SAFETY: NEON is baseline on aarch64; the loads cover i..i + 4 <= n, inside a and b, and a last group of
        // fewer than 4 is read from a zero-padded copy (pad4). For a length that is a multiple of 4, as the chunk
        // kernel's always is, the operations and their order are those of a plain 4-wide walk
        unsafe {
            let (mut s0, mut s1, mut i) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), 0usize);
            while i + 8 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
                s1 = vfmaq_f32(s1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
                i += 8;
            }
            while i + 4 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
                i += 4;
            }
            if i < n {
                let (ta, tb) = (pad4(a, i, n), pad4(b, i, n));
                s0 = vfmaq_f32(s0, vld1q_f32(ta.as_ptr()), vld1q_f32(tb.as_ptr()));
            }
            hsumq(vaddq_f32(s0, s1))
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn dot3v(a: &[f32], b: &[f32], r: &[f32]) -> f32 {
        use core::arch::aarch64::*;
        let n = a.len();
        assert!(b.len() >= n && r.len() >= n);
        // SAFETY: as dotv, for a, b and r
        unsafe {
            let (mut s0, mut s1, mut i) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), 0usize);
            while i + 8 <= n {
                s0 = vfmaq_f32(
                    s0,
                    vmulq_f32(vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i))),
                    vld1q_f32(r.as_ptr().add(i)),
                );
                s1 = vfmaq_f32(
                    s1,
                    vmulq_f32(vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4))),
                    vld1q_f32(r.as_ptr().add(i + 4)),
                );
                i += 8;
            }
            while i + 4 <= n {
                s0 = vfmaq_f32(
                    s0,
                    vmulq_f32(vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i))),
                    vld1q_f32(r.as_ptr().add(i)),
                );
                i += 4;
            }
            if i < n {
                let (ta, tb, tr) = (pad4(a, i, n), pad4(b, i, n), pad4(r, i, n));
                s0 = vfmaq_f32(s0, vmulq_f32(vld1q_f32(ta.as_ptr()), vld1q_f32(tb.as_ptr())), vld1q_f32(tr.as_ptr()));
            }
            hsumq(vaddq_f32(s0, s1))
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn dothv(row: &[u16], b: &[f32]) -> f32 {
        use core::arch::aarch64::*;
        let n = row.len();
        assert!(b.len() >= n);
        // SAFETY: as dotv, for row (f16 bits) and b; fcvtl and hsumq are register-only
        unsafe {
            let (mut s0, mut s1, mut i) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), 0usize);
            while i + 8 <= n {
                let h = vld1q_u16(row.as_ptr().add(i));
                s0 = vfmaq_f32(s0, fcvtl(vget_low_u16(h)), vld1q_f32(b.as_ptr().add(i)));
                s1 = vfmaq_f32(s1, fcvtl(vget_high_u16(h)), vld1q_f32(b.as_ptr().add(i + 4)));
                i += 8;
            }
            while i + 4 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(b.as_ptr().add(i)), fcvtl(vld1_u16(row.as_ptr().add(i))));
                i += 4;
            }
            if i < n {
                let (th, tb) = (pad4(row, i, n), pad4(b, i, n));
                s0 = vfmaq_f32(s0, vld1q_f32(tb.as_ptr()), fcvtl(vld1_u16(th.as_ptr())));
            }
            hsumq(vaddq_f32(s0, s1))
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn axpyv(dst: &mut [f32], src: &[f32], a: f32) {
        use core::arch::aarch64::*;
        assert!(src.len() >= dst.len());
        // SAFETY: NEON is baseline on aarch64; every vector load and store covers i..i + 8 <= n, inside dst and src
        unsafe {
            let n = dst.len();
            let (va, mut i) = (vdupq_n_f32(a), 0usize);
            while i + 8 <= n {
                vst1q_f32(
                    dst.as_mut_ptr().add(i),
                    vfmaq_f32(vld1q_f32(dst.as_ptr().add(i)), va, vld1q_f32(src.as_ptr().add(i))),
                );
                vst1q_f32(
                    dst.as_mut_ptr().add(i + 4),
                    vfmaq_f32(vld1q_f32(dst.as_ptr().add(i + 4)), va, vld1q_f32(src.as_ptr().add(i + 4))),
                );
                i += 8;
            }
            while i < n {
                dst[i] = a.mul_add(src[i], dst[i]);
                i += 1;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn closev(row: &mut [u16], glast: &[f32], dv: &[f32], dv_pitch: usize, j: usize, tail: &[f32], c: usize) {
        use core::arch::aarch64::*;
        let dim = row.len();
        assert!(
            glast.len() >= dim
                && (c == 0 || (tail.len() >= (c - 1) * dv_pitch + dim && dv.len() > (c - 1) * dv_pitch + j))
        );
        // SAFETY: NEON is baseline on aarch64; the loads and stores cover i..i + 4 <= dim of row and glast, and
        // t * dv_pitch + i..+ 4 of tail with t < c; dv's element t * dv_pitch + j is in range (all asserted above)
        unsafe {
            let mut i = 0usize;
            while i + 4 <= dim {
                let mut x = vmulq_f32(fcvtl(vld1_u16(row.as_ptr().add(i))), vld1q_f32(glast.as_ptr().add(i)));
                for t in 0..c {
                    x = vfmaq_f32(
                        x,
                        vdupq_n_f32(*dv.get_unchecked(t * dv_pitch + j)),
                        vld1q_f32(tail.as_ptr().add(t * dv_pitch + i)),
                    );
                }
                vst1_u16(row.as_mut_ptr().add(i), fcvtn(x));
                i += 4;
            }
            while i < dim {
                let mut x = f16_to_f32(row[i]) * glast[i];
                for t in 0..c {
                    x = dv[t * dv_pitch + j].mul_add(tail[t * dv_pitch + i], x);
                }
                row[i] = f32_to_f16(x);
                i += 1;
            }
        }
    }
}

/// Chunked KDA recurrence over `c` tokens (2 <= c <= 64) for one head, an algebraically identical form of running
/// `delta_rule_h_kda` token by token: the per-channel gate makes each state column decay on its own schedule, so the
/// intra-chunk couplings G[t][m] and Gq[t][m] are scalars — sums over the key dim of k_t*k_m (q_t*k_m) weighted by
/// the gate product between the two steps. The token chain then becomes: two matrix products against the state
/// (P and the output's base), one triangular solve batched across the value channels, and one rank-update to close
/// the chunk. Every pass is a contiguous vector pass instead of the sequential kernel's per-token dependency
/// chain, which is where its throughput goes missing. NOT bit-exact against the sequential path: the fp16 state is
/// rounded once per chunk instead of once per token (strictly less noise), and the fp32 accumulation reassociates.
/// q/k/v/o are read at their natural strides (rows of cv); alpha at d_inner; the state (rows x dim, fp16) is
/// updated in place. `rows` is the band height (<= dim) and `bstride` the per-token stride of beta at the call site.
#[allow(clippy::too_many_arguments)]
pub fn gdn_chunk_kda(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: &[f32],
    o: &mut [f32],
    q_scale: f32,
    c: usize,
    dim: usize,
    kstride: usize,
    vstride: usize,
    ostride: usize,
    d_inner: usize,
    rows: usize,
    bstride: usize,
) {
    debug_assert!((1..=64).contains(&c) && (16..=256).contains(&dim) && rows >= 1 && rows <= dim);
    const C: usize = 64;
    const D: usize = 256;
    // one flat [c][D] region per array; D pitch everywhere so closev/axpy take plain slices
    let mut gam = [0.0f32; C * D]; // cumulative gate products within the chunk
    let mut kt = [0.0f32; C * D]; // k_t scaled by its gate product
    let mut qt = [0.0f32; C * D]; // q_t scaled by its gate product
    let mut tail = [0.0f32; C * D]; // k_t scaled by the gate product from t+1 to the chunk end
    let mut p = [0.0f32; C * D]; // row_j . kt_t (the state term of the solve)
    let mut qs = [0.0f32; C * D]; // row_j . qt_t (the output's base term)
    let mut dv = [0.0f32; C * D]; // the per-token rank-1 coefficients
    let mut g = [[0.0f32; C]; C]; // G[t][m]: k_t . k_m decayed from m+1 to t
    let mut gq = [[0.0f32; C]; C];
    for t in 0..c {
        let a = &alpha[t * d_inner..t * d_inner + dim];
        if t == 0 {
            gam[..dim].copy_from_slice(a);
        } else {
            let (l, r) = gam.split_at_mut(t * D);
            gdn_vec::mulv(&l[(t - 1) * D..(t - 1) * D + dim], a, &mut r[..dim]);
        }
        gdn_vec::mulv(&k[t * kstride..t * kstride + dim], &gam[t * D..t * D + dim], &mut kt[t * D..t * D + dim]);
        gdn_vec::mulv(&q[t * kstride..t * kstride + dim], &gam[t * D..t * D + dim], &mut qt[t * D..t * D + dim]);
    }
    // the product from t+1 to the chunk end, accumulated backwards: a forward division would go 0/0 once a long
    // gate product underflows (alpha can be e^-3, and 32 of those are fp32 denormal territory)
    {
        let mut run = [1.0f32; D];
        for t in (0..c).rev() {
            gdn_vec::mulv(&k[t * kstride..t * kstride + dim], &run[..dim], &mut tail[t * D..t * D + dim]);
            if t > 0 {
                let a = &alpha[t * d_inner..t * d_inner + dim];
                gdn_vec::mulmev(&mut run[..dim], a);
            }
        }
    }
    // the scalar coupling layer: the gate product between the two steps as a running product (never a quotient),
    // then the two dots against token m
    for t in 0..c {
        gq[t][t] = gdn_vec::dotv(&q[t * kstride..t * kstride + dim], &k[t * kstride..t * kstride + dim]);
    }
    for t in 1..c {
        let mut ratio = [1.0f32; D];
        for m in (0..t).rev() {
            let b = &alpha[(m + 1) * d_inner..(m + 1) * d_inner + dim];
            gdn_vec::mulmev(&mut ratio[..dim], b);
            g[t][m] =
                gdn_vec::dot3v(&k[t * kstride..t * kstride + dim], &k[m * kstride..m * kstride + dim], &ratio[..dim]);
            gq[t][m] =
                gdn_vec::dot3v(&q[t * kstride..t * kstride + dim], &k[m * kstride..m * kstride + dim], &ratio[..dim]);
        }
    }
    // P and the output's base term: j outer, so each fp16 state row is widened to the vector lanes once for all t
    for j in 0..rows {
        let row = &state[j * dim..(j + 1) * dim];
        for t in 0..c {
            p[t * D + j] = gdn_vec::dothv(row, &kt[t * D..t * D + dim]);
            qs[t * D + j] = gdn_vec::dothv(row, &qt[t * D..t * D + dim]);
        }
    }
    for t in 0..c {
        let b = beta[t * bstride];
        let (vt, pt) = (&v[t * vstride..t * vstride + rows], &p[t * D..t * D + rows]);
        let dvt = &mut dv[t * D..t * D + rows];
        for j in 0..rows {
            dvt[j] = b * (vt[j] - pt[j]);
        }
    }
    // the triangular solve: token t's coefficient is corrected by every earlier token's already-solved
    // coefficient. dst row t and src row m < t are disjoint ranges of one buffer: split at t*D.
    for t in 0..c {
        let bt = beta[t * bstride];
        for m in 0..t {
            let gm = g[t][m] * bt;
            if gm == 0.0 {
                continue;
            }
            let (left, right) = dv.split_at_mut(t * D);
            gdn_vec::axpyv(&mut right[..rows], &left[m * D..m * D + rows], -gm);
        }
    }
    // the output pass: the gate-scaled state term plus the intra-chunk attention over solved coefficients
    for t in 0..c {
        let orow = &mut o[t * ostride..t * ostride + rows];
        for j in 0..rows {
            orow[j] = (qs[t * D + j] + gq[t][t] * dv[t * D + j]) * q_scale;
        }
        for m in 0..t {
            let gm = gq[t][m] * q_scale;
            if gm == 0.0 {
                continue;
            }
            gdn_vec::axpyv(orow, &dv[m * D..m * D + rows], gm);
        }
    }
    // close the chunk: the state decays by the last gate row and folds in every token's rank update. dv and tail
    // are walked at the D pitch (rows of f32), the state row in fp16 lanes.
    for j in 0..rows {
        gdn_vec::closev(&mut state[j * dim..(j + 1) * dim], &gam[(c - 1) * D..(c - 1) * D + dim], &dv, D, j, &tail, c);
    }
}

/// delta_rule_h in plain Rust, matching the AVX2 kernel (x86::delta_rule_h) lane for lane. For each row, 16 numbers are
/// handled per step in two 8-lane accumulators: the row's numbers are widened from fp16, decayed and dotted with k;
/// then d = (v - sum) * beta, and each number becomes fma(d, k, r), is stored back as fp16 (round to nearest even) and
/// is dotted with q in f32. dim must be a multiple of 16. This covers the shapes no native kernel takes.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_h_scalar(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) {
    assert!(dim.is_multiple_of(16) && state.len() >= v.len() * dim && o.len() >= v.len());
    // hsum8(a0 + a1): lanes l and l + 4 of the 8-lane sum, then (0 + 2) + (1 + 3)
    let hsum = |a: &[[f32; 8]; 2]| {
        let s: [f32; 8] = std::array::from_fn(|l| a[0][l] + a[1][l]);
        let t: [f32; 4] = std::array::from_fn(|l| s[l] + s[l + 4]);
        (t[0] + t[2]) + (t[1] + t[3])
    };
    let mut r = vec![0.0f32; dim];
    for j in 0..v.len() {
        let row = &mut state[j * dim..(j + 1) * dim];
        let mut a = [[0.0f32; 8]; 2];
        for i in 0..dim {
            r[i] = f16_to_f32(row[i]) * alpha;
            let (h, l) = ((i / 8) % 2, i % 8);
            a[h][l] = r[i].mul_add(k[i], a[h][l]);
        }
        let d = (v[j] - hsum(&a)) * beta;
        let mut a = [[0.0f32; 8]; 2];
        for i in 0..dim {
            let x = d.mul_add(k[i], r[i]);
            row[i] = q8k::f32_to_f16(x);
            let (h, l) = ((i / 8) % 2, i % 8);
            a[h][l] = x.mul_add(q[i], a[h][l]);
        }
        o[j] = hsum(&a) * q_scale;
    }
}

/// One step of the gated DeltaNet recurrence over rows = v.len() rows of its fp16 state, using a native kernel: NEON or
/// AVX2, four rows at a time, both giving the same bits. Returns false when no native kernel fits (no AVX2/FMA/F16C,
/// dim not a multiple of 16 or over 256, or rows not a multiple of 4), and the caller then falls back to the portable
/// version.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn delta_rule_h(
    state: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) -> bool {
    if !dim.is_multiple_of(16) || dim > 256 || !v.len().is_multiple_of(4) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::delta_rule_h(state, q, k, v, alpha, beta, q_scale, o, dim);
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: the if above checked the features
        unsafe { x86::delta_rule_h(state, q, k, v, alpha, beta, q_scale, o, dim) };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

#[cfg(test)]
mod gdn_tests {
    use super::*;

    /// The chunked KDA recurrence must track a float64 reference at least as closely as the sequential fp16-state
    /// kernel does: the chunked form reassociates but rounds the state once per chunk instead of once per token.
    #[test]
    fn gdn_chunk_kda_matches_sequential() {
        let (dim, n) = (64usize, 96usize);
        let mut seed = 0x2545f491c9394689u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut q = vec![0.0f32; n * dim];
        let mut k = vec![0.0f32; n * dim];
        let mut v = vec![0.0f32; n * dim];
        let mut alpha = vec![0.0f32; n * dim];
        let beta: Vec<f32> = (0..n).map(|_| (0.2 + 0.6 * (1.0 + rnd()) / 2.0) as f32).collect();
        for t in 0..n {
            for i in 0..dim {
                q[t * dim + i] = rnd() as f32;
                k[t * dim + i] = rnd() as f32;
                v[t * dim + i] = (rnd() * 0.5) as f32;
                alpha[t * dim + i] = (-(3.0 * (1.0 + rnd()) / 2.0)).exp() as f32;
            }
            let norm = |z: &mut [f32]| {
                let nrm: f32 = z.iter().map(|u| u * u).sum::<f32>().sqrt();
                z.iter_mut().for_each(|u| *u /= nrm);
            };
            norm(&mut q[t * dim..]);
            norm(&mut k[t * dim..]);
        }
        // sequential fp16-state reference
        let mut s_seq = vec![0u16; dim * dim];
        let mut o_seq = vec![0.0f32; n * dim];
        for t in 0..n {
            delta_rule_h_kda(
                &mut s_seq,
                &q[t * dim..(t + 1) * dim],
                &k[t * dim..(t + 1) * dim],
                &v[t * dim..(t + 1) * dim],
                &alpha[t * dim..(t + 1) * dim],
                beta[t],
                0.125,
                &mut o_seq[t * dim..(t + 1) * dim],
                dim,
            );
        }
        // chunked, three chunks of 32
        let mut s_chg = vec![0u16; dim * dim];
        let mut o_chg = vec![0.0f32; n * dim];
        let mut off = 0usize;
        for c in [64usize, 16, 16] {
            gdn_chunk_kda(
                &mut s_chg,
                &q[off * dim..],
                &k[off * dim..],
                &v[off * dim..],
                &alpha[off * dim..],
                &beta[off..],
                &mut o_chg[off * dim..],
                0.125,
                c,
                dim,
                dim,
                dim,
                dim,
                dim,
                dim,
                1,
            );
            off += c;
        }
        // float64 golden, exact recurrence, no state rounding
        let mut gold = vec![0.0f64; dim * dim];
        let mut o_gold = vec![0.0f64; n * dim];
        for t in 0..n {
            for j in 0..dim {
                let row = &mut gold[j * dim..j * dim + dim];
                let mut s = 0.0f64;
                for i in 0..dim {
                    row[i] *= alpha[t * dim + i] as f64;
                    s += row[i] * k[t * dim + i] as f64;
                }
                let d = (v[t * dim + j] as f64 - s) * beta[t] as f64;
                for i in 0..dim {
                    row[i] += d * k[t * dim + i] as f64;
                    o_gold[t * dim + j] += row[i] * q[t * dim + i] as f64;
                }
            }
            for j in 0..dim {
                o_gold[t * dim + j] *= 0.125;
            }
        }
        let err = |o: &[f32], s: &[u16]| -> f64 {
            let mut e = 0.0f64;
            for x in o.iter().zip(o_gold.iter()) {
                e = e.max((*x.0 as f64 - x.1).abs());
            }
            let st: Vec<f64> = s.iter().map(|u| f16_to_f32(*u) as f64).collect();
            for (x, y) in st.iter().zip(gold.iter()) {
                e = e.max((x - y).abs());
            }
            e
        };
        let (e_seq, e_chg) = (err(&o_seq, &s_seq), err(&o_chg, &s_chg));
        // measured contract: the chunked form sits at the fp16 state rounding floor (half-ulp) and its OUTPUT is two
        // orders of magnitude closer to the golden than the per-token kernel, whose rounding noise accumulates.
        assert!(e_seq < 2e-2, "sequential drift {e_seq}");
        assert!(e_chg < 2e-2, "chunked drift {e_chg}");
        let o_err = |o: &[f32]| -> f64 {
            o.iter().zip(o_gold.iter()).map(|(a, b)| (f64::from(*a) - *b).abs()).fold(0.0, f64::max)
        };
        let (ec, es) = (o_err(&o_chg), o_err(&o_seq));
        // With mul_add pinned to single-rounded FMA on both twins (see delta_rule_h_kda_portable),
        // the sequential kernel's old double-rounding disadvantage is gone: the contract is now
        // that BOTH paths sit at the fp16 state-buffer noise floor (was: chunked strictly beats seq).
        assert!(ec < 1e-6 && es < 5e-6, "chunked {ec} and sequential {es} must both sit at the fp16 noise floor");
    }
}

#[cfg(test)]
#[cfg(test)]
#[cfg(target_arch = "aarch64")]
mod kda_bitexact_tests {
    // The NEON decode step must be BIT-identical to the portable kernel (it feeds draft-verify and
    // the cross-ISA parity contract: x86 runs the portable twin). Also fuzz fcvtn vs q8k::f32_to_f16.
    use super::*;
    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 56) as f32; // [0, 256)
            u * 0.01 - 1.0
        }
    }
    fn one(dim: usize, nheads: usize, adversarial: bool) {
        let mut fx = rng(if adversarial { 7777 } else { 4242 });
        let mut state: Vec<u16> = (0..nheads * dim)
            .map(|_| {
                if adversarial {
                    // half subnormals and tiny normals around the conversion edges
                    (((fx().abs() * 1024.0) as u64) % 1024) as u16
                } else {
                    q8k::f32_to_f16(fx() * 0.4)
                }
            })
            .collect();
        let q: Vec<f32> = (0..dim).map(|_| if adversarial { fx() * 30000.0 } else { fx() }).collect();
        let k: Vec<f32> = (0..dim).map(|_| if adversarial { fx() * 30000.0 } else { fx() }).collect();
        let v: Vec<f32> = (0..nheads).map(|_| if adversarial { fx() * 1e4 } else { fx() }).collect();
        let alpha: Vec<f32> = (0..dim)
            .map(|_| {
                if adversarial {
                    match (fx().abs() * 4.0) as u32 % 4 {
                        0 => 0.0,      // kill
                        1 => 1.0,      // pass
                        2 => f32::MAX, // overflow the product
                        _ => 1e-30,    // underflow the product
                    }
                } else {
                    0.5 + fx().abs() * 0.4
                }
            })
            .collect();
        let (beta, scale) = if adversarial { (1e5, 1e-5) } else { (0.6, 0.088) };
        let mut s1 = state.clone();
        let mut s2 = state.clone();
        let mut o1 = vec![0.0f32; nheads];
        let mut o2 = vec![0.0f32; nheads];
        delta_rule_h_kda_portable(&mut s1, &q, &k, &v, &alpha, beta, scale, &mut o1, dim);
        delta_rule_h_kda(&mut s2, &q, &k, &v, &alpha, beta, scale, &mut o2, dim);
        assert_eq!(s1, s2, "state rows differ (adversarial={adversarial})");
        let b1: Vec<u32> = o1.iter().map(|x| x.to_bits()).collect();
        let b2: Vec<u32> = o2.iter().map(|x| x.to_bits()).collect();
        assert_eq!(b1, b2, "outputs differ (adversarial={adversarial})");
        let _ = &mut state;
    }
    #[test]
    fn kda_neon_matches_portable_bits() {
        one(128, 4, false);
        one(64, 16, false);
        one(16, 1, false);
    }
    #[test]
    fn kda_neon_matches_portable_bits_adversarial() {
        one(128, 4, true);
        one(32, 3, true);
    }
    #[test]
    fn fcvtn_matches_manual_f32_to_f16() {
        use core::arch::aarch64::*;
        let mut s: u64 = 0x1234567887654321;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        };
        let mut pool: Vec<u32> = (0..70000).map(|_| next()).collect();
        // specials and half-boundary neighborhoods
        pool.extend([
            0x00000000u32,
            0x80000000,
            0x38800000,
            0x387fffff,
            0x477fefff,
            0x477ff000,
            0x477ff001,
            0x7f800000,
            0xff800000,
        ]);
        for e in -16i32..=18 {
            let base = ((127 + e) as u32) << 23;
            pool.extend([base, base + 0x7fffff, base + 0x400000, base + 0x3fffff, base + 0x400001]);
        }
        for chunk in pool.chunks_exact(4) {
            let x = unsafe { vld1q_f32(chunk.as_ptr() as *const f32) };
            let got = unsafe { gdn_vec::fcvtn(x) };
            let want: Vec<u16> = chunk.iter().map(|&b| q8k::f32_to_f16(f32::from_bits(b))).collect();
            let lo = unsafe { vget_low_u16(vcombine_u16(got, vdup_n_u16(0))) };
            let arr: [u16; 4] = unsafe { std::mem::transmute(lo) };
            assert_eq!(arr, [want[0], want[1], want[2], want[3]], "bits {:08x?}", chunk);
        }
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod kda_x86_bitexact_tests {
    // The AVX2 decode step must be BIT-identical to the portable kernel — x86 is the reference the
    // arm2 fuzz is pinned against, and the cross-ISA parity contract depends on the two twins
    // agreeing on every bit. Also fuzz the F16C pack vs q8k::f32_to_f16. One documented
    // divergence: for NaN inputs vcvtps_ph emits the hardware default quiet NaN and drops the
    // payload, where the manual converter keeps it; NaN never enters a state row in a healthy run
    // (and the arm2 fuzz pool below likewise excludes it), so the fuzz filters those chunks.
    use super::*;
    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 56) as f32; // [0, 256)
            u * 0.01 - 1.0
        }
    }
    fn one(dim: usize, nheads: usize, adversarial: bool) {
        let mut fx = rng(if adversarial { 7777 } else { 4242 });
        let mut state: Vec<u16> = (0..nheads * dim)
            .map(|_| {
                if adversarial {
                    // half subnormals and tiny normals around the conversion edges
                    (((fx().abs() * 1024.0) as u64) % 1024) as u16
                } else {
                    q8k::f32_to_f16(fx() * 0.4)
                }
            })
            .collect();
        let q: Vec<f32> = (0..dim).map(|_| if adversarial { fx() * 30000.0 } else { fx() }).collect();
        let k: Vec<f32> = (0..dim).map(|_| if adversarial { fx() * 30000.0 } else { fx() }).collect();
        let v: Vec<f32> = (0..nheads).map(|_| if adversarial { fx() * 1e4 } else { fx() }).collect();
        let alpha: Vec<f32> = (0..dim)
            .map(|_| {
                if adversarial {
                    match (fx().abs() * 4.0) as u32 % 4 {
                        0 => 0.0,      // kill
                        1 => 1.0,      // pass
                        2 => f32::MAX, // overflow the product
                        _ => 1e-30,    // underflow the product
                    }
                } else {
                    0.5 + fx().abs() * 0.4
                }
            })
            .collect();
        let (beta, scale) = if adversarial { (1e5, 1e-5) } else { (0.6, 0.088) };
        let mut s1 = state.clone();
        let mut s2 = state.clone();
        let mut o1 = vec![0.0f32; nheads];
        let mut o2 = vec![0.0f32; nheads];
        delta_rule_h_kda_portable(&mut s1, &q, &k, &v, &alpha, beta, scale, &mut o1, dim);
        delta_rule_h_kda(&mut s2, &q, &k, &v, &alpha, beta, scale, &mut o2, dim);
        assert_eq!(s1, s2, "state rows differ (adversarial={adversarial})");
        let b1: Vec<u32> = o1.iter().map(|x| x.to_bits()).collect();
        let b2: Vec<u32> = o2.iter().map(|x| x.to_bits()).collect();
        assert_eq!(b1, b2, "outputs differ (adversarial={adversarial})");
        let _ = &mut state;
    }
    #[test]
    fn kda_x86_matches_portable_bits() {
        assert!(std::arch::is_x86_feature_detected!("avx2"), "bench host must have AVX2");
        one(128, 4, false);
        one(64, 16, false);
        one(16, 1, false);
    }
    #[test]
    fn kda_x86_matches_portable_bits_adversarial() {
        one(128, 4, true);
        one(32, 3, true);
    }
    #[test]
    fn f16c_pack_matches_manual_f32_to_f16() {
        use core::arch::x86_64::*;
        let mut s: u64 = 0x1234567887654321;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        };
        let mut pool: Vec<u32> = (0..70000).map(|_| next()).collect();
        // specials and half-boundary neighborhoods (no NaN: see module comment)
        pool.extend([
            0x00000000u32,
            0x80000000,
            0x38800000,
            0x387fffff,
            0x477fefff,
            0x477ff000,
            0x477ff001,
            0x7f800000,
            0xff800000,
        ]);
        for e in -16i32..=18 {
            let base = ((127 + e) as u32) << 23;
            pool.extend([base, base + 0x7fffff, base + 0x400000, base + 0x3fffff, base + 0x400001]);
        }
        pool.retain(|&b| !f32::from_bits(b).is_nan());
        for chunk in pool.chunks_exact(4) {
            let x = unsafe { _mm_loadu_ps(chunk.as_ptr() as *const f32) };
            let got = unsafe { _mm_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT) };
            let mut arr = [0u16; 4];
            unsafe { _mm_storel_epi64(arr.as_mut_ptr() as *mut core::arch::x86_64::__m128i, got) };
            let want: [u16; 4] = std::array::from_fn(|i| q8k::f32_to_f16(f32::from_bits(chunk[i])));
            assert_eq!(arr, want, "bits {:08x?}", chunk);
        }
    }
}

mod gdn_bench {
    #[cfg(test)]
    use super::*;
    #[test]
    #[ignore = "microbenchmark"]
    fn gdn_kernel_time() {
        use std::time::Instant;
        for kind in ["chunk32", "seq"] {
            let (dim, c, heads) = (128usize, 32usize, 36 * 16); // Ling: 36 KDA layers x 16 value heads
            let mut seed = 0x9e3779b97f4a7c15u64;
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            };
            let q: Vec<f32> = (0..c * dim).map(|_| rnd() as f32).collect();
            let k: Vec<f32> = (0..c * dim).map(|_| rnd() as f32).collect();
            let v: Vec<f32> = (0..c * dim).map(|_| (rnd() * 0.5) as f32).collect();
            let alpha: Vec<f32> = (0..c * dim).map(|_| (-(3.0 * (1.0 + rnd()) / 2.0)).exp() as f32).collect();
            let beta: Vec<f32> = (0..c).map(|_| (0.2 + 0.6 * (1.0 + rnd()) / 2.0) as f32).collect();
            let mut state = vec![0u16; dim * dim];
            let mut o = vec![0.0f32; c * dim];
            let _ = heads;
            let reps = 20000;
            let t0 = Instant::now();
            for _ in 0..reps {
                if kind == "chunk32" {
                    gdn_chunk_kda(
                        &mut state, &q, &k, &v, &alpha, &beta, &mut o, 0.125, c, dim, dim, dim, dim, dim, dim, 1,
                    );
                } else {
                    for t in 0..c {
                        delta_rule_h_kda(
                            &mut state,
                            &q[t * dim..(t + 1) * dim],
                            &k[t * dim..(t + 1) * dim],
                            &v[t * dim..(t + 1) * dim],
                            &alpha[t * dim..(t + 1) * dim],
                            beta[t],
                            0.125,
                            &mut o[t * dim..(t + 1) * dim],
                            dim,
                        );
                    }
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            let chunks = reps as f64;
            println!(
                "{kind}: {dt:.3} s for {chunks:.0} chunk-heads -> {:.1} us/chunk-head; full 8192-tok prefill = {:.1} s",
                dt / chunks * 1e6,
                dt
            );
        }
    }
}

#[cfg(test)]
mod sigma_tests {
    /// delta_rule_f32 (NEON on ARM64, AVX2 on x86-64) gives delta_rule_f32_scalar's bits, for a row count that uses
    /// both the 4-row groups and single rows, reading a base and then in place.
    #[test]
    fn f32_kernel_matches_scalar() {
        let (dim, rows) = (128usize, 7usize);
        let f = |i: usize, m: usize| ((i * m % 97) as f32 - 48.0) / 97.0;
        let base: Vec<f32> = (0..rows * dim).map(|i| f(i, 31)).collect();
        let (mut a, mut b) = (vec![0f32; rows * dim], vec![0f32; rows * dim]);
        let (mut oa, mut ob) = (vec![0f32; rows], vec![0f32; rows]);
        for t in 0..5 {
            let q: Vec<f32> = (0..dim).map(|i| f(i + t, 7)).collect();
            let k: Vec<f32> = (0..dim).map(|i| f(i + 3 * t, 13)).collect();
            let v: Vec<f32> = (0..rows).map(|i| f(i + t, 5)).collect();
            let src = (t == 0).then_some(&base[..]);
            super::delta_rule_f32(src, &mut a, &q, &k, &v, 0.93, 0.6, 0.088, &mut oa, dim);
            super::delta_rule_f32_scalar(src, &mut b, &q, &k, &v, 0.93, 0.6, 0.088, &mut ob, dim);
            for (x, y) in a.iter().zip(&b).chain(oa.iter().zip(&ob)) {
                assert_eq!(x.to_bits(), y.to_bits(), "token {t}");
            }
        }
    }

    /// delta_rule_f32_sigma over a block (with folds forced by small decays) against the plain step token by token:
    /// the same state and outputs to rounding.
    #[test]
    fn sigma_matches_plain() {
        let (dim, rows, n) = (128usize, 8usize, 40usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let unit = |v: Vec<f32>| {
            let n2 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(|x| x / n2).collect::<Vec<f32>>()
        };
        let init: Vec<f32> = (0..rows * dim).map(|_| rnd()).collect();
        let toks: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, f32, f32)> = (0..n)
            .map(|t| {
                let q = unit((0..dim).map(|_| rnd()).collect());
                let k = unit((0..dim).map(|_| rnd()).collect());
                let v: Vec<f32> = (0..rows).map(|_| rnd()).collect();
                // decays near 1, and some tiny ones to force folds
                let a = if t % 9 == 4 { 1e-4 } else { 0.9 + 0.1 * (rnd() + 0.5) };
                (q, k, v, a, 0.5 + rnd())
            })
            .collect();
        let scale = 1.0 / (dim as f32).sqrt();
        let mut plain = init.clone();
        let mut op = vec![vec![0f32; rows]; n];
        for (t, (q, k, v, a, b)) in toks.iter().enumerate() {
            super::delta_rule_f32(None, &mut plain, q, k, v, *a, *b, scale, &mut op[t], dim);
        }
        let mut sg = vec![0f32; rows * dim];
        let mut os = vec![vec![0f32; rows]; n];
        let (mut cp, mut cn) = (vec![0f32; rows], vec![0f32; rows]);
        let mut sigma = 1.0f32;
        let mut kp = toks[0].1.clone();
        for (t, (q, k, v, a, b)) in toks.iter().enumerate() {
            let s1 = sigma * a;
            let (fold, sn) = if s1 < 1e-6 { (s1, 1.0) } else { (1.0, s1) };
            let kq: f32 = k.iter().zip(q).map(|(x, y)| x * y).sum();
            let src = if t == 0 { Some(&init[..]) } else { None };
            super::delta_rule_f32_sigma(
                src, &mut sg, &kp, &cp, fold, q, k, v, *b, sn, kq, scale, &mut os[t], &mut cn, dim,
            );
            std::mem::swap(&mut cp, &mut cn);
            sigma = sn;
            kp = k.clone();
        }
        super::delta_rule_f32_sigma_end(&mut sg, &kp, &cp, sigma, dim);
        let close = |x: f32, y: f32| (x - y).abs() <= 2e-4 * (1.0 + x.abs().max(y.abs()));
        for t in 0..n {
            for j in 0..rows {
                assert!(close(op[t][j], os[t][j]), "token {t} row {j}: {} v {}", op[t][j], os[t][j]);
            }
        }
        for (x, y) in plain.iter().zip(&sg) {
            assert!(close(*x, *y), "state {x} v {y}");
        }
    }
}

#[cfg(test)]
mod delta_bench {
    /// cargo test --release -p torc-kernels --lib delta_bench -- --ignored --nocapture: one thread, one head (128 x 128
    /// f32 state), 512 tokens through delta_rule_f32 and delta_rule_f32_sigma; prints ns a token and vector FMAs a ns.
    #[test]
    #[ignore]
    fn delta_bench() {
        let (dim, rows, n) = (128usize, 128usize, 512usize);
        let q: Vec<f32> = (0..dim).map(|i| ((i * 7 % 13) as f32 - 6.0) / 64.0).collect();
        let k: Vec<f32> = (0..dim).map(|i| ((i * 5 % 11) as f32 - 5.0) / 64.0).collect();
        let v: Vec<f32> = (0..rows).map(|i| ((i * 3 % 7) as f32 - 3.0) / 8.0).collect();
        let mut st = vec![0.01f32; rows * dim];
        let mut o = vec![0f32; rows];
        let t = std::time::Instant::now();
        for _ in 0..n {
            super::delta_rule_f32(None, &mut st, &q, &k, &v, 0.97, 0.5, 0.088, &mut o, dim);
        }
        let ns = t.elapsed().as_nanos() as f64 / n as f64;
        eprintln!("plain: {ns:.0} ns a token-head, {:.2} vector ops a ns", (rows * dim / 4 * 4) as f64 / ns);
        let (mut cp, mut cn) = (vec![0f32; rows], vec![0f32; rows]);
        let mut sigma = 1.0f32;
        let t = std::time::Instant::now();
        for _ in 0..n {
            let s1 = sigma * 0.97;
            let (fold, sn) = if s1 < 1e-6 { (s1, 1.0) } else { (1.0, s1) };
            super::delta_rule_f32_sigma(
                None, &mut st, &k, &cp, fold, &q, &k, &v, 0.5, sn, 0.1, 0.088, &mut o, &mut cn, dim,
            );
            std::mem::swap(&mut cp, &mut cn);
            sigma = sn;
        }
        let ns = t.elapsed().as_nanos() as f64 / n as f64;
        eprintln!("sigma: {ns:.0} ns a token-head, {:.2} vector ops a ns", (rows * dim / 4 * 3) as f64 / ns);
    }
}
