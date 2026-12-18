//! mmproj.rs - the vision projector's side file.
//!
//! A vision model ships as two files: the language model ToRc already reads, and a second GGUF (llama.cpp calls it
//! `--mmproj`) holding a CLIP-style vision tower and the two-layer merger that turns its patch features into the
//! language model's hidden size. This file reads that second GGUF with ToRc's own reader.
//!
//! The tower's matrices are kept as Q8_0 rows, which is what `moe::Mat` multiplies: the file's fp16 weights are
//! requantised once at load, and a file that stores them as Q8_0 itself (`mmproj-…-Q8_0.gguf`) comes through those
//! same 32-weight blocks, so neither file shape is worse than the step the engine takes by itself. Their column counts
//! (1152, 4304) are not whole 256-blocks, and this engine quantises a vector in whole 256-blocks everywhere, so every
//! matrix is padded up to one, with zeros on both sides of the product. The padding adds nothing to any sum and buys
//! the vector kernels unchanged.

use format::gguf::Gguf;
use format::meta::{Meta, Value};
use kernels::ops as kops;
use memmap2::Mmap;

use crate::moe::Mat;

/// The weights a vision projector file holds in practice.
const F32: u32 = 0;
const F16: u32 = 1;
/// ggml's Q8_0: 34 bytes per 32 weights. The tower's own matrices are Q8_0 rows, so a file that already stores them
/// that way is read without a loss the engine would not take itself.
const Q8_0: u32 = 8;

/// A matrix of the tower as it is multiplied: Q8_0 rows of `cols` weights, `cols` already padded to a whole number
/// of 256-blocks.
pub struct Lin {
    pub rows: usize,
    /// weights a row, padding included
    pub cols: usize,
    pub bytes: Vec<u8>,
}

impl Lin {
    /// The same rows as a `Mat`, which is what the dense products take.
    pub fn mat(&self) -> Mat<'_> {
        Mat { ty: 8, rows: self.rows, cols: self.cols, data: &self.bytes }
    }

    /// `rows` by `cols` of f32 weights, each row quantised on its own.
    pub(crate) fn quant(rows: usize, cols: usize, w: &[f32]) -> Lin {
        assert_eq!(w.len(), rows * cols, "weights and shape disagree");
        let pc = cols.div_ceil(256) * 256;
        let mut bytes = Vec::with_capacity(rows * pc / 32 * 34);
        let mut pad = Vec::with_capacity(pc);
        for r in w.chunks_exact(cols) {
            if pc == cols {
                q8_0_row(r, &mut bytes);
            } else {
                pad.clear();
                pad.extend_from_slice(r);
                pad.resize(pc, 0.0);
                q8_0_row(&pad, &mut bytes);
            }
        }
        Lin { rows, cols: pc, bytes }
    }
}

/// One row of weights as ggml's block_q8_0 blocks: 32 weights with their scale ahead of them. The scale is stored as
/// a half (that is what the block is: two bytes and 32 values), and the values are quantised against the half that is
/// stored, so nothing here is finer than what the kernels read back.
fn q8_0_row(x: &[f32], out: &mut Vec<u8>) {
    for g in x.chunks_exact(32) {
        let a = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let h = kernels::q8k::f32_to_f16(a / 127.0);
        let sc = kernels::f16_to_f32(h);
        out.extend_from_slice(&h.to_le_bytes());
        let id = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for &v in g {
            out.push(((v * id).round_ties_even() as i32).clamp(-127, 127) as i8 as u8);
        }
    }
}

/// One vision block: pre-LayerNorm, fused QKV, output, LayerNorm, up/GELU/down.
pub struct Block {
    pub qkv: Lin,
    pub qkv_b: Vec<f32>,
    pub out: Lin,
    pub out_b: Vec<f32>,
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub up: Lin,
    pub up_b: Vec<f32>,
    pub down: Lin,
    pub down_b: Vec<f32>,
}

/// The tower's sizes and the numbers the file states about its pictures.
#[derive(Clone, Debug)]
pub struct Vhparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    /// a patch's edge in pixels
    pub patch: usize,
    /// the merger's side: merge*merge patches become one language-model token
    pub merge: usize,
    /// the language model's hidden size, which is what the merger writes
    pub proj: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// the learned position table holds pos_side squared entries
    pub pos_side: usize,
    /// the file's own pixel bounds; 0 when it states none
    pub min_px: usize,
    pub max_px: usize,
    /// the most language-model tokens one picture may cost. 0 means the engine's own ceiling (`MAX_TOKENS` in
    /// `encoder.rs`); `TORC_VIT_MAX_TOKENS` sets it, for a server whose context can afford a bigger upload than the
    /// default allows (an OCR page, a wide screenshot).
    pub max_tokens: usize,
    /// the gelu of the merger and the feed-forward: the tanh approximation (what ggml's FFN_GELU is, and what the
    /// reference implementations of these models run) or the exact one
    pub gelu_erf: bool,
    /// the tower blocks whose output also feeds a projector of its own (Qwen3 VL: 8, 16 and 24), in block order.
    /// Empty for a tower without them, which is every projector file before Qwen3 VL.
    pub deepstack: Vec<usize>,
}

/// The whole vision tower, in the form the engine multiplies.
pub struct Tower {
    pub hp: Vhparams,
    /// the patch embedding: rows are the features, columns the patch's pixels (3 channels x patch x patch)
    pub conv: Lin,
    pub conv_b: Vec<f32>,
    /// the learned position table, feature first, entry x + pos_side * y
    pub pos: Vec<f32>,
    pub blk: Vec<Block>,
    pub post_w: Vec<f32>,
    pub post_b: Vec<f32>,
    pub mm0: Lin,
    pub mm0_b: Vec<f32>,
    pub mm1: Lin,
    pub mm1_b: Vec<f32>,
    /// the deepstack projectors, in block order: empty for a tower whose file names none
    pub deep: Vec<Deepstack>,
}

/// One deepstack projector: a LayerNorm over a merged cell's four patches, then up/GELU/down to the language model's
/// width — the same shape as the merger, run on the output of three of the tower's blocks instead of on its last one.
/// The language model adds the rows of each one to the hidden states of one of its first layers, which is what makes
/// a Qwen3 VL picture the features of three depths rather than one.
pub struct Deepstack {
    /// the tower block whose output this reads
    pub blk: usize,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub fc1: Lin,
    pub fc1_b: Vec<f32>,
    pub fc2: Lin,
    pub fc2_b: Vec<f32>,
}

/// What a file says about itself, read without touching its weights.
#[derive(Debug)]
pub struct Info {
    pub path: String,
    pub arch: String,
    pub projector: String,
    pub hp: Vhparams,
}

pub struct Mmproj {
    pub info: Info,
    pub tower: Tower,
}

/// Reads a vision projector's metadata. Cheap: it is the header only.
pub fn info(path: &str) -> Result<Info, String> {
    let g = Gguf::open(path).map_err(|e| format!("{path}: {e}"))?;
    let m = Meta::parse(&g.metadata).map_err(|e| format!("{path}: {e}"))?;
    let arch = g.arch.clone();
    if arch != "clip" {
        return Err(format!("{path}: architecture is {arch}; a vision projector file says clip"));
    }
    let need = |k: &str| -> Result<u32, String> {
        m.u32(k).ok_or_else(|| format!("{path}: {k} is missing, this is not a vision projector file?"))
    };
    let projector =
        m.str("clip.projector_type").ok_or_else(|| format!("{path}: clip.projector_type is missing"))?.to_string();
    let mean = arr3(&m, "clip.vision.image_mean", path)?;
    let std = arr3(&m, "clip.vision.image_std", path)?;
    let n_embd = need("clip.vision.embedding_length")? as usize;
    let n_head = need("clip.vision.attention.head_count")? as usize;
    let n_layer = need("clip.vision.block_count")? as usize;
    let deepstack = deepstack_blocks(&m, n_layer, path)?;
    let hp = Vhparams {
        n_layer,
        n_embd,
        n_head,
        n_ff: need("clip.vision.feed_forward_length")? as usize,
        patch: need("clip.vision.patch_size")? as usize,
        merge: m.u32("clip.vision.spatial_merge_size").unwrap_or(2) as usize,
        proj: need("clip.vision.projection_dim")? as usize,
        eps: m
            .f32("clip.vision.attention.layer_norm_epsilon")
            .or_else(|| m.f32("clip.vision.layer_norm_epsilon"))
            .unwrap_or(1e-6),
        mean,
        std,
        pos_side: m.u32("clip.vision.position_embedding_size").unwrap_or(0) as usize,
        min_px: m.u32("clip.vision.image_min_pixels").unwrap_or(0) as usize,
        max_px: m.u32("clip.vision.image_max_pixels").unwrap_or(0) as usize,
        max_tokens: crate::switches::num::<usize>("TORC_VIT_MAX_TOKENS").unwrap_or(0),
        gelu_erf: crate::switches::is("TORC_VIT_GELU", "erf"),
        deepstack,
    };
    if !n_embd.is_multiple_of(n_head) || hp.patch == 0 || hp.merge == 0 || hp.n_layer == 0 {
        return Err(format!("{path}: impossible sizes ({n_embd} features, {n_head} heads)"));
    }
    if hp.proj == 0 {
        return Err(format!("{path}: clip.vision.projection_dim is 0"));
    }
    Ok(Info { path: path.to_string(), arch, projector, hp })
}

/// Three numbers of an array entry (the image mean and std).
fn arr3(m: &Meta, key: &str, path: &str) -> Result<[f32; 3], String> {
    let Value::Array(_, xs) = m.get(key).ok_or_else(|| format!("{path}: {key} is missing"))? else {
        return Err(format!("{path}: {key} is not an array"));
    };
    let mut out = [0.5f32; 3];
    if xs.len() != 3 {
        return Err(format!("{path}: {key} holds {} values, not 3", xs.len()));
    }
    for (o, x) in out.iter_mut().zip(xs) {
        *o = match x {
            Value::Float(f) => *f as f32,
            Value::Int(i) => *i as f32,
            _ => return Err(format!("{path}: {key} holds something that is not a number")),
        };
    }
    Ok(out)
}

/// The tower blocks that also feed a projector of their own, from `clip.vision.is_deepstack_layers`: one bool per
/// block, in block order. A file without the key has none. One that disagrees with its own block count is not
/// guessable, so it is refused here rather than at the first weight read.
fn deepstack_blocks(m: &Meta, n_layer: usize, path: &str) -> Result<Vec<usize>, String> {
    let Some(Value::Array(_, xs)) = m.get("clip.vision.is_deepstack_layers") else { return Ok(Vec::new()) };
    if xs.len() != n_layer {
        return Err(format!(
            "{path}: clip.vision.is_deepstack_layers holds {} entries for a tower of {n_layer} blocks",
            xs.len()
        ));
    }
    let mut out = Vec::new();
    for (i, x) in xs.iter().enumerate() {
        match x {
            Value::Bool(true) => out.push(i),
            Value::Bool(false) => {}
            _ => return Err(format!("{path}: clip.vision.is_deepstack_layers entry {i} is not a bool")),
        }
    }
    Ok(out)
}

/// The projectors this build can run, for the error message and for `torc info`.
pub const SUPPORTED: &[&str] = &["qwen3vl_merger"];

impl Mmproj {
    /// Loads a vision projector: its metadata, then every weight the tower needs.
    pub fn load(path: &str) -> Result<Mmproj, String> {
        let inf = info(path)?;
        if !SUPPORTED.contains(&inf.projector.as_str()) {
            return Err(format!(
                "{path}: projector {} is not implemented; this build does {} (Qwen3 VL, Qwen3.5/3.6 vision)",
                inf.projector,
                SUPPORTED.join(", ")
            ));
        }
        let g = Gguf::open(path).map_err(|e| format!("{path}: {e}"))?;
        let maps = g
            .files
            .iter()
            .map(|p| {
                std::fs::File::open(p).map_err(|e| format!("cannot open {p}: {e}")).and_then(|f| {
                    // SAFETY: the projector file is not modified while it is mapped (it is only read, and model files
                    // do not change)
                    unsafe { Mmap::map(&f) }.map_err(|e| format!("cannot map {p}: {e}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // ggml names a matrix by its columns first, so the loader's shapes below are (cols, rows)
        let rd = |name: &str, want: &[u64]| -> Result<Vec<f32>, String> {
            let t = g.tensor(name).ok_or_else(|| format!("{path}: tensor {name} is missing"))?;
            if t.ty != F32 && t.ty != F16 && t.ty != Q8_0 {
                return Err(format!(
                    "{path}: tensor {name} is ggml type {}, and this reads fp16, fp32 and Q8_0 only",
                    t.ty
                ));
            }
            let dims = &t.dims[..t.n_dims as usize];
            if dims != want {
                return Err(format!("{path}: tensor {name} has shape {dims:?}, expected {want:?}"));
            }
            let n = want.iter().product::<u64>() as usize;
            // a block format has no place for a count that is not a whole number of blocks, and the dequantiser
            // refuses such a tensor rather than reading a partial block
            if t.ty == Q8_0 && !n.is_multiple_of(32) {
                return Err(format!(
                    "{path}: tensor {name} holds {n} weights, which is not a whole number of Q8_0 blocks"
                ));
            }
            let part = &maps[usize::from(t.file)];
            let (a, b) = (t.offset as usize, t.offset as usize + t.bytes as usize);
            let bytes = part.get(a..b).ok_or_else(|| format!("{path}: tensor {name} runs past its file"))?;
            let mut v = vec![0.0f32; n];
            kops::dequantize(t.ty, bytes, &mut v);
            Ok(v)
        };
        // a matrix read and quantised in one step
        let lin = |name: &str, cols_rows: [u64; 2]| -> Result<Lin, String> {
            let w = rd(name, &cols_rows)?;
            Ok(Lin::quant(cols_rows[1] as usize, cols_rows[0] as usize, &w))
        };
        let hp = inf.hp.clone();
        let n = hp.n_embd as u64;
        // The model's patch convolution is 3D (2 frames x 16 x 16). The file holds it as two 2D halves, and a still
        // image repeats its one frame, so a patch's embedding is both halves over the same patch: summed here, once.
        let w0 = rd("v.patch_embd.weight", &[16, 16, 3, n])?;
        let w1 = rd("v.patch_embd.weight.1", &[16, 16, 3, n])?;
        let conv_w = w0.iter().zip(&w1).map(|(a, b)| a + b).collect::<Vec<_>>();
        let conv = Lin::quant(n as usize, 3 * hp.patch * hp.patch, &conv_w);
        let conv_b = rd("v.patch_embd.bias", &[n])?;
        let side = pos_side(&g, &hp, &inf.path)?;
        // the file does not always state the table's side, and the tower needs it for a picture of another size
        let hp = Vhparams { pos_side: side, ..hp };
        let pos = rd("v.position_embd.weight", &[n, (side * side) as u64])?;
        let post_w = rd("v.post_ln.weight", &[n])?;
        let post_b = rd("v.post_ln.bias", &[n])?;
        let mut blk = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let p = format!("v.blk.{l}");
            blk.push(Block {
                qkv: lin(&format!("{p}.attn_qkv.weight"), [n, 3 * n])?,
                qkv_b: rd(&format!("{p}.attn_qkv.bias"), &[3 * n])?,
                out: lin(&format!("{p}.attn_out.weight"), [n, n])?,
                out_b: rd(&format!("{p}.attn_out.bias"), &[n])?,
                ln1_w: rd(&format!("{p}.ln1.weight"), &[n])?,
                ln1_b: rd(&format!("{p}.ln1.bias"), &[n])?,
                ln2_w: rd(&format!("{p}.ln2.weight"), &[n])?,
                ln2_b: rd(&format!("{p}.ln2.bias"), &[n])?,
                up: lin(&format!("{p}.ffn_up.weight"), [n, hp.n_ff as u64])?,
                up_b: rd(&format!("{p}.ffn_up.bias"), &[hp.n_ff as u64])?,
                down: lin(&format!("{p}.ffn_down.weight"), [hp.n_ff as u64, n])?,
                down_b: rd(&format!("{p}.ffn_down.bias"), &[n])?,
            });
        }
        // the merger: four patches' features in one vector, up to the same width, gelu, then the language model's
        let m4 = (hp.n_embd * hp.merge * hp.merge) as u64;
        let mm0 = lin("mm.0.weight", [m4, m4])?;
        let mm0_b = rd("mm.0.bias", &[m4])?;
        let mm1 = lin("mm.2.weight", [m4, hp.proj as u64])?;
        let mm1_b = rd("mm.2.bias", &[hp.proj as u64])?;
        // the deepstack projectors, one per block the file's flags name. Their tensors are the merger's shapes
        // (`fc1` is 4·n_embd by 4·n_embd, `fc2` reaches the language model's width), and a file whose flags promise
        // them without the weights fails on the first missing one, naming it.
        let mut deep = Vec::with_capacity(hp.deepstack.len());
        for &l in &hp.deepstack {
            let p = format!("v.deepstack.{l}");
            deep.push(Deepstack {
                blk: l,
                ln_w: rd(&format!("{p}.norm.weight"), &[m4])?,
                ln_b: rd(&format!("{p}.norm.bias"), &[m4])?,
                fc1: lin(&format!("{p}.fc1.weight"), [m4, m4])?,
                fc1_b: rd(&format!("{p}.fc1.bias"), &[m4])?,
                fc2: lin(&format!("{p}.fc2.weight"), [m4, hp.proj as u64])?,
                fc2_b: rd(&format!("{p}.fc2.bias"), &[hp.proj as u64])?,
            });
        }
        Ok(Mmproj {
            info: inf,
            tower: Tower { hp, conv, conv_b, pos, blk, post_w, post_b, mm0, mm0_b, mm1, mm1_b, deep },
        })
    }
}

/// The side of the learned position table. The file usually states it; the tensor's row count says the same, and a
/// file that disagrees about the two is not guessable.
fn pos_side(g: &Gguf, hp: &Vhparams, path: &str) -> Result<usize, String> {
    let t = g.tensor("v.position_embd.weight").ok_or_else(|| format!("{path}: v.position_embd.weight is missing"))?;
    let rows = t.dims.get(1).copied().unwrap_or(0) as usize;
    let side = f64::from(rows as u32).sqrt().round() as usize;
    if side * side != rows {
        return Err(format!("{path}: v.position_embd.weight holds {rows} entries, not a square number"));
    }
    if hp.pos_side != 0 && hp.pos_side != side {
        return Err(format!("{path}: the metadata says a table of {} a side, the tensor holds {side}", hp.pos_side));
    }
    Ok(side)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_padded_row_quantises_to_whole_blocks_and_adds_nothing() {
        // 4304 columns (the vision feed-forward) is not a whole number of 256-blocks: the row is padded, and the
        // padding weights are zero, so the product of a padded vector is the product of the unpadded one
        let cols = 4304;
        let w = vec![0.25f32; 2 * cols];
        let lin = Lin::quant(2, cols, &w);
        assert_eq!(lin.cols, 4352);
        assert_eq!(lin.bytes.len(), 2 * 4352 / 32 * 34);
        // the last block of a row is the padding: scale 0, all values 0
        let row = &lin.bytes[..4352 / 32 * 34];
        let last = &row[4320 / 32 * 34..];
        assert_eq!(&last[..2], &[0, 0]);
        assert!(last[4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn a_q8_row_is_its_scale_times_its_values() {
        let mut x = vec![1.0f32, -1.0, 0.5];
        x.resize(32, 0.0);
        let mut out = Vec::new();
        q8_0_row(&x, &mut out);
        assert_eq!(out.len(), 34);
        // the scale is a half: 1/127 is not one, and the values are quantised against the half that was stored
        let sc = kernels::f16_to_f32(u16::from_le_bytes([out[0], out[1]]));
        assert!((sc - 1.0 / 127.0).abs() < 1e-6);
        assert_eq!(out[2] as i8, 127);
        assert_eq!(out[3] as i8, -127);
        assert_eq!(out[4] as i8, 64); // 63.5 rounds to the even one
    }

    #[test]
    fn a_zero_row_does_not_become_a_nan() {
        let mut out = Vec::new();
        q8_0_row(&[0.0f32; 32], &mut out);
        assert_eq!(&out[..2], &[0, 0]);
        assert!(out[4..].iter().all(|&b| b == 0));
    }
}
