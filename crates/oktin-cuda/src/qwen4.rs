//! Native forward execution for the ModelOpt Qwen4 35B-A3B and Flash Next checkpoints.
//! The caller owns a single thread and serializes all access to a dedicated
//! CUDA stream. Small per-request state snapshots share append-only KV rows.
use crate::{
    nvfp4::{self, Expert, Matrix, Shape},
    resident::DeviceBuf,
};
use std::ffi::c_void;
use std::ptr::null_mut;

pub const VOCAB: usize = 248320;
pub const MAX_ROWS: usize = 4096;
pub const MAX_SLOTS: usize = 4;
const H: usize = 2048;
const S: usize = 8192;
const EOS: u32 = 248044;
const FLASH_SHARD_ROWS: usize = 2_500_012;
const FLASH_HEAD_WIDTH: usize = 160;
type Ptr = *mut c_void;
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Variant {
    Moe,
    Flash,
}
impl Variant {
    fn hidden(self) -> usize {
        if self == Self::Flash { 2560 } else { H }
    }
    fn streams(self) -> usize {
        self.hidden() * 4
    }
    fn rank(self) -> usize {
        if self == Self::Flash { 320 } else { 256 }
    }
    fn layers(self) -> usize {
        if self == Self::Flash { 48 } else { 40 }
    }
    fn experts(self) -> usize {
        if self == Self::Flash { 512 } else { 256 }
    }
    fn intermediate(self) -> usize {
        if self == Self::Flash { 640 } else { 512 }
    }
    fn values(self) -> usize {
        if self == Self::Flash { 48 } else { 32 }
    }
    fn attn_width(self) -> usize {
        if self == Self::Flash { 6144 } else { 4096 }
    }
}

#[repr(C)]
struct Batch {
    states: [Ptr; 4],
    caches: [Ptr; 4],
    starts: [i32; 4],
    count: i32,
    width: i32,
    context: i32,
    positions: Ptr,
}
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut Ptr) -> i32;
    fn cublasDestroy_v2(handle: Ptr) -> i32;
    fn cublasSetStream_v2(handle: Ptr, stream: Ptr) -> i32;
    fn cudaMemcpyAsync(dst: Ptr, src: Ptr, n: usize, kind: i32, stream: Ptr) -> i32;
    fn cudaMemsetAsync(dst: Ptr, value: i32, n: usize, stream: Ptr) -> i32;
    fn oq_pack_fp8(src: Ptr, dst: Ptr, rows: i32, inner: i32) -> i32;
    fn oq_mx_round(src: Ptr, count: i32) -> i32;
    fn oq_tile_bf16(dst: Ptr, src: Ptr, rows: i32) -> i32;
    fn oq_work_size() -> usize;
    fn oq_state_size() -> usize;
    fn oq_set_stream(stream: Ptr);
    fn oq_stage(work: Ptr, ids: *const u32, n: i32) -> i32;
    fn oq_embed(work: Ptr, table: Ptr, n: i32) -> i32;
    fn oq_mix(work: Ptr, handle: Ptr, w: *const Ptr, n: i32, width: i32) -> i32;
    fn oq_lexical(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch) -> i32;
    fn oq_delta(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch, layer: i32) -> i32;
    fn oq_attention(
        work: Ptr,
        handle: Ptr,
        w: *const Ptr,
        b: *const Batch,
        layer: i32,
        kv_only: i32,
    ) -> i32;
    fn oq_moe(work: Ptr, handle: Ptr, w: *const Ptr, n: i32) -> i32;
    fn oq_lt_size() -> usize;
    fn oq_lt_pack(table: Ptr, sf: Ptr) -> i32;
    fn oq_pack_head(screen: Ptr, head: Ptr) -> i32;
    fn oq_screen_size() -> usize;
    fn oq_greedy_head(a: Ptr, screen: Ptr, head: Ptr, n: i32) -> i32;
    fn oq_logits(work: Ptr, head: Ptr, n: i32) -> i32;
    fn oq_argmax(work: Ptr, n: i32, dst: *mut u32) -> i32;
    fn oq_download(work: Ptr, n: i32, dst: *mut f32) -> i32;
    fn oq38_work_size() -> usize;
    fn oq38_state_size() -> usize;
    fn oq38_set_stream(stream: Ptr);
    fn oq38_stage(work: Ptr, ids: *const u32, n: i32) -> i32;
    fn oq38_embed(work: Ptr, table: Ptr, n: i32) -> i32;
    fn oq38_mix(work: Ptr, handle: Ptr, w: *const Ptr, n: i32, width: i32) -> i32;
    fn oq38_lexical_stage(work: Ptr, rows: *const u8, n: i32) -> i32;
    fn oq38_lexical(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch) -> i32;
    fn oq38_delta(work: Ptr, handle: Ptr, w: *const Ptr, b: *const Batch, layer: i32) -> i32;
    fn oq38_attention(
        work: Ptr,
        handle: Ptr,
        w: *const Ptr,
        b: *const Batch,
        layer: i32,
        kv_only: i32,
    ) -> i32;
    fn oq38_moe(work: Ptr, handle: Ptr, w: *const Ptr, n: i32) -> i32;
    fn oq38_logits(work: Ptr, head: Ptr, n: i32) -> i32;
    fn oq38_argmax(work: Ptr, n: i32, dst: *mut u32) -> i32;
    fn oq38_download(work: Ptr, n: i32, dst: *mut f32) -> i32;
    fn oktin_cuda_stream_create_detached(stream: *mut Ptr) -> i32;
    fn oktin_cuda_stream_destroy(stream: Ptr) -> i32;
    fn oktin_cuda_stream_sync(stream: Ptr) -> i32;
    fn oktin_cuda_graph_begin_capture(stream: Ptr) -> i32;
    fn oktin_cuda_graph_abort_capture(stream: Ptr) -> i32;
    fn oktin_cuda_graph_end_and_instantiate(stream: Ptr, graph: *mut Ptr, exec: *mut Ptr) -> i32;
    fn oktin_cuda_graph_launch(exec: Ptr, stream: Ptr) -> i32;
    fn oktin_cuda_graph_destroy(graph: Ptr, exec: Ptr) -> i32;
}

#[derive(Clone, Copy)]
struct Runtime {
    work_size: unsafe extern "C" fn() -> usize,
    state_size: unsafe extern "C" fn() -> usize,
    set_stream: unsafe extern "C" fn(Ptr),
    stage: unsafe extern "C" fn(Ptr, *const u32, i32) -> i32,
    embed: unsafe extern "C" fn(Ptr, Ptr, i32) -> i32,
    mix: unsafe extern "C" fn(Ptr, Ptr, *const Ptr, i32, i32) -> i32,
    lexical: unsafe extern "C" fn(Ptr, Ptr, *const Ptr, *const Batch) -> i32,
    delta: unsafe extern "C" fn(Ptr, Ptr, *const Ptr, *const Batch, i32) -> i32,
    attention: unsafe extern "C" fn(Ptr, Ptr, *const Ptr, *const Batch, i32, i32) -> i32,
    moe: unsafe extern "C" fn(Ptr, Ptr, *const Ptr, i32) -> i32,
    logits: unsafe extern "C" fn(Ptr, Ptr, i32) -> i32,
    argmax: unsafe extern "C" fn(Ptr, i32, *mut u32) -> i32,
    download: unsafe extern "C" fn(Ptr, i32, *mut f32) -> i32,
}
impl Runtime {
    fn for_variant(variant: Variant) -> Self {
        match variant {
            Variant::Moe => Self {
                work_size: oq_work_size,
                state_size: oq_state_size,
                set_stream: oq_set_stream,
                stage: oq_stage,
                embed: oq_embed,
                mix: oq_mix,
                lexical: oq_lexical,
                delta: oq_delta,
                attention: oq_attention,
                moe: oq_moe,
                logits: oq_logits,
                argmax: oq_argmax,
                download: oq_download,
            },
            Variant::Flash => Self {
                work_size: oq38_work_size,
                state_size: oq38_state_size,
                set_stream: oq38_set_stream,
                stage: oq38_stage,
                embed: oq38_embed,
                mix: oq38_mix,
                lexical: oq38_lexical,
                delta: oq38_delta,
                attention: oq38_attention,
                moe: oq38_moe,
                logits: oq38_logits,
                argmax: oq38_argmax,
                download: oq38_download,
            },
        }
    }
}

fn check(name: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        Err(format!("{name}: CUDA status {rc}"))
    } else {
        Ok(())
    }
}
fn alloc(n: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(n).map_err(|e| e.to_string())
}
fn copy(dst: &DeviceBuf, src: &DeviceBuf, stream: Ptr) -> Result<()> {
    if dst.bytes() != src.bytes() {
        return Err("incompatible state".into());
    }
    // SAFETY: disjoint, equally sized device allocations on the same GPU.
    check("state copy", unsafe {
        cudaMemcpyAsync(dst.as_ptr(), src.as_ptr(), src.bytes(), 3, stream)
    })
}
fn clear(b: &DeviceBuf, stream: Ptr) -> Result<()> {
    // SAFETY: the single GPU owner has exclusive use of this allocation.
    check("reset", unsafe {
        cudaMemsetAsync(b.as_ptr(), 0, b.bytes(), stream)
    })
}

pub trait Tensors {
    fn tensor(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&[u8]>;
    /// An owning immutable view; required for Flash's file-backed PLE shards.
    fn mapped_tensor(
        &self,
        _name: &str,
        _dtype: &str,
        _shape: &[usize],
    ) -> Result<Option<Box<dyn AsRef<[u8]> + Send + Sync>>> {
        Ok(None)
    }
}

struct Upload<'a> {
    tensors: &'a dyn Tensors,
    keep: Vec<DeviceBuf>,
    variant: Variant,
}
impl Upload<'_> {
    fn keep(&mut self, buf: DeviceBuf) -> Ptr {
        let p = buf.as_ptr();
        self.keep.push(buf);
        p
    }
    fn upload(&mut self, bytes: &[u8]) -> Result<Ptr> {
        Ok(self.keep(DeviceBuf::upload_bytes(bytes).map_err(|e| e.to_string())?))
    }
    fn data(&self, name: &str, ty: &str, shape: &[usize]) -> Result<&[u8]> {
        let bytes = self.tensors.tensor(name, ty, shape)?;
        let size = match ty {
            "F32" => 4,
            "I64" => 8,
            "BF16" => 2,
            _ => 1,
        };
        if bytes.len() != shape.iter().product::<usize>() * size {
            return Err(format!("invalid size for {name}"));
        }
        Ok(bytes)
    }
    fn weight(&mut self, name: &str, ty: &str, shape: &[usize]) -> Result<Ptr> {
        let buf =
            DeviceBuf::upload_bytes(self.data(name, ty, shape)?).map_err(|e| e.to_string())?;
        Ok(self.keep(buf))
    }
    fn bf(&mut self, p: &str, key: &str, dims: &[usize]) -> Result<Ptr> {
        self.weight(&format!("{p}{key}.weight"), "BF16", dims)
    }
    fn packed_fp8(&mut self, src: Ptr, rows: usize, inner: usize) -> Result<Ptr> {
        let buf = alloc(rows * inner + 4 * (rows / 128) * (inner / 128))?;
        // SAFETY: the source is a complete BF16 matrix. The result holds one
        // E4M3 byte per element and one FP32 scale for each 128x128 block.
        check("pack block FP8", unsafe {
            oq_pack_fp8(src, buf.as_ptr(), rows as i32, inner as i32)
        })?;
        Ok(self.keep(buf))
    }
    fn mixer(&mut self, p: &str, inject: bool) -> Result<[Ptr; 5]> {
        let s = self.variant.streams();
        let rank = self.variant.rank();
        let gain = self.bf(p, "hc_norm", &[s])?;
        let up = self.bf(p, "input_mix_weight_up", &[s, rank])?;
        if std::env::var("OKTIN_Q4_FP8_HC").is_ok_and(|v| v == "1") {
            let rows = (rank + if inject { 4 } else { 0 }).next_multiple_of(128);
            let mut raw = self
                .data(
                    &format!("{p}input_mix_weight_down.weight"),
                    "BF16",
                    &[rank, s],
                )?
                .to_vec();
            if inject {
                raw.extend_from_slice(self.data(
                    &format!("{p}block_inject_weight.weight"),
                    "BF16",
                    &[4, s],
                )?);
            }
            raw.resize(2 * rows * s, 0);
            let tmp = DeviceBuf::upload_bytes(&raw).map_err(|e| e.to_string())?;
            let packed = self.packed_fp8(tmp.as_ptr(), rows, s)?;
            // SAFETY: both ranks are divisible by 32 and up is freshly uploaded.
            check("round HC up", unsafe { oq_mx_round(up, (rank * s) as i32) })?;
            return Ok([gain, null_mut(), up, null_mut(), packed]);
        }
        Ok([
            gain,
            self.bf(p, "input_mix_weight_down", &[rank, s])?,
            up,
            if inject {
                self.bf(p, "block_inject_weight", &[4, s])?
            } else {
                null_mut()
            },
            null_mut(),
        ])
    }
    fn experts(&mut self, p: &str) -> Result<Ptr> {
        let h = self.variant.hidden();
        let m = self.variant.intermediate();
        let count = self.variant.experts();
        let shape = Shape::new(h, m).map_err(|e| e.to_string())?;
        let mut bytes =
            Vec::with_capacity(count * 3 * (shape.weight_bytes() + shape.scale_bytes()));
        let mut scales = Vec::new();
        let mut activation = [0f32; 2];
        for i in 0..count {
            for (mat, r, k) in [("gate", m, h), ("up", m, h), ("down", h, m)] {
                let base = format!("{p}experts.{i}.{mat}_proj.");
                bytes.extend_from_slice(self.data(&format!("{base}weight"), "U8", &[r, k / 2])?);
                bytes.extend_from_slice(self.data(
                    &format!("{base}weight_scale"),
                    "F8_E4M3",
                    &[r, k / 16],
                )?);
                let input = self.data(&format!("{base}input_scale"), "F32", &[])?;
                let range = f32::from_le_bytes(input.try_into().map_err(|_| "expected scalar")?);
                if !range.is_finite() || range <= 0. {
                    return Err(format!("invalid activation range for {base}"));
                }
                let bucket = usize::from(mat == "down");
                activation[bucket] = activation[bucket].max(range);
                let raw = self.data(&format!("{base}weight_scale_2"), "F32", &[])?;
                scales.push(f32::from_le_bytes(
                    raw.try_into().map_err(|_| "expected scalar")?,
                ));
            }
        }
        let base = self.upload(&bytes)?.cast::<u8>();
        let matrix = |i: usize| {
            let w = base.wrapping_add(i * (shape.weight_bytes() + shape.scale_bytes()));
            let mut matrix = Matrix::new(
                shape,
                w,
                shape.weight_bytes(),
                w.wrapping_add(shape.weight_bytes()),
                shape.scale_bytes(),
                scales[i],
            )
            .map_err(|e| e.to_string())?;
            matrix.input_scale = activation[usize::from(i % 3 == 2)];
            Ok::<_, String>(matrix)
        };
        let mut experts = Vec::with_capacity(count);
        for i in 0..count {
            experts.push(Expert {
                gate: matrix(i * 3)?,
                up: matrix(i * 3 + 1)?,
                down: matrix(i * 3 + 2)?,
            });
        }
        Ok(self.keep(nvfp4::upload_experts(&experts).map_err(|e| e.to_string())?))
    }
    fn layer(&mut self, i: usize) -> Result<Layer> {
        let h = self.variant.hidden();
        let m = self.variant.intermediate();
        let experts = self.variant.experts();
        let values = self.variant.values();
        let attention = self.variant.attn_width();
        let streams = self.variant.streams();
        let base = format!("model.language_model.layers.{i}.");
        let a = self.mixer(&format!("{base}attn_hyper_connection."), true)?;
        let b = self.mixer(&format!("{base}mlp_hyper_connection."), true)?;
        let p = &format!("{base}mlp.");
        let mut mlp = [
            self.bf(p, "gate", &[experts, h])?,
            self.bf(p, "shared_expert_gate", &[1, h])?,
            self.bf(p, "shared_expert.gate_proj", &[m, h])?,
            self.bf(p, "shared_expert.up_proj", &[m, h])?,
            self.bf(p, "shared_expert.down_proj", &[h, m])?,
            self.experts(p)?,
            null_mut(),
        ];
        // SAFETY: size is a constant from the linked CUDA implementation.
        if self.variant == Variant::Moe
            && std::env::var("OKTIN_Q4_LT").is_ok_and(|v| v == "1")
            && unsafe { oq_lt_size() } != 0
        {
            let sf = alloc(256 * 3 * 65536)?;
            // SAFETY: the validated table contains 256 experts, each with
            // three projections and 65536 scale bytes per projection.
            check("pack grouped scales", unsafe {
                oq_lt_pack(mlp[5], sf.as_ptr())
            })?;
            mlp[6] = self.keep(sf);
        }
        let mut attn = if i % 4 == 3 {
            let p = &format!("{base}self_attn.");
            [
                self.bf(p, "q_proj", &[2 * attention, h])?,
                self.bf(p, "k_proj", &[512, h])?,
                self.bf(p, "v_proj", &[512, h])?,
                self.bf(p, "indexer.index_qk_proj", &[640, h])?,
                self.bf(p, "q_norm", &[256])?,
                self.bf(p, "k_norm", &[256])?,
                self.bf(p, "indexer.q_layernorm", &[128])?,
                self.bf(p, "indexer.k_layernorm", &[128])?,
                self.bf(p, "o_proj", &[h, attention])?,
                null_mut(),
                null_mut(),
            ]
        } else {
            let p = &format!("{base}linear_attn.");
            [
                self.bf(p, "in_proj_qkv", &[streams, h])?,
                self.bf(p, "in_proj_z", &[values * 128, h])?,
                self.bf(p, "in_proj_a", &[values, h])?,
                self.bf(p, "in_proj_b", &[values, h])?,
                self.weight(&format!("{p}A_log"), "BF16", &[values])?,
                self.weight(&format!("{p}dt_bias"), "BF16", &[values])?,
                self.bf(p, "conv1d", &[streams, 1, 4])?,
                self.bf(p, "norm", &[128])?,
                self.bf(p, "out_proj", &[h, values * 128])?,
                null_mut(),
                null_mut(),
            ]
        };
        if self.variant == Variant::Moe && std::env::var("OKTIN_Q4_TILED").is_ok_and(|v| v == "1") {
            let z = if i % 4 == 3 { 0 } else { values * 128 };
            let tiled = alloc(2 * (S + z) * H)?;
            let ptr = tiled.as_ptr();
            // SAFETY: the 35B main input projection has S rows, followed
            // by the GDN Z projection where present. Both are BF16, K=2048.
            unsafe {
                check(
                    "tile input projection",
                    oq_tile_bf16(ptr, attn[0], S as i32),
                )?;
                if z != 0 {
                    let tail = ptr.byte_add(2 * S * H);
                    check(
                        "tile gate projection",
                        oq_tile_bf16(tail, attn[1], z as i32),
                    )?;
                }
            }
            attn[9] = self.keep(tiled);
        }
        if i % 4 != 3
            && self.variant == Variant::Moe
            && std::env::var("OKTIN_Q4_FP8_GDN_OUT").is_ok_and(|v| v == "1")
        {
            attn[10] = self.packed_fp8(attn[8], h, values * 128)?;
        }
        Ok(Layer { a, b, attn, mlp })
    }
    fn lexical(&mut self) -> Result<[Ptr; 11]> {
        let p = "model.language_model.layers.1.ple.";
        let e = &format!("{p}ple_embedding.");
        let sizes = format!("{e}ngram_heads_vocab_sizes");
        let offsets = format!("{e}ngram_heads_offsets");
        // Upload the exact bounds we validated, even for changing tensor sources.
        let sizes = self.data(&sizes, "I64", &[16])?.to_vec();
        let offsets = self.data(&offsets, "I64", &[16])?.to_vec();
        for (size, offset) in sizes
            .as_chunks::<8>()
            .0
            .iter()
            .zip(offsets.as_chunks::<8>().0)
        {
            let size = i64::from_le_bytes(*size);
            let offset = i64::from_le_bytes(*offset);
            if size < 1 || offset < 0 || size > 128 * 1250028 || offset > 128 * 1250028 - size {
                return Err("invalid lexical row range".into());
            }
        }
        let mut pointers = Vec::new();
        for i in 0..128 {
            let name = format!("{e}ngram_embedding.shard_{i}.weight");
            let ptr = self.weight(&name, "F8_E4M3", &[1250028, 128])?;
            pointers.extend_from_slice(&ptr.addr().to_ne_bytes());
        }
        Ok([
            self.weight(&format!("{e}layer_multipliers"), "I64", &[3])?,
            self.upload(&sizes)?,
            self.upload(&offsets)?,
            self.upload(&pointers)?,
            self.weight(&format!("{e}ngram_embedding.weight_scale"), "F32", &[1])?,
            self.bf(p, "key_proj", &[S, H])?,
            self.bf(p, "value_proj", &[H, H])?,
            self.bf(p, "norm_key", &[S])?,
            self.bf(p, "norm_query", &[S])?,
            self.bf(p, "norm_conv", &[S])?,
            self.bf(p, "conv1d", &[S, 1, 4])?,
        ])
    }

    fn flash_lexical(&mut self) -> Result<([Ptr; 11], CpuPle)> {
        let p = "model.language_model.layers.1.ple.";
        let e = &format!("{p}ple_embedding.");
        let mult = read_i64s::<3>(self.data(&format!("{e}layer_multipliers"), "I64", &[3])?)?;
        let sizes =
            read_i64s::<16>(self.data(&format!("{e}ngram_heads_vocab_sizes"), "I64", &[16])?)?;
        let offsets =
            read_i64s::<16>(self.data(&format!("{e}ngram_heads_offsets"), "I64", &[16])?)?;
        let capacity = (128 * FLASH_SHARD_ROWS) as i64;
        for (&size, &offset) in sizes.iter().zip(&offsets) {
            if size < 1 || offset < 0 || size > capacity || offset > capacity - size {
                return Err("invalid Flash lexical row range".into());
            }
        }
        let mut shards = Vec::with_capacity(128);
        for i in 0..128 {
            let name = format!("{e}ngram_embedding.shard_{i}.weight");
            let shard = self
                .tensors
                .mapped_tensor(&name, "F8_E4M3", &[FLASH_SHARD_ROWS, FLASH_HEAD_WIDTH])?
                .ok_or("Flash PLE requires owning memory-mapped tensors")?;
            if shard.as_ref().as_ref().len() != FLASH_SHARD_ROWS * FLASH_HEAD_WIDTH {
                return Err(format!("invalid size for {name}"));
            }
            shards.push(shard);
        }
        let h = self.variant.hidden();
        let s = self.variant.streams();
        // Flash stores the PLE tensor scale in BF16. Widen it exactly
        // before passing it to the common FP32 dequantization path.
        let raw = self.data(&format!("{e}ngram_embedding.weight_scale"), "BF16", &[1])?;
        let scale = f32::from_bits(u32::from(u16::from_le_bytes([raw[0], raw[1]])) << 16);
        if !scale.is_finite() || scale <= 0. {
            return Err("invalid Flash PLE weight scale".into());
        }
        let weights = [
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            self.upload(&scale.to_ne_bytes())?,
            self.bf(p, "key_proj", &[s, h])?,
            self.bf(p, "value_proj", &[h, h])?,
            self.bf(p, "norm_key", &[s])?,
            self.bf(p, "norm_query", &[s])?,
            self.bf(p, "norm_conv", &[s])?,
            self.bf(p, "conv1d", &[s, 1, 4])?,
        ];
        Ok((
            weights,
            CpuPle {
                shards,
                mult,
                sizes,
                offsets,
            },
        ))
    }
}

fn read_i64s<const N: usize>(data: &[u8]) -> Result<[i64; N]> {
    if data.len() != N * 8 {
        return Err("invalid lexical metadata".into());
    }
    let mut out = [0; N];
    for (dst, bytes) in out.iter_mut().zip(data.as_chunks::<8>().0) {
        *dst = i64::from_le_bytes(*bytes);
    }
    Ok(out)
}

struct CpuPle {
    shards: Vec<Box<dyn AsRef<[u8]> + Send + Sync>>,
    mult: [i64; 3],
    sizes: [i64; 16],
    offsets: [i64; 16],
}
impl CpuPle {
    fn rows(&self, id: u32, prev: [u32; 2]) -> [usize; 16] {
        let mut rows = [0; 16];
        let mut hash = self.mult[0].wrapping_mul(i64::from(id));
        let mut visible = true;
        for k in 1..=2 {
            let prior = prev[2 - k];
            visible &= prior != EOS;
            let prior = if visible { prior } else { EOS };
            hash ^= self.mult[k].wrapping_mul(i64::from(prior));
            for h in (k - 1) * 8..k * 8 {
                rows[h] = (hash.rem_euclid(self.sizes[h]) + self.offsets[h]) as usize;
            }
        }
        rows
    }

    fn gather(&self, ids: &[u32], mut prev: [u32; 2], out: &mut Vec<u8>) -> [u32; 2] {
        for &id in ids {
            for row in self.rows(id, prev) {
                let shard = self.shards[row / FLASH_SHARD_ROWS].as_ref().as_ref();
                let start = (row % FLASH_SHARD_ROWS) * FLASH_HEAD_WIDTH;
                out.extend_from_slice(&shard[start..start + FLASH_HEAD_WIDTH]);
            }
            prev = [prev[1], id];
        }
        prev
    }
}

struct Layer {
    a: [Ptr; 5],
    b: [Ptr; 5],
    attn: [Ptr; 11],
    mlp: [Ptr; 7],
}
struct Session {
    kv: DeviceBuf,
    state: DeviceBuf,
    saved: [DeviceBuf; 3],
    pos: usize,
    marks: [Option<usize>; 3],
    prev: [u32; 2],
    saved_prev: [Option<[u32; 2]>; 3],
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DecodeGraphKey {
    slots: [usize; MAX_SLOTS],
    bounds: [usize; MAX_SLOTS],
    count: usize,
    logits: bool,
}

// Match the group bound used by oq_attention when positions live on device.
// Zero identifies dense attention; sparse bounds are clipped to the pool.
fn decode_graph_key(
    slots: &[usize],
    positions: &[i32],
    width: usize,
    context: usize,
    logits: bool,
    sparse_enabled: bool,
) -> Option<DecodeGraphKey> {
    if slots.is_empty() || slots.len() > MAX_SLOTS || slots.len() != positions.len() || width != 1 {
        return None;
    }
    let mut key = DecodeGraphKey {
        slots: [0; MAX_SLOTS],
        bounds: [0; MAX_SLOTS],
        count: slots.len(),
        logits,
    };
    key.slots[..slots.len()].copy_from_slice(slots);
    for (i, &position) in positions.iter().enumerate() {
        let pos = usize::try_from(position).ok()?;
        if pos >= context {
            return None;
        }
        if pos >= 2048 {
            if !sparse_enabled {
                return None;
            }
            key.bounds[i] = ((pos + 1) / 4).next_multiple_of(256).min(context / 4);
        }
    }
    Some(key)
}

struct DecodeGraph {
    key: DecodeGraphKey,
    graph: Ptr,
    exec: Ptr,
}
pub struct Model {
    _weights: Vec<DeviceBuf>,
    cpu_ple: Option<CpuPle>,
    variant: Variant,
    runtime: Runtime,
    layers: Vec<Layer>,
    embed: Ptr,
    head: Ptr,
    screen: Ptr,
    lexical: [Ptr; 11],
    final_mix: [Ptr; 5],
    work: DeviceBuf,
    handle: Ptr,
    stream: Ptr,
    positions: DeviceBuf,
    graph_enabled: bool,
    sparse_graph_enabled: bool,
    graphs: Vec<DecodeGraph>,
    graph_disabled: Vec<DecodeGraphKey>,
    warmed: [[[bool; 2]; 2]; MAX_SLOTS],
    context: usize,
    sessions: Vec<Session>,
}
impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: initialized once by load, never shared across threads.
        unsafe {
            oktin_cuda_stream_sync(self.stream);
            for graph in self.graphs.drain(..) {
                oktin_cuda_graph_destroy(graph.graph, graph.exec);
            }
            cublasDestroy_v2(self.handle);
            oktin_cuda_stream_destroy(self.stream);
        }
    }
}
impl Model {
    pub fn load(source: &dyn Tensors, context: usize, slots: usize) -> Result<Self> {
        Self::load_variant(source, context, slots, Variant::Moe)
    }
    pub fn load_flash(source: &dyn Tensors, context: usize, slots: usize) -> Result<Self> {
        Self::load_variant(source, context, slots, Variant::Flash)
    }
    fn load_variant(
        source: &dyn Tensors,
        context: usize,
        slots: usize,
        variant: Variant,
    ) -> Result<Self> {
        if !(2..=133120).contains(&context) || !(1..=4).contains(&slots) {
            return Err("unsupported Qwen4 context or slot count".into());
        }
        let context = context.next_multiple_of(4);
        let runtime = Runtime::for_variant(variant);
        let mut u = Upload {
            tensors: source,
            keep: Vec::new(),
            variant,
        };
        let hidden = variant.hidden();
        let embed = u.bf("model.language_model.", "embed_tokens", &[VOCAB, hidden])?;
        let head = u.bf("", "lm_head", &[VOCAB, hidden])?;
        let screen = if variant == Variant::Moe {
            // SAFETY: these buffers match the 35B vocabulary packing ABI.
            let screen = u.keep(alloc(unsafe { oq_screen_size() })?);
            check("pack vocabulary", unsafe { oq_pack_head(screen, head) })?;
            screen
        } else {
            null_mut()
        };
        let final_mix = u.mixer("model.language_model.hyper_connection_mixer.", false)?;
        let (lexical, cpu_ple) = if variant == Variant::Flash {
            let (weights, ple) = u.flash_lexical()?;
            (weights, Some(ple))
        } else {
            (u.lexical()?, None)
        };
        let mut layers = Vec::new();
        for i in 0..variant.layers() {
            layers.push(u.layer(i)?);
            if i % 4 == 3 {
                eprintln!("Qwen4: loaded {}/{} layers", i + 1, variant.layers());
            }
        }
        // SAFETY: no arguments or side effects, sizes come from the compiled CUDA ABI.
        let (scratch, sz) = unsafe { ((runtime.work_size)(), (runtime.state_size)()) };
        let work = alloc(scratch)?;
        let positions = alloc(MAX_SLOTS * std::mem::size_of::<i32>())?;
        let mut sessions = Vec::new();
        for _ in 0..slots {
            let s = Session {
                kv: alloc((variant.layers() / 4) * context * 1184 * 2)?,
                state: alloc(sz)?,
                saved: [alloc(sz)?, alloc(sz)?, alloc(sz)?],
                pos: 0,
                marks: [None; 3],
                prev: [EOS; 2],
                saved_prev: [None; 3],
            };
            sessions.push(s);
        }
        let mut handle = null_mut();
        // SAFETY: handle is a writable pointer and this thread owns the device.
        check("cuBLAS", unsafe { cublasCreate_v2(&mut handle) })?;
        let mut stream = null_mut();
        // All Qwen kernels, cuBLAS and transfers must use the same captureable stream.
        // SAFETY: these handles are owned by this model and destroyed on failure/drop.
        unsafe {
            if let Err(e) = check("stream", oktin_cuda_stream_create_detached(&mut stream)) {
                cublasDestroy_v2(handle);
                return Err(e);
            }
            if let Err(e) = check("cuBLAS stream", cublasSetStream_v2(handle, stream)) {
                oktin_cuda_stream_destroy(stream);
                cublasDestroy_v2(handle);
                return Err(e);
            }
        }
        let mut model = Self {
            _weights: u.keep,
            cpu_ple,
            variant,
            runtime,
            layers,
            embed,
            head,
            screen,
            lexical,
            final_mix,
            work,
            handle,
            stream,
            positions,
            graph_enabled: variant == Variant::Moe
                && std::env::var_os("OKTIN_NO_CUDA_GRAPH").is_none(),
            sparse_graph_enabled: std::env::var("OKTIN_Q4_SPARSE_GRAPH").is_ok_and(|v| v == "1"),
            graphs: Vec::new(),
            graph_disabled: Vec::new(),
            warmed: [[[false; 2]; 2]; MAX_SLOTS],
            context,
            sessions,
        };
        for i in 0..slots {
            model.reset(i, true)?;
        }
        Ok(model)
    }
    pub fn reset(&mut self, slot: usize, wipe: bool) -> Result<()> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        s.marks = [None; 3];
        s.saved_prev = [None; 3];
        s.prev = [EOS; 2];
        s.pos = 0;
        clear(&s.state, self.stream)?;
        if wipe {
            clear(&s.kv, self.stream)?;
            for b in &s.saved {
                clear(b, self.stream)?;
            }
        }
        Ok(())
    }
    pub fn checkpoint(&mut self, slot: usize, bank: usize) -> Result<()> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        copy(
            s.saved.get(bank).ok_or("invalid cache bank")?,
            &s.state,
            self.stream,
        )?;
        s.marks[bank] = Some(s.pos);
        s.saved_prev[bank] = Some(s.prev);
        Ok(())
    }
    pub fn restore(&mut self, slot: usize, bank: usize) -> Result<usize> {
        let s = self.sessions.get_mut(slot).ok_or("invalid slot")?;
        let end = s
            .marks
            .get(bank)
            .copied()
            .flatten()
            .ok_or("missing cache checkpoint")?;
        copy(&s.state, &s.saved[bank], self.stream)?;
        s.pos = end;
        s.prev = s.saved_prev[bank].ok_or("missing lexical checkpoint")?;
        for (mark, prev) in s.marks.iter_mut().zip(&mut s.saved_prev) {
            if mark.is_some_and(|p| p > end) {
                *mark = None;
                *prev = None;
            }
        }
        Ok(end)
    }
    fn forward(&self, batch: &Batch, logits: bool, lexical: Option<&[u8]>) -> Result<()> {
        let a = self.work.as_ptr();
        let h = self.handle;
        let n = batch.count * batch.width;
        // SAFETY: all weights and session pointers are owned by this model. The
        // caller validates the batch and holds its buffers through stream sync.
        unsafe {
            check("embed", (self.runtime.embed)(a, self.embed, n))?;
            for (i, l) in self.layers.iter().enumerate() {
                if i == 1 {
                    if self.variant == Variant::Flash {
                        let rows = lexical.ok_or("missing Flash lexical rows")?;
                        check(
                            "stage lexical rows",
                            oq38_lexical_stage(a, rows.as_ptr(), n),
                        )?;
                    }
                    check(
                        "lexical",
                        (self.runtime.lexical)(a, h, self.lexical.as_ptr(), batch),
                    )?;
                }
                check(
                    "attention mixer",
                    (self.runtime.mix)(a, h, l.a.as_ptr(), n, 0),
                )?;
                if i % 4 == 3 {
                    // With no consumer of the final hidden rows, only KV and
                    // pooled keys are live. Checkpoints always request logits.
                    let kv_only = !logits && i + 1 == self.layers.len();
                    check(
                        "QSA",
                        (self.runtime.attention)(
                            a,
                            h,
                            l.attn.as_ptr(),
                            batch,
                            (i / 4) as i32,
                            kv_only as i32,
                        ),
                    )?;
                    if kv_only {
                        break;
                    }
                } else {
                    check(
                        "GDN",
                        (self.runtime.delta)(a, h, l.attn.as_ptr(), batch, (i - i / 4) as i32),
                    )?;
                }
                check("MLP mixer", (self.runtime.mix)(a, h, l.b.as_ptr(), n, 0))?;
                check("experts", (self.runtime.moe)(a, h, l.mlp.as_ptr(), n))?;
            }
            if logits {
                check(
                    "final mixer",
                    (self.runtime.mix)(a, h, self.final_mix.as_ptr(), batch.count, batch.width),
                )?;
            }
        }
        Ok(())
    }

    fn capture_graph(&self, batch: &Batch, logits: bool) -> Result<(Ptr, Ptr)> {
        // Capture records launches only. State changes occur on the subsequent launch.
        unsafe {
            if let Err(e) = check("begin capture", oktin_cuda_graph_begin_capture(self.stream)) {
                oktin_cuda_graph_abort_capture(self.stream);
                return Err(e);
            }
            if let Err(e) = self.forward(batch, logits, None) {
                oktin_cuda_graph_abort_capture(self.stream);
                return Err(e);
            }
            let (mut graph, mut exec) = (null_mut(), null_mut());
            if let Err(e) = check(
                "instantiate graph",
                oktin_cuda_graph_end_and_instantiate(self.stream, &mut graph, &mut exec),
            ) {
                oktin_cuda_graph_abort_capture(self.stream);
                return Err(e);
            }
            Ok((graph, exec))
        }
    }

    /// Input is sequence-major. Every row has the same number of new tokens.
    pub fn step(&mut self, slots: &[usize], ids: &[u32], logits: bool) -> Result<Vec<f32>> {
        self.run(slots, ids, logits, None)
    }
    pub fn greedy(&mut self, slots: &[usize], ids: &[u32]) -> Result<Vec<u32>> {
        let mut tokens = [0; MAX_SLOTS];
        self.run(slots, ids, true, Some(&mut tokens))?;
        let tokens = &tokens[..slots.len()];
        if tokens.iter().any(|&id| id as usize >= VOCAB) {
            return Err("nonfinite model output".into());
        }
        Ok(tokens.to_vec())
    }
    fn run(
        &mut self,
        slots: &[usize],
        ids: &[u32],
        logits: bool,
        greedy: Option<&mut [u32; MAX_SLOTS]>,
    ) -> Result<Vec<f32>> {
        let count = slots.len();
        if count == 0
            || count > MAX_SLOTS
            || ids.is_empty()
            || ids.len() > MAX_ROWS
            || !ids.len().is_multiple_of(count)
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("invalid input batch".into());
        }
        let width = ids.len() / count;
        let mut batch = Batch {
            states: [null_mut(); 4],
            caches: [null_mut(); 4],
            starts: [0; 4],
            count: count as i32,
            width: width as i32,
            context: self.context as i32,
            positions: null_mut(),
        };
        for (i, &id) in slots.iter().enumerate() {
            let slot = self.sessions.get(id).ok_or("invalid slot")?;
            if slots[..i].contains(&id) || slot.pos + width > self.context {
                return Err("duplicate slot or context exceeded".into());
            }
            batch.states[i] = slot.state.as_ptr();
            batch.caches[i] = slot.kv.as_ptr();
            batch.starts[i] = slot.pos as i32;
        }
        // Gather file-backed rows before issuing GPU work. Keep both the
        // gathered buffer and its mmap owners alive until the stream drains.
        let mut next_prev = [[EOS; 2]; MAX_SLOTS];
        let lexical = if let Some(ple) = &self.cpu_ple {
            let mut rows = Vec::with_capacity(ids.len() * self.variant.hidden());
            for (i, &slot) in slots.iter().enumerate() {
                next_prev[i] = ple.gather(
                    &ids[i * width..(i + 1) * width],
                    self.sessions[slot].prev,
                    &mut rows,
                );
            }
            Some(rows)
        } else {
            None
        };
        let a = self.work.as_ptr();
        let n = ids.len() as i32;
        let graph_key = if self.graph_enabled {
            decode_graph_key(
                slots,
                &batch.starts[..count],
                width,
                self.context,
                logits,
                self.sparse_graph_enabled,
            )
        } else {
            None
        };
        let mut result = vec![
            0.;
            if logits && greedy.is_none() {
                count * VOCAB
            } else {
                0
            }
        ];
        let mut eager = false;
        // Every input pointer stays live until the unconditional stream synchronization below.
        let dispatched = (|| -> Result<()> {
            unsafe {
                (self.runtime.set_stream)(self.stream);
                check("stage tokens", (self.runtime.stage)(a, ids.as_ptr(), n))?;
                let mut exec = null_mut();
                if let Some(key) = graph_key {
                    check(
                        "stage positions",
                        cudaMemcpyAsync(
                            self.positions.as_ptr(),
                            batch.starts.as_ptr() as Ptr,
                            count * std::mem::size_of::<i32>(),
                            1,
                            self.stream,
                        ),
                    )?;
                    if let Some(graph) = self.graphs.iter().find(|g| g.key == key) {
                        exec = graph.exec;
                    } else if self.warmed[count - 1]
                        [usize::from(key.bounds[..count].iter().any(|&bound| bound != 0))]
                        [logits as usize]
                        && !self.graph_disabled.contains(&key)
                    {
                        batch.positions = self.positions.as_ptr();
                        match self.capture_graph(&batch, logits) {
                            Ok((graph, captured)) => {
                                // Graphs contain thousands of nodes. Bound their memory use
                                // when schedulers vary the order of active slots.
                                if self.graphs.len() == 8 {
                                    let old = self.graphs.remove(0);
                                    oktin_cuda_graph_destroy(old.graph, old.exec);
                                }
                                self.graphs.push(DecodeGraph {
                                    key,
                                    graph,
                                    exec: captured,
                                });
                                exec = captured;
                            }
                            Err(e) => {
                                eprintln!(
                                    "Qwen4: CUDA graph unavailable for this batch ({e}); using eager execution"
                                );
                                self.graph_disabled.push(key);
                            }
                        }
                    }
                }
                if exec.is_null() {
                    batch.positions = null_mut();
                    eager = true;
                    self.forward(&batch, logits, lexical.as_deref())?;
                } else {
                    check("graph launch", oktin_cuda_graph_launch(exec, self.stream))?;
                }
                if let Some(tokens) = greedy {
                    if self.variant == Variant::Moe {
                        check(
                            "greedy head",
                            oq_greedy_head(a, self.screen, self.head, count as i32),
                        )?;
                    } else {
                        check("head", (self.runtime.logits)(a, self.head, count as i32))?;
                    }
                    check(
                        "greedy selection",
                        (self.runtime.argmax)(a, count as i32, tokens.as_mut_ptr()),
                    )?;
                } else if logits {
                    check("head", (self.runtime.logits)(a, self.head, count as i32))?;
                    check(
                        "download logits",
                        (self.runtime.download)(a, count as i32, result.as_mut_ptr()),
                    )?;
                }
            }
            Ok(())
        })();
        // Also synchronize on error: async transfers borrow input/output buffers, and a
        // partially submitted decode must not outlive this call.
        let synchronized = check("Qwen4 stream", unsafe {
            oktin_cuda_stream_sync(self.stream)
        });
        dispatched?;
        synchronized?;
        if eager && width == 1 {
            let sparse = batch.starts[..count].iter().any(|&pos| pos >= 2048);
            self.warmed[count - 1][usize::from(sparse)][logits as usize] = true;
        }
        for (i, &id) in slots.iter().enumerate() {
            if self.cpu_ple.is_some() {
                self.sessions[id].prev = next_prev[i];
            }
            self.sessions[id].pos += width;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod graph_key_tests {
    use super::*;

    fn key(slots: &[usize], positions: &[i32], context: usize) -> DecodeGraphKey {
        decode_graph_key(slots, positions, 1, context, true, true).unwrap()
    }

    #[test]
    fn separates_dense_sparse_and_group_boundaries() {
        let dense = key(&[2], &[2047], 4096);
        let first = key(&[2], &[2048], 4096);
        assert_ne!(dense, first);
        assert_eq!(first, key(&[2], &[2050], 4096));
        assert_ne!(first, key(&[2], &[2051], 4096));
        assert_eq!(key(&[2], &[2051], 4096), key(&[2], &[3074], 4096));
        assert_ne!(key(&[2], &[3074], 4096), key(&[2], &[3075], 4096));
    }

    #[test]
    fn keys_each_slot_and_clips_at_context_end() {
        let mixed = key(&[3, 0], &[2048, 2051], 2060);
        assert_eq!(mixed.bounds, [512, 515, 0, 0]);
        assert_eq!(mixed, key(&[3, 0], &[2050, 2059], 2060));
        assert_ne!(mixed, key(&[0, 3], &[2050, 2059], 2060));
        assert_ne!(mixed, key(&[3, 0], &[2051, 2050], 2060));
    }

    #[test]
    fn capture_is_single_token_and_sparse_is_opt_in() {
        assert!(decode_graph_key(&[0], &[2048], 1, 4096, true, false).is_none());
        assert!(decode_graph_key(&[0], &[2047], 1, 4096, true, false).is_some());
        assert!(decode_graph_key(&[0], &[2048], 2, 4096, true, true).is_none());
        assert!(decode_graph_key(&[0], &[4096], 1, 4096, true, true).is_none());
        assert!(decode_graph_key(&[0, 1], &[0], 1, 4096, true, true).is_none());
        assert_ne!(
            key(&[0], &[2048], 4096),
            decode_graph_key(&[0], &[2048], 1, 4096, false, true).unwrap()
        );
    }

    #[test]
    fn preserves_separate_segments_across_long_context_boundaries() {
        assert_eq!(key(&[0], &[16384], 32768).bounds[0], 4096);
        assert_eq!(key(&[0], &[16387], 32768).bounds[0], 4352);
        assert_ne!(key(&[0], &[16384], 32768), key(&[0], &[16387], 32768));
    }
}

#[cfg(test)]
mod flash_ple_tests {
    use super::*;

    fn table() -> CpuPle {
        let mut bytes = vec![0u8; 8 * FLASH_HEAD_WIDTH];
        for row in 0..8 {
            bytes[row * FLASH_HEAD_WIDTH..(row + 1) * FLASH_HEAD_WIDTH].fill(row as u8);
        }
        CpuPle {
            shards: vec![Box::new(bytes)],
            mult: [1, 3, 5],
            sizes: [8; 16],
            offsets: [0; 16],
        }
    }

    #[test]
    fn hashes_respect_eos_and_ngram_order() {
        let ple = table();
        assert_eq!(
            ple.rows(7, [10, 11]),
            [6, 6, 6, 6, 6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4]
        );
        assert_eq!(
            ple.rows(7, [10, EOS]),
            [3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7]
        );
    }

    #[test]
    fn hashes_wrap_signed_products_before_remainder() {
        let mut ple = table();
        ple.mult = [i64::MAX, i64::MIN, i64::MAX - 2];
        ple.sizes = [13; 16];
        assert_eq!(
            ple.rows(248319, [248318, 248317]),
            [7, 7, 7, 7, 7, 7, 7, 7, 11, 11, 11, 11, 11, 11, 11, 11]
        );
    }

    #[test]
    fn gather_is_chunk_and_checkpoint_invariant() {
        let ple = table();
        let ids = [7, EOS, 8, 2];
        let mut whole = Vec::new();
        let end = ple.gather(&ids, [10, 11], &mut whole);
        let mut split = Vec::new();
        let saved = ple.gather(&ids[..2], [10, 11], &mut split);
        let split_end = ple.gather(&ids[2..], saved, &mut split);
        let mut replay = Vec::new();
        let replay_end = ple.gather(&ids[2..], saved, &mut replay);
        assert_eq!(whole, split);
        assert_eq!(replay, whole[2 * 16 * FLASH_HEAD_WIDTH..]);
        assert_eq!(end, [8, 2]);
        assert_eq!(split_end, end);
        assert_eq!(replay_end, end);
    }
}
