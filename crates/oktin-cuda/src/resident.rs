#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
use crate::CudaError;

#[cfg(feature = "cuda")]
extern "C" {
    fn oktin_cuda_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn oktin_cuda_free(dev_ptr: *mut c_void) -> i32;
    fn oktin_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn oktin_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn oktin_cuda_synchronize() -> i32;
    fn oktin_cuda_stream_create(out_stream: *mut *mut c_void) -> i32;
    fn oktin_cuda_stream_destroy(stream: *mut c_void) -> i32;
    fn oktin_cuda_stream_sync(stream: *mut c_void) -> i32;
    fn oktin_cuda_set_active_stream(stream: *mut c_void);
    fn oktin_cuda_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_cuda_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_cuda_graph_begin_capture(stream: *mut c_void) -> i32;
    fn oktin_cuda_graph_end_and_instantiate(
        stream: *mut c_void,
        out_graph: *mut *mut c_void,
        out_exec: *mut *mut c_void,
    ) -> i32;
    fn oktin_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
    fn oktin_cuda_graph_destroy(graph: *mut c_void, exec: *mut c_void) -> i32;
    fn oktin_embed_lookup_bf16_g(
        d_table_bf16: *const c_void,
        d_params: *const i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    fn oktin_embed_lookup_q4(
        d_table_q4: *const u8,
        d_scales_bf16: *const c_void,
        token_id: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    fn oktin_embed_lookup_q4_g(
        d_table_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_params: *const i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    fn oktin_gqa_attention_kv_bf16_g(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;
    fn oktin_gqa_attention_kv_bf16_q8_g(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;

    fn oktin_embed_lookup_bf16(
        d_table_bf16: *const c_void,
        token_id: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    fn oktin_bf16_rmsnorm(
        d_x: *const f32,
        d_weight_bf16: *const c_void,
        d_out: *mut f32,
        rows: i32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    fn oktin_bf16_gemv_fast(
        d_weight_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_q4_gemv_fast(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_add_bf16_bias(d_dst: *mut f32, d_bias_bf16: *const c_void, n: i32) -> i32;
    fn oktin_add_inplace_f32(d_a: *mut f32, d_b: *const f32, n: i32) -> i32;
    fn oktin_rope_apply(
        d_vec: *mut f32,
        num_heads: i32,
        head_dim: i32,
        pos: i32,
        theta: f32,
    ) -> i32;
    fn oktin_kv_append_bf16(
        d_cache_bf16: *mut c_void,
        d_src: *const f32,
        pos: i32,
        kv_dim: i32,
    ) -> i32;
    fn oktin_gqa_attention_kv_bf16(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        seq_len: i32,
        scale: f32,
    ) -> i32;
    fn oktin_swiglu_silu_mul(d_gate: *const f32, d_up: *const f32, d_out: *mut f32, n: i32) -> i32;
    fn oktin_apply_repetition_penalty(
        d_logits: *mut f32,
        vocab_size: i32,
        d_recent_tokens: *const u32,
        n_recent: i32,
        penalty: f32,
    ) -> i32;
    fn oktin_argmax_sample(d_logits: *const f32, n: i32, d_out_idx: *mut u32) -> i32;
    fn oktin_cuda_host_alloc(host_ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn oktin_cuda_host_free(host_ptr: *mut c_void) -> i32;
    fn oktin_quantize_q8_g64(
        d_x: *const f32,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        n: i32,
    ) -> i32;
    fn oktin_q4_gemv_dp4a(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_bias_bf16: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_q4_gemv_qkv_dp4a(
        qw: *const u8,
        qs: *const c_void,
        qb: *const c_void,
        kw: *const u8,
        ks: *const c_void,
        kb: *const c_void,
        vw: *const u8,
        vs: *const c_void,
        vb: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *mut f32,
        q_dim: i32,
        kv_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_q4_gemv_swiglu_dp4a(
        gate_w: *const u8,
        gate_s: *const c_void,
        up_w: *const u8,
        up_s: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        inter_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_residual_add_rmsnorm(
        d_hidden: *mut f32,
        d_proj: *const f32,
        d_weight_bf16: *const c_void,
        d_out: *mut f32,
        rows: i32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    fn oktin_residual_add_rmsnorm_q8(
        d_hidden: *mut f32,
        d_proj: *const f32,
        d_weight_bf16: *const c_void,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    fn oktin_rope_kv_append_g(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_bf16: *mut c_void,
        d_v_cache_bf16: *mut c_void,
        d_inv_freq: *const f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
    ) -> i32;
    fn oktin_argmax_fast(
        d_logits: *const f32,
        n: i32,
        d_tmp_vals: *mut f32,
        d_tmp_idxs: *mut u32,
        d_out_idx: *mut u32,
    ) -> i32;
    fn oktin_q4_gemm_prefill(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_bf16_gemv_matmul(
        d_weight_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        batch: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
    fn oktin_embed_lookup_q4_batch(
        d_table_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_tokens: *const u32,
        batch_m: i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    fn oktin_embed_lookup_bf16_batch(
        d_table_bf16: *const c_void,
        d_tokens: *const u32,
        batch_m: i32,
        vocab: i32,
        hidden: i32,
        d_out: *mut f32,
    ) -> i32;
    fn oktin_add_bf16_bias_batch(
        d_dst: *mut f32,
        d_bias_bf16: *const c_void,
        batch_m: i32,
        dim: i32,
    ) -> i32;
    fn oktin_rope_kv_append_batch(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_bf16: *mut c_void,
        d_v_cache_bf16: *mut c_void,
        d_inv_freq: *const f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
    ) -> i32;
    fn oktin_gqa_attention_kv_bf16_batch(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    fn oktin_gqa_attention_kv_bf16_flash_batch(
        d_q: *const f32,
        d_k_cache_bf16: *const c_void,
        d_v_cache_bf16: *const c_void,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    fn oktin_rope_kv_append_q8_g(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q8: *mut i8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
    ) -> i32;
    fn oktin_rope_kv_append_q8_batch(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q8: *mut i8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
    ) -> i32;
    fn oktin_gqa_attention_kv_q8_g(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q8: *const i8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;
    fn oktin_gqa_attention_kv_q8_batch(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q8: *const i8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    fn oktin_rope_kv_append_k8v4_g(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q4: *mut u8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
    ) -> i32;
    fn oktin_rope_kv_append_k8v4_batch(
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *const f32,
        d_k_cache_q8: *mut i8,
        d_v_cache_q4: *mut u8,
        d_k_scales: *mut f32,
        d_v_scales: *mut f32,
        d_inv_freq: *const f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
    ) -> i32;
    fn oktin_gqa_attention_kv_k8v4_g(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q4: *const u8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        d_params: *const i32,
        scale: f32,
    ) -> i32;
    fn oktin_gqa_attention_kv_k8v4_batch(
        d_q: *const f32,
        d_k_cache_q8: *const i8,
        d_v_cache_q4: *const u8,
        d_k_scales: *const f32,
        d_v_scales: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        start_pos: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        scale: f32,
    ) -> i32;
    fn oktin_quantize_q8_g64_batch(
        d_x: *const f32,
        d_out_pairs: *mut c_void,
        d_out_scales: *mut f32,
        d_out_bias: *mut f32,
        batch_m: i32,
        n: i32,
    ) -> i32;
    fn oktin_q4_gemm_dp4a_prefill(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
}

/// RAII GPU VRAM allocation. Automatically calls `cudaFree` on drop.
#[cfg(feature = "cuda")]
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for DeviceBuf {}
#[cfg(feature = "cuda")]
unsafe impl Sync for DeviceBuf {}

#[cfg(feature = "cuda")]
impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { oktin_cuda_malloc(&mut ptr, bytes.max(4)) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(Self { ptr, bytes })
    }

    pub fn upload_bytes(data: &[u8]) -> Result<Self, CudaError> {
        let buf = Self::alloc(data.len())?;
        let rc =
            unsafe { oktin_cuda_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len()) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(buf)
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_f32_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(feature = "cuda")]
impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = oktin_cuda_free(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bfloat16` bits.
#[cfg(feature = "cuda")]
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        return if (bits & 0x007F_FFFF) != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Symmetric group-wise Q4 (group_size = 64) quantizer for BF16 weight bytes `[out_dim, in_dim]`.
/// Returns `(packed_u8, scales_f32)` with scales pre-rounded to BF16 (round-to-nearest-even) so
/// quantized nibbles match the exact effective scale stored on GPU.
#[cfg(feature = "cuda")]
pub fn quantize_bf16_to_q4_g64(
    raw_bf16: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<f32>) {
    let groups_per_row = in_dim / 64;
    let packed_per_row = in_dim / 2;
    let mut packed = vec![0u8; out_dim * packed_per_row];
    let mut scales = vec![0.0f32; out_dim * groups_per_row];

    let bf16_to_f32 = |lo: u8, hi: u8| -> f32 {
        let bits = (u16::from_le_bytes([lo, hi]) as u32) << 16;
        f32::from_bits(bits)
    };

    // Parallelize row quantization across physical CPU cores to slash cold-start latency
    // on larger models (3B/7B+).
    use rayon::prelude::*;
    packed
        .par_chunks_mut(packed_per_row)
        .zip(scales.par_chunks_mut(groups_per_row))
        .enumerate()
        .for_each(|(row, (row_packed, row_scales))| {
            let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
            for g in 0..groups_per_row {
                let base = g * 64;
                let mut max_abs = 0.0f32;
                for k in 0..64 {
                    let b = (base + k) * 2;
                    let vf = bf16_to_f32(row_bytes[b], row_bytes[b + 1]);
                    let v = if vf.is_finite() { vf.abs() } else { 0.0 };
                    if v > max_abs {
                        max_abs = v;
                    }
                }
                let raw_scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                let scale_bf16 = f32_to_bf16_bits(raw_scale);
                let eff_scale = f32::from_bits((scale_bf16 as u32) << 16).max(1e-30);
                let inv_scale = 1.0 / eff_scale;
                row_scales[g] = eff_scale;

                for pair in 0..32 {
                    let b0 = (base + pair * 2) * 2;
                    let b1 = (base + pair * 2 + 1) * 2;
                    let v0_raw = bf16_to_f32(row_bytes[b0], row_bytes[b0 + 1]);
                    let v1_raw = bf16_to_f32(row_bytes[b1], row_bytes[b1 + 1]);
                    let v0 = if v0_raw.is_finite() { v0_raw } else { 0.0 };
                    let v1 = if v1_raw.is_finite() { v1_raw } else { 0.0 };
                    let q0 = (v0 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
                    let q1 = (v1 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
                    row_packed[g * 32 + pair] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                }
            }
        });
    (packed, scales)
}

#[cfg(feature = "cuda")]
pub enum DeviceWeight {
    Bf16(DeviceBuf),
    Q4 { data: DeviceBuf, scales: DeviceBuf },
}

#[cfg(feature = "cuda")]
impl DeviceWeight {
    pub fn upload_bf16(raw: &[u8]) -> Result<Self, CudaError> {
        Ok(Self::Bf16(DeviceBuf::upload_bytes(raw)?))
    }

    pub fn upload_q4_raw(packed: &[u8], scales_bf16: &[u8]) -> Result<Self, CudaError> {
        Ok(Self::Q4 {
            data: DeviceBuf::upload_bytes(packed)?,
            scales: DeviceBuf::upload_bytes(scales_bf16)?,
        })
    }

    pub fn quantize_bf16_to_q4_g64_packed(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        if !in_dim.is_multiple_of(64) || raw.len() != out_dim * in_dim * 2 {
            return None;
        }
        let (packed, scales) = quantize_bf16_to_q4_g64(raw, out_dim, in_dim);
        let mut scales_bf16 = Vec::with_capacity(scales.len() * 2);
        for s in scales {
            let bits = f32_to_bf16_bits(s);
            scales_bf16.extend_from_slice(&bits.to_le_bytes());
        }
        Some((packed, scales_bf16))
    }

    pub fn upload_q4_from_bf16(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, CudaError> {
        if let Some((packed, scales_bf16)) =
            Self::quantize_bf16_to_q4_g64_packed(raw, out_dim, in_dim)
        {
            Self::upload_q4_raw(&packed, &scales_bf16)
        } else {
            Self::upload_bf16(raw)
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.bytes(),
            Self::Q4 { data, scales } => data.bytes() + scales.bytes(),
        }
    }

    /// Launches the BF16 or Q4_G64 GEMV kernel into `d_out`.
    ///
    /// # Safety
    /// `d_x` must point to at least `in_dim` valid device `f32` elements and `d_out`
    /// must point to at least `out_dim` writable device `f32` elements.
    #[inline]
    pub unsafe fn gemv(&self, d_x: *const f32, d_out: *mut f32, out_dim: i32, in_dim: i32) -> i32 {
        match self {
            Self::Bf16(b) => oktin_bf16_gemv_fast(b.as_ptr(), d_x, d_out, out_dim, in_dim),
            Self::Q4 { data, scales } => oktin_q4_gemv_fast(
                data.as_ptr() as *const u8,
                scales.as_ptr() as *const c_void,
                d_x,
                d_out,
                out_dim,
                in_dim,
            ),
        }
    }

    /// Launches the batched BF16 or Q4_G64 prefill GEMM kernel into `d_out`.
    ///
    /// # Safety
    /// `d_x` must point to at least `batch_m * in_dim` valid device `f32` elements and `d_out`
    /// must point to at least `batch_m * out_dim` writable device `f32` elements.
    #[inline]
    pub unsafe fn gemm_batch(
        &self,
        d_x: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32 {
        match self {
            Self::Bf16(b) => {
                oktin_bf16_gemv_matmul(b.as_ptr(), d_x, d_out, batch_m, out_dim, in_dim)
            }
            Self::Q4 { data, scales } => oktin_q4_gemm_prefill(
                data.as_ptr() as *const u8,
                scales.as_ptr() as *const c_void,
                d_x,
                d_out,
                batch_m,
                out_dim,
                in_dim,
            ),
        }
    }

    /// # Safety
    /// For `Q4` weights with `in_dim % 64 == 0`, `d_x_pairs`, `d_x_scales`, and `d_x_bias` must
    /// hold the `oktin_quantize_q8_g64_batch` output for `d_x`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_batch_dp4a(
        &self,
        d_x: *const f32,
        d_x_pairs: *const c_void,
        d_x_scales: *const f32,
        d_x_bias: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32 {
        match self {
            Self::Bf16(b) => {
                oktin_bf16_gemv_matmul(b.as_ptr(), d_x, d_out, batch_m, out_dim, in_dim)
            }
            Self::Q4 { data, scales } => {
                if in_dim > 0 && (in_dim % 64) == 0 {
                    oktin_q4_gemm_dp4a_prefill(
                        data.as_ptr() as *const u8,
                        scales.as_ptr() as *const c_void,
                        d_x_pairs,
                        d_x_scales,
                        d_x_bias,
                        d_out,
                        batch_m,
                        out_dim,
                        in_dim,
                    )
                } else {
                    oktin_q4_gemm_prefill(
                        data.as_ptr() as *const u8,
                        scales.as_ptr() as *const c_void,
                        d_x,
                        d_out,
                        batch_m,
                        out_dim,
                        in_dim,
                    )
                }
            }
        }
    }

    #[inline]
    pub fn q4_ptrs(&self) -> Option<(*const u8, *const c_void)> {
        match self {
            Self::Q4 { data, scales } => {
                Some((data.as_ptr() as *const u8, scales.as_ptr() as *const c_void))
            }
            Self::Bf16(_) => None,
        }
    }
}

#[cfg(feature = "cuda")]
pub struct ResidentLayerWeights {
    pub in_norm: DeviceBuf,
    pub q_w: DeviceWeight,
    pub q_b: Option<DeviceBuf>,
    pub q_norm: Option<DeviceBuf>,
    pub k_w: DeviceWeight,
    pub k_b: Option<DeviceBuf>,
    pub k_norm: Option<DeviceBuf>,
    pub v_w: DeviceWeight,
    pub v_b: Option<DeviceBuf>,
    pub o_w: DeviceWeight,
    pub post_norm: DeviceBuf,
    pub gate_w: DeviceWeight,
    pub up_w: DeviceWeight,
    pub down_w: DeviceWeight,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    #[default]
    Bf16,
    Q8,
    K8V4,
}

#[cfg(feature = "cuda")]
impl KvQuantMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "f16" => Some(Self::Bf16),
            "q8" | "int8" | "q8_0" => Some(Self::Q8),
            "k8v4" | "q8q4" => Some(Self::K8V4),
            _ => None,
        }
    }
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct ResidentConfig {
    pub hidden: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub inter_dim: usize,
    pub vocab: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
}

/// Host-side overflow layers in Hybrid CPU+GPU mode, powered by `oktin_core::cpu_engine`
/// (persistent thread pool sized to physical cores + AVX2/FMA `Q4_G64` kernels).
#[cfg(feature = "cuda")]
pub use oktin_core::cpu_engine::{
    sample_logits, CpuLayer, CpuModelConfig, Rope as CpuRope, SamplingConfig,
};

#[cfg(feature = "cuda")]
fn to_cpu_cfg(cfg: &ResidentConfig) -> CpuModelConfig {
    CpuModelConfig {
        hidden: cfg.hidden,
        q_dim: cfg.q_dim,
        kv_dim: cfg.kv_dim,
        inter_dim: cfg.inter_dim,
        vocab: cfg.vocab,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
        rms_eps: cfg.rms_eps,
        rope_theta: cfg.rope_theta,
        max_seq: cfg.max_seq,
    }
}

#[cfg(feature = "cuda")]
struct PrefillScratch {
    max_m: usize,
    b_tokens: DeviceBuf,
    b_hidden: DeviceBuf,
    b_normed: DeviceBuf,
    b_q: DeviceBuf,
    b_k: DeviceBuf,
    b_v: DeviceBuf,
    b_attn: DeviceBuf,
    b_proj: DeviceBuf,
    b_gate: DeviceBuf,
    b_up: DeviceBuf,
    b_x_pairs: DeviceBuf,
    b_x_scales: DeviceBuf,
    b_x_bias: DeviceBuf,
}

#[cfg(feature = "cuda")]
impl PrefillScratch {
    fn alloc(cfg: &ResidentConfig, max_m: usize) -> Result<Self, CudaError> {
        let max_dim = cfg.hidden.max(cfg.q_dim).max(cfg.inter_dim);
        let max_pairs = max_m * max_dim.div_ceil(8);
        let max_groups = max_m * max_dim.div_ceil(64);
        Ok(Self {
            max_m,
            b_tokens: DeviceBuf::alloc(max_m * 4)?,
            b_hidden: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_normed: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_q: DeviceBuf::alloc(max_m * cfg.q_dim * 4)?,
            b_k: DeviceBuf::alloc(max_m * cfg.kv_dim * 4)?,
            b_v: DeviceBuf::alloc(max_m * cfg.kv_dim * 4)?,
            b_attn: DeviceBuf::alloc(max_m * cfg.q_dim * 4)?,
            b_proj: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_gate: DeviceBuf::alloc(max_m * cfg.inter_dim * 4)?,
            b_up: DeviceBuf::alloc(max_m * cfg.inter_dim * 4)?,
            b_x_pairs: DeviceBuf::alloc(max_pairs * 8)?,
            b_x_scales: DeviceBuf::alloc(max_groups * 4)?,
            b_x_bias: DeviceBuf::alloc(max_groups * 4)?,
        })
    }
}

/// Persistent full-GPU or Hybrid CPU+GPU BF16/Q4 transformer engine where GPU layers, KV cache,
/// and scratch buffers live inside VRAM. Only `u32` token ID crosses PCIe in full-GPU mode.
#[cfg(feature = "cuda")]
pub struct ResidentCudaEngine {
    pub cfg: ResidentConfig,
    pub embed_w: DeviceWeight,
    pub final_norm_w: DeviceBuf,
    pub lm_head_w: Option<DeviceWeight>, // None => tied to embed_w
    pub layers: Vec<ResidentLayerWeights>,
    pub cpu_layers: Vec<CpuLayer>,
    cpu_cfg: CpuModelConfig,
    cpu_rope: CpuRope,
    pub k_caches: Vec<DeviceBuf>,
    pub v_caches: Vec<DeviceBuf>,
    pub k_scales: Vec<DeviceBuf>,
    pub v_scales: Vec<DeviceBuf>,
    pub kv_quant: KvQuantMode,
    // Scratch buffers
    d_hidden: DeviceBuf,
    d_normed: DeviceBuf,
    d_q: DeviceBuf,
    d_k: DeviceBuf,
    d_v: DeviceBuf,
    d_attn: DeviceBuf,
    d_proj: DeviceBuf,
    d_gate: DeviceBuf,
    d_up: DeviceBuf,
    d_logits: DeviceBuf,
    d_recent_tokens: DeviceBuf,
    d_params: DeviceBuf, // [token_id, pos, seq_len] for CUDA Graph replay
    d_tok_out: DeviceBuf,
    // Precomputed RoPE inv_freq, Q8 DP4A activation scratch, and multi-block argmax scratch
    d_inv_freq: DeviceBuf,
    d_x_pairs: DeviceBuf,
    d_x_scales: DeviceBuf,
    d_x_bias: DeviceBuf,
    d_argmax_vals: DeviceBuf,
    d_argmax_idxs: DeviceBuf,
    prefill_scratch: Option<PrefillScratch>,
    governor_prefill_chunk: usize,
    governor_yield_ms: u64,
    verify_logits: Option<(usize, DeviceBuf)>,
    pinned_hidden: *mut f32,
    pinned_tok_out: *mut u32,
    decode_stream: *mut c_void,
    cuda_graph: *mut c_void,
    cuda_graph_exec: *mut c_void,
    cuda_graph_kv: *mut c_void,
    cuda_graph_kv_exec: *mut c_void,
    cuda_graph_head: *mut c_void,
    cuda_graph_head_exec: *mut c_void,
    use_cuda_graph: bool,
    pub cached_tokens: Vec<u32>,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub sampling: SamplingConfig,
    rng_state: u64,
}

#[cfg(feature = "cuda")]
unsafe impl Send for ResidentCudaEngine {}
#[cfg(feature = "cuda")]
unsafe impl Sync for ResidentCudaEngine {}

#[cfg(feature = "cuda")]
impl Drop for ResidentCudaEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.cuda_graph.is_null() || !self.cuda_graph_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph, self.cuda_graph_exec);
                self.cuda_graph = std::ptr::null_mut();
                self.cuda_graph_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_kv.is_null() || !self.cuda_graph_kv_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_kv, self.cuda_graph_kv_exec);
                self.cuda_graph_kv = std::ptr::null_mut();
                self.cuda_graph_kv_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_head.is_null() || !self.cuda_graph_head_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_head, self.cuda_graph_head_exec);
                self.cuda_graph_head = std::ptr::null_mut();
                self.cuda_graph_head_exec = std::ptr::null_mut();
            }
            if !self.pinned_hidden.is_null() {
                let _ = oktin_cuda_host_free(self.pinned_hidden as *mut c_void);
                self.pinned_hidden = std::ptr::null_mut();
            }
            if !self.pinned_tok_out.is_null() {
                let _ = oktin_cuda_host_free(self.pinned_tok_out as *mut c_void);
                self.pinned_tok_out = std::ptr::null_mut();
            }
            if !self.decode_stream.is_null() {
                let _ = oktin_cuda_stream_destroy(self.decode_stream);
                self.decode_stream = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    pub fn new(
        cfg: ResidentConfig,
        embed_w: DeviceWeight,
        final_norm_w: DeviceBuf,
        lm_head_w: Option<DeviceWeight>,
        layers: Vec<ResidentLayerWeights>,
    ) -> Result<Self, CudaError> {
        Self::new_with_kv_quant(
            cfg,
            embed_w,
            final_norm_w,
            lm_head_w,
            layers,
            KvQuantMode::Bf16,
        )
    }

    pub fn new_with_kv_quant(
        cfg: ResidentConfig,
        embed_w: DeviceWeight,
        final_norm_w: DeviceBuf,
        lm_head_w: Option<DeviceWeight>,
        layers: Vec<ResidentLayerWeights>,
        kv_quant: KvQuantMode,
    ) -> Result<Self, CudaError> {
        let n_layers = layers.len();
        let (k_bytes, v_bytes, scale_bytes) = match kv_quant {
            KvQuantMode::Bf16 => (
                cfg.max_seq * cfg.kv_dim * 2,
                cfg.max_seq * cfg.kv_dim * 2,
                0,
            ),
            KvQuantMode::Q8 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
            KvQuantMode::K8V4 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * (cfg.kv_dim / 2),
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
        };
        let mut k_caches = Vec::with_capacity(n_layers);
        let mut v_caches = Vec::with_capacity(n_layers);
        let mut k_scales = Vec::with_capacity(n_layers);
        let mut v_scales = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            k_caches.push(DeviceBuf::alloc(k_bytes)?);
            v_caches.push(DeviceBuf::alloc(v_bytes)?);
            if scale_bytes > 0 {
                k_scales.push(DeviceBuf::alloc(scale_bytes)?);
                v_scales.push(DeviceBuf::alloc(scale_bytes)?);
            }
        }

        let half = (cfg.head_dim / 2).max(1);
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2.0 * i as f32) / cfg.head_dim as f32))
            .collect();
        let inv_freq_bytes = unsafe {
            std::slice::from_raw_parts(inv_freq.as_ptr() as *const u8, inv_freq.len() * 4)
        };
        let d_inv_freq = DeviceBuf::upload_bytes(inv_freq_bytes)?;
        let max_in_dim = cfg.hidden.max(cfg.q_dim).max(cfg.inter_dim).max(64);
        let max_groups = max_in_dim.div_ceil(64);
        let max_pairs = max_groups * 8;
        let mut pinned_ptr: *mut c_void = std::ptr::null_mut();
        let pin_rc = unsafe { oktin_cuda_host_alloc(&mut pinned_ptr, cfg.hidden * 4) };
        let pinned_hidden = if pin_rc == 0 {
            pinned_ptr as *mut f32
        } else {
            std::ptr::null_mut()
        };
        let mut pinned_tok_ptr: *mut c_void = std::ptr::null_mut();
        // Pinned host scratch: [0] tok_out, [1..4] params(3), [4..132] recent_tokens(128)
        let pin_tok_rc = unsafe { oktin_cuda_host_alloc(&mut pinned_tok_ptr, 132 * 4) };
        let pinned_tok_out = if pin_tok_rc == 0 {
            pinned_tok_ptr as *mut u32
        } else {
            std::ptr::null_mut()
        };

        Ok(Self {
            d_hidden: DeviceBuf::alloc(cfg.hidden * 4)?,
            d_normed: DeviceBuf::alloc(cfg.hidden * 4)?,
            d_q: DeviceBuf::alloc(cfg.q_dim * 4)?,
            d_k: DeviceBuf::alloc(cfg.kv_dim * 4)?,
            d_v: DeviceBuf::alloc(cfg.kv_dim * 4)?,
            d_attn: DeviceBuf::alloc(cfg.q_dim * 4)?,
            d_proj: DeviceBuf::alloc(cfg.hidden * 4)?,
            d_gate: DeviceBuf::alloc(cfg.inter_dim * 4)?,
            d_up: DeviceBuf::alloc(cfg.inter_dim * 4)?,
            d_logits: DeviceBuf::alloc(cfg.vocab * 4)?,
            d_recent_tokens: DeviceBuf::alloc(128 * 4)?,
            d_params: DeviceBuf::alloc(3 * 4)?,
            d_tok_out: DeviceBuf::alloc(4)?,
            d_inv_freq,
            d_x_pairs: DeviceBuf::alloc(max_pairs * 8)?,
            d_x_scales: DeviceBuf::alloc(max_groups * 4)?,
            d_x_bias: DeviceBuf::alloc(max_groups * 4)?,
            d_argmax_vals: DeviceBuf::alloc(64 * 4)?,
            d_argmax_idxs: DeviceBuf::alloc(64 * 4)?,
            prefill_scratch: Some(PrefillScratch::alloc(&cfg, 64.min(cfg.max_seq.max(1)))?),
            governor_prefill_chunk: 0,
            governor_yield_ms: 0,
            verify_logits: None,
            pinned_hidden,
            pinned_tok_out,
            decode_stream: std::ptr::null_mut(),
            cuda_graph: std::ptr::null_mut(),
            cuda_graph_exec: std::ptr::null_mut(),
            cuda_graph_kv: std::ptr::null_mut(),
            cuda_graph_kv_exec: std::ptr::null_mut(),
            cuda_graph_head: std::ptr::null_mut(),
            cuda_graph_head_exec: std::ptr::null_mut(),
            use_cuda_graph: std::env::var_os("OKTIN_NO_CUDA_GRAPH").is_none(),
            cfg: cfg.clone(),
            cpu_cfg: to_cpu_cfg(&cfg),
            cpu_rope: CpuRope::new(cfg.head_dim, cfg.rope_theta),
            embed_w,
            final_norm_w,
            lm_head_w,
            layers,
            cpu_layers: Vec::new(),
            k_caches,
            v_caches,
            k_scales,
            v_scales,
            kv_quant,
            cached_tokens: Vec::new(),
            repetition_penalty: 1.12,
            repetition_window: 128,
            sampling: SamplingConfig::default(),
            rng_state: 42,
        })
    }

    pub fn set_sampling(&mut self, cfg: SamplingConfig) {
        let penalty_changed = (self.repetition_penalty - cfg.repeat_penalty).abs() > 1e-6;
        self.sampling = cfg;
        self.repetition_penalty = cfg.repeat_penalty;
        self.rng_state = cfg.seed;
        if penalty_changed {
            // Repetition penalty is baked into captured CUDA graph kernel args; rebuild lazily.
            unsafe {
                if !self.cuda_graph_exec.is_null() || !self.cuda_graph.is_null() {
                    let _ = oktin_cuda_graph_destroy(self.cuda_graph, self.cuda_graph_exec);
                    self.cuda_graph = std::ptr::null_mut();
                    self.cuda_graph_exec = std::ptr::null_mut();
                }
                if !self.cuda_graph_head_exec.is_null() || !self.cuda_graph_head.is_null() {
                    let _ =
                        oktin_cuda_graph_destroy(self.cuda_graph_head, self.cuda_graph_head_exec);
                    self.cuda_graph_head = std::ptr::null_mut();
                    self.cuda_graph_head_exec = std::ptr::null_mut();
                }
            }
        }
    }

    pub fn set_cpu_layers(&mut self, cpu_layers: Vec<CpuLayer>) {
        self.cpu_layers = cpu_layers;
    }

    /// Pre-captures CUDA Graphs at model load time so the very first user request incurs zero
    /// graph-instantiation latency.
    pub fn warmup_graphs(&mut self) -> Result<(), CudaError> {
        if !self.use_cuda_graph {
            return Ok(());
        }
        if self.cpu_layers.is_empty() {
            if self.cuda_graph_exec.is_null() {
                self.capture_decode_graph(true)?;
            }
        } else {
            if self.cuda_graph_kv_exec.is_null() {
                self.capture_decode_graph(false)?;
            }
            if self.cuda_graph_head_exec.is_null() {
                self.capture_head_graph()?;
            }
        }
        Ok(())
    }

    pub fn clear_kv(&mut self) {
        self.cached_tokens.clear();
        for l in &mut self.cpu_layers {
            l.clear();
        }
    }

    /// Re-allocates GPU KV cache buffers if they were previously released by `trim_memory()`.
    pub fn ensure_kv_allocated(&mut self) -> Result<(), CudaError> {
        let n_layers = self.layers.len();
        if self.k_caches.len() == n_layers {
            return Ok(());
        }
        let cfg = &self.cfg;
        let (k_bytes, v_bytes, scale_bytes) = match self.kv_quant {
            KvQuantMode::Bf16 => (
                cfg.max_seq * cfg.kv_dim * 2,
                cfg.max_seq * cfg.kv_dim * 2,
                0,
            ),
            KvQuantMode::Q8 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
            KvQuantMode::K8V4 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * (cfg.kv_dim / 2),
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
        };
        self.k_caches.clear();
        self.v_caches.clear();
        self.k_scales.clear();
        self.v_scales.clear();
        for _ in 0..n_layers {
            self.k_caches.push(DeviceBuf::alloc(k_bytes)?);
            self.v_caches.push(DeviceBuf::alloc(v_bytes)?);
            if scale_bytes > 0 {
                self.k_scales.push(DeviceBuf::alloc(scale_bytes)?);
                self.v_scales.push(DeviceBuf::alloc(scale_bytes)?);
            }
        }
        Ok(())
    }

    /// Reclaims ALL temporary working-set VRAM (prefill scratch, speculative verify logits,
    /// captured CUDA graphs, and GPU KV caches) without unloading model weights or exiting.
    /// Next request transparently re-allocates KV buffers and re-captures graphs.
    pub fn trim_memory(&mut self) -> usize {
        let mut reclaimed = 0usize;
        if let Some(sc) = self.prefill_scratch.take() {
            reclaimed += sc.b_tokens.bytes()
                + sc.b_hidden.bytes()
                + sc.b_normed.bytes()
                + sc.b_q.bytes()
                + sc.b_k.bytes()
                + sc.b_v.bytes()
                + sc.b_attn.bytes()
                + sc.b_proj.bytes()
                + sc.b_gate.bytes()
                + sc.b_up.bytes()
                + sc.b_x_pairs.bytes()
                + sc.b_x_scales.bytes()
                + sc.b_x_bias.bytes();
        }
        if let Some((_, buf)) = self.verify_logits.take() {
            reclaimed += buf.bytes();
        }
        unsafe {
            if !self.cuda_graph.is_null() || !self.cuda_graph_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph, self.cuda_graph_exec);
                self.cuda_graph = std::ptr::null_mut();
                self.cuda_graph_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_kv.is_null() || !self.cuda_graph_kv_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_kv, self.cuda_graph_kv_exec);
                self.cuda_graph_kv = std::ptr::null_mut();
                self.cuda_graph_kv_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_head.is_null() || !self.cuda_graph_head_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_head, self.cuda_graph_head_exec);
                self.cuda_graph_head = std::ptr::null_mut();
                self.cuda_graph_head_exec = std::ptr::null_mut();
            }
        }
        reclaimed += self.kv_cache_bytes();
        self.k_caches.clear();
        self.v_caches.clear();
        self.k_scales.clear();
        self.v_scales.clear();
        self.clear_kv();
        reclaimed
    }

    pub fn total_vram_bytes(&self) -> usize {
        let mut sum = self.embed_w.bytes() + self.final_norm_w.bytes();
        if let Some(ref lh) = self.lm_head_w {
            sum += lh.bytes();
        }
        for l in &self.layers {
            sum += l.in_norm.bytes()
                + l.q_w.bytes()
                + l.k_w.bytes()
                + l.v_w.bytes()
                + l.o_w.bytes()
                + l.post_norm.bytes()
                + l.gate_w.bytes()
                + l.up_w.bytes()
                + l.down_w.bytes();
            if let Some(ref b) = l.q_b {
                sum += b.bytes();
            }
            if let Some(ref b) = l.k_b {
                sum += b.bytes();
            }
            if let Some(ref b) = l.v_b {
                sum += b.bytes();
            }
        }
        for c in &self.k_caches {
            sum += c.bytes();
        }
        for c in &self.v_caches {
            sum += c.bytes();
        }
        for c in &self.k_scales {
            sum += c.bytes();
        }
        for c in &self.v_scales {
            sum += c.bytes();
        }
        sum
    }

    /// Updates live Elastic Resource Governor hints (prefill chunk cap and inter-chunk yield).
    pub fn set_governor_hints(&mut self, prefill_chunk: usize, yield_ms: u64) {
        self.governor_prefill_chunk = prefill_chunk;
        self.governor_yield_ms = yield_ms;
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.k_caches
            .iter()
            .chain(self.v_caches.iter())
            .chain(self.k_scales.iter())
            .chain(self.v_scales.iter())
            .map(|c| c.bytes())
            .sum()
    }

    fn capture_decode_graph(&mut self, include_head: bool) -> Result<(), CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        let cfg = &self.cfg;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let d_params = self.d_params.as_ptr() as *const i32;
        let win = self.repetition_window.min(128);
        let can_dp4a_hidden = cfg.hidden.is_multiple_of(64) && cfg.hidden <= 8192;
        let can_dp4a_q = cfg.q_dim.is_multiple_of(64);
        let can_dp4a_inter = cfg.inter_dim.is_multiple_of(64);

        unsafe {
            if self.decode_stream.is_null() {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
            chk(oktin_cuda_graph_begin_capture(self.decode_stream))?;

            match self.embed_w {
                DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16_g(
                    b.as_ptr(),
                    d_params,
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
                DeviceWeight::Q4 {
                    ref data,
                    ref scales,
                } => chk(oktin_embed_lookup_q4_g(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    d_params,
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
            }

            for (i, layer) in self.layers.iter().enumerate() {
                let prev_proj = if i == 0 {
                    std::ptr::null()
                } else {
                    self.d_proj.as_f32_ptr() as *const f32
                };
                if can_dp4a_hidden {
                    if let (Some((qw, qs)), Some((kw, ks)), Some((vw, vs))) = (
                        layer.q_w.q4_ptrs(),
                        layer.k_w.q4_ptrs(),
                        layer.v_w.q4_ptrs(),
                    ) {
                        chk(oktin_residual_add_rmsnorm_q8(
                            self.d_hidden.as_f32_ptr(),
                            prev_proj,
                            layer.in_norm.as_ptr(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        let qb = layer
                            .q_b
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr() as *const c_void);
                        let kb = layer
                            .k_b
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr() as *const c_void);
                        let vb = layer
                            .v_b
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr() as *const c_void);
                        chk(oktin_q4_gemv_qkv_dp4a(
                            qw,
                            qs,
                            qb,
                            kw,
                            ks,
                            kb,
                            vw,
                            vs,
                            vb,
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            cfg.q_dim as i32,
                            cfg.kv_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                    } else {
                        chk(oktin_residual_add_rmsnorm(
                            self.d_hidden.as_f32_ptr(),
                            prev_proj,
                            layer.in_norm.as_ptr(),
                            self.d_normed.as_f32_ptr(),
                            1,
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        chk(layer.q_w.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_q.as_f32_ptr(),
                            cfg.q_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                        chk(layer.k_w.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            cfg.kv_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                        chk(layer.v_w.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            cfg.kv_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                        if let Some(ref b) = layer.q_b {
                            chk(oktin_add_bf16_bias(
                                self.d_q.as_f32_ptr(),
                                b.as_ptr(),
                                cfg.q_dim as i32,
                            ))?;
                        }
                        if let Some(ref b) = layer.k_b {
                            chk(oktin_add_bf16_bias(
                                self.d_k.as_f32_ptr(),
                                b.as_ptr(),
                                cfg.kv_dim as i32,
                            ))?;
                        }
                        if let Some(ref b) = layer.v_b {
                            chk(oktin_add_bf16_bias(
                                self.d_v.as_f32_ptr(),
                                b.as_ptr(),
                                cfg.kv_dim as i32,
                            ))?;
                        }
                    }
                } else {
                    chk(oktin_residual_add_rmsnorm(
                        self.d_hidden.as_f32_ptr(),
                        prev_proj,
                        layer.in_norm.as_ptr(),
                        self.d_normed.as_f32_ptr(),
                        1,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    chk(layer.q_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_q.as_f32_ptr(),
                        cfg.q_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(layer.k_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_k.as_f32_ptr(),
                        cfg.kv_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(layer.v_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_v.as_f32_ptr(),
                        cfg.kv_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    if let Some(ref b) = layer.q_b {
                        chk(oktin_add_bf16_bias(
                            self.d_q.as_f32_ptr(),
                            b.as_ptr(),
                            cfg.q_dim as i32,
                        ))?;
                    }
                    if let Some(ref b) = layer.k_b {
                        chk(oktin_add_bf16_bias(
                            self.d_k.as_f32_ptr(),
                            b.as_ptr(),
                            cfg.kv_dim as i32,
                        ))?;
                    }
                    if let Some(ref b) = layer.v_b {
                        chk(oktin_add_bf16_bias(
                            self.d_v.as_f32_ptr(),
                            b.as_ptr(),
                            cfg.kv_dim as i32,
                        ))?;
                    }
                }

                if let Some(ref qn) = layer.q_norm {
                    chk(oktin_bf16_rmsnorm(
                        self.d_q.as_f32_ptr(),
                        qn.as_ptr(),
                        self.d_q.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.head_dim as i32,
                        cfg.rms_eps,
                    ))?;
                }
                if let Some(ref kn) = layer.k_norm {
                    chk(oktin_bf16_rmsnorm(
                        self.d_k.as_f32_ptr(),
                        kn.as_ptr(),
                        self.d_k.as_f32_ptr(),
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        cfg.rms_eps,
                    ))?;
                }

                if self.kv_quant == KvQuantMode::K8V4 {
                    chk(oktin_rope_kv_append_k8v4_g(
                        self.d_q.as_f32_ptr(),
                        self.d_k.as_f32_ptr(),
                        self.d_v.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *mut i8,
                        self.v_caches[i].as_ptr() as *mut u8,
                        self.k_scales[i].as_f32_ptr(),
                        self.v_scales[i].as_f32_ptr(),
                        self.d_inv_freq.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        d_params,
                    ))?;
                    chk(oktin_gqa_attention_kv_k8v4_g(
                        self.d_q.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *const i8,
                        self.v_caches[i].as_ptr() as *const u8,
                        self.k_scales[i].as_f32_ptr() as *const f32,
                        self.v_scales[i].as_f32_ptr() as *const f32,
                        self.d_attn.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        d_params,
                        scale,
                    ))?;
                    if can_dp4a_q {
                        if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                            chk(oktin_quantize_q8_g64(
                                self.d_attn.as_f32_ptr(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                cfg.q_dim as i32,
                            ))?;
                            chk(oktin_q4_gemv_dp4a(
                                ow,
                                os,
                                std::ptr::null(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        } else {
                            chk(layer.o_w.gemv(
                                self.d_attn.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        }
                    } else {
                        chk(layer.o_w.gemv(
                            self.d_attn.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                } else if self.kv_quant == KvQuantMode::Q8 {
                    chk(oktin_rope_kv_append_q8_g(
                        self.d_q.as_f32_ptr(),
                        self.d_k.as_f32_ptr(),
                        self.d_v.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *mut i8,
                        self.v_caches[i].as_ptr() as *mut i8,
                        self.k_scales[i].as_f32_ptr(),
                        self.v_scales[i].as_f32_ptr(),
                        self.d_inv_freq.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        d_params,
                    ))?;
                    chk(oktin_gqa_attention_kv_q8_g(
                        self.d_q.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *const i8,
                        self.v_caches[i].as_ptr() as *const i8,
                        self.k_scales[i].as_f32_ptr() as *const f32,
                        self.v_scales[i].as_f32_ptr() as *const f32,
                        self.d_attn.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        d_params,
                        scale,
                    ))?;
                    if can_dp4a_q {
                        if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                            chk(oktin_quantize_q8_g64(
                                self.d_attn.as_f32_ptr(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                cfg.q_dim as i32,
                            ))?;
                            chk(oktin_q4_gemv_dp4a(
                                ow,
                                os,
                                std::ptr::null(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        } else {
                            chk(layer.o_w.gemv(
                                self.d_attn.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        }
                    } else {
                        chk(layer.o_w.gemv(
                            self.d_attn.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                } else {
                    chk(oktin_rope_kv_append_g(
                        self.d_q.as_f32_ptr(),
                        self.d_k.as_f32_ptr(),
                        self.d_v.as_f32_ptr(),
                        self.k_caches[i].as_ptr(),
                        self.v_caches[i].as_ptr(),
                        self.d_inv_freq.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        d_params,
                    ))?;

                    if can_dp4a_q && cfg.head_dim.is_multiple_of(64) && cfg.head_dim <= 256 {
                        if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                            chk(oktin_gqa_attention_kv_bf16_q8_g(
                                self.d_q.as_f32_ptr(),
                                self.k_caches[i].as_ptr(),
                                self.v_caches[i].as_ptr(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                cfg.num_heads as i32,
                                cfg.num_kv_heads as i32,
                                cfg.head_dim as i32,
                                d_params,
                                scale,
                            ))?;
                            chk(oktin_q4_gemv_dp4a(
                                ow,
                                os,
                                std::ptr::null(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        } else {
                            chk(oktin_gqa_attention_kv_bf16_g(
                                self.d_q.as_f32_ptr(),
                                self.k_caches[i].as_ptr(),
                                self.v_caches[i].as_ptr(),
                                self.d_attn.as_f32_ptr(),
                                cfg.num_heads as i32,
                                cfg.num_kv_heads as i32,
                                cfg.head_dim as i32,
                                d_params,
                                scale,
                            ))?;
                            chk(layer.o_w.gemv(
                                self.d_attn.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        }
                    } else {
                        chk(oktin_gqa_attention_kv_bf16_g(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            self.d_attn.as_f32_ptr(),
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            d_params,
                            scale,
                        ))?;
                        if can_dp4a_q {
                            if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                                chk(oktin_quantize_q8_g64(
                                    self.d_attn.as_f32_ptr(),
                                    self.d_x_pairs.as_ptr(),
                                    self.d_x_scales.as_f32_ptr(),
                                    self.d_x_bias.as_f32_ptr(),
                                    cfg.q_dim as i32,
                                ))?;
                                chk(oktin_q4_gemv_dp4a(
                                    ow,
                                    os,
                                    std::ptr::null(),
                                    self.d_x_pairs.as_ptr(),
                                    self.d_x_scales.as_f32_ptr(),
                                    self.d_x_bias.as_f32_ptr(),
                                    self.d_proj.as_f32_ptr(),
                                    cfg.hidden as i32,
                                    cfg.q_dim as i32,
                                ))?;
                            } else {
                                chk(layer.o_w.gemv(
                                    self.d_attn.as_f32_ptr(),
                                    self.d_proj.as_f32_ptr(),
                                    cfg.hidden as i32,
                                    cfg.q_dim as i32,
                                ))?;
                            }
                        } else {
                            chk(layer.o_w.gemv(
                                self.d_attn.as_f32_ptr(),
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                            ))?;
                        }
                    }
                }

                if can_dp4a_hidden {
                    if let (Some((gw, gs)), Some((uw, us))) =
                        (layer.gate_w.q4_ptrs(), layer.up_w.q4_ptrs())
                    {
                        chk(oktin_residual_add_rmsnorm_q8(
                            self.d_hidden.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            layer.post_norm.as_ptr(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        chk(oktin_q4_gemv_swiglu_dp4a(
                            gw,
                            gs,
                            uw,
                            us,
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            self.d_gate.as_f32_ptr(),
                            cfg.inter_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                    } else {
                        chk(oktin_residual_add_rmsnorm(
                            self.d_hidden.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            layer.post_norm.as_ptr(),
                            self.d_normed.as_f32_ptr(),
                            1,
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        chk(layer.gate_w.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_gate.as_f32_ptr(),
                            cfg.inter_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                        chk(layer.up_w.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_up.as_f32_ptr(),
                            cfg.inter_dim as i32,
                            cfg.hidden as i32,
                        ))?;
                        chk(oktin_swiglu_silu_mul(
                            self.d_gate.as_f32_ptr(),
                            self.d_up.as_f32_ptr(),
                            self.d_gate.as_f32_ptr(),
                            cfg.inter_dim as i32,
                        ))?;
                    }
                } else {
                    chk(oktin_residual_add_rmsnorm(
                        self.d_hidden.as_f32_ptr(),
                        self.d_proj.as_f32_ptr(),
                        layer.post_norm.as_ptr(),
                        self.d_normed.as_f32_ptr(),
                        1,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    chk(layer.gate_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_gate.as_f32_ptr(),
                        cfg.inter_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(layer.up_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_up.as_f32_ptr(),
                        cfg.inter_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(oktin_swiglu_silu_mul(
                        self.d_gate.as_f32_ptr(),
                        self.d_up.as_f32_ptr(),
                        self.d_gate.as_f32_ptr(),
                        cfg.inter_dim as i32,
                    ))?;
                }

                if can_dp4a_inter {
                    if let Some((dw, ds)) = layer.down_w.q4_ptrs() {
                        chk(oktin_quantize_q8_g64(
                            self.d_gate.as_f32_ptr(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            cfg.inter_dim as i32,
                        ))?;
                        chk(oktin_q4_gemv_dp4a(
                            dw,
                            ds,
                            std::ptr::null(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.inter_dim as i32,
                        ))?;
                    } else {
                        chk(layer.down_w.gemv(
                            self.d_gate.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.inter_dim as i32,
                        ))?;
                    }
                } else {
                    chk(layer.down_w.gemv(
                        self.d_gate.as_f32_ptr(),
                        self.d_proj.as_f32_ptr(),
                        cfg.hidden as i32,
                        cfg.inter_dim as i32,
                    ))?;
                }
            }

            if include_head {
                let last_proj = if self.layers.is_empty() {
                    std::ptr::null()
                } else {
                    self.d_proj.as_f32_ptr() as *const f32
                };
                let lm_weight = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
                if can_dp4a_hidden {
                    if let Some((lw, ls)) = lm_weight.q4_ptrs() {
                        chk(oktin_residual_add_rmsnorm_q8(
                            self.d_hidden.as_f32_ptr(),
                            last_proj,
                            self.final_norm_w.as_ptr(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        chk(oktin_q4_gemv_dp4a(
                            lw,
                            ls,
                            std::ptr::null(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            cfg.hidden as i32,
                        ))?;
                    } else {
                        chk(oktin_residual_add_rmsnorm(
                            self.d_hidden.as_f32_ptr(),
                            last_proj,
                            self.final_norm_w.as_ptr(),
                            self.d_normed.as_f32_ptr(),
                            1,
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        chk(lm_weight.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                } else {
                    chk(oktin_residual_add_rmsnorm(
                        self.d_hidden.as_f32_ptr(),
                        last_proj,
                        self.final_norm_w.as_ptr(),
                        self.d_normed.as_f32_ptr(),
                        1,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    chk(lm_weight.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        cfg.hidden as i32,
                    ))?;
                }
                if self.repetition_penalty > 1.0 && win > 0 {
                    chk(oktin_apply_repetition_penalty(
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        self.d_recent_tokens.as_ptr() as *const u32,
                        win as i32,
                        self.repetition_penalty,
                    ))?;
                }
                chk(oktin_argmax_fast(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;
                chk(oktin_cuda_graph_end_and_instantiate(
                    self.decode_stream,
                    &mut self.cuda_graph,
                    &mut self.cuda_graph_exec,
                ))?;
            } else {
                if !self.layers.is_empty() {
                    chk(oktin_add_inplace_f32(
                        self.d_hidden.as_f32_ptr(),
                        self.d_proj.as_f32_ptr(),
                        cfg.hidden as i32,
                    ))?;
                }
                chk(oktin_cuda_graph_end_and_instantiate(
                    self.decode_stream,
                    &mut self.cuda_graph_kv,
                    &mut self.cuda_graph_kv_exec,
                ))?;
            }
        }
        Ok(())
    }

    fn capture_head_graph(&mut self) -> Result<(), CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        let cfg = &self.cfg;
        let win = self.repetition_window.min(128);
        let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);

        unsafe {
            if self.decode_stream.is_null() {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
            chk(oktin_cuda_graph_begin_capture(self.decode_stream))?;
            chk(oktin_residual_add_rmsnorm(
                self.d_hidden.as_f32_ptr(),
                std::ptr::null(),
                self.final_norm_w.as_ptr(),
                self.d_normed.as_f32_ptr(),
                1,
                cfg.hidden as i32,
                cfg.rms_eps,
            ))?;
            let lm_weight = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
            if can_dp4a_hidden {
                if let Some((lw, ls)) = lm_weight.q4_ptrs() {
                    chk(oktin_quantize_q8_g64(
                        self.d_normed.as_f32_ptr(),
                        self.d_x_pairs.as_ptr(),
                        self.d_x_scales.as_f32_ptr(),
                        self.d_x_bias.as_f32_ptr(),
                        cfg.hidden as i32,
                    ))?;
                    chk(oktin_q4_gemv_dp4a(
                        lw,
                        ls,
                        std::ptr::null(),
                        self.d_x_pairs.as_ptr(),
                        self.d_x_scales.as_f32_ptr(),
                        self.d_x_bias.as_f32_ptr(),
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        cfg.hidden as i32,
                    ))?;
                } else {
                    chk(lm_weight.gemv(
                        self.d_normed.as_f32_ptr(),
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        cfg.hidden as i32,
                    ))?;
                }
            } else {
                chk(lm_weight.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                ))?;
            }
            if self.repetition_penalty > 1.0 && win > 0 {
                chk(oktin_apply_repetition_penalty(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.d_recent_tokens.as_ptr() as *const u32,
                    win as i32,
                    self.repetition_penalty,
                ))?;
            }
            chk(oktin_argmax_fast(
                self.d_logits.as_f32_ptr(),
                cfg.vocab as i32,
                self.d_argmax_vals.as_f32_ptr(),
                self.d_argmax_idxs.as_ptr() as *mut u32,
                self.d_tok_out.as_ptr() as *mut u32,
            ))?;
            chk(oktin_cuda_graph_end_and_instantiate(
                self.decode_stream,
                &mut self.cuda_graph_head,
                &mut self.cuda_graph_head_exec,
            ))?;
        }
        Ok(())
    }

    fn forward_token_graph(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        if compute_logits {
            if self.cuda_graph_exec.is_null() {
                self.capture_decode_graph(true)?;
            }
        } else if self.cuda_graph_kv_exec.is_null() {
            self.capture_decode_graph(false)?;
        }
        let seq_len = (pos + 1).min(self.cfg.max_seq);
        let params: [i32; 3] = [
            ((token_id as usize) % self.cfg.vocab) as i32,
            pos as i32,
            seq_len as i32,
        ];
        if !compute_logits {
            unsafe {
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_params.as_ptr(),
                    params.as_ptr() as *const c_void,
                    12,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_graph_launch(
                    self.cuda_graph_kv_exec,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
            }
            return Ok(0);
        }
        let win = self.repetition_window.min(128);
        let mut recent_buf = [u32::MAX; 128];
        if self.repetition_penalty > 1.0 && !self.cached_tokens.is_empty() && win > 0 {
            let start = self.cached_tokens.len().saturating_sub(win);
            let mut idx = 0usize;
            for &tok in &self.cached_tokens[start..] {
                if idx < win && !recent_buf[..idx].contains(&tok) {
                    recent_buf[idx] = tok;
                    idx += 1;
                }
            }
        }
        let mut next_tok: u32 = 0;
        unsafe {
            chk(oktin_cuda_memcpy_h2d_async(
                self.d_params.as_ptr(),
                params.as_ptr() as *const c_void,
                12,
                self.decode_stream,
            ))?;
            if self.repetition_penalty > 1.0 && win > 0 {
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_recent_tokens.as_ptr(),
                    recent_buf.as_ptr() as *const c_void,
                    win * 4,
                    self.decode_stream,
                ))?;
            }
            chk(oktin_cuda_graph_launch(
                self.cuda_graph_exec,
                self.decode_stream,
            ))?;
            if self.sampling.temperature > 0.0 {
                let mut host_logits = vec![0.0f32; self.cfg.vocab];
                chk(oktin_cuda_memcpy_d2h_async(
                    host_logits.as_mut_ptr() as *mut c_void,
                    self.d_logits.as_ptr(),
                    self.cfg.vocab * 4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                next_tok = sample_logits(&host_logits, &self.sampling, &mut self.rng_state);
            } else {
                chk(oktin_cuda_memcpy_d2h_async(
                    &mut next_tok as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
            }
        }
        Ok(next_tok)
    }

    fn launch_token_graph_async(&mut self, token_id: u32, pos: usize) -> Result<(), CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        if self.cuda_graph_exec.is_null() {
            self.capture_decode_graph(true)?;
        }
        let seq_len = (pos + 1).min(self.cfg.max_seq);
        let win = self.repetition_window.min(128);
        unsafe {
            let p_params = self.pinned_tok_out.add(1) as *mut i32;
            *p_params.add(0) = ((token_id as usize) % self.cfg.vocab) as i32;
            *p_params.add(1) = pos as i32;
            *p_params.add(2) = seq_len as i32;

            chk(oktin_cuda_memcpy_h2d_async(
                self.d_params.as_ptr(),
                p_params as *const c_void,
                12,
                self.decode_stream,
            ))?;
            if self.repetition_penalty > 1.0 && win > 0 {
                let p_recent = self.pinned_tok_out.add(4);
                let recent_slice = std::slice::from_raw_parts_mut(p_recent, win);
                recent_slice.fill(u32::MAX);
                if !self.cached_tokens.is_empty() {
                    let start = self.cached_tokens.len().saturating_sub(win);
                    let mut idx = 0usize;
                    for &tok in &self.cached_tokens[start..] {
                        if idx < win && !recent_slice[..idx].contains(&tok) {
                            recent_slice[idx] = tok;
                            idx += 1;
                        }
                    }
                }
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_recent_tokens.as_ptr(),
                    p_recent as *const c_void,
                    win * 4,
                    self.decode_stream,
                ))?;
            }
            chk(oktin_cuda_graph_launch(
                self.cuda_graph_exec,
                self.decode_stream,
            ))?;
            chk(oktin_cuda_memcpy_d2h_async(
                self.pinned_tok_out as *mut c_void,
                self.d_tok_out.as_ptr(),
                4,
                self.decode_stream,
            ))?;
        }
        Ok(())
    }

    fn finish_token_graph_async(&mut self) -> Result<u32, CudaError> {
        let rc = unsafe { oktin_cuda_stream_sync(self.decode_stream) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(unsafe { *self.pinned_tok_out })
    }

    fn forward_token_hybrid_graph(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        if self.cuda_graph_kv_exec.is_null() {
            self.capture_decode_graph(false)?;
        }
        if compute_logits && self.cuda_graph_head_exec.is_null() {
            self.capture_head_graph()?;
        }
        let seq_len = (pos + 1).min(self.cfg.max_seq);
        let params: [i32; 3] = [
            ((token_id as usize) % self.cfg.vocab) as i32,
            pos as i32,
            seq_len as i32,
        ];
        let hidden = self.cfg.hidden;
        let mut fallback_hidden: Vec<f32> = Vec::new();
        let host_slice: &mut [f32] = if !self.pinned_hidden.is_null() {
            unsafe { std::slice::from_raw_parts_mut(self.pinned_hidden, hidden) }
        } else {
            fallback_hidden.resize(hidden, 0.0);
            &mut fallback_hidden
        };

        unsafe {
            chk(oktin_cuda_memcpy_h2d_async(
                self.d_params.as_ptr(),
                params.as_ptr() as *const c_void,
                12,
                self.decode_stream,
            ))?;
            chk(oktin_cuda_graph_launch(
                self.cuda_graph_kv_exec,
                self.decode_stream,
            ))?;
            chk(oktin_cuda_memcpy_d2h_async(
                host_slice.as_mut_ptr() as *mut c_void,
                self.d_hidden.as_ptr(),
                hidden * 4,
                self.decode_stream,
            ))?;
            chk(oktin_cuda_stream_sync(self.decode_stream))?;
        }

        oktin_core::cpu_engine::forward_layers(
            &mut self.cpu_layers,
            host_slice,
            pos,
            &self.cpu_cfg,
            &self.cpu_rope,
        );

        if !compute_logits {
            return Ok(0);
        }

        let win = self.repetition_window.min(128);
        let mut recent_buf = [u32::MAX; 128];
        if self.repetition_penalty > 1.0 && !self.cached_tokens.is_empty() && win > 0 {
            let start = self.cached_tokens.len().saturating_sub(win);
            let mut idx = 0usize;
            for &tok in &self.cached_tokens[start..] {
                if idx < win && !recent_buf[..idx].contains(&tok) {
                    recent_buf[idx] = tok;
                    idx += 1;
                }
            }
        }
        let mut next_tok: u32 = 0;
        unsafe {
            chk(oktin_cuda_memcpy_h2d_async(
                self.d_hidden.as_ptr(),
                host_slice.as_ptr() as *const c_void,
                hidden * 4,
                self.decode_stream,
            ))?;
            if self.repetition_penalty > 1.0 && win > 0 {
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_recent_tokens.as_ptr(),
                    recent_buf.as_ptr() as *const c_void,
                    win * 4,
                    self.decode_stream,
                ))?;
            }
            chk(oktin_cuda_graph_launch(
                self.cuda_graph_head_exec,
                self.decode_stream,
            ))?;
            if self.sampling.temperature > 0.0 {
                let mut host_logits = vec![0.0f32; self.cfg.vocab];
                chk(oktin_cuda_memcpy_d2h_async(
                    host_logits.as_mut_ptr() as *mut c_void,
                    self.d_logits.as_ptr(),
                    self.cfg.vocab * 4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                next_tok = sample_logits(&host_logits, &self.sampling, &mut self.rng_state);
            } else {
                chk(oktin_cuda_memcpy_d2h_async(
                    &mut next_tok as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
            }
        }
        Ok(next_tok)
    }

    /// True batched GPU prefill: reads every layer's weights ONCE per chunk of up to 64 prompt tokens.
    fn prefill_batch_gpu(&mut self, tokens: &[u32], start_pos: usize) -> Result<u32, CudaError> {
        Ok(self
            .prefill_batch_gpu_cancellable(tokens, start_pos, &mut || false)?
            .unwrap_or(0))
    }

    /// Batched GPU prefill that checks `is_cancelled()` between chunks so long prompts abort
    /// cleanly on Ctrl+C / SSE disconnect without reallocating `PrefillScratch`.
    fn prefill_batch_gpu_cancellable(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Option<u32>, CudaError> {
        const PREFILL_CHUNK: usize = 64;
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        if self.decode_stream.is_null() {
            unsafe {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
        }
        unsafe {
            oktin_cuda_set_active_stream(self.decode_stream);
        }
        let cfg = &self.cfg;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let total = tokens.len().min(cfg.max_seq.saturating_sub(start_pos));
        if total == 0 {
            return Ok(Some(0));
        }
        let max_m = total.min(PREFILL_CHUNK);
        let needs_alloc = match self.prefill_scratch {
            Some(ref s) => s.max_m < max_m,
            None => true,
        };
        if needs_alloc {
            let cap_m = max_m.max(PREFILL_CHUNK.min(cfg.max_seq.max(1)));
            self.prefill_scratch = Some(PrefillScratch::alloc(cfg, cap_m)?);
        }
        let sc = self.prefill_scratch.as_ref().unwrap();
        let b_tokens = &sc.b_tokens;
        let b_hidden = &sc.b_hidden;
        let b_normed = &sc.b_normed;
        let b_q = &sc.b_q;
        let b_k = &sc.b_k;
        let b_v = &sc.b_v;
        let b_attn = &sc.b_attn;
        let b_proj = &sc.b_proj;
        let b_gate = &sc.b_gate;
        let b_up = &sc.b_up;
        let b_x_pairs = &sc.b_x_pairs;
        let b_x_scales = &sc.b_x_scales;
        let b_x_bias = &sc.b_x_bias;
        let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);
        let can_dp4a_q = cfg.q_dim.is_multiple_of(64);
        let can_dp4a_inter = cfg.inter_dim.is_multiple_of(64);

        let default_chunk = if total <= 64 { 64 } else { 32 };
        let chunk_size = if self.governor_prefill_chunk > 0 && self.governor_prefill_chunk < 32 {
            self.governor_prefill_chunk.clamp(8, PREFILL_CHUNK)
        } else {
            default_chunk
        };
        let yield_ms = self.governor_yield_ms;
        let mut offset = 0usize;
        while offset < total {
            if is_cancelled() {
                return Ok(None);
            }
            if offset > 0 && yield_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(yield_ms));
            }
            let m = (total - offset).min(chunk_size);
            let cur_pos = start_pos + offset;
            let chunk = &tokens[offset..offset + m];

            unsafe {
                chk(oktin_cuda_memcpy_h2d_async(
                    b_tokens.as_ptr(),
                    chunk.as_ptr() as *const c_void,
                    m * 4,
                    self.decode_stream,
                ))?;
                match self.embed_w {
                    DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16_batch(
                        b.as_ptr(),
                        b_tokens.as_ptr() as *const u32,
                        m as i32,
                        cfg.vocab as i32,
                        cfg.hidden as i32,
                        b_hidden.as_f32_ptr(),
                    ))?,
                    DeviceWeight::Q4 {
                        ref data,
                        ref scales,
                    } => chk(oktin_embed_lookup_q4_batch(
                        data.as_ptr() as *const u8,
                        scales.as_ptr() as *const c_void,
                        b_tokens.as_ptr() as *const u32,
                        m as i32,
                        cfg.vocab as i32,
                        cfg.hidden as i32,
                        b_hidden.as_f32_ptr(),
                    ))?,
                }

                for (i, layer) in self.layers.iter().enumerate() {
                    if i > 0 && is_cancelled() {
                        let _ = oktin_cuda_synchronize();
                        return Ok(None);
                    }
                    let prev_proj = if i == 0 {
                        std::ptr::null()
                    } else {
                        b_proj.as_f32_ptr() as *const f32
                    };
                    chk(oktin_residual_add_rmsnorm(
                        b_hidden.as_f32_ptr(),
                        prev_proj,
                        layer.in_norm.as_ptr(),
                        b_normed.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    if can_dp4a_hidden {
                        chk(oktin_quantize_q8_g64_batch(
                            b_normed.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                    chk(layer.q_w.gemm_batch_dp4a(
                        b_normed.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_q.as_f32_ptr(),
                        m as i32,
                        cfg.q_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(layer.k_w.gemm_batch_dp4a(
                        b_normed.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_k.as_f32_ptr(),
                        m as i32,
                        cfg.kv_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(layer.v_w.gemm_batch_dp4a(
                        b_normed.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_v.as_f32_ptr(),
                        m as i32,
                        cfg.kv_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    if let Some(ref b) = layer.q_b {
                        chk(oktin_add_bf16_bias_batch(
                            b_q.as_f32_ptr(),
                            b.as_ptr(),
                            m as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                    if let Some(ref b) = layer.k_b {
                        chk(oktin_add_bf16_bias_batch(
                            b_k.as_f32_ptr(),
                            b.as_ptr(),
                            m as i32,
                            cfg.kv_dim as i32,
                        ))?;
                    }
                    if let Some(ref b) = layer.v_b {
                        chk(oktin_add_bf16_bias_batch(
                            b_v.as_f32_ptr(),
                            b.as_ptr(),
                            m as i32,
                            cfg.kv_dim as i32,
                        ))?;
                    }
                    if let Some(ref qn) = layer.q_norm {
                        chk(oktin_bf16_rmsnorm(
                            b_q.as_f32_ptr(),
                            qn.as_ptr(),
                            b_q.as_f32_ptr(),
                            (m * cfg.num_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_eps,
                        ))?;
                    }
                    if let Some(ref kn) = layer.k_norm {
                        chk(oktin_bf16_rmsnorm(
                            b_k.as_f32_ptr(),
                            kn.as_ptr(),
                            b_k.as_f32_ptr(),
                            (m * cfg.num_kv_heads) as i32,
                            cfg.head_dim as i32,
                            cfg.rms_eps,
                        ))?;
                    }
                    if self.kv_quant == KvQuantMode::K8V4 {
                        chk(oktin_rope_kv_append_k8v4_batch(
                            b_q.as_f32_ptr(),
                            b_k.as_f32_ptr(),
                            b_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *mut i8,
                            self.v_caches[i].as_ptr() as *mut u8,
                            self.k_scales[i].as_f32_ptr(),
                            self.v_scales[i].as_f32_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            m as i32,
                            cur_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        ))?;
                        chk(oktin_gqa_attention_kv_k8v4_batch(
                            b_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *const i8,
                            self.v_caches[i].as_ptr() as *const u8,
                            self.k_scales[i].as_f32_ptr() as *const f32,
                            self.v_scales[i].as_f32_ptr() as *const f32,
                            b_attn.as_f32_ptr(),
                            m as i32,
                            cur_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    } else if self.kv_quant == KvQuantMode::Q8 {
                        chk(oktin_rope_kv_append_q8_batch(
                            b_q.as_f32_ptr(),
                            b_k.as_f32_ptr(),
                            b_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *mut i8,
                            self.v_caches[i].as_ptr() as *mut i8,
                            self.k_scales[i].as_f32_ptr(),
                            self.v_scales[i].as_f32_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            m as i32,
                            cur_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        ))?;
                        chk(oktin_gqa_attention_kv_q8_batch(
                            b_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *const i8,
                            self.v_caches[i].as_ptr() as *const i8,
                            self.k_scales[i].as_f32_ptr() as *const f32,
                            self.v_scales[i].as_f32_ptr() as *const f32,
                            b_attn.as_f32_ptr(),
                            m as i32,
                            cur_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    } else {
                        chk(oktin_rope_kv_append_batch(
                            b_q.as_f32_ptr(),
                            b_k.as_f32_ptr(),
                            b_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            m as i32,
                            cur_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        ))?;
                        if cur_pos + m >= 128 && cfg.head_dim <= 256 {
                            chk(oktin_gqa_attention_kv_bf16_flash_batch(
                                b_q.as_f32_ptr(),
                                self.k_caches[i].as_ptr(),
                                self.v_caches[i].as_ptr(),
                                b_attn.as_f32_ptr(),
                                m as i32,
                                cur_pos as i32,
                                cfg.num_heads as i32,
                                cfg.num_kv_heads as i32,
                                cfg.head_dim as i32,
                                scale,
                            ))?;
                        } else {
                            chk(oktin_gqa_attention_kv_bf16_batch(
                                b_q.as_f32_ptr(),
                                self.k_caches[i].as_ptr(),
                                self.v_caches[i].as_ptr(),
                                b_attn.as_f32_ptr(),
                                m as i32,
                                cur_pos as i32,
                                cfg.num_heads as i32,
                                cfg.num_kv_heads as i32,
                                cfg.head_dim as i32,
                                scale,
                            ))?;
                        }
                    }
                    if can_dp4a_q {
                        chk(oktin_quantize_q8_g64_batch(
                            b_attn.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                    chk(layer.o_w.gemm_batch_dp4a(
                        b_attn.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_proj.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                        cfg.q_dim as i32,
                    ))?;
                    chk(oktin_residual_add_rmsnorm(
                        b_hidden.as_f32_ptr(),
                        b_proj.as_f32_ptr(),
                        layer.post_norm.as_ptr(),
                        b_normed.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    if can_dp4a_hidden {
                        chk(oktin_quantize_q8_g64_batch(
                            b_normed.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                    chk(layer.gate_w.gemm_batch_dp4a(
                        b_normed.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_gate.as_f32_ptr(),
                        m as i32,
                        cfg.inter_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(layer.up_w.gemm_batch_dp4a(
                        b_normed.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_up.as_f32_ptr(),
                        m as i32,
                        cfg.inter_dim as i32,
                        cfg.hidden as i32,
                    ))?;
                    chk(oktin_swiglu_silu_mul(
                        b_gate.as_f32_ptr(),
                        b_up.as_f32_ptr(),
                        b_gate.as_f32_ptr(),
                        (m * cfg.inter_dim) as i32,
                    ))?;
                    if can_dp4a_inter {
                        chk(oktin_quantize_q8_g64_batch(
                            b_gate.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.inter_dim as i32,
                        ))?;
                    }
                    chk(layer.down_w.gemm_batch_dp4a(
                        b_gate.as_f32_ptr(),
                        b_x_pairs.as_ptr(),
                        b_x_scales.as_f32_ptr(),
                        b_x_bias.as_f32_ptr(),
                        b_proj.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                        cfg.inter_dim as i32,
                    ))?;
                }
                if !self.layers.is_empty() {
                    chk(oktin_add_inplace_f32(
                        b_hidden.as_f32_ptr(),
                        b_proj.as_f32_ptr(),
                        (m * cfg.hidden) as i32,
                    ))?;
                }
            }

            offset += m;
            if offset == total {
                // Compute logits for the final prompt token (row m - 1).
                let last_row = unsafe { b_hidden.as_f32_ptr().add((m - 1) * cfg.hidden) };
                let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);
                let win = self.repetition_window.min(128);
                let mut recent_buf = [u32::MAX; 128];
                if self.repetition_penalty > 1.0 && win > 0 {
                    let mut idx = 0usize;
                    let total_ctx = self.cached_tokens.len() + total;
                    let skip = total_ctx.saturating_sub(win);
                    for (k, &tok) in self
                        .cached_tokens
                        .iter()
                        .chain(tokens[..total].iter())
                        .enumerate()
                    {
                        if k >= skip && idx < win && !recent_buf[..idx].contains(&tok) {
                            recent_buf[idx] = tok;
                            idx += 1;
                        }
                    }
                }
                let mut next_tok: u32 = 0;
                unsafe {
                    chk(oktin_residual_add_rmsnorm(
                        last_row,
                        std::ptr::null(),
                        self.final_norm_w.as_ptr(),
                        self.d_normed.as_f32_ptr(),
                        1,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    let lm_weight = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
                    if can_dp4a_hidden {
                        if let Some((lw, ls)) = lm_weight.q4_ptrs() {
                            chk(oktin_quantize_q8_g64(
                                self.d_normed.as_f32_ptr(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                cfg.hidden as i32,
                            ))?;
                            chk(oktin_q4_gemv_dp4a(
                                lw,
                                ls,
                                std::ptr::null(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                self.d_logits.as_f32_ptr(),
                                cfg.vocab as i32,
                                cfg.hidden as i32,
                            ))?;
                        } else {
                            chk(lm_weight.gemv(
                                self.d_normed.as_f32_ptr(),
                                self.d_logits.as_f32_ptr(),
                                cfg.vocab as i32,
                                cfg.hidden as i32,
                            ))?;
                        }
                    } else {
                        chk(lm_weight.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                    if self.repetition_penalty > 1.0 && win > 0 {
                        chk(oktin_cuda_memcpy_h2d_async(
                            self.d_recent_tokens.as_ptr(),
                            recent_buf.as_ptr() as *const c_void,
                            win * 4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_apply_repetition_penalty(
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            self.d_recent_tokens.as_ptr() as *const u32,
                            win as i32,
                            self.repetition_penalty,
                        ))?;
                    }
                    if self.sampling.temperature > 0.0 {
                        let mut host_logits = vec![0.0f32; cfg.vocab];
                        chk(oktin_cuda_memcpy_d2h_async(
                            host_logits.as_mut_ptr() as *mut c_void,
                            self.d_logits.as_ptr(),
                            cfg.vocab * 4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_cuda_stream_sync(self.decode_stream))?;
                        next_tok = sample_logits(&host_logits, &self.sampling, &mut self.rng_state);
                    } else {
                        chk(oktin_argmax_fast(
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            self.d_argmax_vals.as_f32_ptr(),
                            self.d_argmax_idxs.as_ptr() as *mut u32,
                            self.d_tok_out.as_ptr() as *mut u32,
                        ))?;
                        chk(oktin_cuda_memcpy_d2h_async(
                            &mut next_tok as *mut u32 as *mut c_void,
                            self.d_tok_out.as_ptr(),
                            4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    }
                }
                return Ok(Some(next_tok));
            }
        }
        Ok(None)
    }

    /// Runs a single token forward pass entirely inside GPU VRAM and returns the greedy next token ID.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<u32, CudaError> {
        self.forward_token_impl(token_id, pos, true)
    }

    fn forward_token_impl(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, CudaError> {
        if self.use_cuda_graph {
            if self.cpu_layers.is_empty() {
                return self.forward_token_graph(token_id, pos, compute_logits);
            }
            return self.forward_token_hybrid_graph(token_id, pos, compute_logits);
        }
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        self.ensure_kv_allocated()?;
        unsafe {
            oktin_cuda_set_active_stream(self.decode_stream);
        }
        let cfg = &self.cfg;
        let tid = (token_id as usize) % cfg.vocab;
        let seq_len = (pos + 1).min(cfg.max_seq);
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        unsafe {
            match self.embed_w {
                DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16(
                    b.as_ptr(),
                    tid as i32,
                    cfg.hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
                DeviceWeight::Q4 {
                    ref data,
                    ref scales,
                } => chk(oktin_embed_lookup_q4(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    tid as i32,
                    cfg.hidden as i32,
                    self.d_hidden.as_f32_ptr(),
                ))?,
            }

            for (i, layer) in self.layers.iter().enumerate() {
                chk(oktin_bf16_rmsnorm(
                    self.d_hidden.as_f32_ptr(),
                    layer.in_norm.as_ptr(),
                    self.d_normed.as_f32_ptr(),
                    1,
                    cfg.hidden as i32,
                    cfg.rms_eps,
                ))?;

                chk(layer.q_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_q.as_f32_ptr(),
                    cfg.q_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.k_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_k.as_f32_ptr(),
                    cfg.kv_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.v_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_v.as_f32_ptr(),
                    cfg.kv_dim as i32,
                    cfg.hidden as i32,
                ))?;

                if let Some(ref b) = layer.q_b {
                    chk(oktin_add_bf16_bias(
                        self.d_q.as_f32_ptr(),
                        b.as_ptr(),
                        cfg.q_dim as i32,
                    ))?;
                }
                if let Some(ref b) = layer.k_b {
                    chk(oktin_add_bf16_bias(
                        self.d_k.as_f32_ptr(),
                        b.as_ptr(),
                        cfg.kv_dim as i32,
                    ))?;
                }
                if let Some(ref b) = layer.v_b {
                    chk(oktin_add_bf16_bias(
                        self.d_v.as_f32_ptr(),
                        b.as_ptr(),
                        cfg.kv_dim as i32,
                    ))?;
                }

                if let Some(ref qn) = layer.q_norm {
                    chk(oktin_bf16_rmsnorm(
                        self.d_q.as_f32_ptr(),
                        qn.as_ptr(),
                        self.d_q.as_f32_ptr(),
                        cfg.num_heads as i32,
                        cfg.head_dim as i32,
                        cfg.rms_eps,
                    ))?;
                }
                if let Some(ref kn) = layer.k_norm {
                    chk(oktin_bf16_rmsnorm(
                        self.d_k.as_f32_ptr(),
                        kn.as_ptr(),
                        self.d_k.as_f32_ptr(),
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        cfg.rms_eps,
                    ))?;
                }

                match self.kv_quant {
                    KvQuantMode::K8V4 => {
                        chk(oktin_rope_kv_append_k8v4_batch(
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *mut i8,
                            self.v_caches[i].as_ptr() as *mut u8,
                            self.k_scales[i].as_f32_ptr(),
                            self.v_scales[i].as_f32_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        ))?;
                        chk(oktin_gqa_attention_kv_k8v4_batch(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *const i8,
                            self.v_caches[i].as_ptr() as *const u8,
                            self.k_scales[i].as_f32_ptr() as *const f32,
                            self.v_scales[i].as_f32_ptr() as *const f32,
                            self.d_attn.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    }
                    KvQuantMode::Q8 => {
                        chk(oktin_rope_kv_append_q8_batch(
                            self.d_q.as_f32_ptr(),
                            self.d_k.as_f32_ptr(),
                            self.d_v.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *mut i8,
                            self.v_caches[i].as_ptr() as *mut i8,
                            self.k_scales[i].as_f32_ptr(),
                            self.v_scales[i].as_f32_ptr(),
                            self.d_inv_freq.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                        ))?;
                        chk(oktin_gqa_attention_kv_q8_batch(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr() as *const i8,
                            self.v_caches[i].as_ptr() as *const i8,
                            self.k_scales[i].as_f32_ptr() as *const f32,
                            self.v_scales[i].as_f32_ptr() as *const f32,
                            self.d_attn.as_f32_ptr(),
                            1,
                            pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    }
                    KvQuantMode::Bf16 => {
                        chk(oktin_rope_apply(
                            self.d_q.as_f32_ptr(),
                            cfg.num_heads as i32,
                            cfg.head_dim as i32,
                            pos as i32,
                            cfg.rope_theta,
                        ))?;
                        chk(oktin_rope_apply(
                            self.d_k.as_f32_ptr(),
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            pos as i32,
                            cfg.rope_theta,
                        ))?;

                        chk(oktin_kv_append_bf16(
                            self.k_caches[i].as_ptr(),
                            self.d_k.as_f32_ptr(),
                            pos as i32,
                            cfg.kv_dim as i32,
                        ))?;
                        chk(oktin_kv_append_bf16(
                            self.v_caches[i].as_ptr(),
                            self.d_v.as_f32_ptr(),
                            pos as i32,
                            cfg.kv_dim as i32,
                        ))?;

                        chk(oktin_gqa_attention_kv_bf16(
                            self.d_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            self.d_attn.as_f32_ptr(),
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            seq_len as i32,
                            scale,
                        ))?;
                    }
                }

                if cfg.q_dim.is_multiple_of(64) {
                    if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                        chk(oktin_quantize_q8_g64(
                            self.d_attn.as_f32_ptr(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            cfg.q_dim as i32,
                        ))?;
                        chk(oktin_q4_gemv_dp4a(
                            ow,
                            os,
                            std::ptr::null(),
                            self.d_x_pairs.as_ptr(),
                            self.d_x_scales.as_f32_ptr(),
                            self.d_x_bias.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    } else {
                        chk(layer.o_w.gemv(
                            self.d_attn.as_f32_ptr(),
                            self.d_proj.as_f32_ptr(),
                            cfg.hidden as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                } else {
                    chk(layer.o_w.gemv(
                        self.d_attn.as_f32_ptr(),
                        self.d_proj.as_f32_ptr(),
                        cfg.hidden as i32,
                        cfg.q_dim as i32,
                    ))?;
                }
                chk(oktin_add_inplace_f32(
                    self.d_hidden.as_f32_ptr(),
                    self.d_proj.as_f32_ptr(),
                    cfg.hidden as i32,
                ))?;

                chk(oktin_bf16_rmsnorm(
                    self.d_hidden.as_f32_ptr(),
                    layer.post_norm.as_ptr(),
                    self.d_normed.as_f32_ptr(),
                    1,
                    cfg.hidden as i32,
                    cfg.rms_eps,
                ))?;
                chk(layer.gate_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_gate.as_f32_ptr(),
                    cfg.inter_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.up_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_up.as_f32_ptr(),
                    cfg.inter_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(oktin_swiglu_silu_mul(
                    self.d_gate.as_f32_ptr(),
                    self.d_up.as_f32_ptr(),
                    self.d_gate.as_f32_ptr(),
                    cfg.inter_dim as i32,
                ))?;
                chk(layer.down_w.gemv(
                    self.d_gate.as_f32_ptr(),
                    self.d_proj.as_f32_ptr(),
                    cfg.hidden as i32,
                    cfg.inter_dim as i32,
                ))?;
                chk(oktin_add_inplace_f32(
                    self.d_hidden.as_f32_ptr(),
                    self.d_proj.as_f32_ptr(),
                    cfg.hidden as i32,
                ))?;
            }

            // Hybrid CPU overflow layers (Rayon pool + SIMD Q4_G64).
            if !self.cpu_layers.is_empty() {
                chk(oktin_cuda_synchronize())?;
                let mut host_hidden = vec![0.0f32; cfg.hidden];
                chk(oktin_cuda_memcpy_d2h(
                    host_hidden.as_mut_ptr() as *mut c_void,
                    self.d_hidden.as_ptr(),
                    cfg.hidden * 4,
                ))?;
                oktin_core::cpu_engine::forward_layers(
                    &mut self.cpu_layers,
                    &mut host_hidden,
                    pos,
                    &self.cpu_cfg,
                    &self.cpu_rope,
                );
                chk(oktin_cuda_memcpy_h2d(
                    self.d_hidden.as_ptr(),
                    host_hidden.as_ptr() as *const c_void,
                    cfg.hidden * 4,
                ))?;
            }

            if !compute_logits {
                return Ok(0);
            }

            chk(oktin_bf16_rmsnorm(
                self.d_hidden.as_f32_ptr(),
                self.final_norm_w.as_ptr(),
                self.d_normed.as_f32_ptr(),
                1,
                cfg.hidden as i32,
                cfg.rms_eps,
            ))?;

            if let Some(ref lm) = self.lm_head_w {
                chk(lm.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                ))?;
            } else {
                chk(self.embed_w.gemv(
                    self.d_normed.as_f32_ptr(),
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                ))?;
            }

            if self.repetition_penalty > 1.0 && !self.cached_tokens.is_empty() {
                let win = self.repetition_window.min(128);
                let start = self.cached_tokens.len().saturating_sub(win);
                // Deduplicate recent token IDs so each token is penalized only once per step.
                let mut unique: Vec<u32> = Vec::with_capacity(win);
                for &tok in &self.cached_tokens[start..] {
                    if !unique.contains(&tok) {
                        unique.push(tok);
                    }
                }
                if !unique.is_empty() {
                    let bytes = unique.len() * 4;
                    chk(oktin_cuda_memcpy_h2d(
                        self.d_recent_tokens.as_ptr(),
                        unique.as_ptr() as *const c_void,
                        bytes,
                    ))?;
                    chk(oktin_apply_repetition_penalty(
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        self.d_recent_tokens.as_ptr() as *const u32,
                        unique.len() as i32,
                        self.repetition_penalty,
                    ))?;
                }
            }

            if self.sampling.temperature > 0.0 {
                chk(oktin_cuda_synchronize())?;
                let mut host_logits = vec![0.0f32; cfg.vocab];
                chk(oktin_cuda_memcpy_d2h(
                    host_logits.as_mut_ptr() as *mut c_void,
                    self.d_logits.as_ptr(),
                    cfg.vocab * 4,
                ))?;
                Ok(sample_logits(
                    &host_logits,
                    &self.sampling,
                    &mut self.rng_state,
                ))
            } else {
                chk(oktin_argmax_sample(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;
                chk(oktin_cuda_synchronize())?;

                let mut next_tok: u32 = 0;
                chk(oktin_cuda_memcpy_d2h(
                    &mut next_tok as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                ))?;
                Ok(next_tok)
            }
        }
    }

    /// Truncates the KV cache cursor back to `new_len` (O(1) on GPU; slots are position-indexed).
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.cached_tokens.truncate(new_len);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.cpu_layers {
            l.truncate(new_len, kvd);
        }
    }

    /// Runs a single batched DP4A forward pass over `tokens` (`1..=64`) starting at `start_pos`,
    /// writing KV entries for all tokens and returning the target model's exact greedy next token
    /// for EVERY row `0..tokens.len()` (reads every weight matrix + `lm_head` only ONCE!).
    pub fn verify_tokens_batch_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<u32>, CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        let m = tokens
            .len()
            .min(64)
            .min(self.cfg.max_seq.saturating_sub(start_pos));
        if m == 0 {
            return Ok(Vec::new());
        }
        if self.decode_stream.is_null() {
            unsafe {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
        }
        unsafe {
            oktin_cuda_set_active_stream(self.decode_stream);
        }
        let cfg = &self.cfg;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let needs_alloc = match self.prefill_scratch {
            Some(ref s) => s.max_m < m,
            None => true,
        };
        if needs_alloc {
            self.prefill_scratch = Some(PrefillScratch::alloc(
                cfg,
                m.max(64.min(cfg.max_seq.max(1))),
            )?);
        }
        let need_logits = match self.verify_logits {
            Some((cap, _)) => cap < m,
            None => true,
        };
        if need_logits {
            let cap = m.max(9);
            self.verify_logits = Some((cap, DeviceBuf::alloc(cap * self.cfg.vocab * 4)?));
        }
        let b_logits_ptr = self.verify_logits.as_ref().unwrap().1.as_f32_ptr();
        let sc = self.prefill_scratch.as_ref().unwrap();
        let cfg = &self.cfg;
        let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);
        let can_dp4a_q = cfg.q_dim.is_multiple_of(64);
        let can_dp4a_inter = cfg.inter_dim.is_multiple_of(64);

        unsafe {
            chk(oktin_cuda_memcpy_h2d_async(
                sc.b_tokens.as_ptr(),
                tokens[..m].as_ptr() as *const c_void,
                m * 4,
                self.decode_stream,
            ))?;
            match self.embed_w {
                DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16_batch(
                    b.as_ptr(),
                    sc.b_tokens.as_ptr() as *const u32,
                    m as i32,
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                    sc.b_hidden.as_f32_ptr(),
                ))?,
                DeviceWeight::Q4 {
                    ref data,
                    ref scales,
                } => chk(oktin_embed_lookup_q4_batch(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    sc.b_tokens.as_ptr() as *const u32,
                    m as i32,
                    cfg.vocab as i32,
                    cfg.hidden as i32,
                    sc.b_hidden.as_f32_ptr(),
                ))?,
            }

            for (i, layer) in self.layers.iter().enumerate() {
                let prev_proj = if i == 0 {
                    std::ptr::null()
                } else {
                    sc.b_proj.as_f32_ptr() as *const f32
                };
                chk(oktin_residual_add_rmsnorm(
                    sc.b_hidden.as_f32_ptr(),
                    prev_proj,
                    layer.in_norm.as_ptr(),
                    sc.b_normed.as_f32_ptr(),
                    m as i32,
                    cfg.hidden as i32,
                    cfg.rms_eps,
                ))?;
                if can_dp4a_hidden {
                    chk(oktin_quantize_q8_g64_batch(
                        sc.b_normed.as_f32_ptr(),
                        sc.b_x_pairs.as_ptr(),
                        sc.b_x_scales.as_f32_ptr(),
                        sc.b_x_bias.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                    ))?;
                }
                chk(layer.q_w.gemm_batch_dp4a(
                    sc.b_normed.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_q.as_f32_ptr(),
                    m as i32,
                    cfg.q_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.k_w.gemm_batch_dp4a(
                    sc.b_normed.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_k.as_f32_ptr(),
                    m as i32,
                    cfg.kv_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.v_w.gemm_batch_dp4a(
                    sc.b_normed.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_v.as_f32_ptr(),
                    m as i32,
                    cfg.kv_dim as i32,
                    cfg.hidden as i32,
                ))?;
                if let Some(ref b) = layer.q_b {
                    chk(oktin_add_bf16_bias_batch(
                        sc.b_q.as_f32_ptr(),
                        b.as_ptr(),
                        m as i32,
                        cfg.q_dim as i32,
                    ))?;
                }
                if let Some(ref b) = layer.k_b {
                    chk(oktin_add_bf16_bias_batch(
                        sc.b_k.as_f32_ptr(),
                        b.as_ptr(),
                        m as i32,
                        cfg.kv_dim as i32,
                    ))?;
                }
                if let Some(ref b) = layer.v_b {
                    chk(oktin_add_bf16_bias_batch(
                        sc.b_v.as_f32_ptr(),
                        b.as_ptr(),
                        m as i32,
                        cfg.kv_dim as i32,
                    ))?;
                }
                if let Some(ref qn) = layer.q_norm {
                    chk(oktin_bf16_rmsnorm(
                        sc.b_q.as_f32_ptr(),
                        qn.as_ptr(),
                        sc.b_q.as_f32_ptr(),
                        (m * cfg.num_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_eps,
                    ))?;
                }
                if let Some(ref kn) = layer.k_norm {
                    chk(oktin_bf16_rmsnorm(
                        sc.b_k.as_f32_ptr(),
                        kn.as_ptr(),
                        sc.b_k.as_f32_ptr(),
                        (m * cfg.num_kv_heads) as i32,
                        cfg.head_dim as i32,
                        cfg.rms_eps,
                    ))?;
                }
                if self.kv_quant == KvQuantMode::K8V4 {
                    chk(oktin_rope_kv_append_k8v4_batch(
                        sc.b_q.as_f32_ptr(),
                        sc.b_k.as_f32_ptr(),
                        sc.b_v.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *mut i8,
                        self.v_caches[i].as_ptr() as *mut u8,
                        self.k_scales[i].as_f32_ptr(),
                        self.v_scales[i].as_f32_ptr(),
                        self.d_inv_freq.as_f32_ptr(),
                        m as i32,
                        start_pos as i32,
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                    ))?;
                    chk(oktin_gqa_attention_kv_k8v4_batch(
                        sc.b_q.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *const i8,
                        self.v_caches[i].as_ptr() as *const u8,
                        self.k_scales[i].as_f32_ptr() as *const f32,
                        self.v_scales[i].as_f32_ptr() as *const f32,
                        sc.b_attn.as_f32_ptr(),
                        m as i32,
                        start_pos as i32,
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        scale,
                    ))?;
                } else if self.kv_quant == KvQuantMode::Q8 {
                    chk(oktin_rope_kv_append_q8_batch(
                        sc.b_q.as_f32_ptr(),
                        sc.b_k.as_f32_ptr(),
                        sc.b_v.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *mut i8,
                        self.v_caches[i].as_ptr() as *mut i8,
                        self.k_scales[i].as_f32_ptr(),
                        self.v_scales[i].as_f32_ptr(),
                        self.d_inv_freq.as_f32_ptr(),
                        m as i32,
                        start_pos as i32,
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                    ))?;
                    chk(oktin_gqa_attention_kv_q8_batch(
                        sc.b_q.as_f32_ptr(),
                        self.k_caches[i].as_ptr() as *const i8,
                        self.v_caches[i].as_ptr() as *const i8,
                        self.k_scales[i].as_f32_ptr() as *const f32,
                        self.v_scales[i].as_f32_ptr() as *const f32,
                        sc.b_attn.as_f32_ptr(),
                        m as i32,
                        start_pos as i32,
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        scale,
                    ))?;
                } else {
                    chk(oktin_rope_kv_append_batch(
                        sc.b_q.as_f32_ptr(),
                        sc.b_k.as_f32_ptr(),
                        sc.b_v.as_f32_ptr(),
                        self.k_caches[i].as_ptr(),
                        self.v_caches[i].as_ptr(),
                        self.d_inv_freq.as_f32_ptr(),
                        m as i32,
                        start_pos as i32,
                        cfg.num_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                    ))?;
                    if start_pos + m >= 128 && cfg.head_dim <= 256 {
                        chk(oktin_gqa_attention_kv_bf16_flash_batch(
                            sc.b_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            sc.b_attn.as_f32_ptr(),
                            m as i32,
                            start_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    } else {
                        chk(oktin_gqa_attention_kv_bf16_batch(
                            sc.b_q.as_f32_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            sc.b_attn.as_f32_ptr(),
                            m as i32,
                            start_pos as i32,
                            cfg.num_heads as i32,
                            cfg.num_kv_heads as i32,
                            cfg.head_dim as i32,
                            scale,
                        ))?;
                    }
                }
                if can_dp4a_q {
                    chk(oktin_quantize_q8_g64_batch(
                        sc.b_attn.as_f32_ptr(),
                        sc.b_x_pairs.as_ptr(),
                        sc.b_x_scales.as_f32_ptr(),
                        sc.b_x_bias.as_f32_ptr(),
                        m as i32,
                        cfg.q_dim as i32,
                    ))?;
                }
                chk(layer.o_w.gemm_batch_dp4a(
                    sc.b_attn.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    m as i32,
                    cfg.hidden as i32,
                    cfg.q_dim as i32,
                ))?;
                chk(oktin_residual_add_rmsnorm(
                    sc.b_hidden.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    layer.post_norm.as_ptr(),
                    sc.b_normed.as_f32_ptr(),
                    m as i32,
                    cfg.hidden as i32,
                    cfg.rms_eps,
                ))?;
                if can_dp4a_hidden {
                    chk(oktin_quantize_q8_g64_batch(
                        sc.b_normed.as_f32_ptr(),
                        sc.b_x_pairs.as_ptr(),
                        sc.b_x_scales.as_f32_ptr(),
                        sc.b_x_bias.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                    ))?;
                }
                chk(layer.gate_w.gemm_batch_dp4a(
                    sc.b_normed.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_gate.as_f32_ptr(),
                    m as i32,
                    cfg.inter_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(layer.up_w.gemm_batch_dp4a(
                    sc.b_normed.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_up.as_f32_ptr(),
                    m as i32,
                    cfg.inter_dim as i32,
                    cfg.hidden as i32,
                ))?;
                chk(oktin_swiglu_silu_mul(
                    sc.b_gate.as_f32_ptr(),
                    sc.b_up.as_f32_ptr(),
                    sc.b_gate.as_f32_ptr(),
                    (m * cfg.inter_dim) as i32,
                ))?;
                if can_dp4a_inter {
                    chk(oktin_quantize_q8_g64_batch(
                        sc.b_gate.as_f32_ptr(),
                        sc.b_x_pairs.as_ptr(),
                        sc.b_x_scales.as_f32_ptr(),
                        sc.b_x_bias.as_f32_ptr(),
                        m as i32,
                        cfg.inter_dim as i32,
                    ))?;
                }
                chk(layer.down_w.gemm_batch_dp4a(
                    sc.b_gate.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    m as i32,
                    cfg.hidden as i32,
                    cfg.inter_dim as i32,
                ))?;
            }
            if !self.layers.is_empty() {
                chk(oktin_add_inplace_f32(
                    sc.b_hidden.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    (m * cfg.hidden) as i32,
                ))?;
            }

            // Final RMSNorm for all m rows at once, then ONE batched lm_head call!
            chk(oktin_residual_add_rmsnorm(
                sc.b_hidden.as_f32_ptr(),
                std::ptr::null(),
                self.final_norm_w.as_ptr(),
                sc.b_normed.as_f32_ptr(),
                m as i32,
                cfg.hidden as i32,
                cfg.rms_eps,
            ))?;
            let lm_weight = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
            if can_dp4a_hidden {
                chk(oktin_quantize_q8_g64_batch(
                    sc.b_normed.as_f32_ptr(),
                    sc.b_x_pairs.as_ptr(),
                    sc.b_x_scales.as_f32_ptr(),
                    sc.b_x_bias.as_f32_ptr(),
                    m as i32,
                    cfg.hidden as i32,
                ))?;
            }
            chk(lm_weight.gemm_batch_dp4a(
                sc.b_normed.as_f32_ptr(),
                sc.b_x_pairs.as_ptr(),
                sc.b_x_scales.as_f32_ptr(),
                sc.b_x_bias.as_f32_ptr(),
                b_logits_ptr,
                m as i32,
                cfg.vocab as i32,
                cfg.hidden as i32,
            ))?;

            let win = self.repetition_window.min(128);
            let mut preds = Vec::with_capacity(m);
            let mut recent_buf = [u32::MAX; 128];
            for r in 0..m {
                let row_logits = b_logits_ptr.add(r * cfg.vocab);
                if self.repetition_penalty > 1.0 && win > 0 {
                    recent_buf.fill(u32::MAX);
                    let total_ctx = self.cached_tokens.len() + r + 1;
                    let skip = total_ctx.saturating_sub(win);
                    let mut idx = 0usize;
                    for (k, &tok) in self
                        .cached_tokens
                        .iter()
                        .chain(tokens[..=r].iter())
                        .enumerate()
                    {
                        if k >= skip && idx < win && !recent_buf[..idx].contains(&tok) {
                            recent_buf[idx] = tok;
                            idx += 1;
                        }
                    }
                    chk(oktin_cuda_memcpy_h2d_async(
                        self.d_recent_tokens.as_ptr(),
                        recent_buf.as_ptr() as *const c_void,
                        win * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_apply_repetition_penalty(
                        row_logits,
                        cfg.vocab as i32,
                        self.d_recent_tokens.as_ptr() as *const u32,
                        win as i32,
                        self.repetition_penalty,
                    ))?;
                }
                let mut tok_id = 0u32;
                chk(oktin_argmax_fast(
                    row_logits,
                    cfg.vocab as i32,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;
                chk(oktin_cuda_memcpy_d2h_async(
                    &mut tok_id as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                preds.push(tok_id);
            }
            Ok(preds)
        }
    }

    /// True batched GPU speculative decoding (e.g. Qwen2.5-0.5B draft + Qwen2.5-3B target).
    /// Guarantees exact greedy target-model output parity.
    pub fn generate_speculative_stream<F>(
        &mut self,
        draft: &mut Self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        draft_k: usize,
        mut on_token: F,
    ) -> Result<
        (
            usize,
            usize,
            usize,
            oktin_core::speculative::SpeculativeStats,
        ),
        CudaError,
    >
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() || max_new_tokens == 0 {
            return Ok((
                0,
                0,
                0,
                oktin_core::speculative::SpeculativeStats::default(),
            ));
        }
        self.ensure_kv_allocated()?;
        draft.ensure_kv_allocated()?;
        let k = draft_k.clamp(1, 8);
        let max_len = self.cfg.max_seq.min(draft.cfg.max_seq);

        // Always bind the target stream first; draft binds its own stream inside forward_token.
        unsafe {
            if !self.decode_stream.is_null() {
                oktin_cuda_set_active_stream(self.decode_stream);
            }
        }
        // Align prefix reuse across BOTH target and draft engines.
        let t_match = self
            .cached_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(&a, &b)| a == b)
            .count();
        let d_match = draft
            .cached_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(&a, &b)| a == b)
            .count();
        let common_len = t_match
            .min(d_match)
            .min(prompt_tokens.len().saturating_sub(1));
        self.truncate_kv(common_len);
        draft.truncate_kv(common_len);

        let new_prefill = prompt_tokens.len().saturating_sub(common_len);
        let mut prev_tok = if new_prefill >= 4 && self.cpu_layers.is_empty() {
            let first = self.prefill_batch_gpu(&prompt_tokens[common_len..], common_len)?;
            self.cached_tokens
                .extend_from_slice(&prompt_tokens[common_len..]);
            first
        } else {
            let mut t = 0u32;
            let last_idx = prompt_tokens.len() - 1;
            for (idx, &tok) in prompt_tokens.iter().enumerate().skip(common_len) {
                t = self.forward_token_impl(tok, idx, idx == last_idx)?;
                self.cached_tokens.push(tok);
            }
            t
        };
        if new_prefill >= 4 && draft.cpu_layers.is_empty() {
            let _ = draft.prefill_batch_gpu(&prompt_tokens[common_len..], common_len)?;
            draft
                .cached_tokens
                .extend_from_slice(&prompt_tokens[common_len..]);
        } else {
            for (idx, &tok) in prompt_tokens.iter().enumerate().skip(common_len) {
                let _ = draft.forward_token_impl(tok, idx, false)?;
                draft.cached_tokens.push(tok);
            }
        }

        let mut stats = oktin_core::speculative::SpeculativeStats::default();
        let mut emitted = 0usize;

        // Emit first target token immediately.
        if eos_token_id == Some(prev_tok) || self.cached_tokens.len() >= max_len {
            return Ok((common_len, new_prefill, emitted, stats));
        }
        emitted += 1;
        if !on_token(prev_tok) {
            return Ok((common_len, new_prefill, emitted, stats));
        }

        let mut draft_tokens = Vec::with_capacity(k);
        let mut verify_input = Vec::with_capacity(k + 1);

        while emitted < max_new_tokens {
            let cur_len = self.cached_tokens.len();
            if cur_len + 1 >= max_len {
                break;
            }
            let room = (max_new_tokens - emitted).min(max_len - cur_len - 1);
            let round_k = k.min(room);
            if round_k == 0 {
                break;
            }

            // Ensure draft has identical committed prefix before proposing.
            while draft.cached_tokens.len() < cur_len {
                let p = draft.cached_tokens.len();
                let tok = self.cached_tokens[p];
                let _ = draft.forward_token_impl(tok, p, false)?;
                draft.cached_tokens.push(tok);
            }

            // 1) Draft proposes `round_k` greedy tokens rapidly.
            unsafe {
                if !draft.decode_stream.is_null() {
                    oktin_cuda_set_active_stream(draft.decode_stream);
                }
            }
            draft_tokens.clear();
            let mut d_prev = prev_tok;
            for step in 0..round_k {
                let pos = cur_len + step;
                let d_next = draft.forward_token(d_prev, pos)?;
                draft.cached_tokens.push(d_prev);
                draft_tokens.push(d_next);
                d_prev = d_next;
                if eos_token_id == Some(d_next) {
                    break;
                }
            }

            // 2) Target verifies [prev_tok, d_0, ..., d_{r-1}] in ONE batched DP4A pass!
            verify_input.clear();
            verify_input.push(prev_tok);
            verify_input.extend_from_slice(&draft_tokens);
            let preds = self.verify_tokens_batch_gpu(&verify_input, cur_len)?;

            // 3) Exact greedy verification + rollback.
            stats.rounds += 1;
            stats.proposed += draft_tokens.len();
            let mut accepted = 0usize;
            let mut stop = false;
            for (i, &d_tok) in draft_tokens.iter().enumerate() {
                let t_tok = preds[i];
                if eos_token_id == Some(t_tok) {
                    stop = true;
                    break;
                }
                emitted += 1;
                if !on_token(t_tok) {
                    stop = true;
                    break;
                }
                if t_tok == d_tok {
                    accepted += 1;
                    stats.accepted += 1;
                } else {
                    prev_tok = t_tok;
                    break;
                }
                if emitted >= max_new_tokens {
                    stop = true;
                    break;
                }
            }

            if !stop && accepted == draft_tokens.len() {
                let bonus = preds[draft_tokens.len()];
                if eos_token_id == Some(bonus) {
                    stop = true;
                } else {
                    emitted += 1;
                    if !on_token(bonus) {
                        stop = true;
                    }
                    prev_tok = bonus;
                }
            }

            // Commit exact accepted tokens into target & draft KV caches.
            let committed_end = cur_len + accepted + 1;
            for &t in &verify_input[..accepted + 1] {
                self.cached_tokens.push(t);
            }
            if stop && accepted < draft_tokens.len() && prev_tok != verify_input[accepted] {
                self.cached_tokens.push(prev_tok);
            }
            self.truncate_kv(committed_end);
            draft.truncate_kv(committed_end);
            stats.emitted = emitted;

            if stop {
                break;
            }
        }

        Ok((common_len, new_prefill, emitted, stats))
    }

    /// Generates tokens using longest-common-prefix KV reuse inside VRAM.
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        on_token: F,
    ) -> Result<(usize, usize, usize), CudaError>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_stream_with_cancel(
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            &mut || false,
            on_token,
        )
    }

    /// Generates tokens with mid-chunk prefill cancellation support.
    pub fn generate_stream_with_cancel<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        is_cancelled: &mut dyn FnMut() -> bool,
        mut on_token: F,
    ) -> Result<(usize, usize, usize), CudaError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Ok((0, 0, 0));
        }
        self.ensure_kv_allocated()?;

        // Prevent silent truncation/hang if prompt approaches or exceeds max_seq
        let effective_prompt: &[u32] = if prompt_tokens.len() >= self.cfg.max_seq {
            let keep = self.cfg.max_seq.saturating_sub(128).max(1);
            let start = prompt_tokens.len() - keep;
            self.clear_kv();
            &prompt_tokens[start..]
        } else {
            prompt_tokens
        };

        let match_len = self
            .cached_tokens
            .iter()
            .zip(effective_prompt.iter())
            .take_while(|(&a, &b)| a == b)
            .count();
        let max_reuse = effective_prompt.len().saturating_sub(1);
        let common_len = match_len.min(max_reuse);
        self.cached_tokens.truncate(common_len);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.cpu_layers {
            l.truncate(common_len, kvd);
        }

        let new_prefill = effective_prompt.len().saturating_sub(common_len);
        let last_prompt_idx = effective_prompt.len().saturating_sub(1);
        let mut next_tok = 0u32;
        if new_prefill >= 4 && self.cpu_layers.is_empty() {
            let Some(tok) = self.prefill_batch_gpu_cancellable(
                &effective_prompt[common_len..],
                common_len,
                is_cancelled,
            )?
            else {
                return Ok((common_len, 0, 0));
            };
            next_tok = tok;
            self.cached_tokens
                .extend_from_slice(&effective_prompt[common_len..]);
        } else {
            for (idx, &tok) in effective_prompt.iter().enumerate().skip(common_len) {
                if is_cancelled() {
                    return Ok((common_len, idx.saturating_sub(common_len), 0));
                }
                if idx >= self.cfg.max_seq {
                    break;
                }
                let need_logits = idx == last_prompt_idx || idx + 1 >= self.cfg.max_seq;
                next_tok = self.forward_token_impl(tok, idx, need_logits)?;
                self.cached_tokens.push(tok);
            }
        }

        let mut generated = 0usize;
        let start_gen_pos = effective_prompt.len();
        let can_pipeline = self.use_cuda_graph
            && self.cpu_layers.is_empty()
            && self.sampling.temperature <= 0.0
            && !self.pinned_tok_out.is_null();

        for step in 0..max_new_tokens {
            let cur_pos = start_gen_pos + step;
            if cur_pos >= self.cfg.max_seq || eos_token_id == Some(next_tok) {
                break;
            }
            generated += 1;
            self.cached_tokens.push(next_tok);

            let will_continue = step + 1 < max_new_tokens && cur_pos + 1 < self.cfg.max_seq;
            if can_pipeline && will_continue {
                // Launch next token's CUDA Graph asynchronously BEFORE emitting `next_tok`,
                // overlapping 100% of detokenizer + IPC + HTTP SSE work with GPU compute.
                self.launch_token_graph_async(next_tok, cur_pos)?;
                let keep_going = on_token(next_tok);
                let produced = self.finish_token_graph_async()?;
                if !keep_going {
                    break;
                }
                next_tok = produced;
            } else {
                if !on_token(next_tok) {
                    break;
                }
                if will_continue {
                    next_tok = self.forward_token(next_tok, cur_pos)?;
                }
            }
        }

        Ok((common_len, new_prefill, generated))
    }
}
