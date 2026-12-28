#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// True batched GPU prefill: reads every layer's weights ONCE per chunk of up to 64 prompt tokens.
    pub(super) fn prefill_batch_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<u32, CudaError> {
        Ok(self
            .prefill_batch_gpu_cancellable(tokens, start_pos, &mut || false)?
            .unwrap_or(0))
    }

    /// Batched GPU prefill that checks `is_cancelled()` between chunks so long prompts abort
    /// cleanly on Ctrl+C / SSE disconnect without reallocating `PrefillScratch`.
    pub(super) fn prefill_batch_gpu_cancellable(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Option<u32>, CudaError> {
        self.prefill_batch_gpu_inner(tokens, start_pos, is_cancelled, None)
    }

    /// Runs a full GPU/Hybrid forward pass and returns final-normed hidden states `[tokens.len(), hidden]`.
    pub fn forward_hidden_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, CudaError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > self.cfg.max_seq {
            return Err(CudaError::KernelError(-1));
        }
        self.ensure_kv_allocated()?;
        self.clear_kv();
        let mut out_hidden = Vec::with_capacity(tokens.len().saturating_mul(self.cfg.hidden));
        let res = self.prefill_batch_gpu_inner(tokens, 0, &mut || false, Some(&mut out_hidden));
        oktin_protocol::zeroize_f32(&mut self.host_hidden_scratch);
        self.clear_kv();
        res?;
        Ok(out_hidden)
    }

    /// Computes a dense pooled embedding vector on GPU (or Hybrid GPU+CPU).
    pub fn embed(
        &mut self,
        tokens: &[u32],
        pooling: oktin_protocol::PoolingMode,
        normalize: bool,
    ) -> Result<Vec<f32>, CudaError> {
        if tokens.is_empty() {
            return Ok(vec![0.0f32; self.cfg.hidden]);
        }
        let mut hidden = self.forward_hidden_all(tokens)?;
        let seq_len = hidden.len() / self.cfg.hidden.max(1);
        if seq_len == 0 {
            oktin_protocol::zeroize_f32(&mut hidden);
            return Err(CudaError::KernelError(-1));
        }
        let pooled = oktin_backend::math::pool_hidden_states(
            &hidden,
            seq_len,
            self.cfg.hidden,
            pooling,
            normalize,
        );
        oktin_protocol::zeroize_f32(&mut hidden);
        Ok(pooled)
    }

    /// Computes sequence classification / reward / reranker logits using `score_head`.
    pub fn classify_or_score(&mut self, tokens: &[u32]) -> Result<Vec<f32>, CudaError> {
        let out_dim = match self.score_head.as_ref() {
            Some((_, d)) if *d > 0 => *d,
            _ => return Err(CudaError::KernelError(-2)),
        };
        let mut hidden = self.forward_hidden_all(tokens)?;
        let h = self.cfg.hidden;
        if hidden.len() < h {
            oktin_protocol::zeroize_f32(&mut hidden);
            return Err(CudaError::KernelError(-1));
        }
        let last_start = hidden.len() - h;
        let result = (|| -> Result<Vec<f32>, CudaError> {
            let last_bytes = unsafe {
                std::slice::from_raw_parts(hidden[last_start..].as_ptr() as *const u8, h * 4)
            };
            let d_out = DeviceBuf::alloc(out_dim * 4)?;
            let mut scores = vec![0.0f32; out_dim];
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let run_res = unsafe {
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_normed.as_ptr(),
                    last_bytes.as_ptr() as *const c_void,
                    h * 4,
                    self.decode_stream,
                ))
                .and_then(|()| {
                    let Some((ref score_w, _)) = self.score_head else {
                        return Err(CudaError::KernelError(-2));
                    };
                    chk(score_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        d_out.as_f32_ptr(),
                        out_dim as i32,
                        h as i32,
                    ))
                })
                .and_then(|()| {
                    chk(oktin_cuda_memcpy_d2h_async(
                        scores.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr(),
                        out_dim * 4,
                        self.decode_stream,
                    ))
                })
            };
            // Always synchronize before `d_out` drops so async kernels never hit freed VRAM.
            let sync_rc = unsafe { oktin_cuda_stream_sync(self.decode_stream) };
            run_res?;
            chk(sync_rc)?;
            Ok(scores)
        })();
        oktin_protocol::zeroize_f32(&mut hidden);
        result
    }

    fn prefill_batch_gpu_inner(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        is_cancelled: &mut dyn FnMut() -> bool,
        mut hidden_sink: Option<&mut Vec<f32>>,
    ) -> Result<Option<u32>, CudaError> {
        const PREFILL_CHUNK: usize = 256;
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
        let desired_m = total.min(PREFILL_CHUNK);
        let needs_alloc = match self.prefill_scratch {
            Some(ref s) => s.max_m < desired_m,
            None => true,
        };
        if needs_alloc {
            match PrefillScratch::alloc(cfg, desired_m) {
                Ok(s) => self.prefill_scratch = Some(s),
                Err(_) if desired_m > 128 => {
                    // Graceful low-VRAM fallback: stay safe at 128-token chunks.
                    self.prefill_scratch = Some(PrefillScratch::alloc(cfg, 128)?);
                }
                Err(e) => return Err(e),
            }
        }
        let sc = self
            .prefill_scratch
            .as_ref()
            .ok_or(CudaError::KernelError(-1))?;
        let alloc_m = sc.max_m;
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

        let default_chunk = if total <= alloc_m {
            total.max(1)
        } else {
            alloc_m
        };
        let chunk_size = if self.governor_prefill_chunk > 0 {
            self.governor_prefill_chunk.clamp(8, alloc_m)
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
                    if can_dp4a_hidden
                        && (layer.q_w.q4_ptrs().is_some()
                            || layer.k_w.q4_ptrs().is_some()
                            || layer.v_w.q4_ptrs().is_some())
                    {
                        chk(oktin_quantize_q8_g64_batch(
                            b_normed.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                    chk(layer.q_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_normed.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_q.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.q_dim as i32,
                            in_dim: cfg.hidden as i32,
                        },
                        self.decode_stream,
                    ))?;
                    chk(layer.k_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_normed.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_k.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.kv_dim as i32,
                            in_dim: cfg.hidden as i32,
                        },
                        self.decode_stream,
                    ))?;
                    chk(layer.v_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_normed.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_v.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.kv_dim as i32,
                            in_dim: cfg.hidden as i32,
                        },
                        self.decode_stream,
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
                    match self.kv_quant {
                        oktin_protocol::KvMode::K8V4
                        | oktin_protocol::KvMode::Turbo
                        | oktin_protocol::KvMode::Affine4 => {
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
                                cfg.rotary_dim as i32,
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
                        }
                        oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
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
                                cfg.rotary_dim as i32,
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
                        }
                        oktin_protocol::KvMode::Bf16 => {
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
                                cfg.rotary_dim as i32,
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
                    }
                    if can_dp4a_q && layer.o_w.q4_ptrs().is_some() {
                        chk(oktin_quantize_q8_g64_batch(
                            b_attn.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.q_dim as i32,
                        ))?;
                    }
                    chk(layer.o_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_attn.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_proj.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.hidden as i32,
                            in_dim: cfg.q_dim as i32,
                        },
                        self.decode_stream,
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
                    if can_dp4a_hidden
                        && (layer.gate_w.q4_ptrs().is_some() || layer.up_w.q4_ptrs().is_some())
                    {
                        chk(oktin_quantize_q8_g64_batch(
                            b_normed.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                    chk(layer.gate_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_normed.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_gate.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.inter_dim as i32,
                            in_dim: cfg.hidden as i32,
                        },
                        self.decode_stream,
                    ))?;
                    chk(layer.up_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_normed.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_up.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.inter_dim as i32,
                            in_dim: cfg.hidden as i32,
                        },
                        self.decode_stream,
                    ))?;
                    chk(oktin_swiglu_silu_mul(
                        b_gate.as_f32_ptr(),
                        b_up.as_f32_ptr(),
                        b_gate.as_f32_ptr(),
                        (m * cfg.inter_dim) as i32,
                    ))?;
                    if can_dp4a_inter && layer.down_w.q4_ptrs().is_some() {
                        chk(oktin_quantize_q8_g64_batch(
                            b_gate.as_f32_ptr(),
                            b_x_pairs.as_ptr(),
                            b_x_scales.as_f32_ptr(),
                            b_x_bias.as_f32_ptr(),
                            m as i32,
                            cfg.inter_dim as i32,
                        ))?;
                    }
                    chk(layer.down_w.gemm_batch_dp4a_on_stream(
                        GemmBatchDp4aArgs {
                            d_x: b_gate.as_f32_ptr(),
                            d_x_pairs: b_x_pairs.as_ptr(),
                            d_x_scales: b_x_scales.as_f32_ptr(),
                            d_x_bias: b_x_bias.as_f32_ptr(),
                            d_out: b_proj.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: cfg.hidden as i32,
                            in_dim: cfg.inter_dim as i32,
                        },
                        self.decode_stream,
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

            // Hybrid CPU overflow layers: process all `m` tokens in ONE batched pass.
            if let Some(overflow) = &mut self.cpu_overflow {
                let batch_elems = m * cfg.hidden;
                if self.host_hidden_scratch.len() < batch_elems {
                    self.host_hidden_scratch.resize(batch_elems, 0.0);
                }
                unsafe {
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.host_hidden_scratch.as_mut_ptr() as *mut c_void,
                        b_hidden.as_ptr(),
                        batch_elems * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                }
                overflow.forward_layers(&mut self.host_hidden_scratch[..batch_elems], cur_pos);
                if hidden_sink.is_some() || offset + m == total {
                    let (upload_off, upload_len) = if hidden_sink.is_some() {
                        (0, batch_elems)
                    } else {
                        ((m - 1) * cfg.hidden, cfg.hidden)
                    };
                    unsafe {
                        chk(oktin_cuda_memcpy_h2d_async(
                            b_hidden.as_f32_ptr().add(upload_off) as *mut c_void,
                            self.host_hidden_scratch[upload_off..upload_off + upload_len].as_ptr()
                                as *const c_void,
                            upload_len * 4,
                            self.decode_stream,
                        ))?;
                    }
                }
            }

            if let Some(sink) = hidden_sink.as_deref_mut() {
                let batch_elems = m * cfg.hidden;
                if self.host_hidden_scratch.len() < batch_elems {
                    self.host_hidden_scratch.resize(batch_elems, 0.0);
                }
                unsafe {
                    chk(oktin_residual_add_rmsnorm(
                        b_hidden.as_f32_ptr(),
                        std::ptr::null(),
                        self.final_norm_w.as_ptr(),
                        b_normed.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.host_hidden_scratch.as_mut_ptr() as *mut c_void,
                        b_normed.as_ptr(),
                        batch_elems * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                }
                sink.extend_from_slice(&self.host_hidden_scratch[..batch_elems]);
                offset += m;
                if offset == total {
                    return Ok(Some(0));
                }
                continue;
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
                        if self.host_logits_scratch.len() != cfg.vocab {
                            self.host_logits_scratch.resize(cfg.vocab, 0.0);
                        }
                        chk(oktin_cuda_memcpy_d2h_async(
                            self.host_logits_scratch.as_mut_ptr() as *mut c_void,
                            self.d_logits.as_ptr(),
                            cfg.vocab * 4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_cuda_stream_sync(self.decode_stream))?;
                        next_tok = sample_logits(
                            &self.host_logits_scratch,
                            &self.sampling,
                            &mut self.rng_state,
                        );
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
}
