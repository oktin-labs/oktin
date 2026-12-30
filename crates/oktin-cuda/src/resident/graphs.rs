#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
struct CaptureAbortGuard {
    stream: *mut c_void,
    active: bool,
}

#[cfg(feature = "cuda")]
impl CaptureAbortGuard {
    fn new(stream: *mut c_void) -> Self {
        Self {
            stream,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

#[cfg(feature = "cuda")]
impl Drop for CaptureAbortGuard {
    fn drop(&mut self) {
        if self.active && !self.stream.is_null() {
            unsafe {
                let _ = oktin_cuda_graph_abort_capture(self.stream);
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// Captures fused `residual_add + rmsnorm + q8_quant` when dynamic SMEM was pre-configured
    /// outside capture, or falls back cleanly to unfused `residual_add_rmsnorm` + `quantize_q8_g64`.
    unsafe fn capture_residual_rmsnorm_q8(
        &self,
        proj_ptr: *const f32,
        norm_w: *const c_void,
        can_fused: bool,
    ) -> Result<(), CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        if can_fused {
            chk(unsafe {
                oktin_residual_add_rmsnorm_q8(
                    self.d_hidden.as_f32_ptr(),
                    proj_ptr,
                    norm_w,
                    self.d_x_pairs.as_ptr(),
                    self.d_x_scales.as_f32_ptr(),
                    self.d_x_bias.as_f32_ptr(),
                    self.cfg.hidden as i32,
                    self.cfg.rms_eps,
                )
            })
        } else {
            chk(unsafe {
                oktin_residual_add_rmsnorm(
                    self.d_hidden.as_f32_ptr(),
                    proj_ptr,
                    norm_w,
                    self.d_normed.as_f32_ptr(),
                    1,
                    self.cfg.hidden as i32,
                    self.cfg.rms_eps,
                )
            })?;
            chk(unsafe {
                oktin_quantize_q8_g64(
                    self.d_normed.as_f32_ptr(),
                    self.d_x_pairs.as_ptr(),
                    self.d_x_scales.as_f32_ptr(),
                    self.d_x_bias.as_f32_ptr(),
                    self.cfg.hidden as i32,
                )
            })
        }
    }

    /// Pre-captures CUDA Graphs at model load time so the very first user request incurs zero
    /// graph-instantiation latency.
    pub fn warmup_graphs(&mut self) -> Result<(), CudaError> {
        if !self.use_cuda_graph {
            return Ok(());
        }
        self.ensure_kv_allocated()?;
        if self.cpu_layer_count() == 0 {
            if self.cuda_graph_exec.is_null() {
                self.capture_decode_graph(true, false)?;
            }
        } else {
            if self.cuda_graph_kv_exec.is_null() {
                self.capture_decode_graph(false, false)?;
            }
            if self.cuda_graph_head_exec.is_null() {
                self.capture_head_graph()?;
            }
        }
        Ok(())
    }

    pub(super) fn capture_decode_graph(
        &mut self,
        include_head: bool,
        use_splitk: bool,
    ) -> Result<(), CudaError> {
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
        let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);
        let can_dp4a_q = cfg.q_dim.is_multiple_of(64);
        let can_dp4a_inter = cfg.inter_dim.is_multiple_of(64);
        // Pre-configure dynamic SMEM opt-in ONCE before cudaStreamBeginCapture so neither
        // cudaFuncSetAttribute nor cudaMalloc is ever invoked inside an active stream capture.
        let can_fused_norm_q8 = can_dp4a_hidden
            && unsafe { oktin_prepare_residual_rmsnorm_q8_smem(cfg.hidden as i32) == 0 };
        let split_ptrs = if use_splitk && self.split_k_long > 1 && cfg.head_dim == 128 {
            match (&self.d_split_acc, &self.d_split_m, &self.d_split_l) {
                (Some(a), Some(m), Some(l)) => Some((
                    a.as_f32_ptr(),
                    m.as_f32_ptr(),
                    l.as_f32_ptr(),
                    self.split_k_long as i32,
                )),
                _ => None,
            }
        } else {
            None
        };

        unsafe {
            if self.decode_stream.is_null() {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
            oktin_cuda_set_active_stream(self.decode_stream);
            chk(oktin_cuda_graph_begin_capture(self.decode_stream))?;
            let mut capture_guard = CaptureAbortGuard::new(self.decode_stream);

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
                        self.capture_residual_rmsnorm_q8(
                            prev_proj,
                            layer.in_norm.as_ptr(),
                            can_fused_norm_q8,
                        )?;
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

                let q_norm_ptr = layer
                    .q_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);
                let k_norm_ptr = layer
                    .k_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);

                match self.kv_quant {
                    oktin_protocol::KvMode::K8V4
                    | oktin_protocol::KvMode::Turbo
                    | oktin_protocol::KvMode::Affine4 => {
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
                            cfg.rotary_dim as i32,
                            d_params,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
                        ))?;
                        if can_dp4a_q && cfg.head_dim.is_multiple_of(64) && cfg.head_dim <= 256 {
                            if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                                if let Some((sa, sm, sl, sk)) = split_ptrs {
                                    chk(oktin_gqa_attention_kv_k8v4_q8_splitk_g(
                                        self.d_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr() as *const i8,
                                        self.v_caches[i].as_ptr() as *const u8,
                                        self.k_scales[i].as_f32_ptr() as *const f32,
                                        self.v_scales[i].as_f32_ptr() as *const f32,
                                        self.d_x_pairs.as_ptr(),
                                        self.d_x_scales.as_f32_ptr(),
                                        self.d_x_bias.as_f32_ptr(),
                                        sa,
                                        sm,
                                        sl,
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        d_params,
                                        scale,
                                        sk,
                                    ))?;
                                } else {
                                    chk(oktin_gqa_attention_kv_k8v4_q8_g(
                                        self.d_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr() as *const i8,
                                        self.v_caches[i].as_ptr() as *const u8,
                                        self.k_scales[i].as_f32_ptr() as *const f32,
                                        self.v_scales[i].as_f32_ptr() as *const f32,
                                        self.d_x_pairs.as_ptr(),
                                        self.d_x_scales.as_f32_ptr(),
                                        self.d_x_bias.as_f32_ptr(),
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        d_params,
                                        scale,
                                    ))?;
                                }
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
                                if let Some((sa, sm, sl, sk)) = split_ptrs {
                                    chk(oktin_gqa_attention_kv_k8v4_splitk_g(
                                        self.d_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr() as *const i8,
                                        self.v_caches[i].as_ptr() as *const u8,
                                        self.k_scales[i].as_f32_ptr() as *const f32,
                                        self.v_scales[i].as_f32_ptr() as *const f32,
                                        self.d_attn.as_f32_ptr(),
                                        sa,
                                        sm,
                                        sl,
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        d_params,
                                        scale,
                                        sk,
                                    ))?;
                                } else {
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
                                }
                                chk(layer.o_w.gemv(
                                    self.d_attn.as_f32_ptr(),
                                    self.d_proj.as_f32_ptr(),
                                    cfg.hidden as i32,
                                    cfg.q_dim as i32,
                                ))?;
                            }
                        } else {
                            if let Some((sa, sm, sl, sk)) = split_ptrs {
                                chk(oktin_gqa_attention_kv_k8v4_splitk_g(
                                    self.d_q.as_f32_ptr(),
                                    self.k_caches[i].as_ptr() as *const i8,
                                    self.v_caches[i].as_ptr() as *const u8,
                                    self.k_scales[i].as_f32_ptr() as *const f32,
                                    self.v_scales[i].as_f32_ptr() as *const f32,
                                    self.d_attn.as_f32_ptr(),
                                    sa,
                                    sm,
                                    sl,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    d_params,
                                    scale,
                                    sk,
                                ))?;
                            } else {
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
                            }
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
                    oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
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
                            cfg.rotary_dim as i32,
                            d_params,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
                        ))?;
                        if can_dp4a_q && cfg.head_dim.is_multiple_of(64) && cfg.head_dim <= 256 {
                            if let Some((ow, os)) = layer.o_w.q4_ptrs() {
                                if let Some((sa, sm, sl, sk)) = split_ptrs {
                                    chk(oktin_gqa_attention_kv_q8_q8_splitk_g(
                                        self.d_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr() as *const i8,
                                        self.v_caches[i].as_ptr() as *const i8,
                                        self.k_scales[i].as_f32_ptr() as *const f32,
                                        self.v_scales[i].as_f32_ptr() as *const f32,
                                        self.d_x_pairs.as_ptr(),
                                        self.d_x_scales.as_f32_ptr(),
                                        self.d_x_bias.as_f32_ptr(),
                                        sa,
                                        sm,
                                        sl,
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        d_params,
                                        scale,
                                        sk,
                                    ))?;
                                } else {
                                    chk(oktin_gqa_attention_kv_q8_q8_g(
                                        self.d_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr() as *const i8,
                                        self.v_caches[i].as_ptr() as *const i8,
                                        self.k_scales[i].as_f32_ptr() as *const f32,
                                        self.v_scales[i].as_f32_ptr() as *const f32,
                                        self.d_x_pairs.as_ptr(),
                                        self.d_x_scales.as_f32_ptr(),
                                        self.d_x_bias.as_f32_ptr(),
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        d_params,
                                        scale,
                                    ))?;
                                }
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
                                if let Some((sa, sm, sl, sk)) = split_ptrs {
                                    chk(oktin_gqa_attention_kv_q8_splitk_g(
                                        self.d_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr() as *const i8,
                                        self.v_caches[i].as_ptr() as *const i8,
                                        self.k_scales[i].as_f32_ptr() as *const f32,
                                        self.v_scales[i].as_f32_ptr() as *const f32,
                                        self.d_attn.as_f32_ptr(),
                                        sa,
                                        sm,
                                        sl,
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        d_params,
                                        scale,
                                        sk,
                                    ))?;
                                } else {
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
                                }
                                chk(layer.o_w.gemv(
                                    self.d_attn.as_f32_ptr(),
                                    self.d_proj.as_f32_ptr(),
                                    cfg.hidden as i32,
                                    cfg.q_dim as i32,
                                ))?;
                            }
                        } else {
                            if let Some((sa, sm, sl, sk)) = split_ptrs {
                                chk(oktin_gqa_attention_kv_q8_splitk_g(
                                    self.d_q.as_f32_ptr(),
                                    self.k_caches[i].as_ptr() as *const i8,
                                    self.v_caches[i].as_ptr() as *const i8,
                                    self.k_scales[i].as_f32_ptr() as *const f32,
                                    self.v_scales[i].as_f32_ptr() as *const f32,
                                    self.d_attn.as_f32_ptr(),
                                    sa,
                                    sm,
                                    sl,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    d_params,
                                    scale,
                                    sk,
                                ))?;
                            } else {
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
                            }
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
                    oktin_protocol::KvMode::Bf16 => {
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
                            cfg.rotary_dim as i32,
                            d_params,
                            q_norm_ptr,
                            k_norm_ptr,
                            cfg.rms_eps,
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
                }

                let mut fused_swiglu_q8 = false;
                if can_dp4a_hidden {
                    if let (Some((gw, gs)), Some((uw, us))) =
                        (layer.gate_w.q4_ptrs(), layer.up_w.q4_ptrs())
                    {
                        self.capture_residual_rmsnorm_q8(
                            self.d_proj.as_f32_ptr(),
                            layer.post_norm.as_ptr(),
                            can_fused_norm_q8,
                        )?;
                        if can_dp4a_inter && layer.down_w.q4_ptrs().is_some() {
                            // Reuse d_gate (Q8 pairs, 16B-aligned) and d_up (scales + bias) so
                            // input d_x_pairs/scales/bias never aliases with fused Q8 output.
                            let inter_groups = cfg.inter_dim / 64;
                            let d_up_scales = self.d_up.as_f32_ptr();
                            let d_up_bias = d_up_scales.add(inter_groups);
                            chk(oktin_q4_gemv_swiglu_q8_dp4a(
                                gw,
                                gs,
                                uw,
                                us,
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                self.d_gate.as_ptr(),
                                d_up_scales,
                                d_up_bias,
                                cfg.inter_dim as i32,
                                cfg.hidden as i32,
                            ))?;
                            fused_swiglu_q8 = true;
                        } else {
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
                        if fused_swiglu_q8 {
                            let inter_groups = cfg.inter_dim / 64;
                            let d_up_scales = self.d_up.as_f32_ptr();
                            let d_up_bias = d_up_scales.add(inter_groups);
                            chk(oktin_q4_gemv_dp4a(
                                dw,
                                ds,
                                std::ptr::null(),
                                self.d_gate.as_ptr(),
                                d_up_scales,
                                d_up_bias,
                                self.d_proj.as_f32_ptr(),
                                cfg.hidden as i32,
                                cfg.inter_dim as i32,
                            ))?;
                        } else {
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
                        }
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
                        self.capture_residual_rmsnorm_q8(
                            last_proj,
                            self.final_norm_w.as_ptr(),
                            can_fused_norm_q8,
                        )?;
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
                let use_sampling = self.sampling.temperature > 0.0;
                if !use_sampling {
                    chk(oktin_argmax_fast(
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        self.d_argmax_vals.as_f32_ptr(),
                        self.d_argmax_idxs.as_ptr() as *mut u32,
                        self.d_tok_out.as_ptr() as *mut u32,
                    ))?;
                }
                capture_guard.disarm();
                let (graph_slot, exec_slot) = if use_splitk {
                    (&mut self.cuda_graph_long, &mut self.cuda_graph_long_exec)
                } else {
                    (&mut self.cuda_graph, &mut self.cuda_graph_exec)
                };
                chk(oktin_cuda_graph_end_and_instantiate(
                    self.decode_stream,
                    graph_slot,
                    exec_slot,
                ))?;
                if !use_splitk {
                    self.graph_buckets.record_captured(1);
                }
            } else {
                if !self.layers.is_empty() {
                    chk(oktin_add_inplace_f32(
                        self.d_hidden.as_f32_ptr(),
                        self.d_proj.as_f32_ptr(),
                        cfg.hidden as i32,
                    ))?;
                }
                capture_guard.disarm();
                let (graph_slot, exec_slot) = if use_splitk {
                    (
                        &mut self.cuda_graph_kv_long,
                        &mut self.cuda_graph_kv_long_exec,
                    )
                } else {
                    (&mut self.cuda_graph_kv, &mut self.cuda_graph_kv_exec)
                };
                chk(oktin_cuda_graph_end_and_instantiate(
                    self.decode_stream,
                    graph_slot,
                    exec_slot,
                ))?;
                if !use_splitk {
                    self.graph_buckets.record_captured(1);
                }
            }
        }
        Ok(())
    }

    pub(super) fn capture_head_graph(&mut self) -> Result<(), CudaError> {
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
        let can_fused_norm_q8 = can_dp4a_hidden
            && unsafe { oktin_prepare_residual_rmsnorm_q8_smem(cfg.hidden as i32) == 0 };

        unsafe {
            if self.decode_stream.is_null() {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
            oktin_cuda_set_active_stream(self.decode_stream);
            chk(oktin_cuda_graph_begin_capture(self.decode_stream))?;
            let mut capture_guard = CaptureAbortGuard::new(self.decode_stream);
            let lm_weight = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
            if can_dp4a_hidden {
                if let Some((lw, ls)) = lm_weight.q4_ptrs() {
                    self.capture_residual_rmsnorm_q8(
                        std::ptr::null(),
                        self.final_norm_w.as_ptr(),
                        can_fused_norm_q8,
                    )?;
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
                        std::ptr::null(),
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
                    std::ptr::null(),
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
            let use_sampling = self.sampling.temperature > 0.0;
            if !use_sampling {
                chk(oktin_argmax_fast(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;
            }
            capture_guard.disarm();
            chk(oktin_cuda_graph_end_and_instantiate(
                self.decode_stream,
                &mut self.cuda_graph_head,
                &mut self.cuda_graph_head_exec,
            ))?;
        }
        Ok(())
    }

    pub(super) fn forward_token_graph(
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
        let seq_len = (pos + 1).min(self.cfg.max_seq);
        let use_long = self.split_k_long > 1 && seq_len >= self.split_k_min_seq;
        let graph_exec = if compute_logits {
            if use_long {
                if self.cuda_graph_long_exec.is_null() {
                    self.capture_decode_graph(true, true)?;
                }
                self.cuda_graph_long_exec
            } else {
                if self.cuda_graph_exec.is_null() {
                    self.capture_decode_graph(true, false)?;
                }
                self.cuda_graph_exec
            }
        } else if use_long {
            if self.cuda_graph_kv_long_exec.is_null() {
                self.capture_decode_graph(false, true)?;
            }
            self.cuda_graph_kv_long_exec
        } else {
            if self.cuda_graph_kv_exec.is_null() {
                self.capture_decode_graph(false, false)?;
            }
            self.cuda_graph_kv_exec
        };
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
                chk(oktin_cuda_graph_launch(graph_exec, self.decode_stream))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
            }
            return Ok(0);
        }
        self.graph_buckets.record_replay(1);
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
            chk(oktin_cuda_graph_launch(graph_exec, self.decode_stream))?;
            if self.sampling.temperature > 0.0
                && self.sampling.top_k == 0
                && self.sampling.top_p >= 1.0
            {
                let seed = self.rng_state;
                self.rng_state = super::decode::splitmix64_step(self.rng_state);
                chk(oktin_gumbel_argmax_f32(
                    self.d_logits.as_f32_ptr(),
                    self.cfg.vocab as i32,
                    self.sampling.temperature,
                    seed,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;
                if !self.pinned_tok_out.is_null() {
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.pinned_tok_out as *mut c_void,
                        self.d_tok_out.as_ptr(),
                        4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    next_tok = *self.pinned_tok_out;
                } else {
                    chk(oktin_cuda_memcpy_d2h_async(
                        &mut next_tok as *mut u32 as *mut c_void,
                        self.d_tok_out.as_ptr(),
                        4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                }
            } else if self.sampling.temperature > 0.0 {
                if self.ensure_pinned_logits() {
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.pinned_logits as *mut c_void,
                        self.d_logits.as_ptr(),
                        self.cfg.vocab * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    let logits = std::slice::from_raw_parts(self.pinned_logits, self.cfg.vocab);
                    next_tok = sample_logits(logits, &self.sampling, &mut self.rng_state);
                } else {
                    if self.host_logits_scratch.len() != self.cfg.vocab {
                        self.host_logits_scratch.resize(self.cfg.vocab, 0.0);
                    }
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.host_logits_scratch.as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr(),
                        self.cfg.vocab * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    next_tok = sample_logits(
                        &self.host_logits_scratch,
                        &self.sampling,
                        &mut self.rng_state,
                    );
                }
            } else if !self.pinned_tok_out.is_null() {
                chk(oktin_cuda_memcpy_d2h_async(
                    self.pinned_tok_out as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                next_tok = *self.pinned_tok_out;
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

    #[inline]
    pub(super) fn uses_gpu_gumbel_sampling(&self) -> bool {
        self.sampling.temperature > 0.0 && self.sampling.top_k == 0 && self.sampling.top_p >= 1.0
    }

    /// Launches the fused GPU Gumbel-Max sampling kernel and copies the winning token ID (4 B).
    pub(super) unsafe fn launch_gumbel_sample_d2h(
        &mut self,
        out_tok: &mut u32,
    ) -> Result<(), CudaError> {
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        let seed = self.rng_state;
        self.rng_state = super::decode::splitmix64_step(self.rng_state);
        unsafe {
            chk(oktin_gumbel_argmax_f32(
                self.d_logits.as_f32_ptr(),
                self.cfg.vocab as i32,
                self.sampling.temperature,
                seed,
                self.d_argmax_vals.as_f32_ptr(),
                self.d_argmax_idxs.as_ptr() as *mut u32,
                self.d_tok_out.as_ptr() as *mut u32,
            ))?;
            if !self.pinned_tok_out.is_null() {
                chk(oktin_cuda_memcpy_d2h_async(
                    self.pinned_tok_out as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                *out_tok = *self.pinned_tok_out;
            } else {
                chk(oktin_cuda_memcpy_d2h_async(
                    out_tok as *mut u32 as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
            }
        }
        Ok(())
    }

    pub(super) fn launch_token_graph_async(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<(), CudaError> {
        if self.pinned_tok_out.is_null() {
            return Err(CudaError::KernelError(-1));
        }
        let use_gumbel = self.uses_gpu_gumbel_sampling();
        if self.sampling.temperature > 0.0 && !use_gumbel && self.pinned_logits.is_null() {
            return Err(CudaError::KernelError(-1));
        }
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        let seq_len = (pos + 1).min(self.cfg.max_seq);
        let use_long = self.split_k_long > 1 && seq_len >= self.split_k_min_seq;
        let graph_exec = if use_long {
            if self.cuda_graph_long_exec.is_null() {
                self.capture_decode_graph(true, true)?;
            }
            self.cuda_graph_long_exec
        } else {
            if self.cuda_graph_exec.is_null() {
                self.capture_decode_graph(true, false)?;
            }
            self.cuda_graph_exec
        };
        let win = self.repetition_window.min(128);
        unsafe {
            let p_params = self.pinned_tok_out.add(1) as *mut i32;
            *p_params.add(0) = ((token_id as usize) % self.cfg.vocab) as i32;
            *p_params.add(1) = pos as i32;
            *p_params.add(2) = seq_len as i32;

            let h2d1_rc = oktin_cuda_memcpy_h2d_async(
                self.d_params.as_ptr(),
                p_params as *const c_void,
                12,
                self.decode_stream,
            );
            chk(h2d1_rc)?;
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
                let h2d2_rc = oktin_cuda_memcpy_h2d_async(
                    self.d_recent_tokens.as_ptr(),
                    p_recent as *const c_void,
                    win * 4,
                    self.decode_stream,
                );
                if h2d2_rc != 0 {
                    let _ = oktin_cuda_stream_sync(self.decode_stream);
                    return Err(CudaError::KernelError(h2d2_rc));
                }
            }
            let gl_rc = oktin_cuda_graph_launch(graph_exec, self.decode_stream);
            if gl_rc != 0 {
                let _ = oktin_cuda_stream_sync(self.decode_stream);
                return Err(CudaError::KernelError(gl_rc));
            }
            let d2h_rc = if use_gumbel {
                let seed = self.rng_state;
                self.rng_state = super::decode::splitmix64_step(self.rng_state);
                let g_rc = oktin_gumbel_argmax_f32(
                    self.d_logits.as_f32_ptr(),
                    self.cfg.vocab as i32,
                    self.sampling.temperature,
                    seed,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                );
                if g_rc != 0 {
                    let _ = oktin_cuda_stream_sync(self.decode_stream);
                    return Err(CudaError::KernelError(g_rc));
                }
                oktin_cuda_memcpy_d2h_async(
                    self.pinned_tok_out as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                )
            } else if self.sampling.temperature > 0.0 {
                oktin_cuda_memcpy_d2h_async(
                    self.pinned_logits as *mut c_void,
                    self.d_logits.as_ptr(),
                    self.cfg.vocab * 4,
                    self.decode_stream,
                )
            } else {
                oktin_cuda_memcpy_d2h_async(
                    self.pinned_tok_out as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                )
            };
            if d2h_rc != 0 {
                let _ = oktin_cuda_stream_sync(self.decode_stream);
                return Err(CudaError::KernelError(d2h_rc));
            }
        }
        Ok(())
    }

    pub(super) fn finish_token_graph_async(&mut self) -> Result<u32, CudaError> {
        let rc = unsafe { oktin_cuda_stream_sync(self.decode_stream) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        let use_gumbel = self.uses_gpu_gumbel_sampling();
        if self.sampling.temperature > 0.0 && !use_gumbel && self.pinned_logits.is_null() {
            return Err(CudaError::KernelError(-1));
        }
        if (self.sampling.temperature <= 0.0 || use_gumbel) && self.pinned_tok_out.is_null() {
            return Err(CudaError::KernelError(-1));
        }
        if self.sampling.temperature > 0.0 && !use_gumbel {
            // SAFETY: stream sync completed and `pinned_logits` is non-null with `cfg.vocab` f32s.
            let logits = unsafe { std::slice::from_raw_parts(self.pinned_logits, self.cfg.vocab) };
            Ok(sample_logits(logits, &self.sampling, &mut self.rng_state))
        } else {
            Ok(unsafe { *self.pinned_tok_out })
        }
    }

    pub(super) fn forward_token_hybrid_graph(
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
        let seq_len = (pos + 1).min(self.cfg.max_seq);
        let use_long = self.split_k_long > 1 && seq_len >= self.split_k_min_seq;
        let kv_exec = if use_long {
            if self.cuda_graph_kv_long_exec.is_null() {
                self.capture_decode_graph(false, true)?;
            }
            self.cuda_graph_kv_long_exec
        } else {
            if self.cuda_graph_kv_exec.is_null() {
                self.capture_decode_graph(false, false)?;
            }
            self.cuda_graph_kv_exec
        };
        if compute_logits && self.cuda_graph_head_exec.is_null() {
            self.capture_head_graph()?;
        }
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
            chk(oktin_cuda_graph_launch(kv_exec, self.decode_stream))?;
            chk(oktin_cuda_memcpy_d2h_async(
                host_slice.as_mut_ptr() as *mut c_void,
                self.d_hidden.as_ptr(),
                hidden * 4,
                self.decode_stream,
            ))?;
            chk(oktin_cuda_stream_sync(self.decode_stream))?;
        }

        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.forward_layers(host_slice, pos);
        }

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
            if self.uses_gpu_gumbel_sampling() {
                self.launch_gumbel_sample_d2h(&mut next_tok)?;
            } else if self.sampling.temperature > 0.0 {
                if self.ensure_pinned_logits() {
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.pinned_logits as *mut c_void,
                        self.d_logits.as_ptr(),
                        self.cfg.vocab * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    let logits = std::slice::from_raw_parts(self.pinned_logits, self.cfg.vocab);
                    next_tok = sample_logits(logits, &self.sampling, &mut self.rng_state);
                } else {
                    if self.host_logits_scratch.len() != self.cfg.vocab {
                        self.host_logits_scratch.resize(self.cfg.vocab, 0.0);
                    }
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.host_logits_scratch.as_mut_ptr() as *mut c_void,
                        self.d_logits.as_ptr(),
                        self.cfg.vocab * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    next_tok = sample_logits(
                        &self.host_logits_scratch,
                        &self.sampling,
                        &mut self.rng_state,
                    );
                }
            } else if !self.pinned_tok_out.is_null() {
                chk(oktin_cuda_memcpy_d2h_async(
                    self.pinned_tok_out as *mut c_void,
                    self.d_tok_out.as_ptr(),
                    4,
                    self.decode_stream,
                ))?;
                chk(oktin_cuda_stream_sync(self.decode_stream))?;
                next_tok = *self.pinned_tok_out;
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
}
