#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
struct CaptureGuard(*mut c_void, bool);

#[cfg(feature = "cuda")]
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if self.1 {
            let mut g: *mut c_void = std::ptr::null_mut();
            let mut e: *mut c_void = std::ptr::null_mut();
            unsafe {
                let _ = oktin_cuda_graph_end_and_instantiate(self.0, &mut g, &mut e);
                if !g.is_null() || !e.is_null() {
                    let _ = oktin_cuda_graph_destroy(g, e);
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// Pre-captures CUDA Graphs at model load time so the very first user request incurs zero
    /// graph-instantiation latency.
    pub fn warmup_graphs(&mut self) -> Result<(), CudaError> {
        if !self.use_cuda_graph {
            return Ok(());
        }
        self.ensure_kv_allocated()?;
        if self.cpu_layer_count() == 0 {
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

    pub(super) fn capture_decode_graph(&mut self, include_head: bool) -> Result<(), CudaError> {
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

        unsafe {
            if self.decode_stream.is_null() {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
            oktin_cuda_set_active_stream(self.decode_stream);
            chk(oktin_cuda_graph_begin_capture(self.decode_stream))?;
            let mut capture_guard = CaptureGuard(self.decode_stream, true);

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
                capture_guard.1 = false;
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
                capture_guard.1 = false;
                chk(oktin_cuda_graph_end_and_instantiate(
                    self.decode_stream,
                    &mut self.cuda_graph_kv,
                    &mut self.cuda_graph_kv_exec,
                ))?;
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

        unsafe {
            if self.decode_stream.is_null() {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
            oktin_cuda_set_active_stream(self.decode_stream);
            chk(oktin_cuda_graph_begin_capture(self.decode_stream))?;
            let mut capture_guard = CaptureGuard(self.decode_stream, true);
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
            capture_guard.1 = false;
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

    pub(super) fn launch_token_graph_async(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<(), CudaError> {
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

    pub(super) fn finish_token_graph_async(&mut self) -> Result<u32, CudaError> {
        let rc = unsafe { oktin_cuda_stream_sync(self.decode_stream) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(unsafe { *self.pinned_tok_out })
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
            if self.sampling.temperature > 0.0 {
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
