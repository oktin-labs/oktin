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
        let b_logits_ptr = self
            .verify_logits
            .as_ref()
            .ok_or(CudaError::KernelError(-1))?
            .1
            .as_f32_ptr();
        let sc = self
            .prefill_scratch
            .as_ref()
            .ok_or(CudaError::KernelError(-1))?;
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
                chk(layer.q_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_normed.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_q.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.q_dim as i32,
                    in_dim: cfg.hidden as i32,
                }))?;
                chk(layer.k_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_normed.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_k.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.kv_dim as i32,
                    in_dim: cfg.hidden as i32,
                }))?;
                chk(layer.v_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_normed.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_v.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.kv_dim as i32,
                    in_dim: cfg.hidden as i32,
                }))?;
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
                match self.kv_quant {
                    oktin_protocol::KvMode::K8V4
                    | oktin_protocol::KvMode::Turbo
                    | oktin_protocol::KvMode::Affine4 => {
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
                            cfg.rotary_dim as i32,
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
                    }
                    oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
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
                            cfg.rotary_dim as i32,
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
                    }
                    oktin_protocol::KvMode::Bf16 => {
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
                            cfg.rotary_dim as i32,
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
                chk(layer.o_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_attn.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_proj.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.hidden as i32,
                    in_dim: cfg.q_dim as i32,
                }))?;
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
                chk(layer.gate_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_normed.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_gate.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.inter_dim as i32,
                    in_dim: cfg.hidden as i32,
                }))?;
                chk(layer.up_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_normed.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_up.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.inter_dim as i32,
                    in_dim: cfg.hidden as i32,
                }))?;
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
                chk(layer.down_w.gemm_batch_dp4a(GemmBatchDp4aArgs {
                    d_x: sc.b_gate.as_f32_ptr(),
                    d_x_pairs: sc.b_x_pairs.as_ptr(),
                    d_x_scales: sc.b_x_scales.as_f32_ptr(),
                    d_x_bias: sc.b_x_bias.as_f32_ptr(),
                    d_out: sc.b_proj.as_f32_ptr(),
                    batch_m: m as i32,
                    out_dim: cfg.hidden as i32,
                    in_dim: cfg.inter_dim as i32,
                }))?;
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
            chk(lm_weight.gemm_batch_dp4a(GemmBatchDp4aArgs {
                d_x: sc.b_normed.as_f32_ptr(),
                d_x_pairs: sc.b_x_pairs.as_ptr(),
                d_x_scales: sc.b_x_scales.as_f32_ptr(),
                d_x_bias: sc.b_x_bias.as_f32_ptr(),
                d_out: b_logits_ptr,
                batch_m: m as i32,
                out_dim: cfg.vocab as i32,
                in_dim: cfg.hidden as i32,
            }))?;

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
    ) -> Result<(usize, usize, usize, oktin_protocol::SpeculativeStats), CudaError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() || max_new_tokens == 0 {
            return Ok((0, 0, 0, oktin_protocol::SpeculativeStats::default()));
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
            .take_while(|&(&a, &b)| a == b)
            .count();
        let d_match = draft
            .cached_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|&(&a, &b)| a == b)
            .count();
        let common_len = t_match
            .min(d_match)
            .min(prompt_tokens.len().saturating_sub(1));
        self.truncate_kv(common_len);
        draft.truncate_kv(common_len);

        let new_prefill = prompt_tokens.len().saturating_sub(common_len);
        let mut prev_tok = if new_prefill >= 4 && self.cpu_layer_count() == 0 {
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
        if new_prefill >= 4 && draft.cpu_layer_count() == 0 {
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

        let mut stats = oktin_protocol::SpeculativeStats::default();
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
}
