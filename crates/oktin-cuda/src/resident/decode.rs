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
    /// Runs a single token forward pass entirely inside GPU VRAM and returns the greedy next token ID.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<u32, CudaError> {
        self.forward_token_impl(token_id, pos, true)
    }

    pub(super) fn forward_token_impl(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, CudaError> {
        self.ensure_kv_allocated()?;
        if self.use_cuda_graph {
            if self.cpu_layer_count() == 0 {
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
                    oktin_protocol::KvMode::K8V4
                    | oktin_protocol::KvMode::Turbo
                    | oktin_protocol::KvMode::Affine4 => {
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
                            cfg.rotary_dim as i32,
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
                    oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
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
                            cfg.rotary_dim as i32,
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
                    oktin_protocol::KvMode::Bf16 => {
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

            // Hybrid CPU overflow layers (via `oktin_backend::HybridCpuOverflow`).
            if let Some(overflow) = &mut self.cpu_overflow {
                chk(oktin_cuda_synchronize())?;
                if self.host_hidden_scratch.len() != cfg.hidden {
                    self.host_hidden_scratch.resize(cfg.hidden, 0.0);
                }
                chk(oktin_cuda_memcpy_d2h(
                    self.host_hidden_scratch.as_mut_ptr() as *mut c_void,
                    self.d_hidden.as_ptr(),
                    cfg.hidden * 4,
                ))?;
                overflow.forward_layers(&mut self.host_hidden_scratch, pos);
                chk(oktin_cuda_memcpy_h2d(
                    self.d_hidden.as_ptr(),
                    self.host_hidden_scratch.as_ptr() as *const c_void,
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
                self.recent_unique_scratch.clear();
                for &tok in &self.cached_tokens[start..] {
                    if !self.recent_unique_scratch.contains(&tok) {
                        self.recent_unique_scratch.push(tok);
                    }
                }
                if !self.recent_unique_scratch.is_empty() {
                    let bytes = self.recent_unique_scratch.len() * 4;
                    chk(oktin_cuda_memcpy_h2d(
                        self.d_recent_tokens.as_ptr(),
                        self.recent_unique_scratch.as_ptr() as *const c_void,
                        bytes,
                    ))?;
                    chk(oktin_apply_repetition_penalty(
                        self.d_logits.as_f32_ptr(),
                        cfg.vocab as i32,
                        self.d_recent_tokens.as_ptr() as *const u32,
                        self.recent_unique_scratch.len() as i32,
                        self.repetition_penalty,
                    ))?;
                }
            }

            if self.sampling.temperature > 0.0 {
                chk(oktin_cuda_synchronize())?;
                if self.host_logits_scratch.len() != cfg.vocab {
                    self.host_logits_scratch.resize(cfg.vocab, 0.0);
                }
                chk(oktin_cuda_memcpy_d2h(
                    self.host_logits_scratch.as_mut_ptr() as *mut c_void,
                    self.d_logits.as_ptr(),
                    cfg.vocab * 4,
                ))?;
                Ok(sample_logits(
                    &self.host_logits_scratch,
                    &self.sampling,
                    &mut self.rng_state,
                ))
            } else {
                chk(oktin_argmax_fast(
                    self.d_logits.as_f32_ptr(),
                    cfg.vocab as i32,
                    self.d_argmax_vals.as_f32_ptr(),
                    self.d_argmax_idxs.as_ptr() as *mut u32,
                    self.d_tok_out.as_ptr() as *mut u32,
                ))?;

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
            .take_while(|&(&a, &b)| a == b)
            .count();
        let max_reuse = effective_prompt.len().saturating_sub(1);
        let common_len = match_len.min(max_reuse);
        self.cached_tokens.truncate(common_len);
        let kvd = self.cfg.kv_dim;
        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.truncate_kv(common_len, kvd);
        }

        let new_prefill = effective_prompt.len().saturating_sub(common_len);
        let last_prompt_idx = effective_prompt.len().saturating_sub(1);
        let mut next_tok = 0u32;
        if new_prefill >= 4 {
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
            && self.cpu_layer_count() == 0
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
