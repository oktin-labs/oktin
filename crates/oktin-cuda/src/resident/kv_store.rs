#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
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
            KvQuantMode::K8V4 | KvQuantMode::Turbo => (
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

    pub fn truncate_kv(&mut self, new_len: usize) {
        self.cached_tokens.truncate(new_len);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.cpu_layers {
            l.truncate(new_len, kvd);
        }
    }

    /// Admits queued requests from `BatchScheduler` for continuous multi-sequence GPU decode.
    /// Returns RAII slot guards that automatically release GPU/scheduler capacity on drop/cancel.
    pub fn admit_batch_slots(
        &self,
        scheduler: &oktin_scheduler::BatchScheduler,
    ) -> Vec<oktin_scheduler::ActiveSlotGuard> {
        scheduler.admit_next_batch()
    }
}

#[cfg(feature = "cuda")]
impl oktin_backend::ComputeBackend for ResidentCudaEngine {
    fn backend_name(&self) -> &'static str {
        "cuda"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "prefill requires at least 1 token",
            ));
        }
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        self.clear_kv();
        let mut last_tok = tokens[0];
        for (pos, &tok) in tokens.iter().enumerate() {
            last_tok = self
                .forward_token(tok, pos)
                .map_err(|e| oktin_protocol::EngineError::new("cuda_prefill", e.to_string()))?;
            self.cached_tokens.push(tok);
        }
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let bytes = logits.len() * std::mem::size_of::<f32>();
        let rc = unsafe {
            oktin_cuda_memcpy_d2h(
                logits.as_mut_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *const c_void,
                bytes,
            )
        };
        if rc != 0 {
            return Err(oktin_protocol::EngineError::new(
                "cuda_d2h",
                format!("failed to copy logits from GPU (rc={rc})"),
            ));
        }
        let _ = last_tok;
        Ok(logits)
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        self.forward_token(token_id, pos)
            .map_err(|e| oktin_protocol::EngineError::new("cuda_decode", e.to_string()))?;
        if self.cached_tokens.len() == pos {
            self.cached_tokens.push(token_id);
        }
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let bytes = logits.len() * std::mem::size_of::<f32>();
        let rc = unsafe {
            oktin_cuda_memcpy_d2h(
                logits.as_mut_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *const c_void,
                bytes,
            )
        };
        if rc != 0 {
            return Err(oktin_protocol::EngineError::new(
                "cuda_d2h",
                format!("failed to copy logits from GPU (rc={rc})"),
            ));
        }
        Ok(logits)
    }

    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
        if seq_len > self.cfg.max_seq {
            return Err(oktin_protocol::EngineError::new(
                "kv_overflow",
                format!(
                    "requested seq_len {seq_len} exceeds max_seq {}",
                    self.cfg.max_seq
                ),
            ));
        }
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        Ok(self.kv_cache_bytes())
    }

    fn trim(&mut self) -> usize {
        self.trim_memory()
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        let kv_bytes = self.kv_cache_bytes() as u64;
        let total = self.total_vram_bytes() as u64;
        oktin_backend::BackendStats {
            active_kv_bytes: kv_bytes,
            weights_bytes: total.saturating_sub(kv_bytes),
            gpu_layers: self.layers.len(),
            cpu_layers: self.cpu_layers.len(),
        }
    }
}
