#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// Computes the maximum number of paged KV blocks that safely fit in GPU VRAM
    /// using `buffers::compute_dynamic_kv_block_capacity`.
    pub fn dynamic_kv_block_capacity(&self, block_size: usize, util_ratio: f64) -> usize {
        let block_tokens = block_size.max(1) as u64;
        let kv_dim = self.cfg.kv_dim as u64;
        let kv_heads = self.cfg.num_kv_heads as u64;
        let n_layers = self.layers.len() as u64;
        let per_layer_per_token: u64 = match self.kv_quant {
            oktin_protocol::KvMode::Bf16 => kv_dim * 4,
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                kv_dim * 2 + kv_heads * 8
            }
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => kv_dim + (kv_dim / 2) + kv_heads * 8,
        };
        let bytes_per_block = per_layer_per_token
            .saturating_mul(block_tokens)
            .saturating_mul(n_layers);
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        let rc = unsafe { crate::ffi::oktin_cuda_mem_info_device(0, &mut free_b, &mut total_b) };
        if rc != 0 || total_b == 0 {
            return 0;
        }
        let total_vram_bytes = total_b as u64;
        let free_vram_bytes = free_b as u64;
        let cur_scratch = self
            .prefill_scratch
            .as_ref()
            .map(|sc| {
                (sc.b_tokens.bytes()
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
                    + sc.b_x_bias.bytes()) as u64
            })
            .unwrap_or(0);
        super::buffers::compute_dynamic_kv_block_capacity(
            total_vram_bytes,
            free_vram_bytes,
            cur_scratch,
            cur_scratch,
            bytes_per_block,
            util_ratio,
        )
    }

    pub fn graph_buckets(&self) -> &super::graph_buckets::BatchedGraphBucketRegistry {
        &self.graph_buckets
    }

    pub fn graph_buckets_mut(&mut self) -> &mut super::graph_buckets::BatchedGraphBucketRegistry {
        &mut self.graph_buckets
    }

    /// Copy disjoint token ranges on the decode stream without moving any
    /// allocation referenced by a graph. The caller owns slot validity.
    pub fn copy_bf16_kv(&mut self, from: usize, to: usize, count: usize) -> Result<(), CudaError> {
        if self.kv_quant != oktin_protocol::KvMode::Bf16
            || self.cpu_layer_count() != 0
            || self.k_caches.len() != self.layers.len()
            || self.v_caches.len() != self.layers.len()
            || from.abs_diff(to) < count
            || count == 0
            || from.max(to).saturating_add(count) > self.cfg.max_seq
        {
            return Err(CudaError::KernelError(-1));
        }
        let stride = self
            .cfg
            .kv_dim
            .checked_mul(2)
            .ok_or(CudaError::KernelError(-1))?;
        for buf in self.k_caches.iter().chain(&self.v_caches) {
            if stride == 0 || buf.bytes() / stride < from.max(to).saturating_add(count) {
                return Err(CudaError::KernelError(-1));
            }
            // SAFETY: token offsets and length are bounded by this allocation.
            let rc = unsafe {
                oktin_cuda_copy_kv(
                    buf.as_ptr().byte_add(to * stride),
                    buf.as_ptr().byte_add(from * stride),
                    count * stride,
                    self.decode_stream,
                )
            };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        }
        Ok(())
    }

    pub fn clear_kv(&mut self) {
        self.snapshot_prefix_len = None;
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens.clear();
        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.clear_kv();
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
            oktin_protocol::KvMode::Bf16 => (
                cfg.max_seq * cfg.kv_dim * 2,
                cfg.max_seq * cfg.kv_dim * 2,
                0,
            ),
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => (
                cfg.max_seq * cfg.kv_dim,
                cfg.max_seq * (cfg.kv_dim / 2),
                cfg.max_seq * cfg.num_kv_heads * 4,
            ),
        };
        self.visual_graphs.clear();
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

    /// Reclaims host-side scratch RAM (and hybrid CPU overflow KV if present) without evicting
    /// GPU VRAM KV caches or captured CUDA Graphs.
    pub fn trim_host_ram(&mut self) -> usize {
        let mut reclaimed = 0usize;
        let before_logits = self.host_logits_scratch.capacity();
        self.host_logits_scratch.clear();
        self.host_logits_scratch.shrink_to_fit();
        reclaimed += before_logits.saturating_sub(self.host_logits_scratch.capacity())
            * std::mem::size_of::<f32>();

        let before_hidden = self.host_hidden_scratch.capacity();
        self.host_hidden_scratch.clear();
        self.host_hidden_scratch.shrink_to_fit();
        reclaimed += before_hidden.saturating_sub(self.host_hidden_scratch.capacity())
            * std::mem::size_of::<f32>();

        let before_recent = self.recent_unique_scratch.capacity();
        self.recent_unique_scratch.clear();
        self.recent_unique_scratch.shrink_to_fit();
        reclaimed += before_recent.saturating_sub(self.recent_unique_scratch.capacity())
            * std::mem::size_of::<u32>();

        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.clear_kv();
            // Keep GPU prefix cache cursor in sync with the cleared CPU overflow KV cache
            // so the next hybrid request re-prefills from pos 0 instead of panicking OOB.
            oktin_protocol::zeroize_u32(&mut self.cached_tokens);
            self.cached_tokens.clear();
        }
        reclaimed
    }

    /// Reclaims temporary working-set VRAM (prefill scratch, speculative verify logits,
    /// captured CUDA graphs, and GPU KV caches) without unloading model weights or exiting.
    /// Next request transparently re-allocates KV buffers and re-captures graphs.
    pub fn trim_vram(&mut self) -> usize {
        let mut reclaimed = 0usize;
        self.visual_graphs.clear();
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
            if !self.cuda_graph_long.is_null() || !self.cuda_graph_long_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_long, self.cuda_graph_long_exec);
                self.cuda_graph_long = std::ptr::null_mut();
                self.cuda_graph_long_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_kv.is_null() || !self.cuda_graph_kv_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_kv, self.cuda_graph_kv_exec);
                self.cuda_graph_kv = std::ptr::null_mut();
                self.cuda_graph_kv_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_kv_long.is_null() || !self.cuda_graph_kv_long_exec.is_null() {
                let _ =
                    oktin_cuda_graph_destroy(self.cuda_graph_kv_long, self.cuda_graph_kv_long_exec);
                self.cuda_graph_kv_long = std::ptr::null_mut();
                self.cuda_graph_kv_long_exec = std::ptr::null_mut();
            }
            if !self.cuda_graph_head.is_null() || !self.cuda_graph_head_exec.is_null() {
                let _ = oktin_cuda_graph_destroy(self.cuda_graph_head, self.cuda_graph_head_exec);
                self.cuda_graph_head = std::ptr::null_mut();
                self.cuda_graph_head_exec = std::ptr::null_mut();
            }
        }
        reclaimed += self.kv_cache_bytes();
        self.visual_graphs.clear();
        self.k_caches.clear();
        self.v_caches.clear();
        self.k_scales.clear();
        self.v_scales.clear();
        self.clear_kv();
        reclaimed
    }

    /// Reclaims both host-side scratch RAM and temporary working-set VRAM.
    pub fn trim_memory(&mut self) -> usize {
        self.trim_host_ram() + self.trim_vram()
    }

    pub fn total_vram_bytes(&self) -> usize {
        let mut sum = self.embed_w.bytes() + self.final_norm_w.bytes();
        sum += self.ffn_scales.iter().map(DeviceBuf::bytes).sum::<usize>();
        if let Some(ref lh) = self.lm_head_w {
            sum += lh.bytes();
        }
        if let Some((ref sh, _)) = self.score_head {
            sum += sh.bytes();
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
            if let Some(ref n) = l.q_norm {
                sum += n.bytes();
            }
            if let Some(ref n) = l.k_norm {
                sum += n.bytes();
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

    pub fn weights_bytes(&self) -> usize {
        self.total_vram_bytes()
            .saturating_sub(self.kv_cache_bytes())
    }

    pub fn scratch_bytes(&self) -> usize {
        self.d_hidden.bytes()
            + self.d_normed.bytes()
            + self.d_q.bytes()
            + self.d_k.bytes()
            + self.d_v.bytes()
            + self.d_attn.bytes()
            + self.d_proj.bytes()
            + self.d_gate.bytes()
            + self.d_up.bytes()
            + self.d_logits.bytes()
            + self.d_recent_tokens.bytes()
            + self.d_params.bytes()
            + self.d_tok_out.bytes()
            + self.d_inv_freq.bytes()
            + self.d_x_pairs.bytes()
            + self.d_x_scales.bytes()
            + self.d_x_bias.bytes()
            + self.d_argmax_vals.bytes()
            + self.d_argmax_idxs.bytes()
            + self.d_split_acc.as_ref().map_or(0, |b| b.bytes())
            + self.d_split_m.as_ref().map_or(0, |b| b.bytes())
            + self.d_split_l.as_ref().map_or(0, |b| b.bytes())
    }

    /// Truncates the resident CUDA KV cache and `cached_tokens` to at most `new_len` tokens.
    /// Used by Phase 2A exact prefix-split tombstoning to halt strictly at the validated
    /// block boundary prior to any modified or tombstoned block.
    ///
    /// Note: `ResidentCudaEngine` currently only runs standard GQA/MHA transformer layers
    /// (no recurrent/linear-attention state); if hybrid recurrent layers are ever added,
    /// fall back to `self.clear_kv()` just like `CpuResidentEngine::truncate_kv`.
    pub fn truncate_kv(&mut self, new_len: usize) {
        if new_len == 0 || new_len > self.cfg.max_seq {
            self.clear_kv();
            return;
        }
        if let Some(len) = &mut self.snapshot_prefix_len {
            *len = (*len).min(new_len);
        }
        if new_len < self.cached_tokens.len() {
            oktin_protocol::zeroize_u32(&mut self.cached_tokens[new_len..]);
            self.cached_tokens.truncate(new_len);
        }
        let kvd = self.cfg.kv_dim;
        if let Some(overflow) = &mut self.cpu_overflow {
            overflow.truncate_kv(new_len, kvd);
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
    fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
        Some(self)
    }

    fn restore_prefix_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if self.paged_config.is_some() || self.snapshot_prefix_len != Some(tokens.len()) {
            return Err("token history does not match the contiguous CUDA KV prefix".into());
        }
        let mut history = Vec::new();
        history
            .try_reserve_exact(tokens.len())
            .map_err(|_| "token history allocation failed")?;
        history.extend_from_slice(tokens);
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens = history;
        Ok(())
    }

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
        if tokens.len() > self.cfg.max_seq {
            return Err(oktin_protocol::EngineError::new(
                "ctx_overflow",
                format!(
                    "prefill length {} exceeds max_seq {}",
                    tokens.len(),
                    self.cfg.max_seq
                ),
            ));
        }
        self.ensure_kv_allocated()
            .map_err(|e| oktin_protocol::EngineError::new("cuda_kv", e.to_string()))?;
        self.clear_kv();
        let mut last_tok = tokens[0];
        // Batch-prefill `tokens[..len - 1]` and evaluate the final token via `forward_token`
        // so `d_logits` has identical repetition-penalty semantics for all prompt lengths.
        if tokens.len() >= 5 {
            let prefix = &tokens[..tokens.len() - 1];
            let last_idx = tokens.len() - 1;
            match self.prefill_batch_gpu(prefix, 0) {
                Ok(_) => {
                    self.cached_tokens.extend_from_slice(prefix);
                    last_tok = self
                        .forward_token(tokens[last_idx], last_idx)
                        .map_err(|e| {
                            oktin_protocol::EngineError::new("cuda_prefill", e.to_string())
                        })?;
                    self.cached_tokens.push(tokens[last_idx]);
                }
                Err(_) => {
                    self.clear_kv();
                    for (pos, &tok) in tokens.iter().enumerate() {
                        last_tok = self.forward_token(tok, pos).map_err(|e| {
                            oktin_protocol::EngineError::new("cuda_prefill", e.to_string())
                        })?;
                        self.cached_tokens.push(tok);
                    }
                }
            }
        } else {
            for (pos, &tok) in tokens.iter().enumerate() {
                last_tok = self
                    .forward_token(tok, pos)
                    .map_err(|e| oktin_protocol::EngineError::new("cuda_prefill", e.to_string()))?;
                self.cached_tokens.push(tok);
            }
        }
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let bytes = logits.len() * std::mem::size_of::<f32>();
        let rc = unsafe {
            let cp = oktin_cuda_memcpy_d2h_async(
                logits.as_mut_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *const c_void,
                bytes,
                self.decode_stream,
            );
            if cp != 0 {
                cp
            } else {
                oktin_cuda_stream_sync(self.decode_stream)
            }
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
        if let Some(len) = self.snapshot_prefix_len {
            if pos != len || pos >= self.cfg.max_seq {
                return Err(oktin_protocol::EngineError::new(
                    "cuda_kv",
                    "decode position does not follow the restored prefix",
                ));
            }
            if self.repetition_penalty > 1.0 && self.cached_tokens.len() != pos {
                return Err(oktin_protocol::EngineError::new(
                    "cuda_kv",
                    "restored token history is required for repetition penalty",
                ));
            }
        }
        self.forward_token(token_id, pos)
            .map_err(|e| oktin_protocol::EngineError::new("cuda_decode", e.to_string()))?;
        if self.snapshot_prefix_len.is_some() {
            self.snapshot_prefix_len = Some(pos + 1);
        }
        if self.cached_tokens.len() == pos {
            self.cached_tokens.push(token_id);
        }
        let mut logits = vec![0.0f32; self.cfg.vocab];
        let bytes = logits.len() * std::mem::size_of::<f32>();
        let rc = unsafe {
            let cp = oktin_cuda_memcpy_d2h_async(
                logits.as_mut_ptr() as *mut c_void,
                self.d_logits.as_ptr() as *const c_void,
                bytes,
                self.decode_stream,
            );
            if cp != 0 {
                cp
            } else {
                oktin_cuda_stream_sync(self.decode_stream)
            }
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
            cpu_layers: self.cpu_layer_count(),
        }
    }
}

/// Multi-sequence GPU KV slot allocator binding `seq_id` -> isolated KV slot index.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct MultiSeqKvPool {
    max_slots: usize,
    slot_bytes: usize,
    owners: Vec<Option<u64>>,
}

#[cfg(feature = "cuda")]
impl MultiSeqKvPool {
    pub fn new(max_slots: usize, slot_bytes: usize) -> Self {
        let cap = max_slots.max(1);
        Self {
            max_slots: cap,
            slot_bytes,
            owners: vec![None; cap],
        }
    }

    /// Allocates (or returns the existing) isolated KV slot index for `seq_id`.
    pub fn allocate_slot(&mut self, seq_id: u64) -> Option<usize> {
        if let Some(existing) = self.owners.iter().position(|&o| o == Some(seq_id)) {
            return Some(existing);
        }
        let free = self.owners.iter().position(|o| o.is_none())?;
        self.owners[free] = Some(seq_id);
        Some(free)
    }

    /// Releases the KV slot owned by `seq_id`.
    pub fn release_slot(&mut self, seq_id: u64) -> bool {
        if let Some(idx) = self.owners.iter().position(|&o| o == Some(seq_id)) {
            self.owners[idx] = None;
            true
        } else {
            false
        }
    }

    /// Returns the byte offset into the contiguous GPU KV pool for `seq_id`.
    pub fn slot_offset(&self, seq_id: u64) -> Option<usize> {
        self.owners
            .iter()
            .position(|&o| o == Some(seq_id))
            .map(|idx| idx * self.slot_bytes)
    }

    pub fn active_slots(&self) -> usize {
        self.owners.iter().filter(|o| o.is_some()).count()
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn reset_all(&mut self) {
        self.owners.fill(None);
    }
}

/// Safe query for current CUDA compute capability `(major, minor)`.
#[cfg(feature = "cuda")]
pub fn cuda_sm_version() -> Result<(i32, i32), CudaError> {
    let mut major = 0i32;
    let mut minor = 0i32;
    let rc = unsafe { ffi::oktin_cuda_sm_version(&mut major, &mut minor) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok((major, minor))
}

/// Returns `true` when the active CUDA GPU is Hopper (`sm_90+`) or newer with TMA/WGMMA support.
#[cfg(feature = "cuda")]
pub fn cuda_supports_tma_wgmma() -> bool {
    unsafe { ffi::oktin_cuda_supports_tma_wgmma() != 0 }
}

/// Resets the CUDA L2 persistence window.
#[cfg(feature = "cuda")]
pub fn cuda_l2_reset_window() -> Result<(), CudaError> {
    let rc = unsafe { ffi::oktin_cuda_l2_reset_window() };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Pins a contiguous VRAM window in the GPU L2 cache (no-op on pre-Ampere GPUs).
#[cfg(feature = "cuda")]
pub fn cuda_l2_pin_window(buf: &DeviceBuf, hit_ratio: f32) -> Result<(), CudaError> {
    let rc = unsafe { ffi::oktin_cuda_l2_pin_window(buf.as_ptr(), buf.bytes(), hit_ratio) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Unpacks Q4_G64 nibbles + BF16 scales into BF16 weights on GPU (branchless mantissa unpack).
#[cfg(feature = "cuda")]
pub fn q4_unpack_magic_bf16(
    packed: &[u8],
    scales_bf16: &[u16],
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, CudaError> {
    let d_p = DeviceBuf::upload_bytes(packed)?;
    let s_bytes = unsafe {
        std::slice::from_raw_parts(scales_bf16.as_ptr() as *const u8, scales_bf16.len() * 2)
    };
    let d_s = DeviceBuf::upload_bytes(s_bytes)?;
    let out_elems = rows * cols;
    let d_out = DeviceBuf::alloc(out_elems * 2)?;
    let rc = unsafe {
        ffi::oktin_q4_unpack_magic_bf16(
            d_p.as_ptr() as *const u8,
            d_s.as_ptr(),
            d_out.as_ptr(),
            rows as i32,
            cols as i32,
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let rc = unsafe { oktin_cuda_synchronize() };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let mut out_bytes = vec![0u8; out_elems * 2];
    let rc = unsafe {
        oktin_cuda_memcpy_d2h(
            out_bytes.as_mut_ptr() as *mut c_void,
            d_out.as_ptr(),
            out_bytes.len(),
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(out_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

/// Applies in-place Fast-TurboQuant FWHT + Rademacher sign-flip rotation on GPU.
/// Preserves L2 norm and inner products for KV cache quantization.
#[cfg(feature = "cuda")]
pub fn turbo_fwht_rotate_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    seed: u64,
) -> Result<(), CudaError> {
    let raw = unsafe { std::slice::from_raw_parts(vec.as_ptr() as *const u8, vec.len() * 4) };
    let d_v = DeviceBuf::upload_bytes(raw)?;
    let rc = unsafe {
        ffi::oktin_turbo_fwht_rotate_f32(d_v.as_f32_ptr(), num_heads as i32, head_dim as i32, seed)
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let rc = unsafe { oktin_cuda_synchronize() };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let mut out = vec![0u8; vec.len() * 4];
    let rc =
        unsafe { oktin_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, d_v.as_ptr(), out.len()) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    for (dst, chunk) in vec.iter_mut().zip(out.as_chunks::<4>().0.iter()) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::MultiSeqKvPool;

    #[test]
    fn test_multi_seq_kv_pool_isolation_exhaustion_and_reuse() {
        let mut pool = MultiSeqKvPool::new(2, 4096);
        assert_eq!(pool.max_slots(), 2);
        assert_eq!(pool.active_slots(), 0);

        let s1 = pool.allocate_slot(101).unwrap();
        let s2 = pool.allocate_slot(202).unwrap();
        assert_ne!(s1, s2);
        assert_eq!(pool.allocate_slot(101), Some(s1));
        assert_eq!(pool.slot_offset(101), Some(s1 * 4096));
        assert_eq!(pool.slot_offset(202), Some(s2 * 4096));
        assert_eq!(pool.allocate_slot(303), None);
        assert_eq!(pool.active_slots(), 2);

        assert!(pool.release_slot(101));
        assert!(!pool.release_slot(101));
        assert_eq!(pool.slot_offset(101), None);
        assert_eq!(pool.allocate_slot(303), Some(s1));

        pool.reset_all();
        assert_eq!(pool.active_slots(), 0);
        assert_eq!(pool.slot_offset(202), None);
        assert_eq!(pool.slot_offset(303), None);
    }
}
