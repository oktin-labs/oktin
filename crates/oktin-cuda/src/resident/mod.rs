//! Resident CUDA inference engine split into focused submodules.

pub mod graph_buckets;

#[cfg(feature = "cuda")]
mod buffers;
#[cfg(feature = "cuda")]
mod decode;
#[cfg(feature = "cuda")]
mod ffi;
#[cfg(feature = "cuda")]
mod graphs;
#[cfg(feature = "cuda")]
mod kv_store;
#[cfg(feature = "cuda")]
mod multi_gpu;
#[cfg(feature = "cuda")]
mod visual_graph;

#[cfg(any(test, feature = "cuda"))]
#[derive(Debug, PartialEq, Eq)]
struct VisualGraphKey {
    position: usize,
    rows: usize,
    image_start: usize,
    gh: usize,
    gw: usize,
    planes: usize,
}
#[cfg(any(test, feature = "cuda"))]
impl VisualGraphKey {
    fn new(
        position: usize,
        rows: usize,
        image_start: usize,
        gh: usize,
        gw: usize,
        planes: usize,
    ) -> Self {
        Self {
            position,
            rows,
            image_start,
            gh,
            gw,
            planes,
        }
    }
}
#[cfg(feature = "cuda")]
mod paged;
#[cfg(feature = "cuda")]
mod prefill;
#[cfg(feature = "cuda")]
mod speculative;

#[cfg(feature = "cuda")]
pub use buffers::*;
#[cfg(feature = "cuda")]
pub use kv_store::{
    MultiSeqKvPool, cuda_l2_pin_window, cuda_l2_reset_window, cuda_sm_version,
    cuda_supports_tma_wgmma, q4_unpack_magic_bf16, turbo_fwht_rotate_f32,
};
#[cfg(feature = "cuda")]
pub use multi_gpu::{
    InterGpuBridge, cuda_device_props, cuda_mem_info_device, geglu_tanh_mul_device,
    logit_softcap_f32_device, scale_inplace_f32_device,
};

#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use ffi::*;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

/// Drain in-flight work on errors before host or device buffers are recycled.
#[cfg(feature = "cuda")]
struct StreamGuard(*mut c_void);
#[cfg(feature = "cuda")]
impl Drop for StreamGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the owner keeps the stream alive until all pending DMA completes.
            unsafe {
                let _ = oktin_cuda_stream_sync(self.0);
            }
        }
    }
}

/// Maximum Split-K partitions per query/KV head for FlashDecoding.
pub const SPLITK_MAX: usize = 64;
/// Minimum sequence length at which the long-context Split-K CUDA graph bucket activates.
pub const SPLITK_MIN_SEQ: usize = 512;

/// Returns the effective minimum sequence length for activating Split-K (`256` when
/// `num_heads < sm_count`, otherwise `SPLITK_MIN_SEQ`).
#[inline]
pub fn choose_split_k_min_seq(sm_count: usize, num_heads: usize) -> usize {
    if num_heads < sm_count {
        256
    } else {
        SPLITK_MIN_SEQ
    }
}

/// Pure Split-K partition selector: targets ~4 blocks per SM when `num_heads < 4 * sm_count`
/// so long-context decode saturates mid-range (T4 40 SMs) and datacenter (L4 58 SMs / A100 108 SMs) GPUs.
/// Returns `1` (disabled) for unsupported `head_dim` or short `max_seq`.
pub fn choose_split_k_raw(
    sm_count: usize,
    num_heads: usize,
    head_dim: usize,
    max_seq: usize,
    kv_quant_supported: bool,
) -> usize {
    choose_split_k_raw_gqa(
        sm_count,
        num_heads,
        num_heads,
        head_dim,
        max_seq,
        kv_quant_supported,
    )
}

/// GQA-aware Split-K partition selector matching `oktin_gqa_attention_kv_*_splitk_g`:
/// when `gqa_ratio = num_heads / num_kv_heads` is in `2..=8`, the kernel launches
/// `(num_kv_heads, split_k)` CTAs, so scaling against `num_kv_heads` avoids under-filling
/// SMs at 4K–14K+ context (e.g. A100 14B and L4 8B both have `num_kv_heads == 8`).
pub fn choose_split_k_raw_gqa(
    sm_count: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_seq: usize,
    kv_quant_supported: bool,
) -> usize {
    let effective_min_seq = choose_split_k_min_seq(sm_count, num_heads);
    if !kv_quant_supported
        || head_dim != 128
        || max_seq < effective_min_seq
        || num_heads == 0
        || num_kv_heads == 0
        || sm_count == 0
    {
        return 1;
    }
    let gqa_ratio = num_heads / num_kv_heads;
    let base_heads = if (2..=8).contains(&gqa_ratio) && num_heads.is_multiple_of(num_kv_heads) {
        num_kv_heads
    } else {
        num_heads
    };
    let target_blocks = sm_count.saturating_mul(4);
    if base_heads >= target_blocks {
        return 1;
    }
    let raw = target_blocks.div_ceil(base_heads);
    raw.next_power_of_two().clamp(2, SPLITK_MAX)
}

#[cfg(feature = "cuda")]
#[inline]
pub fn kv_mode_supports_splitk(_kv_quant: oktin_protocol::KvMode) -> bool {
    true
}

#[cfg(feature = "cuda")]
pub fn choose_split_k(cfg: &ResidentConfig, kv_quant: oktin_protocol::KvMode) -> usize {
    let sm = unsafe { oktin_cuda_sm_count() };
    if sm <= 0 {
        return 1;
    }
    choose_split_k_raw_gqa(
        sm as usize,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.max_seq,
        kv_mode_supports_splitk(kv_quant),
    )
}

/// Persistent full-GPU or Hybrid CPU+GPU BF16/Q4 transformer engine where GPU layers, KV cache,
/// and scratch buffers live inside VRAM. Only `u32` token ID crosses PCIe in full-GPU mode.
#[cfg(feature = "cuda")]
pub struct ResidentCudaEngine {
    pub cfg: ResidentConfig,
    pub embed_w: DeviceWeight,
    pub final_norm_w: DeviceBuf,
    pub lm_head_w: Option<DeviceWeight>, // None => tied to embed_w
    pub score_head: Option<(DeviceWeight, usize)>, // (weight, out_dim) for rerank/classify
    pub layers: Vec<ResidentLayerWeights>,
    pub cpu_overflow: Option<Box<dyn oktin_backend::HybridCpuOverflow>>,
    pub k_caches: Vec<DeviceBuf>,
    pub v_caches: Vec<DeviceBuf>,
    pub k_scales: Vec<DeviceBuf>,
    pub v_scales: Vec<DeviceBuf>,
    pub kv_quant: oktin_protocol::KvMode,
    pub seq_pool: MultiSeqKvPool,
    paged_config: Option<(usize, usize)>,
    paged_scratch: Option<paged::PagedScratch>,
    pub pipeline_bridge: Option<InterGpuBridge>,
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
    ffn_scales: Vec<DeviceBuf>,
    visual_graphs: visual_graph::VisualGraphs,
    capture_visual: bool,
    governor_prefill_chunk: usize,
    governor_yield_ms: u64,
    verify_logits: Option<(usize, DeviceBuf)>,
    pinned_hidden: *mut f32,
    pinned_tok_out: *mut u32,
    pinned_logits: *mut f32,
    decode_stream: *mut c_void,
    split_k_long: usize,
    split_k_min_seq: usize,
    d_split_acc: Option<DeviceBuf>,
    d_split_m: Option<DeviceBuf>,
    d_split_l: Option<DeviceBuf>,
    cuda_graph: *mut c_void,
    cuda_graph_exec: *mut c_void,
    cuda_graph_long: *mut c_void,
    cuda_graph_long_exec: *mut c_void,
    cuda_graph_kv: *mut c_void,
    cuda_graph_kv_exec: *mut c_void,
    cuda_graph_kv_long: *mut c_void,
    cuda_graph_kv_long_exec: *mut c_void,
    cuda_graph_head: *mut c_void,
    cuda_graph_head_exec: *mut c_void,
    use_cuda_graph: bool,
    graph_buckets: graph_buckets::BatchedGraphBucketRegistry,
    pub cached_tokens: Vec<u32>,
    // Valid contiguous KV length after an import, independent of token-history availability.
    snapshot_prefix_len: Option<usize>,
    host_logits_scratch: Vec<f32>,
    host_hidden_scratch: Vec<f32>,
    recent_unique_scratch: Vec<u32>,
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
            if !self.decode_stream.is_null() {
                // Ensure no async D2H/H2D DMA into pinned buffers or graphs is in flight before freeing.
                let _ = oktin_cuda_stream_sync(self.decode_stream);
            }
            if self.paged_config.is_some() || self.paged_scratch.is_some() {
                let _ = self.wipe_paged_staging();
            }
            self.visual_graphs.clear();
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
            if !self.pinned_hidden.is_null() {
                let _ = oktin_cuda_host_free(self.pinned_hidden as *mut c_void);
                self.pinned_hidden = std::ptr::null_mut();
            }
            if !self.pinned_tok_out.is_null() {
                let _ = oktin_cuda_host_free(self.pinned_tok_out as *mut c_void);
                self.pinned_tok_out = std::ptr::null_mut();
            }
            if !self.pinned_logits.is_null() {
                let _ = oktin_cuda_host_free(self.pinned_logits as *mut c_void);
                self.pinned_logits = std::ptr::null_mut();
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
            oktin_protocol::KvMode::Bf16,
        )
    }

    pub fn new_with_kv_quant(
        cfg: ResidentConfig,
        embed_w: DeviceWeight,
        final_norm_w: DeviceBuf,
        lm_head_w: Option<DeviceWeight>,
        layers: Vec<ResidentLayerWeights>,
        kv_quant: oktin_protocol::KvMode,
    ) -> Result<Self, CudaError> {
        if matches!(
            kv_quant,
            oktin_protocol::KvMode::Affine8 | oktin_protocol::KvMode::Affine4
        ) {
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Warn,
                "oktin-cuda",
                "kv_affine_alias",
                "KvMode::{kv_quant} currently aliases symmetric {} CUDA kernels (no affine zero-point buffer)",
                if kv_quant == oktin_protocol::KvMode::Affine8 {
                    "q8"
                } else {
                    "k8v4"
                }
            );
        }
        let n_layers = layers.len();
        let (k_bytes, v_bytes, scale_bytes) = match kv_quant {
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
        let r_dim = if cfg.rotary_dim > 0 && cfg.rotary_dim < cfg.head_dim {
            (cfg.rotary_dim & !1).max(2)
        } else {
            cfg.head_dim
        };
        let r_half = r_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                if i < r_half {
                    1.0f32 / cfg.rope_theta.powf((2.0 * i as f32) / r_dim as f32)
                } else {
                    0.0
                }
            })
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

        let slot_bytes = k_bytes
            .saturating_add(v_bytes)
            .saturating_add(scale_bytes.saturating_mul(2));
        let max_slots = 8;

        let sm_count_usize = {
            let sm = unsafe { oktin_cuda_sm_count() };
            if sm > 0 { sm as usize } else { 0 }
        };
        let split_k_long = choose_split_k(&cfg, kv_quant);
        let split_k_min_seq = choose_split_k_min_seq(sm_count_usize, cfg.num_heads);
        let (d_split_acc, d_split_m, d_split_l) = if split_k_long > 1 {
            let oom_bytes = |bytes_u128: u128| CudaError::OutOfMemory {
                requested_mb: bytes_u128.div_ceil(1024 * 1024).min(u64::MAX as u128) as u64,
                usable_mb: 0,
            };
            let acc_bytes = cfg
                .num_heads
                .checked_mul(split_k_long)
                .and_then(|v| v.checked_mul(cfg.head_dim))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    let req = (cfg.num_heads as u128)
                        .saturating_mul(split_k_long as u128)
                        .saturating_mul(cfg.head_dim as u128)
                        .saturating_mul(4);
                    oom_bytes(req)
                })?;
            let ml_bytes = cfg
                .num_heads
                .checked_mul(split_k_long)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    let req = (cfg.num_heads as u128)
                        .saturating_mul(split_k_long as u128)
                        .saturating_mul(4);
                    oom_bytes(req)
                })?;
            (
                Some(DeviceBuf::alloc(acc_bytes)?),
                Some(DeviceBuf::alloc(ml_bytes)?),
                Some(DeviceBuf::alloc(ml_bytes)?),
            )
        } else {
            (None, None, None)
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
            ffn_scales: Vec::new(),
            visual_graphs: Default::default(),
            capture_visual: std::env::var("OKTIN_VL_PREFILL_GRAPH").as_deref() != Ok("0"),
            prefill_scratch: Some(PrefillScratch::alloc(&cfg, 64.min(cfg.max_seq.max(1)))?),
            governor_prefill_chunk: 0,
            governor_yield_ms: 0,
            verify_logits: None,
            pinned_hidden,
            pinned_tok_out,
            pinned_logits: std::ptr::null_mut(),
            decode_stream: std::ptr::null_mut(),
            split_k_long,
            split_k_min_seq,
            d_split_acc,
            d_split_m,
            d_split_l,
            cuda_graph: std::ptr::null_mut(),
            cuda_graph_exec: std::ptr::null_mut(),
            cuda_graph_long: std::ptr::null_mut(),
            cuda_graph_long_exec: std::ptr::null_mut(),
            cuda_graph_kv: std::ptr::null_mut(),
            cuda_graph_kv_exec: std::ptr::null_mut(),
            cuda_graph_kv_long: std::ptr::null_mut(),
            cuda_graph_kv_long_exec: std::ptr::null_mut(),
            cuda_graph_head: std::ptr::null_mut(),
            cuda_graph_head_exec: std::ptr::null_mut(),
            use_cuda_graph: std::env::var_os("OKTIN_NO_CUDA_GRAPH").is_none(),
            graph_buckets: graph_buckets::BatchedGraphBucketRegistry::new(
                graph_buckets::GraphBucketPlan::default_plan(),
                cfg.hidden.saturating_mul(std::mem::size_of::<f32>()),
            ),
            cfg: cfg.clone(),
            embed_w,
            final_norm_w,
            lm_head_w,
            score_head: None,
            layers,
            cpu_overflow: None,
            k_caches,
            v_caches,
            k_scales,
            v_scales,
            kv_quant,
            seq_pool: MultiSeqKvPool::new(max_slots, slot_bytes),
            paged_config: None,
            paged_scratch: None,
            pipeline_bridge: None,
            cached_tokens: Vec::new(),
            snapshot_prefix_len: None,
            host_logits_scratch: Vec::new(),
            host_hidden_scratch: Vec::new(),
            recent_unique_scratch: Vec::with_capacity(128),
            repetition_penalty: 1.12,
            repetition_window: 128,
            sampling: SamplingConfig::default(),
            rng_state: 42,
        })
    }

    pub fn verify_kernels_loaded(&self) -> Result<(), CudaError> {
        if self.layers.is_empty() || self.embed_w.bytes() == 0 || self.final_norm_w.bytes() == 0 {
            return Err(CudaError::KernelError(-1));
        }
        if self.k_caches.len() != self.layers.len() || self.v_caches.len() != self.layers.len() {
            return Err(CudaError::KernelError(-2));
        }
        if self.d_inv_freq.bytes() == 0 {
            return Err(CudaError::KernelError(-3));
        }
        Ok(())
    }

    /// Snapshot the last completed prefill/decode logits for constrained sampling.
    pub fn last_logits(&self) -> Result<Vec<f32>, CudaError> {
        let n = self.d_logits.bytes() / std::mem::size_of::<f32>();
        let mut logits = vec![0.0f32; n];
        // The greedy pass synchronizes the selected token before returning.
        let rc = unsafe {
            oktin_cuda_memcpy_d2h(
                logits.as_mut_ptr().cast(),
                self.d_logits.as_ptr(),
                std::mem::size_of_val(logits.as_slice()),
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(logits)
    }

    pub fn set_sampling(&mut self, cfg: SamplingConfig) {
        let penalty_changed = (self.repetition_penalty - cfg.repeat_penalty).abs() > 1e-6;
        let greedy_changed = (self.sampling.temperature > 0.0) != (cfg.temperature > 0.0);
        self.sampling = cfg;
        self.repetition_penalty = cfg.repeat_penalty;
        self.rng_state = cfg.seed;
        if penalty_changed || greedy_changed {
            // Repetition penalty and greedy argmax node are baked into captured CUDA graphs; rebuild lazily.
            unsafe {
                if !self.cuda_graph_exec.is_null() || !self.cuda_graph.is_null() {
                    let _ = oktin_cuda_graph_destroy(self.cuda_graph, self.cuda_graph_exec);
                    self.cuda_graph = std::ptr::null_mut();
                    self.cuda_graph_exec = std::ptr::null_mut();
                }
                if !self.cuda_graph_long_exec.is_null() || !self.cuda_graph_long.is_null() {
                    let _ =
                        oktin_cuda_graph_destroy(self.cuda_graph_long, self.cuda_graph_long_exec);
                    self.cuda_graph_long = std::ptr::null_mut();
                    self.cuda_graph_long_exec = std::ptr::null_mut();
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

    /// Lazily allocates page-locked host memory for async D2H logit transfers (`temperature > 0`).
    #[inline]
    pub(super) fn ensure_pinned_logits(&mut self) -> bool {
        if self.cfg.vocab == 0 {
            return false;
        }
        if !self.pinned_logits.is_null() {
            return true;
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is valid stack storage and `cfg.vocab * 4` bytes matches `d_logits`.
        let rc = unsafe { oktin_cuda_host_alloc(&mut ptr, self.cfg.vocab * 4) };
        if rc == 0 && !ptr.is_null() {
            self.pinned_logits = ptr as *mut f32;
            true
        } else {
            false
        }
    }

    pub fn cpu_layer_count(&self) -> usize {
        self.cpu_overflow.as_ref().map_or(0, |o| o.layer_count())
    }

    pub fn set_cpu_overflow(&mut self, overflow: Box<dyn oktin_backend::HybridCpuOverflow>) {
        self.cpu_overflow = Some(overflow);
    }

    pub fn set_score_head(&mut self, weight: DeviceWeight, out_dim: usize) {
        self.score_head = Some((weight, out_dim));
    }

    pub fn has_score_head(&self) -> bool {
        self.score_head.is_some()
    }

    pub fn allocate_sequence(&mut self, seq_id: u64) -> Option<usize> {
        self.seq_pool.allocate_slot(seq_id)
    }

    pub fn release_sequence(&mut self, seq_id: u64) -> bool {
        self.seq_pool.release_slot(seq_id)
    }

    pub fn attach_inter_gpu_bridge(&mut self, bridge: InterGpuBridge) {
        self.pipeline_bridge = Some(bridge);
    }

    /// Transfers `self.d_hidden` via `pipeline_bridge` if attached.
    ///
    /// Returns `Ok(false)` when no bridge is attached, or `Ok(true)` after a non-P2P loopback
    /// transfer (`bridge.src_dev == bridge.dst_dev && !bridge.use_p2p`). Cross-device transfers
    /// require an explicit peer destination pointer on `bridge.dst_dev` via
    /// `InterGpuBridge::transfer_hidden`.
    pub fn handoff_hidden_to_peer(&mut self) -> Result<bool, CudaError> {
        let Some(ref bridge) = self.pipeline_bridge else {
            return Ok(false);
        };
        if bridge.src_dev != bridge.dst_dev || bridge.use_p2p {
            return Err(CudaError::KernelError(-1));
        }
        unsafe {
            bridge.transfer_hidden(
                self.d_hidden.as_ptr(),
                self.decode_stream,
                self.d_hidden.as_ptr(),
                self.decode_stream,
                self.d_hidden.bytes(),
            )?;
        }
        Ok(true)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod pr_c_tests {
    use super::*;

    fn f32_to_bf16_u16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_to_f32(raw: u16) -> f32 {
        f32::from_bits((raw as u32) << 16)
    }

    fn make_q4_host(rows: usize, in_dim: usize, seed: u32) -> (Vec<u8>, Vec<u16>) {
        let groups = in_dim / 64;
        let mut packed = vec![0u8; rows * in_dim / 2];
        let mut scales = vec![0u16; rows * groups];
        for r in 0..rows {
            for g in 0..groups {
                let s = 0.01 + (((r * 13 + g * 7 + seed as usize) % 11) as f32) * 0.005;
                scales[r * groups + g] = f32_to_bf16_u16(s);
                for p in 0..32 {
                    let q0 = ((r * 17 + g * 5 + p * 3 + seed as usize) % 15) as u8;
                    let q1 = ((r * 11 + g * 9 + p * 7 + seed as usize + 2) % 15) as u8;
                    packed[r * (in_dim / 2) + g * 32 + p] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }
        (packed, scales)
    }

    fn ref_q4_dot(packed: &[u8], scales: &[u16], row: usize, in_dim: usize, x: &[f32]) -> f32 {
        let groups = in_dim / 64;
        let row_bytes = in_dim / 2;
        let mut sum = 0.0f32;
        for g in 0..groups {
            let s = bf16_to_f32(scales[row * groups + g]);
            let mut gs = 0.0f32;
            for p in 0..32 {
                let b = packed[row * row_bytes + g * 32 + p];
                let w0 = ((b & 0x0F) as i32 - 8) as f32;
                let w1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                gs += w0 * x[g * 64 + p * 2] + w1 * x[g * 64 + p * 2 + 1];
            }
            sum += gs * s;
        }
        sum
    }

    fn u16_bytes(s: &[u16]) -> &[u8] {
        // SAFETY: `u16` has no padding and we only borrow as read-only bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
    }

    fn f32_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: `f32` has no padding and we only borrow as read-only bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
    }

    #[test]
    fn test_pr_c_q4_gemv_fast_qkv_swiglu_parity() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        // Cover uint2/uint32 fallback (128), exact u128 multiple (1024), and >=4096 non-1024 tail (4160).
        for in_dim in [128usize, 1024, 4160] {
            let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.031).sin()).collect();
            let d_x = DeviceBuf::upload_bytes(f32_bytes(&x)).unwrap();
            let n_groups = in_dim / 64;
            let d_x_pairs = DeviceBuf::alloc(n_groups * 8 * 8).unwrap();
            let d_x_scales = DeviceBuf::alloc(n_groups * 4).unwrap();
            let d_x_bias = DeviceBuf::alloc(n_groups * 4).unwrap();
            chk(unsafe {
                oktin_quantize_q8_g64(
                    d_x.as_f32_ptr(),
                    d_x_pairs.as_ptr(),
                    d_x_scales.as_f32_ptr(),
                    d_x_bias.as_f32_ptr(),
                    in_dim as i32,
                )
            });

            // 1. oktin_q4_gemv_fast (odd out_dim = 5)
            let (fw, fs) = make_q4_host(5, in_dim, 1);
            let d_fw = DeviceBuf::upload_bytes(&fw).unwrap();
            let d_fs = DeviceBuf::upload_bytes(u16_bytes(&fs)).unwrap();
            let d_fo = DeviceBuf::alloc(5 * 4).unwrap();
            chk(unsafe {
                oktin_q4_gemv_fast(
                    d_fw.as_ptr() as *const u8,
                    d_fs.as_ptr(),
                    d_x.as_f32_ptr(),
                    d_fo.as_f32_ptr(),
                    5,
                    in_dim as i32,
                )
            });
            let mut got_f = vec![0.0f32; 5];
            chk(unsafe { oktin_cuda_synchronize() });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(got_f.as_mut_ptr() as *mut c_void, d_fo.as_ptr(), 20)
            });
            for (r, &gv) in got_f.iter().enumerate() {
                let rv = ref_q4_dot(&fw, &fs, r, in_dim, &x);
                assert!(
                    (gv - rv).abs() < 1e-3 * (1.0 + rv.abs()),
                    "fast in_dim={in_dim} r={r}: got={gv} ref={rv}"
                );
            }

            // 2. oktin_q4_gemv_dp4a direct check (odd out_dim = 5, with non-null BF16 bias)
            let dp_bias: Vec<u16> = (0..5)
                .map(|r| f32_to_bf16_u16(-0.2 + r as f32 * 0.15))
                .collect();
            let d_dp_bias = DeviceBuf::upload_bytes(u16_bytes(&dp_bias)).unwrap();
            let d_dpo = DeviceBuf::alloc(5 * 4).unwrap();
            chk(unsafe {
                oktin_q4_gemv_dp4a(
                    d_fw.as_ptr() as *const u8,
                    d_fs.as_ptr(),
                    d_dp_bias.as_ptr(),
                    d_x_pairs.as_ptr(),
                    d_x_scales.as_f32_ptr(),
                    d_x_bias.as_f32_ptr(),
                    d_dpo.as_f32_ptr(),
                    5,
                    in_dim as i32,
                )
            });
            let mut got_dp = vec![0.0f32; 5];
            chk(unsafe { oktin_cuda_synchronize() });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(got_dp.as_mut_ptr() as *mut c_void, d_dpo.as_ptr(), 20)
            });
            for (r, &gv) in got_dp.iter().enumerate() {
                let rv = ref_q4_dot(&fw, &fs, r, in_dim, &x) + bf16_to_f32(dp_bias[r]);
                assert!(
                    (gv - rv).abs() < 0.05 * (1.0 + rv.abs()),
                    "dp4a in_dim={in_dim} r={r}: got={gv} ref={rv}"
                );
            }

            // 3. oktin_q4_gemv_qkv_dp4a (odd q_dim=3, kv_dim=3 exercises segment warp alignment + bias!)
            for (q_dim, kv_dim) in [(3usize, 3usize), (4, 2)] {
                let (qw, qs) = make_q4_host(q_dim, in_dim, 2);
                let (kw, ks) = make_q4_host(kv_dim, in_dim, 3);
                let (vw, vs) = make_q4_host(kv_dim, in_dim, 4);
                let qb: Vec<u16> = (0..q_dim)
                    .map(|r| f32_to_bf16_u16(0.1 * (r as f32 + 1.0)))
                    .collect();
                let kb: Vec<u16> = (0..kv_dim)
                    .map(|r| f32_to_bf16_u16(-0.15 * (r as f32 + 1.0)))
                    .collect();
                let vb: Vec<u16> = (0..kv_dim)
                    .map(|r| f32_to_bf16_u16(0.05 * (r as f32 - 1.0)))
                    .collect();
                let d_qw = DeviceBuf::upload_bytes(&qw).unwrap();
                let d_qs = DeviceBuf::upload_bytes(u16_bytes(&qs)).unwrap();
                let d_qb = DeviceBuf::upload_bytes(u16_bytes(&qb)).unwrap();
                let d_kw = DeviceBuf::upload_bytes(&kw).unwrap();
                let d_ks = DeviceBuf::upload_bytes(u16_bytes(&ks)).unwrap();
                let d_kb = DeviceBuf::upload_bytes(u16_bytes(&kb)).unwrap();
                let d_vw = DeviceBuf::upload_bytes(&vw).unwrap();
                let d_vs = DeviceBuf::upload_bytes(u16_bytes(&vs)).unwrap();
                let d_vb = DeviceBuf::upload_bytes(u16_bytes(&vb)).unwrap();
                let d_q = DeviceBuf::alloc(q_dim * 4).unwrap();
                let d_k = DeviceBuf::alloc(kv_dim * 4).unwrap();
                let d_v = DeviceBuf::alloc(kv_dim * 4).unwrap();
                chk(unsafe {
                    oktin_q4_gemv_qkv_dp4a(
                        d_qw.as_ptr() as *const u8,
                        d_qs.as_ptr(),
                        d_qb.as_ptr(),
                        d_kw.as_ptr() as *const u8,
                        d_ks.as_ptr(),
                        d_kb.as_ptr(),
                        d_vw.as_ptr() as *const u8,
                        d_vs.as_ptr(),
                        d_vb.as_ptr(),
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        d_q.as_f32_ptr(),
                        d_k.as_f32_ptr(),
                        d_v.as_f32_ptr(),
                        q_dim as i32,
                        kv_dim as i32,
                        in_dim as i32,
                    )
                });
                let mut gq = vec![0.0f32; q_dim];
                let mut gk = vec![0.0f32; kv_dim];
                let mut gv = vec![0.0f32; kv_dim];
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(gq.as_mut_ptr() as *mut c_void, d_q.as_ptr(), q_dim * 4)
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(gk.as_mut_ptr() as *mut c_void, d_k.as_ptr(), kv_dim * 4)
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(gv.as_mut_ptr() as *mut c_void, d_v.as_ptr(), kv_dim * 4)
                });
                for r in 0..q_dim {
                    let rv = ref_q4_dot(&qw, &qs, r, in_dim, &x) + bf16_to_f32(qb[r]);
                    assert!(
                        (gq[r] - rv).abs() < 0.05 * (1.0 + rv.abs()),
                        "qkv Q in_dim={in_dim} q={q_dim} kv={kv_dim} r={r}: got={} ref={rv}",
                        gq[r]
                    );
                }
                for r in 0..kv_dim {
                    let rk = ref_q4_dot(&kw, &ks, r, in_dim, &x) + bf16_to_f32(kb[r]);
                    let rv = ref_q4_dot(&vw, &vs, r, in_dim, &x) + bf16_to_f32(vb[r]);
                    assert!(
                        (gk[r] - rk).abs() < 0.05 * (1.0 + rk.abs()),
                        "qkv K in_dim={in_dim} q={q_dim} kv={kv_dim} r={r}: got={} ref={rk}",
                        gk[r]
                    );
                    assert!(
                        (gv[r] - rv).abs() < 0.05 * (1.0 + rv.abs()),
                        "qkv V in_dim={in_dim} q={q_dim} kv={kv_dim} r={r}: got={} ref={rv}",
                        gv[r]
                    );
                }
            }

            // 4. oktin_q4_gemv_swiglu_dp4a (odd inter_dim tails 1, 3, 9)
            for inter_dim in [1usize, 3, 9] {
                let (gw, gs) = make_q4_host(inter_dim, in_dim, 5);
                let (uw, us) = make_q4_host(inter_dim, in_dim, 6);
                let d_gw = DeviceBuf::upload_bytes(&gw).unwrap();
                let d_gs = DeviceBuf::upload_bytes(u16_bytes(&gs)).unwrap();
                let d_uw = DeviceBuf::upload_bytes(&uw).unwrap();
                let d_us = DeviceBuf::upload_bytes(u16_bytes(&us)).unwrap();
                let d_out = DeviceBuf::alloc(inter_dim * 4).unwrap();
                chk(unsafe {
                    oktin_q4_gemv_swiglu_dp4a(
                        d_gw.as_ptr() as *const u8,
                        d_gs.as_ptr(),
                        d_uw.as_ptr() as *const u8,
                        d_us.as_ptr(),
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        d_out.as_f32_ptr(),
                        inter_dim as i32,
                        in_dim as i32,
                    )
                });
                let mut got_sw = vec![0.0f32; inter_dim];
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        got_sw.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr(),
                        inter_dim * 4,
                    )
                });
                for (r, &gv) in got_sw.iter().enumerate() {
                    let g = ref_q4_dot(&gw, &gs, r, in_dim, &x);
                    let u = ref_q4_dot(&uw, &us, r, in_dim, &x);
                    let rv = (g / (1.0 + (-g).exp())) * u;
                    assert!(
                        (gv - rv).abs() < 0.08 * (1.0 + rv.abs()),
                        "swiglu in_dim={in_dim} inter={inter_dim} r={r}: got={gv} ref={rv}"
                    );
                }
            }

            // 5. oktin_q4_gemv_swiglu_q8_dp4a: bit-exact parity vs swiglu_dp4a + quantize_q8_g64
            {
                let inter_dim = 128usize;
                let inter_groups = inter_dim / 64;
                let (gw, gs) = make_q4_host(inter_dim, in_dim, 7);
                let (uw, us) = make_q4_host(inter_dim, in_dim, 8);
                let d_gw = DeviceBuf::upload_bytes(&gw).unwrap();
                let d_gs = DeviceBuf::upload_bytes(u16_bytes(&gs)).unwrap();
                let d_uw = DeviceBuf::upload_bytes(&uw).unwrap();
                let d_us = DeviceBuf::upload_bytes(u16_bytes(&us)).unwrap();
                let d_ref_y = DeviceBuf::alloc(inter_dim * 4).unwrap();
                let d_ref_pairs = DeviceBuf::alloc(inter_dim).unwrap();
                let d_ref_scales = DeviceBuf::alloc(inter_groups * 4).unwrap();
                let d_ref_bias = DeviceBuf::alloc(inter_groups * 4).unwrap();
                let d_fused_pairs = DeviceBuf::alloc(inter_dim).unwrap();
                let d_fused_scales = DeviceBuf::alloc(inter_groups * 4).unwrap();
                let d_fused_bias = DeviceBuf::alloc(inter_groups * 4).unwrap();

                chk(unsafe {
                    oktin_q4_gemv_swiglu_dp4a(
                        d_gw.as_ptr() as *const u8,
                        d_gs.as_ptr(),
                        d_uw.as_ptr() as *const u8,
                        d_us.as_ptr(),
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        d_ref_y.as_f32_ptr(),
                        inter_dim as i32,
                        in_dim as i32,
                    )
                });
                chk(unsafe {
                    oktin_quantize_q8_g64(
                        d_ref_y.as_f32_ptr(),
                        d_ref_pairs.as_ptr(),
                        d_ref_scales.as_f32_ptr(),
                        d_ref_bias.as_f32_ptr(),
                        inter_dim as i32,
                    )
                });
                chk(unsafe {
                    oktin_q4_gemv_swiglu_q8_dp4a(
                        d_gw.as_ptr() as *const u8,
                        d_gs.as_ptr(),
                        d_uw.as_ptr() as *const u8,
                        d_us.as_ptr(),
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        d_fused_pairs.as_ptr(),
                        d_fused_scales.as_f32_ptr(),
                        d_fused_bias.as_f32_ptr(),
                        inter_dim as i32,
                        in_dim as i32,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });

                let mut ref_p = vec![0u8; inter_dim];
                let mut fused_p = vec![0u8; inter_dim];
                let mut ref_s = vec![0.0f32; inter_groups];
                let mut fused_s = vec![0.0f32; inter_groups];
                let mut ref_b = vec![0.0f32; inter_groups];
                let mut fused_b = vec![0.0f32; inter_groups];
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        ref_p.as_mut_ptr() as *mut c_void,
                        d_ref_pairs.as_ptr(),
                        inter_dim,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        fused_p.as_mut_ptr() as *mut c_void,
                        d_fused_pairs.as_ptr(),
                        inter_dim,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        ref_s.as_mut_ptr() as *mut c_void,
                        d_ref_scales.as_ptr(),
                        inter_groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        fused_s.as_mut_ptr() as *mut c_void,
                        d_fused_scales.as_ptr(),
                        inter_groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        ref_b.as_mut_ptr() as *mut c_void,
                        d_ref_bias.as_ptr(),
                        inter_groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        fused_b.as_mut_ptr() as *mut c_void,
                        d_fused_bias.as_ptr(),
                        inter_groups * 4,
                    )
                });
                assert_eq!(fused_p, ref_p, "swiglu_q8 pairs mismatch (in_dim={in_dim})");
                assert_eq!(
                    fused_s, ref_s,
                    "swiglu_q8 scales mismatch (in_dim={in_dim})"
                );
                assert_eq!(fused_b, ref_b, "swiglu_q8 bias mismatch (in_dim={in_dim})");
            }
        }

        // Zero-dim no-op and invalid-arg guards.
        let nu = std::ptr::null::<u8>();
        let nv = std::ptr::null::<c_void>();
        let nf = std::ptr::null::<f32>();
        let nm = std::ptr::null_mut::<f32>();
        unsafe {
            assert_eq!(oktin_q4_gemv_fast(nu, nv, nf, nm, 0, 128), 0);
            assert_eq!(oktin_q4_gemv_dp4a(nu, nv, nv, nv, nf, nf, nm, 0, 128), 0);
            assert_eq!(
                oktin_q4_gemv_qkv_dp4a(
                    nu, nv, nv, nu, nv, nv, nu, nv, nv, nv, nf, nf, nm, nm, nm, 0, 0, 128
                ),
                0
            );
            assert_eq!(
                oktin_q4_gemv_swiglu_dp4a(nu, nv, nu, nv, nv, nf, nf, nm, 0, 128),
                0
            );
            assert_ne!(oktin_q4_gemv_fast(nu, nv, nf, nm, 4, 72), 0);
            assert_ne!(oktin_q4_gemv_dp4a(nu, nv, nv, nv, nf, nf, nm, 4, 72), 0);
            assert_ne!(
                oktin_q4_gemv_qkv_dp4a(
                    nu, nv, nv, nu, nv, nv, nu, nv, nv, nv, nf, nf, nm, nm, nm, -1, 2, 128
                ),
                0
            );
            assert_ne!(
                oktin_q4_gemv_swiglu_dp4a(nu, nv, nu, nv, nv, nf, nf, nm, 4, 72),
                0
            );
        }
    }

    #[test]
    fn test_pr_d_fused_qk_norm_rope_and_quant_attn_q8() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        // Exercise non-multiple-of-32 `half` (head_dim = 80, 96) and partial RoPE (128, rotary=64).
        for (head_dim, rotary_dim, asym_k_null) in
            [(80usize, 80usize, false), (96, 96, true), (128, 64, false)]
        {
            let num_heads = 4usize;
            let num_kv_heads = 2usize;
            let half = head_dim / 2;
            let r_dim = rotary_dim;
            let r_half = r_dim / 2;
            let pos = 3i32;
            let seq_len = 4i32;
            let q_in: Vec<f32> = (0..num_heads * head_dim)
                .map(|i| ((i as f32) * 0.19).sin())
                .collect();
            let k_in: Vec<f32> = (0..num_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.13 + 0.4).cos())
                .collect();
            let v_in: Vec<f32> = (0..num_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.07 - 0.2).sin())
                .collect();
            let qn_u16: Vec<u16> = (0..head_dim)
                .map(|i| f32_to_bf16_u16(0.8 + (i as f32) * 0.005))
                .collect();
            let kn_u16: Vec<u16> = (0..head_dim)
                .map(|i| f32_to_bf16_u16(1.2 - (i as f32) * 0.004))
                .collect();
            let inv_freq: Vec<f32> = (0..half)
                .map(|i| {
                    if i < r_half {
                        1.0f32 / 10000.0f32.powf((2.0 * i as f32) / r_dim as f32)
                    } else {
                        0.0
                    }
                })
                .collect();
            let eps = 1e-6f32;
            let params = [0i32, pos, seq_len];

            // CPU reference for Q/K norm + RoPE (matches disjoint pair layout).
            let mut q_ref = q_in.clone();
            for h in 0..num_heads {
                let s = &mut q_ref[h * head_dim..(h + 1) * head_dim];
                let ss: f32 = s.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
                for (d, x) in s.iter_mut().enumerate() {
                    *x *= inv * bf16_to_f32(qn_u16[d]);
                }
                for i in 0..r_half {
                    let ang = pos as f32 * inv_freq[i];
                    let (sa, ca) = ang.sin_cos();
                    let (x0, x1) = (s[i], s[i + r_half]);
                    s[i] = x0 * ca - x1 * sa;
                    s[i + r_half] = x1 * ca + x0 * sa;
                }
            }
            let mut k_ref = k_in.clone();
            for kh in 0..num_kv_heads {
                let s = &mut k_ref[kh * head_dim..(kh + 1) * head_dim];
                if !asym_k_null {
                    let ss: f32 = s.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
                    for (d, x) in s.iter_mut().enumerate() {
                        *x *= inv * bf16_to_f32(kn_u16[d]);
                    }
                }
                for i in 0..r_half {
                    let ang = pos as f32 * inv_freq[i];
                    let (sa, ca) = ang.sin_cos();
                    let (x0, x1) = (s[i], s[i + r_half]);
                    s[i] = x0 * ca - x1 * sa;
                    s[i + r_half] = x1 * ca + x0 * sa;
                }
            }

            let d_q = DeviceBuf::upload_bytes(f32_bytes(&q_in)).unwrap();
            let d_k = DeviceBuf::upload_bytes(f32_bytes(&k_in)).unwrap();
            let d_v = DeviceBuf::upload_bytes(f32_bytes(&v_in)).unwrap();
            let d_qn = DeviceBuf::upload_bytes(u16_bytes(&qn_u16)).unwrap();
            let d_kn = DeviceBuf::upload_bytes(u16_bytes(&kn_u16)).unwrap();
            let d_inv = DeviceBuf::upload_bytes(f32_bytes(&inv_freq)).unwrap();
            let p_bytes = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 12) };
            let d_params = DeviceBuf::upload_bytes(p_bytes).unwrap();
            let kv_elems = (seq_len as usize) * num_kv_heads * head_dim;
            let zero_kv = vec![0u8; kv_elems];
            let zero_vc4 = vec![0u8; kv_elems / 2];
            let zero_sc = vec![0u8; (seq_len as usize) * num_kv_heads * 4];
            let d_kc_q8 = DeviceBuf::upload_bytes(&zero_kv).unwrap();
            let d_vc_q4 = DeviceBuf::upload_bytes(&zero_vc4).unwrap();
            let d_ks = DeviceBuf::upload_bytes(&zero_sc).unwrap();
            let d_vs = DeviceBuf::upload_bytes(&zero_sc).unwrap();

            let kn_ptr = if asym_k_null {
                std::ptr::null()
            } else {
                d_kn.as_ptr()
            };
            chk(unsafe {
                oktin_rope_kv_append_k8v4_g(
                    d_q.as_f32_ptr(),
                    d_k.as_f32_ptr(),
                    d_v.as_f32_ptr(),
                    d_kc_q8.as_ptr() as *mut i8,
                    d_vc_q4.as_ptr() as *mut u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_inv.as_f32_ptr(),
                    num_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    r_dim as i32,
                    d_params.as_ptr() as *const i32,
                    d_qn.as_ptr(),
                    kn_ptr,
                    eps,
                )
            });
            let mut got_q = vec![0.0f32; num_heads * head_dim];
            let mut got_k = vec![0.0f32; num_kv_heads * head_dim];
            chk(unsafe { oktin_cuda_synchronize() });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(
                    got_q.as_mut_ptr() as *mut c_void,
                    d_q.as_ptr(),
                    got_q.len() * 4,
                )
            });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(
                    got_k.as_mut_ptr() as *mut c_void,
                    d_k.as_ptr(),
                    got_k.len() * 4,
                )
            });
            for (i, (&g, &r)) in got_q.iter().zip(q_ref.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "q_norm hd={head_dim} rd={r_dim} i={i}: got={g} ref={r}"
                );
            }
            for (i, (&g, &r)) in got_k.iter().zip(k_ref.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "k_norm hd={head_dim} rd={r_dim} asym={asym_k_null} i={i}: got={g} ref={r}"
                );
            }

            // Verify fused quantized attn+Q8 vs unfused attn + quantize_q8_g64 for head_dim=128.
            if head_dim == 128 {
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let q_dim = num_heads * head_dim;
                let n_groups = q_dim / 64;
                let d_attn = DeviceBuf::alloc(q_dim * 4).unwrap();
                let d_p_ref = DeviceBuf::alloc(n_groups * 8 * 8).unwrap();
                let d_s_ref = DeviceBuf::alloc(n_groups * 4).unwrap();
                let d_b_ref = DeviceBuf::alloc(n_groups * 4).unwrap();
                let d_p_fus = DeviceBuf::alloc(n_groups * 8 * 8).unwrap();
                let d_s_fus = DeviceBuf::alloc(n_groups * 4).unwrap();
                let d_b_fus = DeviceBuf::alloc(n_groups * 4).unwrap();

                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_g(
                        d_q.as_f32_ptr(),
                        d_kc_q8.as_ptr() as *const i8,
                        d_vc_q4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_attn.as_f32_ptr(),
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_quantize_q8_g64(
                        d_attn.as_f32_ptr(),
                        d_p_ref.as_ptr(),
                        d_s_ref.as_f32_ptr(),
                        d_b_ref.as_f32_ptr(),
                        q_dim as i32,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_q8_g(
                        d_q.as_f32_ptr(),
                        d_kc_q8.as_ptr() as *const i8,
                        d_vc_q4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_p_fus.as_ptr(),
                        d_s_fus.as_f32_ptr(),
                        d_b_fus.as_f32_ptr(),
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                let mut pr = vec![0u8; n_groups * 64];
                let mut pf = vec![0u8; n_groups * 64];
                let mut sr = vec![0.0f32; n_groups];
                let mut sf = vec![0.0f32; n_groups];
                let mut br = vec![0.0f32; n_groups];
                let mut bf = vec![0.0f32; n_groups];
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pr.as_mut_ptr() as *mut c_void,
                        d_p_ref.as_ptr(),
                        pr.len(),
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pf.as_mut_ptr() as *mut c_void,
                        d_p_fus.as_ptr(),
                        pf.len(),
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sr.as_mut_ptr() as *mut c_void,
                        d_s_ref.as_ptr(),
                        sr.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sf.as_mut_ptr() as *mut c_void,
                        d_s_fus.as_ptr(),
                        sf.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        br.as_mut_ptr() as *mut c_void,
                        d_b_ref.as_ptr(),
                        br.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        bf.as_mut_ptr() as *mut c_void,
                        d_b_fus.as_ptr(),
                        bf.len() * 4,
                    )
                });
                assert_eq!(pf, pr, "k8v4_q8_g packed bytes mismatch vs unfused");
                assert!(
                    sf.iter().any(|&s| s > 0.0),
                    "k8v4_q8_g scales unexpectedly all zero"
                );
                assert!(
                    pf.iter().any(|&b| b != 0),
                    "k8v4_q8_g packed bytes unexpectedly all zero"
                );
                for g in 0..n_groups {
                    assert!((sf[g] - sr[g]).abs() < 1e-6);
                    assert!((bf[g] - br[g]).abs() < 1e-4);
                }

                // Also verify q8_q8_g vs unfused q8_g + quantize_q8_g64 with initialized Q8 KV slots.
                let d_kc_q8_2 = DeviceBuf::upload_bytes(&zero_kv).unwrap();
                let d_vc_q8 = DeviceBuf::upload_bytes(&zero_kv).unwrap();
                let d_ks_2 = DeviceBuf::upload_bytes(&zero_sc).unwrap();
                let d_vs_2 = DeviceBuf::upload_bytes(&zero_sc).unwrap();
                let d_q_2 = DeviceBuf::upload_bytes(f32_bytes(&q_in)).unwrap();
                let d_k_2 = DeviceBuf::upload_bytes(f32_bytes(&k_in)).unwrap();
                chk(unsafe {
                    oktin_rope_kv_append_q8_g(
                        d_q_2.as_f32_ptr(),
                        d_k_2.as_f32_ptr(),
                        d_v.as_f32_ptr(),
                        d_kc_q8_2.as_ptr() as *mut i8,
                        d_vc_q8.as_ptr() as *mut i8,
                        d_ks_2.as_f32_ptr(),
                        d_vs_2.as_f32_ptr(),
                        d_inv.as_f32_ptr(),
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        r_dim as i32,
                        d_params.as_ptr() as *const i32,
                        d_qn.as_ptr(),
                        kn_ptr,
                        eps,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_g(
                        d_q_2.as_f32_ptr(),
                        d_kc_q8_2.as_ptr() as *const i8,
                        d_vc_q8.as_ptr() as *const i8,
                        d_ks_2.as_f32_ptr(),
                        d_vs_2.as_f32_ptr(),
                        d_attn.as_f32_ptr(),
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_quantize_q8_g64(
                        d_attn.as_f32_ptr(),
                        d_p_ref.as_ptr(),
                        d_s_ref.as_f32_ptr(),
                        d_b_ref.as_f32_ptr(),
                        q_dim as i32,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_q8_g(
                        d_q_2.as_f32_ptr(),
                        d_kc_q8_2.as_ptr() as *const i8,
                        d_vc_q8.as_ptr() as *const i8,
                        d_ks_2.as_f32_ptr(),
                        d_vs_2.as_f32_ptr(),
                        d_p_fus.as_ptr(),
                        d_s_fus.as_f32_ptr(),
                        d_b_fus.as_f32_ptr(),
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pr.as_mut_ptr() as *mut c_void,
                        d_p_ref.as_ptr(),
                        pr.len(),
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pf.as_mut_ptr() as *mut c_void,
                        d_p_fus.as_ptr(),
                        pf.len(),
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sr.as_mut_ptr() as *mut c_void,
                        d_s_ref.as_ptr(),
                        sr.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sf.as_mut_ptr() as *mut c_void,
                        d_s_fus.as_ptr(),
                        sf.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        br.as_mut_ptr() as *mut c_void,
                        d_b_ref.as_ptr(),
                        br.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        bf.as_mut_ptr() as *mut c_void,
                        d_b_fus.as_ptr(),
                        bf.len() * 4,
                    )
                });
                assert_eq!(pf, pr, "q8_q8_g packed bytes mismatch vs unfused");
                assert!(
                    sf.iter().any(|&s| s > 0.0),
                    "q8_q8_g scales unexpectedly all zero"
                );
                assert!(
                    pf.iter().any(|&b| b != 0),
                    "q8_q8_g packed bytes unexpectedly all zero"
                );
                for g in 0..n_groups {
                    assert!((sf[g] - sr[g]).abs() < 1e-6);
                    assert!((bf[g] - br[g]).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn test_pr_e3_hd128_attention_parity_vs_generic_and_cpu() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let max_seq = 17usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut seed = 0x1234_5678u32;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as i32 - (1 << 23)) as f32 / (1u32 << 23) as f32
        };

        let h_q: Vec<f32> = (0..nh * hd).map(|_| next_f()).collect();
        let h_ks: Vec<f32> = (0..max_seq * nkv)
            .map(|_| 0.005 + 0.02 * next_f().abs())
            .collect();
        let h_vs: Vec<f32> = (0..max_seq * nkv)
            .map(|_| 0.005 + 0.03 * next_f().abs())
            .collect();
        let h_kq: Vec<i8> = (0..max_seq * nkv * hd)
            .map(|_| (next_f() * 127.0).round() as i8)
            .collect();
        let h_vq8: Vec<i8> = (0..max_seq * nkv * hd)
            .map(|_| (next_f() * 127.0).round() as i8)
            .collect();
        let h_vq4: Vec<u8> = (0..max_seq * nkv * (hd / 2))
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let lo = (seed & 15) as u8;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let hi = (seed & 15) as u8;
                lo | (hi << 4)
            })
            .collect();

        let d_q_aligned = DeviceBuf::alloc(h_q.len() * 4).unwrap();
        let mut q_shifted = vec![0.0f32; h_q.len() + 1];
        q_shifted[1..].copy_from_slice(&h_q);
        let d_q_unaligned_base = DeviceBuf::alloc(q_shifted.len() * 4).unwrap();
        let d_kq = DeviceBuf::alloc(h_kq.len()).unwrap();
        let d_vq8 = DeviceBuf::alloc(h_vq8.len()).unwrap();
        let d_vq4 = DeviceBuf::alloc(h_vq4.len()).unwrap();
        let d_ks = DeviceBuf::alloc(h_ks.len() * 4).unwrap();
        let d_vs = DeviceBuf::alloc(h_vs.len() * 4).unwrap();
        let d_ov = DeviceBuf::alloc(nh * hd * 4).unwrap();
        let d_og = DeviceBuf::alloc(nh * hd * 4).unwrap();
        let d_p = DeviceBuf::alloc(12).unwrap();

        let upload_bytes = |dst: &DeviceBuf, bytes: &[u8]| {
            chk(unsafe {
                oktin_cuda_memcpy_h2d(dst.as_ptr(), bytes.as_ptr() as *const c_void, bytes.len())
            });
        };
        let upload_f32 = |dst: &DeviceBuf, s: &[f32]| {
            upload_bytes(dst, unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
            });
        };
        let upload_i32 = |dst: &DeviceBuf, s: &[i32]| {
            upload_bytes(dst, unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
            });
        };
        upload_f32(&d_q_aligned, &h_q);
        upload_f32(&d_q_unaligned_base, &q_shifted);
        upload_bytes(&d_kq, unsafe {
            std::slice::from_raw_parts(h_kq.as_ptr() as *const u8, h_kq.len())
        });
        upload_bytes(&d_vq8, unsafe {
            std::slice::from_raw_parts(h_vq8.as_ptr() as *const u8, h_vq8.len())
        });
        upload_bytes(&d_vq4, &h_vq4);
        upload_f32(&d_ks, &h_ks);
        upload_f32(&d_vs, &h_vs);
        let d_q_unaligned = unsafe { d_q_unaligned_base.as_f32_ptr().add(1) };

        // Reject invalid GQA args on host without launching.
        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_q8_g(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    nh as i32,
                    0,
                    hd as i32,
                    d_p.as_ptr() as *const i32,
                    scale,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_k8v4_g(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    97,
                    d_p.as_ptr() as *const i32,
                    scale,
                )
            },
            -1
        );

        let mut ov = vec![0.0f32; nh * hd];
        let mut og = vec![0.0f32; nh * hd];
        // Exercise empty (0), single-warp (1), and multi-iteration (17 > NUM_WARPS=8) sequences.
        for s in [0usize, 1, 17] {
            let params = [0i32, s.saturating_sub(1) as i32, s as i32];
            upload_i32(&d_p, &params);

            // q8: aligned hd128 vs misaligned-q generic vs CPU f64 ref
            chk(unsafe {
                oktin_gqa_attention_kv_q8_g(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_p.as_ptr() as *const i32,
                    scale,
                )
            });
            chk(unsafe {
                oktin_gqa_attention_kv_q8_g(
                    d_q_unaligned,
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_og.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_p.as_ptr() as *const i32,
                    scale,
                )
            });
            chk(unsafe { oktin_cuda_synchronize() });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(ov.as_mut_ptr() as *mut c_void, d_ov.as_ptr(), ov.len() * 4)
            });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(og.as_mut_ptr() as *mut c_void, d_og.as_ptr(), og.len() * 4)
            });
            for h in 0..nh {
                let kv_h = h / (nh / nkv);
                let mut scores = vec![0.0f64; s];
                let mut m = f64::NEG_INFINITY;
                for t in 0..s {
                    let kb = (t * nkv + kv_h) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| h_q[h * hd + d] as f64 * h_kq[kb + d] as f64)
                        .sum();
                    scores[t] = dot * h_ks[t * nkv + kv_h] as f64 * scale as f64;
                    if scores[t] > m {
                        m = scores[t];
                    }
                }
                let sum: f64 = scores.iter().map(|&sc| (sc - m).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for t in 0..s {
                        let vb = (t * nkv + kv_h) * hd;
                        acc += (scores[t] - m).exp()
                            * h_vs[t * nkv + kv_h] as f64
                            * h_vq8[vb + d] as f64;
                    }
                    let cpu = if s > 0 && sum > 0.0 {
                        (acc / sum) as f32
                    } else {
                        0.0
                    };
                    assert!(
                        (ov[h * hd + d] - og[h * hd + d]).abs() < 1e-4,
                        "q8 s={s} h={h} d={d}"
                    );
                    assert!(
                        (ov[h * hd + d] - cpu).abs() < 1e-4,
                        "q8 cpu s={s} h={h} d={d}"
                    );
                }
            }

            // k8v4: aligned hd128 vs misaligned-q generic vs CPU f64 ref
            chk(unsafe {
                oktin_gqa_attention_kv_k8v4_g(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_p.as_ptr() as *const i32,
                    scale,
                )
            });
            chk(unsafe {
                oktin_gqa_attention_kv_k8v4_g(
                    d_q_unaligned,
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_og.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_p.as_ptr() as *const i32,
                    scale,
                )
            });
            chk(unsafe { oktin_cuda_synchronize() });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(ov.as_mut_ptr() as *mut c_void, d_ov.as_ptr(), ov.len() * 4)
            });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(og.as_mut_ptr() as *mut c_void, d_og.as_ptr(), og.len() * 4)
            });
            for h in 0..nh {
                let kv_h = h / (nh / nkv);
                let mut scores = vec![0.0f64; s];
                let mut m = f64::NEG_INFINITY;
                for t in 0..s {
                    let kb = (t * nkv + kv_h) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| h_q[h * hd + d] as f64 * h_kq[kb + d] as f64)
                        .sum();
                    scores[t] = dot * h_ks[t * nkv + kv_h] as f64 * scale as f64;
                    if scores[t] > m {
                        m = scores[t];
                    }
                }
                let sum: f64 = scores.iter().map(|&sc| (sc - m).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for t in 0..s {
                        let vb = (t * nkv + kv_h) * (hd / 2);
                        let pk = h_vq4[vb + if d < 64 { d } else { d - 64 }];
                        let qv = if d < 64 {
                            (pk & 0x0F) as i32 - 8
                        } else {
                            (pk >> 4) as i32 - 8
                        };
                        acc += (scores[t] - m).exp() * h_vs[t * nkv + kv_h] as f64 * qv as f64;
                    }
                    let cpu = if s > 0 && sum > 0.0 {
                        (acc / sum) as f32
                    } else {
                        0.0
                    };
                    assert!(
                        (ov[h * hd + d] - og[h * hd + d]).abs() < 1e-4,
                        "k8v4 s={s} h={h} d={d}"
                    );
                    assert!(
                        (ov[h * hd + d] - cpu).abs() < 1e-4,
                        "k8v4 cpu s={s} h={h} d={d}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_pr_e3b_hd128_batch_parity_vs_generic_and_cpu() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let batch_m = 5usize;
        let max_seq = 17usize; // start_pos=12 + batch_m=5 -> seq_len up to 17 > NUM_WARPS=8
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut seed = 0x51a7_23e9u32;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as i32 - (1 << 23)) as f32 / (1u32 << 23) as f32
        };

        let h_q: Vec<f32> = (0..batch_m * nh * hd).map(|_| next_f()).collect();
        let h_ks: Vec<f32> = (0..max_seq * nkv)
            .map(|_| 0.005 + 0.02 * next_f().abs())
            .collect();
        let h_vs: Vec<f32> = (0..max_seq * nkv)
            .map(|_| 0.005 + 0.03 * next_f().abs())
            .collect();
        let h_kq: Vec<i8> = (0..max_seq * nkv * hd)
            .map(|_| (next_f() * 127.0).round() as i8)
            .collect();
        let h_vq8: Vec<i8> = (0..max_seq * nkv * hd)
            .map(|_| (next_f() * 127.0).round() as i8)
            .collect();
        let h_vq4: Vec<u8> = (0..max_seq * nkv * (hd / 2))
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let lo = (seed & 15) as u8;
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let hi = (seed & 15) as u8;
                lo | (hi << 4)
            })
            .collect();

        let d_q_aligned = DeviceBuf::alloc(h_q.len() * 4).unwrap();
        let mut q_shifted = vec![0.0f32; h_q.len() + 1];
        q_shifted[1..].copy_from_slice(&h_q);
        let d_q_unaligned_base = DeviceBuf::alloc(q_shifted.len() * 4).unwrap();
        let d_kq = DeviceBuf::alloc(h_kq.len()).unwrap();
        let d_vq8 = DeviceBuf::alloc(h_vq8.len()).unwrap();
        let d_vq4 = DeviceBuf::alloc(h_vq4.len()).unwrap();
        let d_ks = DeviceBuf::alloc(h_ks.len() * 4).unwrap();
        let d_vs = DeviceBuf::alloc(h_vs.len() * 4).unwrap();
        let d_ov = DeviceBuf::alloc(batch_m * nh * hd * 4).unwrap();
        let d_og = DeviceBuf::alloc(batch_m * nh * hd * 4).unwrap();

        let upload_bytes = |dst: &DeviceBuf, bytes: &[u8]| {
            chk(unsafe {
                oktin_cuda_memcpy_h2d(dst.as_ptr(), bytes.as_ptr() as *const c_void, bytes.len())
            });
        };
        let upload_f32 = |dst: &DeviceBuf, s: &[f32]| {
            upload_bytes(dst, unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
            });
        };
        upload_f32(&d_q_aligned, &h_q);
        upload_f32(&d_q_unaligned_base, &q_shifted);
        upload_bytes(&d_kq, unsafe {
            std::slice::from_raw_parts(h_kq.as_ptr() as *const u8, h_kq.len())
        });
        upload_bytes(&d_vq8, unsafe {
            std::slice::from_raw_parts(h_vq8.as_ptr() as *const u8, h_vq8.len())
        });
        upload_bytes(&d_vq4, &h_vq4);
        upload_f32(&d_ks, &h_ks);
        upload_f32(&d_vs, &h_vs);
        let d_q_unaligned = unsafe { d_q_unaligned_base.as_f32_ptr().add(1) };

        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_k8v4_batch(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    batch_m as i32,
                    0,
                    nh as i32,
                    nkv as i32,
                    97,
                    scale,
                )
            },
            -1
        );
        // Host guards: nullptr, negative start_pos, zero num_kv_heads, and batch_m == 0.
        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_q8_batch(
                    std::ptr::null(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    1,
                    0,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    scale,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_q8_batch(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    1,
                    -1,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    scale,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_q8_batch(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    1,
                    0,
                    nh as i32,
                    0,
                    hd as i32,
                    scale,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                oktin_gqa_attention_kv_k8v4_batch(
                    d_q_aligned.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_ov.as_f32_ptr(),
                    0,
                    0,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    scale,
                )
            },
            0
        );

        let mut ov = vec![0.0f32; batch_m * nh * hd];
        let mut og = vec![0.0f32; batch_m * nh * hd];
        // bm = 1 actually executes kernel_gqa_attention_kv_hd128_batch_impl<false/true>;
        // bm = 5 exercises the flash path alongside start_pos = 0 and 12.
        for bm in [1usize, batch_m] {
            for start_pos in [0usize, 12] {
                // q8_batch: aligned hd128_batch_impl (bm=1) / flash (bm=5) vs misaligned-q generic vs CPU f64 ref
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_batch(
                        d_q_aligned.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_ov.as_f32_ptr(),
                        bm as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_batch(
                        d_q_unaligned,
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_og.as_f32_ptr(),
                        bm as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        ov.as_mut_ptr() as *mut c_void,
                        d_ov.as_ptr(),
                        bm * nh * hd * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        og.as_mut_ptr() as *mut c_void,
                        d_og.as_ptr(),
                        bm * nh * hd * 4,
                    )
                });
                for m in 0..bm {
                    let s = start_pos + m + 1;
                    for h in 0..nh {
                        let kv_h = h / (nh / nkv);
                        let qb = (m * nh + h) * hd;
                        let mut scores = vec![0.0f64; s];
                        let mut mx = f64::NEG_INFINITY;
                        for t in 0..s {
                            let kb = (t * nkv + kv_h) * hd;
                            let dot: f64 = (0..hd)
                                .map(|d| h_q[qb + d] as f64 * h_kq[kb + d] as f64)
                                .sum();
                            scores[t] = dot * h_ks[t * nkv + kv_h] as f64 * scale as f64;
                            if scores[t] > mx {
                                mx = scores[t];
                            }
                        }
                        let sum: f64 = scores.iter().map(|&sc| (sc - mx).exp()).sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..s {
                                let vb = (t * nkv + kv_h) * hd;
                                acc += (scores[t] - mx).exp()
                                    * h_vs[t * nkv + kv_h] as f64
                                    * h_vq8[vb + d] as f64;
                            }
                            let cpu = (acc / sum) as f32;
                            assert!(
                                (ov[qb + d] - og[qb + d]).abs() < 1e-4,
                                "q8_batch bm={bm} sp={start_pos} m={m} h={h} d={d}"
                            );
                            assert!(
                                (ov[qb + d] - cpu).abs() < 1e-4,
                                "q8_batch cpu bm={bm} sp={start_pos} m={m} h={h} d={d}"
                            );
                        }
                    }
                }

                // k8v4_batch: aligned hd128_batch_impl (bm=1) / flash (bm=5) vs misaligned generic vs CPU f64 ref
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_batch(
                        d_q_aligned.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_ov.as_f32_ptr(),
                        bm as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_batch(
                        d_q_unaligned,
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_og.as_f32_ptr(),
                        bm as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        ov.as_mut_ptr() as *mut c_void,
                        d_ov.as_ptr(),
                        bm * nh * hd * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        og.as_mut_ptr() as *mut c_void,
                        d_og.as_ptr(),
                        bm * nh * hd * 4,
                    )
                });
                for m in 0..bm {
                    let s = start_pos + m + 1;
                    for h in 0..nh {
                        let kv_h = h / (nh / nkv);
                        let qb = (m * nh + h) * hd;
                        let mut scores = vec![0.0f64; s];
                        let mut mx = f64::NEG_INFINITY;
                        for t in 0..s {
                            let kb = (t * nkv + kv_h) * hd;
                            let dot: f64 = (0..hd)
                                .map(|d| h_q[qb + d] as f64 * h_kq[kb + d] as f64)
                                .sum();
                            scores[t] = dot * h_ks[t * nkv + kv_h] as f64 * scale as f64;
                            if scores[t] > mx {
                                mx = scores[t];
                            }
                        }
                        let sum: f64 = scores.iter().map(|&sc| (sc - mx).exp()).sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..s {
                                let vb = (t * nkv + kv_h) * (hd / 2);
                                let pk = h_vq4[vb + if d < 64 { d } else { d - 64 }];
                                let qv = if d < 64 {
                                    (pk & 0x0F) as i32 - 8
                                } else {
                                    (pk >> 4) as i32 - 8
                                };
                                acc += (scores[t] - mx).exp()
                                    * h_vs[t * nkv + kv_h] as f64
                                    * qv as f64;
                            }
                            let cpu = (acc / sum) as f32;
                            assert!(
                                (ov[qb + d] - og[qb + d]).abs() < 1e-4,
                                "k8v4_batch bm={bm} sp={start_pos} m={m} h={h} d={d}"
                            );
                            assert!(
                                (ov[qb + d] - cpu).abs() < 1e-4,
                                "k8v4_batch cpu bm={bm} sp={start_pos} m={m} h={h} d={d}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_pr_e3c_q8_flash_batch_parity_vs_generic_and_cpu() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        let hd = 128usize;
        let batch_m = 13usize; // exercises full TILE_Q=8 tile + partial 5-token tail
        let scale = 1.0f32 / (hd as f32).sqrt();
        // Exercise both IS_GQA2=true (4,2) and IS_GQA2=false (3,1) across TILE_KV=32 boundaries.
        for (nh, nkv) in [(4usize, 2usize), (3usize, 1usize)] {
            let max_seq = 50usize; // start_pos=37 + batch_m=13 -> crosses TILE_KV=32 boundary
            let mut seed = 0x77c1_9a3du32 ^ (nh as u32);
            let mut next_f = || -> f32 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as i32 - (1 << 23)) as f32 / (1u32 << 23) as f32
            };
            let h_q: Vec<f32> = (0..batch_m * nh * hd).map(|_| next_f()).collect();
            let h_ks: Vec<f32> = (0..max_seq * nkv)
                .map(|_| 0.005 + 0.02 * next_f().abs())
                .collect();
            let h_vs: Vec<f32> = (0..max_seq * nkv)
                .map(|_| 0.005 + 0.03 * next_f().abs())
                .collect();
            let h_kq: Vec<i8> = (0..max_seq * nkv * hd)
                .map(|_| (next_f() * 127.0).round() as i8)
                .collect();
            let h_vq8: Vec<i8> = (0..max_seq * nkv * hd)
                .map(|_| (next_f() * 127.0).round() as i8)
                .collect();

            let d_q = DeviceBuf::alloc(h_q.len() * 4).unwrap();
            let mut q_shifted = vec![0.0f32; h_q.len() + 1];
            q_shifted[1..].copy_from_slice(&h_q);
            let d_q_un_base = DeviceBuf::alloc(q_shifted.len() * 4).unwrap();
            let d_kq = DeviceBuf::alloc(h_kq.len()).unwrap();
            let d_vq8 = DeviceBuf::alloc(h_vq8.len()).unwrap();
            let d_ks = DeviceBuf::alloc(h_ks.len() * 4).unwrap();
            let d_vs = DeviceBuf::alloc(h_vs.len() * 4).unwrap();
            let d_of = DeviceBuf::alloc(batch_m * nh * hd * 4).unwrap();
            let d_og = DeviceBuf::alloc(batch_m * nh * hd * 4).unwrap();

            let upload_bytes = |dst: &DeviceBuf, bytes: &[u8]| {
                chk(unsafe {
                    oktin_cuda_memcpy_h2d(
                        dst.as_ptr(),
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                    )
                });
            };
            let upload_f32 = |dst: &DeviceBuf, s: &[f32]| {
                upload_bytes(dst, unsafe {
                    std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
                });
            };
            upload_f32(&d_q, &h_q);
            upload_f32(&d_q_un_base, &q_shifted);
            upload_bytes(&d_kq, unsafe {
                std::slice::from_raw_parts(h_kq.as_ptr() as *const u8, h_kq.len())
            });
            upload_bytes(&d_vq8, unsafe {
                std::slice::from_raw_parts(h_vq8.as_ptr() as *const u8, h_vq8.len())
            });
            upload_f32(&d_ks, &h_ks);
            upload_f32(&d_vs, &h_vs);
            let d_q_un = unsafe { d_q_un_base.as_f32_ptr().add(1) };

            let mut of = vec![0.0f32; batch_m * nh * hd];
            let mut og = vec![0.0f32; batch_m * nh * hd];
            for start_pos in [0usize, 37] {
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_batch(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_of.as_f32_ptr(),
                        batch_m as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_batch(
                        d_q_un,
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_og.as_f32_ptr(),
                        batch_m as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        of.as_mut_ptr() as *mut c_void,
                        d_of.as_ptr(),
                        of.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        og.as_mut_ptr() as *mut c_void,
                        d_og.as_ptr(),
                        og.len() * 4,
                    )
                });
                for m in 0..batch_m {
                    let s = start_pos + m + 1;
                    for h in 0..nh {
                        let kv_h = h / (nh / nkv);
                        let qb = (m * nh + h) * hd;
                        let mut scores = vec![0.0f64; s];
                        let mut mx = f64::NEG_INFINITY;
                        for t in 0..s {
                            let kb = (t * nkv + kv_h) * hd;
                            let dot: f64 = (0..hd)
                                .map(|d| h_q[qb + d] as f64 * h_kq[kb + d] as f64)
                                .sum();
                            scores[t] = dot * h_ks[t * nkv + kv_h] as f64 * scale as f64;
                            if scores[t] > mx {
                                mx = scores[t];
                            }
                        }
                        let sum: f64 = scores.iter().map(|&sc| (sc - mx).exp()).sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..s {
                                let vb = (t * nkv + kv_h) * hd;
                                acc += (scores[t] - mx).exp()
                                    * h_vs[t * nkv + kv_h] as f64
                                    * h_vq8[vb + d] as f64;
                            }
                            let cpu = (acc / sum) as f32;
                            assert!(
                                (of[qb + d] - og[qb + d]).abs() < 1e-4,
                                "q8_flash nh={nh} nkv={nkv} sp={start_pos} m={m} h={h} d={d}"
                            );
                            assert!(
                                (of[qb + d] - cpu).abs() < 1e-4,
                                "q8_flash cpu nh={nh} nkv={nkv} sp={start_pos} m={m} h={h} d={d}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_pr_e3e_k8v4_flash_batch_parity_vs_generic_and_cpu() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        let hd = 128usize;
        let batch_m = 13usize; // full TILE_Q=8 + partial 5-token tail
        let scale = 1.0f32 / (hd as f32).sqrt();
        for (nh, nkv) in [(4usize, 2usize), (3usize, 1usize)] {
            let max_seq = 50usize; // start_pos=37 + batch_m=13 -> crosses TILE_KV=32 boundary
            let mut seed = 0x33b5_11f7u32 ^ (nh as u32);
            let mut next_f = || -> f32 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as i32 - (1 << 23)) as f32 / (1u32 << 23) as f32
            };
            let h_q: Vec<f32> = (0..batch_m * nh * hd).map(|_| next_f()).collect();
            let h_ks: Vec<f32> = (0..max_seq * nkv)
                .map(|_| 0.005 + 0.02 * next_f().abs())
                .collect();
            let h_vs: Vec<f32> = (0..max_seq * nkv)
                .map(|_| 0.005 + 0.03 * next_f().abs())
                .collect();
            let h_kq: Vec<i8> = (0..max_seq * nkv * hd)
                .map(|_| (next_f() * 127.0).round() as i8)
                .collect();
            let h_vq4: Vec<u8> = (0..max_seq * nkv * (hd / 2))
                .enumerate()
                .map(|(i, _)| match i % 16 {
                    // Mix deterministic extreme nibbles (0x0F/0xF0/0x00/0xFF) to detect cross-nibble leaks.
                    0 => 0x0F,
                    1 => 0xF0,
                    2 => 0x00,
                    3 => 0xFF,
                    _ => {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let lo = (seed & 15) as u8;
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let hi = (seed & 15) as u8;
                        lo | (hi << 4)
                    }
                })
                .collect();

            let d_q = DeviceBuf::alloc(h_q.len() * 4).unwrap();
            let mut q_shifted = vec![0.0f32; h_q.len() + 1];
            q_shifted[1..].copy_from_slice(&h_q);
            let d_q_un_base = DeviceBuf::alloc(q_shifted.len() * 4).unwrap();
            let d_kq = DeviceBuf::alloc(h_kq.len()).unwrap();
            let d_vq4 = DeviceBuf::alloc(h_vq4.len()).unwrap();
            let d_ks = DeviceBuf::alloc(h_ks.len() * 4).unwrap();
            let d_vs = DeviceBuf::alloc(h_vs.len() * 4).unwrap();
            let d_of = DeviceBuf::alloc(batch_m * nh * hd * 4).unwrap();
            let d_og = DeviceBuf::alloc(batch_m * nh * hd * 4).unwrap();

            let upload_bytes = |dst: &DeviceBuf, bytes: &[u8]| {
                chk(unsafe {
                    oktin_cuda_memcpy_h2d(
                        dst.as_ptr(),
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                    )
                });
            };
            let upload_f32 = |dst: &DeviceBuf, s: &[f32]| {
                upload_bytes(dst, unsafe {
                    std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
                });
            };
            upload_f32(&d_q, &h_q);
            upload_f32(&d_q_un_base, &q_shifted);
            upload_bytes(&d_kq, unsafe {
                std::slice::from_raw_parts(h_kq.as_ptr() as *const u8, h_kq.len())
            });
            upload_bytes(&d_vq4, &h_vq4);
            upload_f32(&d_ks, &h_ks);
            upload_f32(&d_vs, &h_vs);
            let d_q_un = unsafe { d_q_un_base.as_f32_ptr().add(1) };

            let mut of = vec![0.0f32; batch_m * nh * hd];
            let mut og = vec![0.0f32; batch_m * nh * hd];
            for start_pos in [0usize, 37] {
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_batch(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_of.as_f32_ptr(),
                        batch_m as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_batch(
                        d_q_un,
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_og.as_f32_ptr(),
                        batch_m as i32,
                        start_pos as i32,
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        scale,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        of.as_mut_ptr() as *mut c_void,
                        d_of.as_ptr(),
                        of.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        og.as_mut_ptr() as *mut c_void,
                        d_og.as_ptr(),
                        og.len() * 4,
                    )
                });
                for m in 0..batch_m {
                    let s = start_pos + m + 1;
                    for h in 0..nh {
                        let kv_h = h / (nh / nkv);
                        let qb = (m * nh + h) * hd;
                        let mut scores = vec![0.0f64; s];
                        let mut mx = f64::NEG_INFINITY;
                        for t in 0..s {
                            let kb = (t * nkv + kv_h) * hd;
                            let dot: f64 = (0..hd)
                                .map(|d| h_q[qb + d] as f64 * h_kq[kb + d] as f64)
                                .sum();
                            scores[t] = dot * h_ks[t * nkv + kv_h] as f64 * scale as f64;
                            if scores[t] > mx {
                                mx = scores[t];
                            }
                        }
                        let sum: f64 = scores.iter().map(|&sc| (sc - mx).exp()).sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for t in 0..s {
                                let vb = (t * nkv + kv_h) * (hd / 2);
                                let pk = h_vq4[vb + if d < 64 { d } else { d - 64 }];
                                let qv = if d < 64 {
                                    (pk & 0x0F) as i32 - 8
                                } else {
                                    (pk >> 4) as i32 - 8
                                };
                                acc += (scores[t] - mx).exp()
                                    * h_vs[t * nkv + kv_h] as f64
                                    * qv as f64;
                            }
                            let cpu = (acc / sum) as f32;
                            assert!(
                                (of[qb + d] - og[qb + d]).abs() < 1e-4,
                                "k8v4_flash nh={nh} nkv={nkv} sp={start_pos} m={m} h={h} d={d}"
                            );
                            assert!(
                                (of[qb + d] - cpu).abs() < 1e-4,
                                "k8v4_flash cpu nh={nh} nkv={nkv} sp={start_pos} m={m} h={h} d={d}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_pr1_flashdecoding_splitk_parity_and_guards() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let max_seq = 1537usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let h_q: Vec<f32> = (0..nh * hd)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin() * 0.7)
            .collect();
        let h_kq: Vec<i8> = (0..max_seq * nkv * hd)
            .map(|i| (((i * 31 + 17) % 241) as i32 - 120) as i8)
            .collect();
        let h_vq8: Vec<i8> = (0..max_seq * nkv * hd)
            .map(|i| (((i * 29 + 11) % 241) as i32 - 120) as i8)
            .collect();
        let h_vq4: Vec<u8> = (0..max_seq * nkv * (hd / 2))
            .map(|i| {
                let lo = ((i * 7 + 3) % 15) as u8;
                let hi = ((i * 11 + 5) % 15) as u8;
                (lo & 0x0F) | ((hi & 0x0F) << 4)
            })
            .collect();
        let h_ks: Vec<f32> = (0..max_seq * nkv)
            .map(|i| 0.015 + ((i % 13) as f32) * 0.002)
            .collect();
        let h_vs: Vec<f32> = (0..max_seq * nkv)
            .map(|i| 0.02 + ((i % 11) as f32) * 0.003)
            .collect();

        let d_q = DeviceBuf::upload_bytes(f32_bytes(&h_q)).unwrap();
        let d_kq = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(h_kq.as_ptr() as *const u8, h_kq.len())
        })
        .unwrap();
        let d_vq8 = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(h_vq8.as_ptr() as *const u8, h_vq8.len())
        })
        .unwrap();
        let d_vq4 = DeviceBuf::upload_bytes(&h_vq4).unwrap();
        let d_ks = DeviceBuf::upload_bytes(f32_bytes(&h_ks)).unwrap();
        let d_vs = DeviceBuf::upload_bytes(f32_bytes(&h_vs)).unwrap();

        let d_out_ref = DeviceBuf::alloc(nh * hd * 4).unwrap();
        let d_out_sk = DeviceBuf::alloc(nh * hd * 4).unwrap();
        let d_split_acc = DeviceBuf::alloc(nh * SPLITK_MAX * hd * 4).unwrap();
        let d_split_m = DeviceBuf::alloc(nh * SPLITK_MAX * 4).unwrap();
        let d_split_l = DeviceBuf::alloc(nh * SPLITK_MAX * 4).unwrap();

        let groups = (nh * hd) / 64;
        let d_pairs_ref = DeviceBuf::alloc(groups * 8 * 8).unwrap();
        let d_scales_ref = DeviceBuf::alloc(groups * 4).unwrap();
        let d_bias_ref = DeviceBuf::alloc(groups * 4).unwrap();
        let d_pairs_sk = DeviceBuf::alloc(groups * 8 * 8).unwrap();
        let d_scales_sk = DeviceBuf::alloc(groups * 4).unwrap();
        let d_bias_sk = DeviceBuf::alloc(groups * 4).unwrap();

        // 1. Parity across short (empty splits!), medium, and long seq_len for all 4 Split-K kernels.
        for &seq_len in &[1usize, 7, 15, 64, 1024, 1537] {
            let params = [0i32, (seq_len - 1) as i32, seq_len as i32];
            let d_params = DeviceBuf::upload_bytes(unsafe {
                std::slice::from_raw_parts(params.as_ptr() as *const u8, 12)
            })
            .unwrap();

            for &sk in &[2i32, 4, 8, 16] {
                // k8v4 f32
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_out_ref.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_splitk_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_out_sk.as_f32_ptr(),
                        d_split_acc.as_f32_ptr(),
                        d_split_m.as_f32_ptr(),
                        d_split_l.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                        sk,
                    )
                });
                let mut h_ref = vec![0.0f32; nh * hd];
                let mut h_sk = vec![0.0f32; nh * hd];
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        h_ref.as_mut_ptr() as *mut c_void,
                        d_out_ref.as_ptr(),
                        h_ref.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        h_sk.as_mut_ptr() as *mut c_void,
                        d_out_sk.as_ptr(),
                        h_sk.len() * 4,
                    )
                });
                for (i, (&r, &s)) in h_ref.iter().zip(h_sk.iter()).enumerate() {
                    assert!(
                        s.is_finite() && (r - s).abs() < 1e-4 * (1.0 + r.abs()),
                        "k8v4 splitk seq={seq_len} sk={sk} i={i}: ref={r} got={s}"
                    );
                }

                // q8 f32
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_out_ref.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_splitk_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_out_sk.as_f32_ptr(),
                        d_split_acc.as_f32_ptr(),
                        d_split_m.as_f32_ptr(),
                        d_split_l.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                        sk,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        h_ref.as_mut_ptr() as *mut c_void,
                        d_out_ref.as_ptr(),
                        h_ref.len() * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        h_sk.as_mut_ptr() as *mut c_void,
                        d_out_sk.as_ptr(),
                        h_sk.len() * 4,
                    )
                });
                for (i, (&r, &s)) in h_ref.iter().zip(h_sk.iter()).enumerate() {
                    assert!(
                        s.is_finite() && (r - s).abs() < 1e-4 * (1.0 + r.abs()),
                        "q8 splitk seq={seq_len} sk={sk} i={i}: ref={r} got={s}"
                    );
                }

                // Fused k8v4_q8_splitk_g parity
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_q8_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_pairs_ref.as_ptr(),
                        d_scales_ref.as_f32_ptr(),
                        d_bias_ref.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_k8v4_q8_splitk_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_pairs_sk.as_ptr(),
                        d_scales_sk.as_f32_ptr(),
                        d_bias_sk.as_f32_ptr(),
                        d_split_acc.as_f32_ptr(),
                        d_split_m.as_f32_ptr(),
                        d_split_l.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                        sk,
                    )
                });
                let mut sc_ref = vec![0.0f32; groups];
                let mut sc_sk = vec![0.0f32; groups];
                let mut bi_ref = vec![0.0f32; groups];
                let mut bi_sk = vec![0.0f32; groups];
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sc_ref.as_mut_ptr() as *mut c_void,
                        d_scales_ref.as_ptr(),
                        groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sc_sk.as_mut_ptr() as *mut c_void,
                        d_scales_sk.as_ptr(),
                        groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        bi_ref.as_mut_ptr() as *mut c_void,
                        d_bias_ref.as_ptr(),
                        groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        bi_sk.as_mut_ptr() as *mut c_void,
                        d_bias_sk.as_ptr(),
                        groups * 4,
                    )
                });
                for g in 0..groups {
                    assert!(
                        (sc_ref[g] - sc_sk[g]).abs() < 1e-4 * (1.0 + sc_ref[g].abs()),
                        "k8v4_q8_splitk scale seq={seq_len} sk={sk} g={g}: ref={} got={}",
                        sc_ref[g],
                        sc_sk[g]
                    );
                    assert!(
                        (bi_ref[g] - bi_sk[g]).abs() < 2e-2 * (1.0 + bi_ref[g].abs()),
                        "k8v4_q8_splitk bias seq={seq_len} sk={sk} g={g}: ref={} got={}",
                        bi_ref[g],
                        bi_sk[g]
                    );
                }
                let mut pairs_ref = vec![0i8; d_pairs_ref.bytes()];
                let mut pairs_sk = vec![0i8; d_pairs_sk.bytes()];
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pairs_ref.as_mut_ptr() as *mut c_void,
                        d_pairs_ref.as_ptr(),
                        pairs_ref.len(),
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pairs_sk.as_mut_ptr() as *mut c_void,
                        d_pairs_sk.as_ptr(),
                        pairs_sk.len(),
                    )
                });
                for i in 0..pairs_ref.len() {
                    let diff = (pairs_ref[i] as i16 - pairs_sk[i] as i16).abs();
                    assert!(
                        diff <= 1,
                        "k8v4_q8_splitk pairs seq={seq_len} sk={sk} i={i}: ref={} got={}",
                        pairs_ref[i],
                        pairs_sk[i]
                    );
                }

                // Fused q8_q8_splitk_g parity
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_q8_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_pairs_ref.as_ptr(),
                        d_scales_ref.as_f32_ptr(),
                        d_bias_ref.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                    )
                });
                chk(unsafe {
                    oktin_gqa_attention_kv_q8_q8_splitk_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq8.as_ptr() as *const i8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_pairs_sk.as_ptr(),
                        d_scales_sk.as_f32_ptr(),
                        d_bias_sk.as_f32_ptr(),
                        d_split_acc.as_f32_ptr(),
                        d_split_m.as_f32_ptr(),
                        d_split_l.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                        sk,
                    )
                });
                chk(unsafe { oktin_cuda_synchronize() });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sc_ref.as_mut_ptr() as *mut c_void,
                        d_scales_ref.as_ptr(),
                        groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        sc_sk.as_mut_ptr() as *mut c_void,
                        d_scales_sk.as_ptr(),
                        groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        bi_ref.as_mut_ptr() as *mut c_void,
                        d_bias_ref.as_ptr(),
                        groups * 4,
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        bi_sk.as_mut_ptr() as *mut c_void,
                        d_bias_sk.as_ptr(),
                        groups * 4,
                    )
                });
                for g in 0..groups {
                    assert!(
                        (sc_ref[g] - sc_sk[g]).abs() < 1e-4 * (1.0 + sc_ref[g].abs()),
                        "q8_q8_splitk scale seq={seq_len} sk={sk} g={g}: ref={} got={}",
                        sc_ref[g],
                        sc_sk[g]
                    );
                    assert!(
                        (bi_ref[g] - bi_sk[g]).abs() < 2e-2 * (1.0 + bi_ref[g].abs()),
                        "q8_q8_splitk bias seq={seq_len} sk={sk} g={g}: ref={} got={}",
                        bi_ref[g],
                        bi_sk[g]
                    );
                }
                let mut pairs_ref = vec![0i8; d_pairs_ref.bytes()];
                let mut pairs_sk = vec![0i8; d_pairs_sk.bytes()];
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pairs_ref.as_mut_ptr() as *mut c_void,
                        d_pairs_ref.as_ptr(),
                        pairs_ref.len(),
                    )
                });
                chk(unsafe {
                    oktin_cuda_memcpy_d2h(
                        pairs_sk.as_mut_ptr() as *mut c_void,
                        d_pairs_sk.as_ptr(),
                        pairs_sk.len(),
                    )
                });
                for i in 0..pairs_ref.len() {
                    let diff = (pairs_ref[i] as i16 - pairs_sk[i] as i16).abs();
                    assert!(
                        diff <= 1,
                        "q8_q8_splitk pairs seq={seq_len} sk={sk} i={i}: ref={} got={}",
                        pairs_ref[i],
                        pairs_sk[i]
                    );
                }
            }
        }

        // 2. seq_len == 0 guard: returns 0 and produces finite zeros (no NaN from g_sum == 0).
        let zero_params = [0i32, 0, 0];
        let d_zero_params = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(zero_params.as_ptr() as *const u8, 12)
        })
        .unwrap();
        chk(unsafe {
            oktin_gqa_attention_kv_k8v4_splitk_g(
                d_q.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq4.as_ptr() as *const u8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_out_sk.as_f32_ptr(),
                d_split_acc.as_f32_ptr(),
                d_split_m.as_f32_ptr(),
                d_split_l.as_f32_ptr(),
                nh as i32,
                nkv as i32,
                hd as i32,
                d_zero_params.as_ptr() as *const i32,
                scale,
                4,
            )
        });
        let mut h_zero = vec![1.0f32; nh * hd];
        chk(unsafe { oktin_cuda_synchronize() });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                h_zero.as_mut_ptr() as *mut c_void,
                d_out_sk.as_ptr(),
                h_zero.len() * 4,
            )
        });
        assert!(
            h_zero.iter().all(|&v| v == 0.0),
            "seq_len=0 must output 0.0"
        );

        // 3. split_k == 1 delegates cleanly to non-Split-K kernel with exact parity.
        {
            let p1 = [0i32, 14, 15];
            let d_p1 = DeviceBuf::upload_bytes(unsafe {
                std::slice::from_raw_parts(p1.as_ptr() as *const u8, 12)
            })
            .unwrap();
            chk(unsafe {
                oktin_gqa_attention_kv_k8v4_g(
                    d_q.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_out_ref.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_p1.as_ptr() as *const i32,
                    scale,
                )
            });
            chk(unsafe {
                oktin_gqa_attention_kv_k8v4_splitk_g(
                    d_q.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_out_sk.as_f32_ptr(),
                    d_split_acc.as_f32_ptr(),
                    d_split_m.as_f32_ptr(),
                    d_split_l.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_p1.as_ptr() as *const i32,
                    scale,
                    1,
                )
            });
            let mut h_ref1 = vec![0.0f32; nh * hd];
            let mut h_sk1 = vec![0.0f32; nh * hd];
            chk(unsafe { oktin_cuda_synchronize() });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(
                    h_ref1.as_mut_ptr() as *mut c_void,
                    d_out_ref.as_ptr(),
                    h_ref1.len() * 4,
                )
            });
            chk(unsafe {
                oktin_cuda_memcpy_d2h(
                    h_sk1.as_mut_ptr() as *mut c_void,
                    d_out_sk.as_ptr(),
                    h_sk1.len() * 4,
                )
            });
            assert_eq!(h_ref1, h_sk1, "split_k=1 must delegate with exact parity");
        }

        // 4. Invalid bounds (split_k=0/SPLITK_MAX+1, head_dim!=128, null d_k_scales/d_v_scales).
        for &bad_sk in &[0i32, (SPLITK_MAX + 1) as i32] {
            assert_ne!(
                unsafe {
                    oktin_gqa_attention_kv_k8v4_splitk_g(
                        d_q.as_f32_ptr(),
                        d_kq.as_ptr() as *const i8,
                        d_vq4.as_ptr() as *const u8,
                        d_ks.as_f32_ptr(),
                        d_vs.as_f32_ptr(),
                        d_out_sk.as_f32_ptr(),
                        d_split_acc.as_f32_ptr(),
                        d_split_m.as_f32_ptr(),
                        d_split_l.as_f32_ptr(),
                        nh as i32,
                        nkv as i32,
                        hd as i32,
                        d_zero_params.as_ptr() as *const i32,
                        scale,
                        bad_sk,
                    )
                },
                0
            );
        }
        assert_ne!(
            unsafe {
                oktin_gqa_attention_kv_q8_splitk_g(
                    d_q.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    d_vs.as_f32_ptr(),
                    d_out_sk.as_f32_ptr(),
                    d_split_acc.as_f32_ptr(),
                    d_split_m.as_f32_ptr(),
                    d_split_l.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    64,
                    d_zero_params.as_ptr() as *const i32,
                    scale,
                    4,
                )
            },
            0
        );
        assert_ne!(
            unsafe {
                oktin_gqa_attention_kv_k8v4_q8_splitk_g(
                    d_q.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq4.as_ptr() as *const u8,
                    std::ptr::null(),
                    d_vs.as_f32_ptr(),
                    d_pairs_sk.as_ptr(),
                    d_scales_sk.as_f32_ptr(),
                    d_bias_sk.as_f32_ptr(),
                    d_split_acc.as_f32_ptr(),
                    d_split_m.as_f32_ptr(),
                    d_split_l.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_zero_params.as_ptr() as *const i32,
                    scale,
                    4,
                )
            },
            0
        );
        assert_ne!(
            unsafe {
                oktin_gqa_attention_kv_q8_q8_splitk_g(
                    d_q.as_f32_ptr(),
                    d_kq.as_ptr() as *const i8,
                    d_vq8.as_ptr() as *const i8,
                    d_ks.as_f32_ptr(),
                    std::ptr::null(),
                    d_pairs_sk.as_ptr(),
                    d_scales_sk.as_f32_ptr(),
                    d_bias_sk.as_f32_ptr(),
                    d_split_acc.as_f32_ptr(),
                    d_split_m.as_f32_ptr(),
                    d_split_l.as_f32_ptr(),
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    d_zero_params.as_ptr() as *const i32,
                    scale,
                    4,
                )
            },
            0
        );
    }

    #[test]
    fn test_q8_long_ctx_20352_outlier_prefill_and_splitk_parity() {
        let chk = |rc: i32| assert_eq!(rc, 0, "CUDA error code {rc}");

        // Qwen3-1.7B shape at 20,352-token truncated context (`79 * 256 + 128`) + decode at pos 20,352.
        let nh = 16usize;
        let nkv = 8usize;
        let hd = 128usize;
        let max_seq = 20480usize;
        let prefill_seq = 20352usize;
        let prefill_chunk = 128usize;
        let prefill_start = prefill_seq - prefill_chunk; // 20224 = 79 * 256
        let decode_seq = prefill_seq + 1; // 20353
        let needle_pos = 14321usize;
        let split_k = 8i32;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // Build post-RoPE outlier distribution: 10x-30x spikes on every 16th channel,
        // dominant attention sink at pos=0, and sparse high-score needle at pos=14321.
        let mut h_kq = vec![0i8; max_seq * nkv * hd];
        let mut h_vq8 = vec![0i8; max_seq * nkv * hd];
        let mut h_ks = vec![0.02f32; max_seq * nkv];
        let mut h_vs = vec![0.02f32; max_seq * nkv];

        for t in 0..decode_seq {
            for kv_h in 0..nkv {
                let s_idx = t * nkv + kv_h;
                let base = (t * nkv + kv_h) * hd;
                if t == 0 {
                    h_ks[s_idx] = 0.25;
                    h_vs[s_idx] = 0.12;
                } else if t == needle_pos {
                    h_ks[s_idx] = 0.30;
                    h_vs[s_idx] = 0.18;
                } else {
                    h_ks[s_idx] = 0.012 + ((t + kv_h * 7) % 11) as f32 * 0.002;
                    h_vs[s_idx] = 0.015 + ((t * 3 + kv_h) % 9) as f32 * 0.002;
                }
                for d in 0..hd {
                    let is_outlier = (d & 15) == 0;
                    let k_val: i32 = if t == 0 {
                        if is_outlier {
                            115
                        } else {
                            ((d as i32 * 7 + kv_h as i32 * 13) % 41) - 20
                        }
                    } else if t == needle_pos {
                        if is_outlier {
                            125
                        } else {
                            (((d + kv_h) as i32 * 11) % 61) - 30
                        }
                    } else if is_outlier {
                        (((t * 17 + d * 3 + kv_h * 5) % 199) as i32) - 99
                    } else {
                        (((t * 31 + d * 13 + kv_h * 7) % 81) as i32) - 40
                    };
                    let v_val: i32 = if t == needle_pos {
                        if (d & 1) == 0 { 110 } else { -95 }
                    } else if t == 0 {
                        if (d & 3) == 0 { -80 } else { 40 }
                    } else {
                        (((t * 29 + d * 19 + kv_h * 11) % 121) as i32) - 60
                    };
                    h_kq[base + d] = k_val.clamp(-127, 127) as i8;
                    h_vq8[base + d] = v_val.clamp(-127, 127) as i8;
                }
            }
        }

        let mut h_q_batch = vec![0.0f32; prefill_chunk * nh * hd];
        for m in 0..prefill_chunk {
            for h in 0..nh {
                let base = (m * nh + h) * hd;
                for d in 0..hd {
                    let is_outlier = (d & 15) == 0;
                    let mag = if is_outlier { 1.8 } else { 0.25 };
                    h_q_batch[base + d] = (((m * 13 + h * 7 + d * 3) as f32) * 0.17).sin() * mag
                        + if is_outlier { 1.2 } else { 0.0 };
                }
            }
        }
        let h_q_last = &h_q_batch[(prefill_chunk - 1) * nh * hd..prefill_chunk * nh * hd];

        let d_q_batch = DeviceBuf::upload_bytes(f32_bytes(&h_q_batch)).unwrap();
        let d_q_last = DeviceBuf::upload_bytes(f32_bytes(h_q_last)).unwrap();
        let d_kq = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(h_kq.as_ptr() as *const u8, h_kq.len())
        })
        .unwrap();
        let d_vq8 = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(h_vq8.as_ptr() as *const u8, h_vq8.len())
        })
        .unwrap();
        let d_ks = DeviceBuf::upload_bytes(f32_bytes(&h_ks)).unwrap();
        let d_vs = DeviceBuf::upload_bytes(f32_bytes(&h_vs)).unwrap();

        let d_out_prefill = DeviceBuf::alloc(prefill_chunk * nh * hd * 4).unwrap();
        let d_out_ref = DeviceBuf::alloc(nh * hd * 4).unwrap();
        let d_out_sk = DeviceBuf::alloc(nh * hd * 4).unwrap();
        let d_split_acc = DeviceBuf::alloc(nh * (split_k as usize) * hd * 4).unwrap();
        let d_split_m = DeviceBuf::alloc(nh * (split_k as usize) * 4).unwrap();
        let d_split_l = DeviceBuf::alloc(nh * (split_k as usize) * 4).unwrap();

        let groups = (nh * hd) / 64;
        let d_pairs_ref = DeviceBuf::alloc(groups * 8 * 8).unwrap();
        let d_scales_ref = DeviceBuf::alloc(groups * 4).unwrap();
        let d_bias_ref = DeviceBuf::alloc(groups * 4).unwrap();
        let d_pairs_sk = DeviceBuf::alloc(groups * 8 * 8).unwrap();
        let d_scales_sk = DeviceBuf::alloc(groups * 4).unwrap();
        let d_bias_sk = DeviceBuf::alloc(groups * 4).unwrap();

        let cpu_attn_f64 = |q_vec: &[f32], seq_len: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; nh * hd];
            let kv_group = nh / nkv;
            for h in 0..nh {
                let kv_h = h / kv_group;
                let mut scores = vec![0.0f64; seq_len];
                let mut max_s = f64::NEG_INFINITY;
                for t in 0..seq_len {
                    let ks = h_ks[t * nkv + kv_h] as f64;
                    let k_base = (t * nkv + kv_h) * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += (q_vec[h * hd + d] as f64) * (h_kq[k_base + d] as f64);
                    }
                    let s = dot * ks * (scale as f64);
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_w = 0.0f64;
                let mut acc = [0.0f64; 128];
                for t in 0..seq_len {
                    let w = (scores[t] - max_s).exp();
                    sum_w += w;
                    let wv = w * (h_vs[t * nkv + kv_h] as f64);
                    let v_base = (t * nkv + kv_h) * hd;
                    for d in 0..hd {
                        acc[d] += wv * (h_vq8[v_base + d] as f64);
                    }
                }
                for d in 0..hd {
                    out[h * hd + d] = (acc[d] / sum_w) as f32;
                }
            }
            out
        };

        // 1. Final 128-token prefill chunk (`start_pos = 20224`, last row `seq_len = 20352`)
        chk(unsafe {
            oktin_gqa_attention_kv_q8_batch(
                d_q_batch.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq8.as_ptr() as *const i8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_out_prefill.as_f32_ptr(),
                prefill_chunk as i32,
                prefill_start as i32,
                nh as i32,
                nkv as i32,
                hd as i32,
                scale,
            )
        });
        let prefill_params = [0i32, (prefill_seq - 1) as i32, prefill_seq as i32];
        let d_prefill_params = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(prefill_params.as_ptr() as *const u8, 12)
        })
        .unwrap();
        chk(unsafe {
            oktin_gqa_attention_kv_q8_g(
                d_q_last.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq8.as_ptr() as *const i8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_out_ref.as_f32_ptr(),
                nh as i32,
                nkv as i32,
                hd as i32,
                d_prefill_params.as_ptr() as *const i32,
                scale,
            )
        });
        chk(unsafe { oktin_cuda_synchronize() });

        let mut h_prefill_all = vec![0.0f32; prefill_chunk * nh * hd];
        let mut h_ref_20352 = vec![0.0f32; nh * hd];
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                h_prefill_all.as_mut_ptr() as *mut c_void,
                d_out_prefill.as_ptr(),
                h_prefill_all.len() * 4,
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                h_ref_20352.as_mut_ptr() as *mut c_void,
                d_out_ref.as_ptr(),
                h_ref_20352.len() * 4,
            )
        });
        let h_prefill_last = &h_prefill_all[(prefill_chunk - 1) * nh * hd..prefill_chunk * nh * hd];
        let cpu_20352 = cpu_attn_f64(h_q_last, prefill_seq);

        let mut max_prefill_vs_gpu = 0.0f32;
        let mut max_prefill_vs_cpu = 0.0f32;
        for i in 0..nh * hd {
            max_prefill_vs_gpu = max_prefill_vs_gpu.max((h_prefill_last[i] - h_ref_20352[i]).abs());
            max_prefill_vs_cpu = max_prefill_vs_cpu.max((h_prefill_last[i] - cpu_20352[i]).abs());
        }
        assert!(
            max_prefill_vs_gpu <= 1e-3,
            "q8_batch prefill vs q8_g max_abs_diff={max_prefill_vs_gpu} (> 1e-3)"
        );
        assert!(
            max_prefill_vs_cpu <= 5e-3,
            "q8_batch prefill vs CPU f64 max_abs_diff={max_prefill_vs_cpu} (> 5e-3)"
        );

        // 2. Decode at pos=20352 (seq_len=20353, split_k=8): f32 Split-K & fused Q8 Split-K
        let decode_params = [0i32, (decode_seq - 1) as i32, decode_seq as i32];
        let d_decode_params = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(decode_params.as_ptr() as *const u8, 12)
        })
        .unwrap();
        chk(unsafe {
            oktin_gqa_attention_kv_q8_g(
                d_q_last.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq8.as_ptr() as *const i8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_out_ref.as_f32_ptr(),
                nh as i32,
                nkv as i32,
                hd as i32,
                d_decode_params.as_ptr() as *const i32,
                scale,
            )
        });
        chk(unsafe {
            oktin_gqa_attention_kv_q8_splitk_g(
                d_q_last.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq8.as_ptr() as *const i8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_out_sk.as_f32_ptr(),
                d_split_acc.as_f32_ptr(),
                d_split_m.as_f32_ptr(),
                d_split_l.as_f32_ptr(),
                nh as i32,
                nkv as i32,
                hd as i32,
                d_decode_params.as_ptr() as *const i32,
                scale,
                split_k,
            )
        });
        chk(unsafe {
            oktin_gqa_attention_kv_q8_q8_g(
                d_q_last.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq8.as_ptr() as *const i8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_pairs_ref.as_ptr(),
                d_scales_ref.as_f32_ptr(),
                d_bias_ref.as_f32_ptr(),
                nh as i32,
                nkv as i32,
                hd as i32,
                d_decode_params.as_ptr() as *const i32,
                scale,
            )
        });
        chk(unsafe {
            oktin_gqa_attention_kv_q8_q8_splitk_g(
                d_q_last.as_f32_ptr(),
                d_kq.as_ptr() as *const i8,
                d_vq8.as_ptr() as *const i8,
                d_ks.as_f32_ptr(),
                d_vs.as_f32_ptr(),
                d_pairs_sk.as_ptr(),
                d_scales_sk.as_f32_ptr(),
                d_bias_sk.as_f32_ptr(),
                d_split_acc.as_f32_ptr(),
                d_split_m.as_f32_ptr(),
                d_split_l.as_f32_ptr(),
                nh as i32,
                nkv as i32,
                hd as i32,
                d_decode_params.as_ptr() as *const i32,
                scale,
                split_k,
            )
        });
        chk(unsafe { oktin_cuda_synchronize() });

        let mut h_ref_20353 = vec![0.0f32; nh * hd];
        let mut h_sk_20353 = vec![0.0f32; nh * hd];
        let mut sc_ref = vec![0.0f32; groups];
        let mut sc_sk = vec![0.0f32; groups];
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                h_ref_20353.as_mut_ptr() as *mut c_void,
                d_out_ref.as_ptr(),
                h_ref_20353.len() * 4,
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                h_sk_20353.as_mut_ptr() as *mut c_void,
                d_out_sk.as_ptr(),
                h_sk_20353.len() * 4,
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                sc_ref.as_mut_ptr() as *mut c_void,
                d_scales_ref.as_ptr(),
                groups * 4,
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                sc_sk.as_mut_ptr() as *mut c_void,
                d_scales_sk.as_ptr(),
                groups * 4,
            )
        });

        let cpu_20353 = cpu_attn_f64(h_q_last, decode_seq);
        let mut max_sk_vs_gpu = 0.0f32;
        let mut max_sk_vs_cpu = 0.0f32;
        for i in 0..nh * hd {
            max_sk_vs_gpu = max_sk_vs_gpu.max((h_sk_20353[i] - h_ref_20353[i]).abs());
            max_sk_vs_cpu = max_sk_vs_cpu.max((h_sk_20353[i] - cpu_20353[i]).abs());
        }
        assert!(
            max_sk_vs_gpu <= 1e-3,
            "q8_splitk_g vs q8_g at seq=20353 max_abs_diff={max_sk_vs_gpu} (> 1e-3)"
        );
        assert!(
            max_sk_vs_cpu <= 5e-3,
            "q8_splitk_g vs CPU f64 at seq=20353 max_abs_diff={max_sk_vs_cpu} (> 5e-3)"
        );
        let mut bi_ref = vec![0.0f32; groups];
        let mut bi_sk = vec![0.0f32; groups];
        let mut pairs_ref = vec![0i8; d_pairs_ref.bytes()];
        let mut pairs_sk = vec![0i8; d_pairs_sk.bytes()];
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                bi_ref.as_mut_ptr() as *mut c_void,
                d_bias_ref.as_ptr(),
                groups * 4,
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                bi_sk.as_mut_ptr() as *mut c_void,
                d_bias_sk.as_ptr(),
                groups * 4,
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                pairs_ref.as_mut_ptr() as *mut c_void,
                d_pairs_ref.as_ptr(),
                pairs_ref.len(),
            )
        });
        chk(unsafe {
            oktin_cuda_memcpy_d2h(
                pairs_sk.as_mut_ptr() as *mut c_void,
                d_pairs_sk.as_ptr(),
                pairs_sk.len(),
            )
        });

        let max_sc_diff = sc_ref
            .iter()
            .zip(sc_sk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_sc_diff <= 1e-3,
            "q8_q8_splitk_g vs q8_q8_g scale max_abs_diff={max_sc_diff} (> 1e-3)"
        );
        for g in 0..groups {
            assert!(
                (bi_ref[g] - bi_sk[g]).abs() <= 2e-2 * (1.0 + bi_ref[g].abs()),
                "q8_q8_splitk_g vs q8_q8_g bias g={g}: ref={} got={}",
                bi_ref[g],
                bi_sk[g]
            );
        }
        for i in 0..pairs_ref.len() {
            let diff = (pairs_ref[i] as i16 - pairs_sk[i] as i16).abs();
            assert!(
                diff <= 1,
                "q8_q8_splitk_g vs q8_q8_g pairs i={i}: ref={} got={}",
                pairs_ref[i],
                pairs_sk[i]
            );
        }

        // 3. Non-blocking stream argmax readback contract (8 alternating-index iterations)
        struct TestStreamGuard(*mut c_void);
        impl Drop for TestStreamGuard {
            fn drop(&mut self) {
                unsafe {
                    oktin_cuda_set_active_stream(std::ptr::null_mut());
                    if !self.0.is_null() {
                        let _ = oktin_cuda_stream_sync(self.0);
                        let _ = oktin_cuda_stream_destroy(self.0);
                    }
                }
            }
        }
        let mut raw_stream: *mut c_void = std::ptr::null_mut();
        chk(unsafe { oktin_cuda_stream_create_detached(&mut raw_stream) });
        let stream_guard = TestStreamGuard(raw_stream);
        unsafe {
            oktin_cuda_set_active_stream(stream_guard.0);
        }

        let vocab = 151936usize;
        let d_logits = DeviceBuf::alloc(vocab * 4).unwrap();
        let d_tmp_vals = DeviceBuf::alloc(1024 * 4).unwrap();
        let d_tmp_idxs = DeviceBuf::alloc(1024 * 4).unwrap();
        let d_tok_out = DeviceBuf::alloc(4).unwrap();
        let targets: [u32; 8] = [17, 151900, 42, 99123, 0, 120456, 7777, 151935];
        let mut h_logits = vec![-1.0f32; vocab];
        let mut prev_idx: Option<usize> = None;

        for (step, &expected) in targets.iter().enumerate() {
            if let Some(p) = prev_idx {
                h_logits[p] = -1.0;
            }
            h_logits[expected as usize] = 12.5 + (step as f32) * 0.25;
            prev_idx = Some(expected as usize);

            let poison: u32 = u32::MAX - (step as u32);
            chk(unsafe {
                oktin_cuda_memcpy_h2d_async(
                    d_tok_out.as_ptr(),
                    &poison as *const u32 as *const c_void,
                    4,
                    stream_guard.0,
                )
            });
            chk(unsafe {
                oktin_cuda_memcpy_h2d_async(
                    d_logits.as_ptr(),
                    h_logits.as_ptr() as *const c_void,
                    vocab * 4,
                    stream_guard.0,
                )
            });
            chk(unsafe {
                oktin_argmax_fast(
                    d_logits.as_f32_ptr(),
                    vocab as i32,
                    d_tmp_vals.as_f32_ptr(),
                    d_tmp_idxs.as_ptr() as *mut u32,
                    d_tok_out.as_ptr() as *mut u32,
                )
            });
            let mut got_tok: u32 = 0;
            chk(unsafe {
                oktin_cuda_memcpy_d2h_async(
                    &mut got_tok as *mut u32 as *mut c_void,
                    d_tok_out.as_ptr(),
                    4,
                    stream_guard.0,
                )
            });
            chk(unsafe { oktin_cuda_stream_sync(stream_guard.0) });
            assert_eq!(
                got_tok, expected,
                "non-blocking stream argmax mismatch on iter {step}: got {got_tok}, expected {expected}"
            );
        }
    }
}

#[cfg(test)]
mod splitk_policy_tests {
    use super::*;

    #[test]
    fn test_choose_split_k_raw_policy() {
        // A100 (108 SMs), Qwen3-14B (40 heads, hd=128): ceil(432/40)=11 -> next_pow2=16
        assert_eq!(choose_split_k_raw(108, 40, 128, 20480, true), 16);
        // Unsupported flag excluded
        assert_eq!(choose_split_k_raw(108, 40, 128, 20480, false), 1);
        // Tesla T4 (40 SMs), Qwen3-14B (40 heads): ceil(160/40)=4
        assert_eq!(choose_split_k_raw(40, 40, 128, 20480, true), 4);
        // Small head count clamps to SPLITK_MAX (16)
        assert_eq!(choose_split_k_raw(108, 8, 128, 4096, true), SPLITK_MAX);
        // Already saturated (num_heads >= 4 * sm_count) -> 1
        assert_eq!(choose_split_k_raw(16, 64, 128, 4096, true), 1);
        // Guards: head_dim != 128, max_seq < SPLITK_MIN_SEQ, zero heads/SMs
        assert_eq!(choose_split_k_raw(108, 40, 64, 4096, true), 1);
        assert_eq!(choose_split_k_raw(108, 40, 128, 255, true), 1);
        assert_eq!(choose_split_k_raw(108, 40, 128, 1023, true), 16);
        assert_eq!(choose_split_k_raw(40, 40, 128, 511, true), 1);
        assert_eq!(choose_split_k_raw(40, 40, 128, 512, true), 4);
        assert_eq!(choose_split_k_raw(108, 0, 128, 4096, true), 1);
        assert_eq!(choose_split_k_raw(0, 40, 128, 4096, true), 1);
    }

    #[test]
    fn test_choose_split_k_raw_gqa_policy() {
        // A100 (108 SMs), Qwen3-14B (40 heads, 8 kv_heads): ceil(432/8)=54 -> next_pow2=64
        assert_eq!(choose_split_k_raw_gqa(108, 40, 8, 128, 20480, true), 64);
        // L4 (58 SMs), Qwen3-8B (32 heads, 8 kv_heads): ceil(232/8)=29 -> next_pow2=32
        assert_eq!(choose_split_k_raw_gqa(58, 32, 8, 128, 20480, true), 32);
        // T4 (40 SMs), Qwen3-4B (32 heads, 8 kv_heads): ceil(160/8)=20 -> next_pow2=32
        assert_eq!(choose_split_k_raw_gqa(40, 32, 8, 128, 20480, true), 32);
        // Non-GQA / high-GQA falls back to num_heads
        assert_eq!(choose_split_k_raw_gqa(108, 40, 40, 128, 20480, true), 16);
        assert_eq!(choose_split_k_raw_gqa(108, 40, 0, 128, 20480, true), 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_kv_mode_supports_splitk_variants() {
        use oktin_protocol::KvMode;
        assert!(kv_mode_supports_splitk(KvMode::K8V4));
        assert!(kv_mode_supports_splitk(KvMode::Q8));
        assert!(kv_mode_supports_splitk(KvMode::Turbo));
        assert!(kv_mode_supports_splitk(KvMode::Affine4));
        assert!(kv_mode_supports_splitk(KvMode::Affine8));
        assert!(kv_mode_supports_splitk(KvMode::Bf16));
    }
}

/// Keep the final uncached image chunk on the large tensor-core path.
/// A short cached suffix still uses the normal small-batch dispatch.
#[cfg(any(feature = "cuda", test))]
fn visual_batch_len(left: usize, cap: usize) -> usize {
    if left <= cap || cap < 256 {
        return left.min(cap);
    }
    (left - 128).min(cap) / 64 * 64
}

#[cfg(test)]
mod visual_batch_tests {
    #[test]
    fn large_image_batches_avoid_a_tiny_final_gemm() {
        for cap in [256, 512, 768, 1024, 1152] {
            for length in 1024..=2420 {
                let mut left = length;
                while left > 0 {
                    let n = super::visual_batch_len(left, cap);
                    assert!((128..=cap).contains(&n));
                    if n != left {
                        assert_eq!(n % 64, 0)
                    }
                    left -= n;
                }
            }
        }
        assert_eq!(super::visual_batch_len(23, 512), 23);
        assert_eq!(super::visual_batch_len(4, 8), 4);
    }
}

#[test]
fn graph_key_separates_grids_positions_and_shape() {
    let key = VisualGraphKey::new(0, 1152, 4, 39, 52, 101);
    assert_ne!(key, VisualGraphKey::new(0, 1152, 4, 52, 39, 101));
    assert_ne!(key, VisualGraphKey::new(1152, 1152, 4, 39, 52, 101));
    assert_ne!(key, VisualGraphKey::new(0, 1100, 4, 39, 52, 101));
    assert_ne!(key, VisualGraphKey::new(0, 1152, 4, 39, 52, 202));
    assert_ne!(key, VisualGraphKey::new(0, 1152, 5, 39, 52, 101));
}
