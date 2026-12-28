//! Resident CUDA inference engine split into focused submodules.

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
                oktin_cuda_set_active_stream(std::ptr::null_mut());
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
            eprintln!(
                "oktin-cuda: KvMode::{kv_quant} currently aliases symmetric {} CUDA kernels (no affine zero-point buffer)",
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
            pipeline_bridge: None,
            cached_tokens: Vec::new(),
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
