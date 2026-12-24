//! Canonical 18-op kernel parity contract, Parity Oracle, and shared math for Oktin.
//!
//! All execution backends (`cpu`, `cuda`, `vulkan`, `metal`, `rocm`) implement
//! [`ComputeBackend`] so the scheduler and engine remain 100% backend-agnostic.

pub mod math;
pub mod parity;

use oktin_protocol::EngineError;

/// Configuration passed when loading a model onto a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendLoadConfig {
    pub max_seq: usize,
    pub kv_quant: String,
    pub gpu_layer_limit: Option<usize>,
    pub deterministic: bool,
}

impl Default for BackendLoadConfig {
    fn default() -> Self {
        Self {
            max_seq: 2048,
            kv_quant: "auto".to_string(),
            gpu_layer_limit: None,
            deterministic: false,
        }
    }
}

/// The 18 canonical operators required across all backends for parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalOp {
    EmbedLookup,
    RmsNorm,
    ResidualAddRmsNorm,
    QuantizeActQ8,
    GemvQuant,
    GemmPrefill,
    QkvProjFused,
    SwiGluFused,
    RopeApply,
    KvAppend,
    AttentionDecode,
    AttentionPrefill,
    MlaAbsorbKv,
    MoeRouteGather,
    LogitsProj,
    RepPenalty,
    ArgmaxSample,
    DeviceSyncAndMem,
}

impl CanonicalOp {
    pub const ALL: [CanonicalOp; 18] = [
        Self::EmbedLookup,
        Self::RmsNorm,
        Self::ResidualAddRmsNorm,
        Self::QuantizeActQ8,
        Self::GemvQuant,
        Self::GemmPrefill,
        Self::QkvProjFused,
        Self::SwiGluFused,
        Self::RopeApply,
        Self::KvAppend,
        Self::AttentionDecode,
        Self::AttentionPrefill,
        Self::MlaAbsorbKv,
        Self::MoeRouteGather,
        Self::LogitsProj,
        Self::RepPenalty,
        Self::ArgmaxSample,
        Self::DeviceSyncAndMem,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EmbedLookup => "embed_lookup",
            Self::RmsNorm => "rmsnorm",
            Self::ResidualAddRmsNorm => "residual_add_rmsnorm",
            Self::QuantizeActQ8 => "quantize_act_q8",
            Self::GemvQuant => "gemv_quant",
            Self::GemmPrefill => "gemm_prefill",
            Self::QkvProjFused => "qkv_proj_fused",
            Self::SwiGluFused => "swiglu_fused",
            Self::RopeApply => "rope_apply",
            Self::KvAppend => "kv_append",
            Self::AttentionDecode => "attention_decode",
            Self::AttentionPrefill => "attention_prefill",
            Self::MlaAbsorbKv => "mla_absorb_kv",
            Self::MoeRouteGather => "moe_route_gather",
            Self::LogitsProj => "logits_proj",
            Self::RepPenalty => "rep_penalty",
            Self::ArgmaxSample => "argmax_sample",
            Self::DeviceSyncAndMem => "device_sync_and_mem",
        }
    }
}

/// Live telemetry snapshot reported by a backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackendStats {
    pub active_kv_bytes: u64,
    pub weights_bytes: u64,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
}

/// Common contract implemented by all Oktin execution backends.
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend identifier (e.g. `"cpu"`, `"cuda"`, `"vulkan"`, `"metal"`, `"rocm"`).
    fn backend_name(&self) -> &'static str;

    /// Runs prefill over a slice of prompt token IDs and returns the next-token logits.
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError>;

    /// Runs a single autoregressive decode step from the previous token ID and KV position.
    fn decode_step(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, EngineError>;

    /// Allocates or ensures KV capacity for `seq_len` tokens, returning bytes allocated.
    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, EngineError>;

    /// Trims/evicts reclaimable scratch or KV memory under pressure, returning bytes freed.
    fn trim(&mut self) -> usize;

    /// Returns current backend memory & layer placement statistics.
    fn stats(&self) -> BackendStats;

    /// Returns which canonical ops are supported (default: all 18 via native or safe fallback rung).
    fn supported_ops(&self) -> &'static [CanonicalOp] {
        &CanonicalOp::ALL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyBackend;

    impl ComputeBackend for DummyBackend {
        fn backend_name(&self) -> &'static str {
            "dummy"
        }
        fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
            Ok(vec![0.0; 4])
        }
        fn decode_step(&mut self, _token_id: u32, _pos: usize) -> Result<Vec<f32>, EngineError> {
            Ok(vec![0.0; 4])
        }
        fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, EngineError> {
            Ok(seq_len * 64)
        }
        fn trim(&mut self) -> usize {
            0
        }
        fn stats(&self) -> BackendStats {
            BackendStats {
                active_kv_bytes: 1024,
                weights_bytes: 4096,
                gpu_layers: 0,
                cpu_layers: 1,
            }
        }
    }

    #[test]
    fn test_compute_backend_trait_object_safe() {
        let mut backend: Box<dyn ComputeBackend> = Box::new(DummyBackend);
        assert_eq!(backend.backend_name(), "dummy");
        assert_eq!(backend.kv_alloc(8).unwrap(), 512);
        assert_eq!(backend.prefill(&[1, 2]).unwrap().len(), 4);
        assert_eq!(backend.decode_step(2, 2).unwrap().len(), 4);
        assert_eq!(backend.trim(), 0);
        assert_eq!(backend.stats().cpu_layers, 1);
        assert_eq!(backend.supported_ops().len(), 18);
    }
}
