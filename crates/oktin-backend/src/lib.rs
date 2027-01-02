//! Canonical 18-op kernel parity contract, Parity Oracle, and shared math for Oktin.
//!
//! All execution backends (`cpu`, `cuda`, `vulkan`, `metal`, `rocm`) implement
//! [`ComputeBackend`] so the scheduler and engine remain 100% backend-agnostic.

pub mod host_kv;
pub mod math;
mod snapshot;
pub use snapshot::{KvTransfer, PrefixSnapshots, SnapshotConfig};
mod paged;
pub mod parity;
pub use paged::{PagedBackend, PagedBatch};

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
    /// Optional access to complete prefix state. Unsupported layouts must decline.
    fn kv_transfer(&mut self) -> Option<&mut dyn KvTransfer> {
        None
    }

    /// Restore any history needed for penalties after importing contiguous KV.
    /// Stateless logit producers do not need a token history.
    fn restore_prefix_tokens(&mut self, _tokens: &[u32]) -> Result<(), String> {
        Ok(())
    }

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

    /// Returns which model capabilities this backend advertises (default: text generation).
    fn supported_capabilities(&self) -> Vec<oktin_protocol::ModelCapability> {
        vec![oktin_protocol::ModelCapability::TextGeneration]
    }

    /// Optional final-layer hidden-state extraction without `lm_head` projection.
    /// Returns `(hidden_flat, seq_len, hidden_dim)`.
    fn forward_hidden(
        &mut self,
        _tokens: &[u32],
        _causal: bool,
    ) -> Result<(Vec<f32>, usize, usize), EngineError> {
        Err(EngineError::new(
            "unsupported_capability",
            "hidden-state extraction is not implemented for this backend",
        ))
    }

    /// Optional dense vector embedding using `forward_hidden` + canonical pooling/normalization.
    fn embed(
        &mut self,
        tokens: &[u32],
        pooling: oktin_protocol::PoolingMode,
        normalize: bool,
    ) -> Result<Vec<f32>, EngineError> {
        let (hidden, seq_len, hidden_dim) = self.forward_hidden(tokens, true)?;
        Ok(math::pool_hidden_states(
            &hidden, seq_len, hidden_dim, pooling, normalize,
        ))
    }

    /// Optional sequence scoring / classification logits.
    fn score_sequence(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        Err(EngineError::new(
            "unsupported_capability",
            "sequence scoring is not implemented for this backend",
        ))
    }

    /// Optional batched FP32 GEMM (`out[m, n] = sum_k a[m, k] * b[n, k]`) with a deterministic
    /// CPU fallback so backends without a native batched GEMM remain 100% functional.
    ///
    /// Layout:
    /// - `a`: row-major `[m, k]`
    /// - `b`: row-major `[n, k]` (matches Oktin weight layout `[out_dim, in_dim]`)
    /// - `out`: row-major `[m, n]`
    fn batched_gemm_f32(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let a_need = m
            .checked_mul(k)
            .ok_or_else(|| "batched_gemm_f32: m * k overflow".to_string())?;
        let b_need = n
            .checked_mul(k)
            .ok_or_else(|| "batched_gemm_f32: n * k overflow".to_string())?;
        let out_need = m
            .checked_mul(n)
            .ok_or_else(|| "batched_gemm_f32: m * n overflow".to_string())?;
        if a.len() < a_need || b.len() < b_need || out.len() < out_need {
            return Err("batched_gemm_f32: buffer too small for requested shape".to_string());
        }
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            let out_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b_row = &b[col * k..(col + 1) * k];
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += a_row[i] * b_row[i];
                }
                out_row[col] = acc;
            }
        }
        Ok(())
    }
}

/// Host-side CPU overflow layer runner for hybrid GPU+CPU execution without coupling GPU
/// backend crates to `oktin-core`.
pub trait HybridCpuOverflow: Send + Sync {
    fn layer_count(&self) -> usize;
    fn forward_layers(&mut self, hidden: &mut [f32], pos: usize);
    fn clear_kv(&mut self);
    fn truncate_kv(&mut self, new_len: usize, kv_dim: usize);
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

    #[test]
    fn test_batched_gemm_f32_default_fallback() {
        let backend = DummyBackend;
        // M=2, N=3, K=4
        let a = vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5];
        let b = vec![
            1.0f32, 0.0, 1.0, 0.0, // row 0
            0.0, 2.0, 0.0, 2.0, // row 1
            1.0, 1.0, 1.0, 1.0, // row 2
        ];
        let mut out = vec![0.0f32; 6];
        backend.batched_gemm_f32(2, 3, 4, &a, &b, &mut out).unwrap();
        let expected = [4.0f32, 12.0, 10.0, 1.0, 0.0, 1.0];
        for (i, (&got, &exp)) in out.iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-6, "idx {i}: got {got}, exp {exp}");
        }
        assert!(
            backend
                .batched_gemm_f32(2, 3, 4, &a[..4], &b, &mut out)
                .is_err()
        );
    }
}
