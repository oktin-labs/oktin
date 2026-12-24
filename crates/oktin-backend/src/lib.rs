//! Unified execution backend trait for Oktin.
//!
//! All execution backends (`cpu`, `cuda`, `vulkan`, `metal`, `rocm`) implement
//! [`ComputeBackend`] so the scheduler and engine remain 100% backend-agnostic.

pub mod math;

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
    }
}
