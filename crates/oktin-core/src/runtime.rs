//! Embeddable pure-Rust runtime trait seam (`oktin-runtime` API surface) for linking Oktin
//! in-process inside desktop apps, CLIs, and Rust agent harnesses with zero HTTP overhead.

use oktin_hw::governor::{GovernorMode, TrimLevel};
use oktin_quant::quant_ladder::QuantTier;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Typed streaming delta separating normal output, reasoning, and tool-call JSON fragments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Text(String),
    Reasoning(String),
    ToolCallFragment(String),
}

/// Cooperative cancellation handle shared between caller and generation loop.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Model load specification for in-process callers.
#[derive(Debug, Clone)]
pub struct LoadSpec {
    pub path: PathBuf,
    pub quant: QuantTier,
    pub mode: GovernorMode,
    pub ctx_len: usize,
}

/// Recommended tuning plan returned by `oktin tune`.
#[derive(Debug, Clone)]
pub struct TunePlan {
    pub bulk_tier: QuantTier,
    pub kv_quant: &'static str,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub estimated_mem_mb: u64,
}

/// Result of a runtime memory trim request.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrimReport {
    pub level: TrimLevel,
    pub reclaimed_bytes: usize,
}

/// Trait implemented by in-process Oktin runtimes.
pub trait OktinRuntime: Send + Sync {
    type Error;

    fn set_mode(&self, mode: GovernorMode) -> Result<(), Self::Error>;
    fn trim(&self, level: TrimLevel) -> Result<TrimReport, Self::Error>;
    fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        cancel: CancelToken,
        on_delta: &mut dyn FnMut(StreamDelta) -> bool,
    ) -> Result<usize, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cancel_token_and_delta_types() {
        let tok = CancelToken::new();
        assert!(!tok.is_cancelled());
        tok.cancel();
        assert!(tok.is_cancelled());
        assert_eq!(
            StreamDelta::Reasoning("step".into()),
            StreamDelta::Reasoning("step".into())
        );
    }
}
