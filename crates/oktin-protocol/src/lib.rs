//! Pure stateless protocol DTOs, run receipts, and error types for Oktin.
//! Zero dependencies on UI, daemon, or execution backends.

use std::fmt;

/// Request payload for a stateless inference call.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    pub id: String,
    pub model: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub deterministic: bool,
    pub session_prefix_hint: Option<String>,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            id: String::new(),
            model: String::new(),
            prompt: String::new(),
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            deterministic: false,
            session_prefix_hint: None,
        }
    }
}

/// Streaming token or completion event emitted by the engine.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenEvent {
    Delta { token_id: u32, text: String },
    Done { receipt: RunReceipt },
    Cancelled,
    Error(EngineError),
}

/// Canonical KV cache compression mode shared across all backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvMode {
    Bf16,
    Q8,
    #[default]
    K8V4,
    Turbo,
}

impl KvMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::K8V4 => "k8v4",
            Self::Turbo => "turbo",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "f16" => Some(Self::Bf16),
            "q8" | "int8" | "q8_0" => Some(Self::Q8),
            "k8v4" | "q8q4" | "auto" => Some(Self::K8V4),
            "turbo" | "fast_turbo" | "kv_turbo" | "turboquant" => Some(Self::Turbo),
            _ => None,
        }
    }
}

/// Memory/thermal pressure trim level (0 = normal, 4 = reject new requests).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum TrimLevel {
    #[default]
    L0Normal = 0,
    L1ShrinkScratch = 1,
    L2EvictColdKv = 2,
    L3DowngradeOrUnload = 3,
    L4RejectNew = 4,
}

impl TrimLevel {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_pressure(
        ram_avail_pct: f32,
        vram_avail_pct: Option<f32>,
        temp_c: Option<f32>,
    ) -> Self {
        let min_mem = match vram_avail_pct {
            Some(v) => ram_avail_pct.min(v),
            None => ram_avail_pct,
        };
        if min_mem < 5.0 {
            return Self::L4RejectNew;
        }
        if min_mem < 10.0 || temp_c.is_some_and(|t| t >= 92.0) {
            return Self::L3DowngradeOrUnload;
        }
        if min_mem < 18.0 || temp_c.is_some_and(|t| t >= 85.0) {
            return Self::L2EvictColdKv;
        }
        if min_mem < 28.0 || temp_c.is_some_and(|t| t >= 78.0) {
            return Self::L1ShrinkScratch;
        }
        Self::L0Normal
    }
}

/// Active ladder rung indices recorded in stateless telemetry receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RungMap {
    pub prefill: u8,
    pub unpack: u8,
    pub kv: u8,
    pub io: u8,
    pub scheduler: u8,
}

/// Honest, stateless run telemetry receipt (suitable for `runs.jsonl`).
#[derive(Debug, Clone, PartialEq)]
pub struct RunReceipt {
    pub ts_unix_ms: u64,
    pub model: String,
    pub quant: String,
    pub kv_mode: String,
    pub backend: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub load_ms: f64,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub kv_hit_pct: f64,
    pub rss_mb: u64,
    pub vram_mb: u64,
    pub stop_reason: String,
}

impl RunReceipt {
    /// Computes true decode throughput excluding TTFT:
    /// `max(output_tokens - 1, 1) / (decode_ms / 1000.0)`
    pub fn compute_decode_tps(output_tokens: usize, total_elapsed_s: f32, ttft_ms: u64) -> f32 {
        if output_tokens > 1 {
            let decode_s = (total_elapsed_s - (ttft_ms as f32 / 1000.0)).max(0.01);
            ((output_tokens - 1) as f32) / decode_s
        } else {
            (output_tokens as f32) / total_elapsed_s.max(0.01)
        }
    }

    /// Serializes the receipt as a compact single-line JSON object for `runs.jsonl`.
    pub fn to_json_line(&self) -> String {
        format!(
            "{{\"ts_unix_ms\":{},\"model\":\"{}\",\"quant\":\"{}\",\"kv_mode\":\"{}\",\"backend\":\"{}\",\"prompt_tokens\":{},\"cached_tokens\":{},\"output_tokens\":{},\"load_ms\":{:.2},\"ttft_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tps\":{:.2},\"kv_hit_pct\":{:.2},\"rss_mb\":{},\"vram_mb\":{},\"stop_reason\":\"{}\"}}",
            self.ts_unix_ms,
            escape_json(&self.model),
            escape_json(&self.quant),
            escape_json(&self.kv_mode),
            escape_json(&self.backend),
            self.prompt_tokens,
            self.cached_tokens,
            self.output_tokens,
            self.load_ms,
            self.ttft_ms,
            self.decode_ms,
            self.decode_tps,
            self.kv_hit_pct,
            self.rss_mb,
            self.vram_mb,
            escape_json(&self.stop_reason),
        )
    }
}

/// Pure engine error type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub code: String,
    pub message: String,
}

impl EngineError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for EngineError {}

/// Strips model-specific debug/thinking tags while preserving leading BPE spaces.
pub fn clean_debug_tags(raw: &str) -> String {
    let mut out = raw.to_string();
    for tag in ["<think>", "</think>", "<|im_end|>", "<|endoftext|>"] {
        if out.contains(tag) {
            out = out.replace(tag, "");
        }
    }
    out
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chaos_05_memory_pressure_trim_level_sweep() {
        assert_eq!(
            TrimLevel::from_pressure(80.0, Some(80.0), Some(55.0)),
            TrimLevel::L0Normal
        );
        assert_eq!(
            TrimLevel::from_pressure(25.0, None, None),
            TrimLevel::L1ShrinkScratch
        );
        assert_eq!(
            TrimLevel::from_pressure(15.0, None, None),
            TrimLevel::L2EvictColdKv
        );
        assert_eq!(
            TrimLevel::from_pressure(8.0, None, None),
            TrimLevel::L3DowngradeOrUnload
        );
        assert_eq!(
            TrimLevel::from_pressure(3.0, None, None),
            TrimLevel::L4RejectNew
        );
        assert_eq!(
            TrimLevel::from_pressure(50.0, Some(4.0), None),
            TrimLevel::L4RejectNew
        );
        assert_eq!(
            TrimLevel::from_pressure(50.0, None, Some(95.0)),
            TrimLevel::L3DowngradeOrUnload
        );
        assert_eq!(KvMode::parse("turbo"), Some(KvMode::Turbo));
        assert_eq!(KvMode::parse("k8v4"), Some(KvMode::K8V4));
        assert_eq!(KvMode::parse("invalid"), None);
    }

    #[test]
    fn test_compute_decode_tps_excludes_ttft() {
        // 7 tokens in 2.7s with 2126 ms TTFT => (7 - 1) / (2.7 - 2.126) = 6 / 0.574 ~= 10.45
        let tps = RunReceipt::compute_decode_tps(7, 2.7, 2126);
        assert!((tps - 10.4529).abs() < 0.05, "got {tps}");
    }

    #[test]
    fn test_clean_debug_tags_preserves_leading_spaces() {
        assert_eq!(clean_debug_tags(" world<|im_end|>"), " world");
    }
}
