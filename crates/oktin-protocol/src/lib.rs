//! Pure stateless protocol DTOs, ZDR policy, error codes, run receipts, and zeroize helpers for Oktin.
//! Zero dependencies on UI, daemon, or execution backends.

pub mod modality;
mod speculative;
pub use speculative::{AdaptiveSpeculation, SpeculativeMode, SpeculativeOptions};
pub mod structured;

pub use modality::{
    ClassifyRequest, ClassifyResponse, ClassifyScore, EmbedRequest, EmbedResponse, ModelCapability,
    PoolingMode, RerankRequest, RerankResponse, RerankScore, TranscribeRequest, TranscribeResponse,
};

use std::fmt;
use std::sync::atomic::{Ordering, compiler_fence};

/// Canonical default maximum output tokens across CLI, SDK, and protocol DTOs.
pub const DEFAULT_MAX_TOKENS: usize = 512;

/// Zero Data Retention (ZDR) operating mode.
/// `Strict` is the unconditional default since Oktin v0.1.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZdrMode {
    /// Default: zero `.kv` disk spill, zero `runs.jsonl`, zero cross-request prefix reuse, zeroize host buffers.
    #[default]
    Strict,
    /// Max paranoia: Strict plus active device zero-fill and RAM-only caches.
    Ephemeral,
    /// Explicit opt-in performance mode allowing disk spill, telemetry, and tenant-salted prefix cache.
    Standard,
}

impl ZdrMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Ephemeral => "ephemeral",
            Self::Standard => "standard",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "strict" => Some(Self::Strict),
            "ephemeral" => Some(Self::Ephemeral),
            "standard" => Some(Self::Standard),
            _ => None,
        }
    }
}

/// Resolved ZDR enforcement policy derived from [`ZdrMode`] and explicit opt-in flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZdrPolicy {
    pub mode: ZdrMode,
    pub allow_kv_spill: bool,
    pub allow_runs_log: bool,
    pub allow_prefix_cache: bool,
    pub active_gpu_zeroize: bool,
    pub mlock_request_bufs: bool,
}

impl Default for ZdrPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

impl ZdrPolicy {
    /// Default strict ZDR policy: no disk KV spill, no `runs.jsonl`, no cross-request prefix cache.
    pub const fn strict() -> Self {
        Self {
            mode: ZdrMode::Strict,
            allow_kv_spill: false,
            allow_runs_log: false,
            allow_prefix_cache: false,
            active_gpu_zeroize: false,
            mlock_request_bufs: false,
        }
    }

    /// Maximum-paranoia ephemeral ZDR policy with active device zeroization.
    pub const fn ephemeral() -> Self {
        Self {
            mode: ZdrMode::Ephemeral,
            allow_kv_spill: false,
            allow_runs_log: false,
            allow_prefix_cache: false,
            active_gpu_zeroize: true,
            mlock_request_bufs: true,
        }
    }

    /// Constructs a policy from explicit flags, unconditionally forcing disk spill, telemetry,
    /// and prefix cache off unless `mode == ZdrMode::Standard`.
    pub const fn from_flags(
        mode: ZdrMode,
        allow_kv_spill: bool,
        allow_runs_log: bool,
        allow_prefix_cache: bool,
        active_gpu_zeroize: bool,
        mlock_request_bufs: bool,
    ) -> Self {
        let is_standard = matches!(mode, ZdrMode::Standard);
        let is_ephemeral = matches!(mode, ZdrMode::Ephemeral);
        Self {
            mode,
            allow_kv_spill: is_standard && allow_kv_spill,
            allow_runs_log: is_standard && allow_runs_log,
            allow_prefix_cache: is_standard && allow_prefix_cache,
            active_gpu_zeroize: is_ephemeral || active_gpu_zeroize,
            mlock_request_bufs: is_ephemeral || mlock_request_bufs,
        }
    }
}

/// Stable machine-readable error code taxonomy for embedders and HTTP/IPC gateways.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    ModelNotFound,
    CacheCorrupt,
    OutOfMemory,
    VramExhausted,
    BackendFallback,
    UnsupportedArch,
    InvalidRequest,
    Cancelled,
    ZdrPolicyBlock,
    ThermalThrottle,
    InternalError,
}

impl ErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ModelNotFound => "MODEL_NOT_FOUND",
            Self::CacheCorrupt => "CACHE_CORRUPT",
            Self::OutOfMemory => "OUT_OF_MEMORY",
            Self::VramExhausted => "VRAM_EXHAUSTED",
            Self::BackendFallback => "BACKEND_FALLBACK",
            Self::UnsupportedArch => "UNSUPPORTED_ARCH",
            Self::InvalidRequest => "INVALID_REQUEST",
            Self::Cancelled => "CANCELLED",
            Self::ZdrPolicyBlock => "ZDR_POLICY_BLOCK",
            Self::ThermalThrottle => "THERMAL_THROTTLE",
            Self::InternalError => "INTERNAL_ERROR",
        }
    }

    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::OutOfMemory | Self::VramExhausted | Self::BackendFallback | Self::ThermalThrottle
        )
    }
}

/// Overwrites a byte slice with zeros using volatile writes and a compiler fence.
#[inline]
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid aligned mutable reference within the slice.
        unsafe { std::ptr::write_volatile(b, 0u8) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Overwrites a `u32` token slice with zeros using volatile writes and a compiler fence.
#[inline]
pub fn zeroize_u32(buf: &mut [u32]) {
    for v in buf.iter_mut() {
        // SAFETY: `v` is a valid aligned mutable reference within the slice.
        unsafe { std::ptr::write_volatile(v, 0u32) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// FNV-1a 64-bit offset basis (`0xcbf29ce484222325`).
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime (`0x0100000001b3`).
pub const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

/// Updates a running FNV-1a 64-bit hash with `bytes`.
#[inline]
pub fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

/// Computes the FNV-1a 64-bit hash of `bytes`.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Statistics accumulated during speculative decoding verification rounds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpeculativeStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub emitted: usize,
}

impl SpeculativeStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    pub fn avg_tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.emitted as f64 / self.rounds as f64
        }
    }
}

/// Proposes up to `draft_k` greedy continuation tokens from the most-recent matching
/// suffix n-gram (`n = n_max.min(5)` down to `n_min.max(2)`) inside `history`.
pub fn propose_ngram_draft(
    history: &[u32],
    n_max: usize,
    n_min: usize,
    draft_k: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    if draft_k == 0 {
        return;
    }
    let hi = n_max.min(5);
    let lo = n_min.max(2);
    if hi < lo || history.len() <= 2 * lo {
        return;
    }
    let min_start = history.len().saturating_sub(4096);
    for n in (lo..=hi).rev() {
        if history.len() <= 2 * n {
            continue;
        }
        let suffix = &history[history.len() - n..];
        let last_start = history.len() - 2 * n;
        for start in (min_start..=last_start).rev() {
            if &history[start..start + n] == suffix {
                let cont_start = start + n;
                let cont_end = cont_start.saturating_add(draft_k).min(history.len() - n);
                if cont_end > cont_start {
                    out.extend_from_slice(&history[cont_start..cont_end]);
                    return;
                }
            }
        }
    }
}

/// EMA acceptance tracker for n-gram self-speculation (pauses drafting for 32 tokens if EMA < 0.25).
#[derive(Debug, Clone, Copy)]
pub struct NgramEma {
    pub ema: f32,
    pub pause_left: u32,
}

impl Default for NgramEma {
    fn default() -> Self {
        Self {
            ema: 0.5,
            pause_left: 0,
        }
    }
}

impl NgramEma {
    #[inline]
    pub fn should_draft(&mut self) -> bool {
        if self.pause_left > 0 {
            self.pause_left -= 1;
            false
        } else {
            true
        }
    }

    #[inline]
    pub fn record(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let rate = accepted as f32 / proposed as f32;
        self.ema = 0.7 * self.ema + 0.3 * rate;
        if self.ema < 0.25 {
            self.pause_left = 32;
            self.ema = 0.5;
        }
    }
}

/// Overwrites an `f32` activation/logit slice with zeros using volatile writes and a compiler fence.
#[inline]
pub fn zeroize_f32(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        // SAFETY: `v` is a valid aligned mutable reference within the slice.
        unsafe { std::ptr::write_volatile(v, 0.0f32) };
    }
    compiler_fence(Ordering::SeqCst);
}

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
            max_tokens: DEFAULT_MAX_TOKENS,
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
    Affine8,
    Affine4,
}

impl KvMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::K8V4 => "k8v4",
            Self::Turbo => "turbo",
            Self::Affine8 => "affine8",
            Self::Affine4 => "affine4",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "f16" => Some(Self::Bf16),
            "q8" | "int8" | "q8_0" => Some(Self::Q8),
            "k8v4" | "q8q4" | "auto" => Some(Self::K8V4),
            "turbo" | "fast_turbo" | "kv_turbo" | "turboquant" => Some(Self::Turbo),
            "affine8" | "aff8" => Some(Self::Affine8),
            "affine4" | "aff4" => Some(Self::Affine4),
            _ => None,
        }
    }
}

impl fmt::Display for KvMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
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

    pub fn as_str(self) -> &'static str {
        match self {
            Self::L0Normal => "normal",
            Self::L1ShrinkScratch => "mild",
            Self::L2EvictColdKv => "moderate",
            Self::L3DowngradeOrUnload => "high",
            Self::L4RejectNew => "critical",
        }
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
    pub peak_rss_mb: u64,
    pub vram_mb: u64,
    pub weights_mb: f64,
    pub kv_cache_mb: f64,
    pub scratch_mb: f64,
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
            "{{\"ts_unix_ms\":{},\"model\":\"{}\",\"quant\":\"{}\",\"kv_mode\":\"{}\",\"backend\":\"{}\",\"prompt_tokens\":{},\"cached_tokens\":{},\"output_tokens\":{},\"load_ms\":{:.2},\"ttft_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tps\":{:.2},\"kv_hit_pct\":{:.2},\"rss_mb\":{},\"peak_rss_mb\":{},\"vram_mb\":{},\"weights_mb\":{:.2},\"kv_cache_mb\":{:.2},\"scratch_mb\":{:.2},\"stop_reason\":\"{}\"}}",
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
            self.peak_rss_mb,
            self.vram_mb,
            self.weights_mb,
            self.kv_cache_mb,
            self.scratch_mb,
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
    for tag in [
        "<think>",
        "</think>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|end|>",
        "<end_of_turn>",
        "<|eot_id|>",
    ] {
        if out.contains(tag) {
            out = out.replace(tag, "");
        }
    }
    out
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// ZDR-safe structured log severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "error" | "err" => Some(Self::Error),
            "warn" | "warning" => Some(Self::Warn),
            "info" => Some(Self::Info),
            "debug" | "dbg" => Some(Self::Debug),
            _ => None,
        }
    }
}

/// Reads `OKTIN_LOG_LEVEL` from the environment, defaulting to [`LogLevel::Info`].
pub fn current_log_level() -> LogLevel {
    std::env::var("OKTIN_LOG_LEVEL")
        .ok()
        .and_then(|v| LogLevel::parse(&v))
        .unwrap_or(LogLevel::Info)
}

/// Strips `\r`, `\n`, and control characters (keeping spaces and printable UTF-8) to prevent log injection.
pub fn sanitize_log_field(s: &str) -> String {
    s.chars()
        .filter(|&c| c != '\r' && c != '\n' && !c.is_control())
        .collect()
}

/// Formats a single structured log event as either JSON or compact `key=value` text.
/// Callers must never pass prompts, completions, API keys, token IDs, or raw payloads.
pub fn format_log_event(
    level: LogLevel,
    target: &str,
    code: &str,
    msg: &str,
    json: bool,
) -> String {
    let target = sanitize_log_field(target);
    let code = sanitize_log_field(code);
    let msg = sanitize_log_field(msg);
    if json {
        format!(
            "{{\"level\":\"{}\",\"target\":\"{}\",\"code\":\"{}\",\"msg\":\"{}\"}}",
            level.as_str(),
            escape_json(&target),
            escape_json(&code),
            escape_json(&msg),
        )
    } else {
        let escaped_msg = msg.replace('\\', "\\\\").replace('"', "\\\"");
        format!(
            "level={} target={} code={} msg=\"{}\"",
            level.as_str(),
            target,
            code,
            escaped_msg,
        )
    }
}

/// Emits a ZDR-safe structured log event to `stderr`, filtered by `OKTIN_LOG_LEVEL`.
/// Uses JSON output when `OKTIN_LOG_FORMAT=json`.
pub fn log_event(level: LogLevel, target: &str, code: &str, msg: &str) {
    if level > current_log_level() {
        return;
    }
    let json =
        std::env::var("OKTIN_LOG_FORMAT").is_ok_and(|v| v.trim().eq_ignore_ascii_case("json"));
    eprintln!("{}", format_log_event(level, target, code, msg, json));
}

/// Emits a formatted ZDR-safe structured log event via [`log_event`].
#[macro_export]
macro_rules! oktin_log {
    ($level:expr, $target:expr, $code:expr, $($arg:tt)*) => {
        $crate::log_event($level, $target, $code, &format!($($arg)*))
    };
}

/// Returns the default stateless run telemetry path (`$XDG_STATE_HOME/oktin/runs.jsonl` or `~/.local/state/oktin/runs.jsonl`).
/// Returns `None` if no user-private state directory is available (never falls back to shared `/tmp`).
pub fn default_runs_jsonl_path() -> Option<std::path::PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(
            std::path::PathBuf::from(xdg)
                .join("oktin")
                .join("runs.jsonl"),
        );
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|home| {
            std::path::PathBuf::from(home)
                .join(".local")
                .join("state")
                .join("oktin")
                .join("runs.jsonl")
        })
}

/// Appends a pure stateless [`RunReceipt`] line to `runs.jsonl` (zero prompt/chat text stored).
pub fn append_run_receipt(path: &std::path::Path, receipt: &RunReceipt) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    writeln!(f, "{}", receipt.to_json_line())
}

#[cfg(test)]
mod tests_runs_jsonl {
    use super::*;

    #[test]
    fn test_default_runs_jsonl_and_append_receipt() {
        let p = default_runs_jsonl_path();
        if let Some(path) = p {
            assert!(path.ends_with("oktin/runs.jsonl"));
        }
        let dir = std::env::temp_dir().join(format!("oktin_proto_runs_{}", std::process::id()));
        let path = dir.join("runs.jsonl");
        let receipt = RunReceipt {
            ts_unix_ms: 1700000000000,
            model: "qwen2.5-3b".to_string(),
            quant: "Q4_G64".to_string(),
            kv_mode: "k8v4".to_string(),
            backend: "cpu".to_string(),
            prompt_tokens: 16,
            cached_tokens: 0,
            output_tokens: 8,
            load_ms: 10.0,
            ttft_ms: 5.0,
            decode_ms: 100.0,
            decode_tps: 80.0,
            kv_hit_pct: 0.0,
            rss_mb: 128,
            peak_rss_mb: 140,
            vram_mb: 0,
            weights_mb: 100.0,
            kv_cache_mb: 12.0,
            scratch_mb: 8.0,
            stop_reason: "eos".to_string(),
        };
        append_run_receipt(&path, &receipt).expect("append receipt");
        let contents = std::fs::read_to_string(&path).expect("read runs.jsonl");
        assert!(contents.contains("\"model\":\"qwen2.5-3b\""));
        assert!(!contents.contains("prompt_text"));
        let _ = std::fs::remove_dir_all(&dir);
    }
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
        assert_eq!(KvMode::parse("affine8"), Some(KvMode::Affine8));
        assert_eq!(KvMode::parse("affine4"), Some(KvMode::Affine4));
        assert_eq!(KvMode::Affine8.as_str(), "affine8");
        assert_eq!(KvMode::Affine4.as_str(), "affine4");
        assert_eq!(KvMode::Affine8.to_string(), "affine8");
        assert_eq!(KvMode::Affine4.to_string(), "affine4");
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
        assert_eq!(clean_debug_tags("4.<|end|>"), "4.");
        assert_eq!(clean_debug_tags("ok<end_of_turn>"), "ok");
        assert_eq!(clean_debug_tags("hi<|eot_id|>"), "hi");
    }

    #[test]
    fn test_zdr_policy_enforcement_and_error_codes() {
        let strict = ZdrPolicy::default();
        assert_eq!(strict.mode, ZdrMode::Strict);
        assert!(!strict.allow_kv_spill);
        assert!(!strict.allow_runs_log);
        assert!(!strict.allow_prefix_cache);

        // Even if caller passes true flags, Strict and Ephemeral force them off.
        let forced = ZdrPolicy::from_flags(ZdrMode::Strict, true, true, true, false, false);
        assert!(!forced.allow_kv_spill);
        assert!(!forced.allow_runs_log);
        assert!(!forced.allow_prefix_cache);

        let eph = ZdrPolicy::from_flags(ZdrMode::Ephemeral, true, true, true, false, false);
        assert!(!eph.allow_kv_spill);
        assert!(!eph.allow_runs_log);
        assert!(!eph.allow_prefix_cache);
        assert!(eph.active_gpu_zeroize);
        assert!(eph.mlock_request_bufs);

        let std_opt = ZdrPolicy::from_flags(ZdrMode::Standard, true, true, true, false, false);
        assert!(std_opt.allow_kv_spill);
        assert!(std_opt.allow_runs_log);
        assert!(std_opt.allow_prefix_cache);

        assert_eq!(ErrorCode::ZdrPolicyBlock.as_str(), "ZDR_POLICY_BLOCK");
        assert!(!ErrorCode::ZdrPolicyBlock.is_retryable());
        assert!(ErrorCode::VramExhausted.is_retryable());
        assert_eq!(ZdrMode::parse("strict"), Some(ZdrMode::Strict));
        assert_eq!(ZdrMode::parse("ephemeral"), Some(ZdrMode::Ephemeral));
        assert_eq!(ZdrMode::parse("standard"), Some(ZdrMode::Standard));
        assert_eq!(ZdrMode::parse("unknown"), None);
    }

    #[test]
    fn test_zeroize_helpers() {
        let mut bytes = [0xAAu8; 16];
        zeroize_bytes(&mut bytes);
        assert!(bytes.iter().all(|&b| b == 0));

        let mut toks = [42u32, 99, 1337];
        zeroize_u32(&mut toks);
        assert!(toks.iter().all(|&t| t == 0));

        let mut logits = [1.5f32, -2.5, 3.25];
        zeroize_f32(&mut logits);
        assert!(logits.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_logger_parse_sanitize_and_format() {
        assert_eq!(LogLevel::parse("error"), Some(LogLevel::Error));
        assert_eq!(LogLevel::parse("ERR"), Some(LogLevel::Error));
        assert_eq!(LogLevel::parse("warn"), Some(LogLevel::Warn));
        assert_eq!(LogLevel::parse(" warning "), Some(LogLevel::Warn));
        assert_eq!(LogLevel::parse("INFO"), Some(LogLevel::Info));
        assert_eq!(LogLevel::parse("debug"), Some(LogLevel::Debug));
        assert_eq!(LogLevel::parse("dbg"), Some(LogLevel::Debug));
        assert_eq!(LogLevel::parse("trace"), None);
        assert!(LogLevel::Error < LogLevel::Warn);
        assert!(LogLevel::Warn < LogLevel::Info);
        assert!(LogLevel::Info < LogLevel::Debug);
        assert_eq!(LogLevel::Warn.as_str(), "warn");

        let dirty = "hello\r\nworld\x1b[31m!\x00 café";
        let clean = sanitize_log_field(dirty);
        assert!(!clean.contains('\r'));
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\x1b'));
        assert!(!clean.contains('\x00'));
        assert_eq!(clean, "helloworld[31m! café");

        let json = format_log_event(
            LogLevel::Warn,
            "oktin-core",
            "flash_fallback",
            "line1\nline2 \"ok\"",
            true,
        );
        assert_eq!(
            json,
            r#"{"level":"warn","target":"oktin-core","code":"flash_fallback","msg":"line1line2 \"ok\""}"#
        );

        let compact = format_log_event(
            LogLevel::Info,
            "oktin-vulkan",
            "vk_init",
            "device=\"gpu\"\r\nready",
            false,
        );
        assert_eq!(
            compact,
            r#"level=info target=oktin-vulkan code=vk_init msg="device=\"gpu\"ready""#
        );
    }

    #[test]
    fn test_propose_ngram_draft_most_recent_and_ema_pause() {
        let mut out = Vec::new();
        // Most-recent tie-break: [1,2] appears at idx 0 (-> [9,9,9]) and idx 5 (-> [7,8]).
        let hist = [1, 2, 9, 9, 9, 1, 2, 7, 8, 1, 2];
        propose_ngram_draft(&hist, 5, 2, 4, &mut out);
        assert_eq!(out, vec![7, 8]);

        // Longer n-gram (3) takes precedence over shorter n-gram (2).
        let hist2 = [10, 20, 30, 40, 41, 20, 30, 99, 98, 10, 20, 30];
        propose_ngram_draft(&hist2, 5, 2, 2, &mut out);
        assert_eq!(out, vec![40, 41]);

        // Too short or zero draft_k -> empty.
        propose_ngram_draft(&[1, 2], 5, 2, 4, &mut out);
        assert!(out.is_empty());
        propose_ngram_draft(&hist, 5, 2, 0, &mut out);
        assert!(out.is_empty());

        // Self-overlap only ([1,2,1,2,1,2]) skips degenerate 1-step overlap and picks non-overlapping match.
        propose_ngram_draft(&[1, 2, 1, 2, 1, 2], 5, 2, 4, &mut out);
        assert_eq!(out, vec![1, 2]);

        // EMA pauses drafting for 32 tokens after repeated 0% acceptance.
        let mut ema = NgramEma::default();
        assert!(ema.should_draft());
        for _ in 0..5 {
            ema.record(0, 4);
            if ema.pause_left > 0 {
                break;
            }
        }
        assert_eq!(ema.pause_left, 32);
        for _ in 0..32 {
            assert!(!ema.should_draft());
        }
        assert!(ema.should_draft());
    }

    #[test]
    fn test_fnv1a_64_vectors_and_incremental_update() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
        let h1 = fnv1a_64_update(FNV1A_64_OFFSET_BASIS, b"foo");
        let h2 = fnv1a_64_update(h1, b"bar");
        assert_eq!(h2, fnv1a_64(b"foobar"));
    }
}
