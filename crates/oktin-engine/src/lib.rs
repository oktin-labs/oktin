//! Embeddable pure-Rust inference engine SDK for Oktin (`oktin-engine`).
//!
//! Zero CLI args, zero terminal UI, zero HTTP server, zero `process::exit()`.
//! Designed for embedding directly into Rust applications, servers, or `oktin-ffi`.

use oktin_core::cpu_engine::{CpuResidentEngine, SamplingConfig};
use oktin_hw::HardwareProfile;
use oktin_hw::governor::GovernorMode;
use oktin_loader::{ModelFormatLoader, open_model_auto};
use oktin_protocol::{EngineError, RunReceipt, TokenEvent};
use oktin_scheduler::{BatchScheduler, BatchTicket};
use oktin_tokenizer::BpeTokenizer;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub use oktin_hw::governor::GovernorMode as EngineGovernorMode;
pub use oktin_protocol::{DEFAULT_MAX_TOKENS, KvMode, ZdrMode, ZdrPolicy};

/// Target execution device policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePolicy {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Vulkan,
    Metal,
    Rocm,
}

/// Sampling & execution parameters for a single generation call.
#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub deterministic: bool,
    pub eos_token_id: Option<u32>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_MAX_TOKENS,
            temperature: 0.0,
            top_p: 1.0,
            repeat_penalty: 1.12,
            deterministic: false,
            eos_token_id: None,
        }
    }
}

/// Fluent builder for [`OktinEngine`].
#[derive(Debug, Clone, Default)]
pub struct OktinEngineBuilder {
    model_path: Option<PathBuf>,
    device: DevicePolicy,
    governor: GovernorMode,
    kv_quant: KvMode,
    zdr: ZdrPolicy,
    max_seq: usize,
    use_q4: bool,
}

impl OktinEngineBuilder {
    pub fn new() -> Self {
        Self {
            model_path: None,
            device: DevicePolicy::Auto,
            governor: GovernorMode::Auto,
            kv_quant: KvMode::K8V4,
            zdr: ZdrPolicy::strict(),
            max_seq: 2048,
            use_q4: true,
        }
    }

    pub fn zdr_mode(mut self, mode: ZdrMode) -> Self {
        self.zdr = ZdrPolicy::from_flags(mode, false, false, false, false, false);
        self
    }

    pub fn zdr_policy(mut self, policy: ZdrPolicy) -> Self {
        self.zdr = policy;
        self
    }

    pub fn model_path(mut self, path: impl AsRef<Path>) -> Self {
        self.model_path = Some(path.as_ref().to_path_buf());
        self
    }

    pub fn device(mut self, device: DevicePolicy) -> Self {
        self.device = device;
        self
    }

    pub fn governor(mut self, governor: GovernorMode) -> Self {
        self.governor = governor;
        self
    }

    pub fn kv_quant(mut self, kv_quant: KvMode) -> Self {
        self.kv_quant = kv_quant;
        self
    }

    pub fn max_seq(mut self, max_seq: usize) -> Self {
        self.max_seq = max_seq.max(64);
        self
    }

    pub fn use_q4(mut self, use_q4: bool) -> Self {
        self.use_q4 = use_q4;
        self
    }

    pub fn build(self) -> Result<OktinEngine, EngineError> {
        let model_path = self
            .model_path
            .ok_or_else(|| EngineError::new("config", "model_path is required"))?;
        let t_load = Instant::now();
        let loader = open_model_auto(&model_path)
            .map_err(|e| EngineError::new("load", format!("failed to open model: {e}")))?;

        let tok_path = if model_path.is_dir() {
            model_path.join("tokenizer.json")
        } else {
            model_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("tokenizer.json")
        };
        let tokenizer = if tok_path.is_file() {
            BpeTokenizer::from_file(&tok_path).unwrap_or_else(|_| BpeTokenizer::empty())
        } else {
            BpeTokenizer::empty()
        };

        let mut cpu_engine = CpuResidentEngine::load(loader.as_ref(), self.max_seq, self.use_q4)
            .map_err(|e| EngineError::new("engine_load", e))?;
        if self.kv_quant == KvMode::Turbo {
            cpu_engine.set_turbo_kv(true);
        }

        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let model_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();

        let init_mem_bytes = cpu_engine.memory_bytes();
        Ok(OktinEngine {
            model_name,
            device: self.device,
            governor: self.governor,
            kv_quant: self.kv_quant,
            zdr: self.zdr,
            use_q4: self.use_q4,
            load_ms,
            hw: HardwareProfile::detect(),
            scheduler: BatchScheduler::new(1, 32),
            tokenizer,
            loader,
            cpu_engine: Mutex::new(cpu_engine),
            memory_bytes: std::sync::atomic::AtomicUsize::new(init_mem_bytes),
        })
    }
}

/// Embeddable pure-Rust Oktin inference engine.
pub struct OktinEngine {
    model_name: String,
    device: DevicePolicy,
    governor: GovernorMode,
    kv_quant: KvMode,
    zdr: ZdrPolicy,
    use_q4: bool,
    load_ms: f64,
    hw: HardwareProfile,
    scheduler: BatchScheduler,
    tokenizer: BpeTokenizer,
    loader: Box<dyn ModelFormatLoader>,
    cpu_engine: Mutex<CpuResidentEngine>,
    memory_bytes: std::sync::atomic::AtomicUsize,
}

impl OktinEngine {
    pub fn builder() -> OktinEngineBuilder {
        OktinEngineBuilder::new()
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }

    pub fn hardware_profile(&self) -> &HardwareProfile {
        &self.hw
    }

    pub fn device_policy(&self) -> DevicePolicy {
        self.device
    }

    pub fn governor_mode(&self) -> GovernorMode {
        self.governor
    }

    pub fn zdr_policy(&self) -> ZdrPolicy {
        self.zdr
    }

    /// Trims internal KV cache / scratch memory and returns bytes freed.
    /// Uses `try_lock()` so calling from inside a `generate()` token callback never deadlocks.
    pub fn trim(&self) -> usize {
        if let Ok(mut eng) = self.cpu_engine.try_lock() {
            let before = eng.memory_bytes();
            eng.clear_kv();
            for l in &mut eng.layers {
                l.clear_and_shrink();
            }
            let after = eng.memory_bytes();
            self.memory_bytes.store(after, Ordering::Relaxed);
            before.saturating_sub(after)
        } else {
            0
        }
    }

    /// Returns a lock-free JSON snapshot of current engine statistics.
    pub fn stats_json(&self) -> String {
        let mem_bytes = self.memory_bytes.load(Ordering::Relaxed);
        let sched = self.scheduler.stats();
        format!(
            "{{\"model\":\"{}\",\"backend\":\"cpu\",\"kv_mode\":\"{}\",\"memory_bytes\":{},\"active_slots\":{},\"total_completed\":{}}}",
            oktin_protocol::escape_json(&self.model_name),
            self.kv_quant.as_str(),
            mem_bytes,
            sched.active_slots,
            sched.total_completed
        )
    }

    /// Runs stateless token generation with cooperative cancellation and streaming events.
    pub fn generate<F>(
        &self,
        prompt_tokens: &[u32],
        params: &GenerateParams,
        cancel_token: Arc<AtomicBool>,
        mut on_event: F,
    ) -> Result<RunReceipt, EngineError>
    where
        F: FnMut(TokenEvent),
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::new("empty_prompt", "prompt_tokens is empty"));
        }

        let _slot = self
            .scheduler
            .acquire_slot(BatchTicket {
                request_id: format!(
                    "sdk-{}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos()
                ),
                tenant_id: "sdk".to_string(),
                prompt_tokens: prompt_tokens.len(),
                max_new_tokens: params.max_tokens,
            })
            .map_err(|e| EngineError::new("busy", e))?;

        let eos = params
            .eos_token_id
            .or_else(|| self.tokenizer.eos_token_id())
            .or_else(|| self.loader.metadata().eos_token_id);

        let mut eng = self
            .cpu_engine
            .lock()
            .map_err(|_| EngineError::new("lock", "engine mutex poisoned"))?;
        if !self.zdr.allow_prefix_cache {
            eng.clear_kv();
        }
        eng.set_sampling(SamplingConfig {
            temperature: if params.deterministic {
                0.0
            } else {
                params.temperature
            },
            top_p: params.top_p,
            repeat_penalty: params.repeat_penalty,
            ..SamplingConfig::default()
        });

        let started = Instant::now();
        let mut ttft_ms: Option<f64> = None;
        let mut cancelled = false;
        let (reused, _new_prefill, output_tokens) =
            eng.generate_stream(prompt_tokens, params.max_tokens, eos, |tok| {
                if cancel_token.load(Ordering::Relaxed) {
                    cancelled = true;
                    return false;
                }
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                let text = self.tokenizer.decode(&[tok]);
                on_event(TokenEvent::Delta {
                    token_id: tok,
                    text,
                });
                true
            });
        if !self.zdr.allow_prefix_cache {
            eng.clear_kv();
        }
        self.memory_bytes
            .store(eng.memory_bytes(), Ordering::Relaxed);

        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let ttft = ttft_ms.unwrap_or(total_ms);
        let decode_ms = (total_ms - ttft).max(0.01);
        let decode_tps =
            RunReceipt::compute_decode_tps(output_tokens, (total_ms / 1000.0) as f32, ttft as u64)
                as f64;
        let kv_hit_pct = if !prompt_tokens.is_empty() {
            (reused as f64 / prompt_tokens.len() as f64) * 100.0
        } else {
            0.0
        };

        let ts_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let receipt = RunReceipt {
            ts_unix_ms,
            model: self.model_name.clone(),
            quant: if self.use_q4 { "Q4_G64" } else { "BF16" }.to_string(),
            kv_mode: self.kv_quant.as_str().to_string(),
            backend: "cpu".to_string(),
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: reused,
            output_tokens,
            load_ms: self.load_ms,
            ttft_ms: ttft,
            decode_ms,
            decode_tps,
            kv_hit_pct,
            rss_mb: (eng.memory_bytes() / (1024 * 1024)) as u64,
            vram_mb: 0,
            stop_reason: if cancelled {
                "cancelled".to_string()
            } else {
                "completed".to_string()
            },
        };

        if cancelled {
            on_event(TokenEvent::Cancelled);
        } else {
            on_event(TokenEvent::Done {
                receipt: receipt.clone(),
            });
        }

        Ok(receipt)
    }

    /// Convenience wrapper that encodes a UTF-8 text prompt with the loaded tokenizer
    /// and delegates to [`Self::generate`], zeroizing prompt token IDs on return.
    pub fn generate_text<F>(
        &self,
        prompt: &str,
        params: &GenerateParams,
        cancel_token: Arc<AtomicBool>,
        on_event: F,
    ) -> Result<RunReceipt, EngineError>
    where
        F: FnMut(TokenEvent),
    {
        if prompt.is_empty() {
            return Err(EngineError::new("empty_prompt", "prompt is empty"));
        }
        let mut tokens = self.tokenizer.encode(prompt);
        if tokens.is_empty() {
            return Err(EngineError::new(
                "empty_prompt",
                "prompt tokenized to 0 tokens",
            ));
        }
        let res = self.generate(&tokens, params, cancel_token, on_event);
        oktin_protocol::zeroize_u32(&mut tokens);
        res
    }
}

/// Returns the default stateless run telemetry path (`$XDG_STATE_HOME/oktin/runs.jsonl` or `~/.local/state/oktin/runs.jsonl`).
/// Returns `None` if no user-private state directory is available (never falls back to shared `/tmp`).
pub fn default_runs_jsonl_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("oktin").join("runs.jsonl"));
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|home| {
            PathBuf::from(home)
                .join(".local")
                .join("state")
                .join("oktin")
                .join("runs.jsonl")
        })
}

/// Appends a pure stateless [`RunReceipt`] line to `runs.jsonl` (zero prompt/chat text stored).
pub fn append_run_receipt(path: &Path, receipt: &RunReceipt) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let mut opts = OpenOptions::new();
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
mod tests {
    use super::*;

    #[test]
    fn test_run_receipt_append_stateless_jsonl() {
        let dir = std::env::temp_dir().join(format!("oktin_engine_runs_{}", std::process::id()));
        let path = dir.join("runs.jsonl");
        let receipt = RunReceipt {
            ts_unix_ms: 1700000000000,
            model: "qwen2.5-3b".to_string(),
            quant: "Q4_G64".to_string(),
            kv_mode: "k8v4".to_string(),
            backend: "cuda".to_string(),
            prompt_tokens: 128,
            cached_tokens: 64,
            output_tokens: 32,
            load_ms: 42.5,
            ttft_ms: 11.2,
            decode_ms: 339.1,
            decode_tps: 91.41,
            kv_hit_pct: 50.0,
            rss_mb: 290,
            vram_mb: 1828,
            stop_reason: "eos".to_string(),
        };
        append_run_receipt(&path, &receipt).expect("append receipt");
        let contents = fs::read_to_string(&path).expect("read runs.jsonl");
        assert!(contents.contains("\"model\":\"qwen2.5-3b\""));
        assert!(contents.contains("\"decode_tps\":91.41"));
        assert!(!contents.contains("prompt_text"));
        let _ = fs::remove_dir_all(&dir);
    }
}
