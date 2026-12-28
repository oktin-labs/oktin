pub mod calibrate;
pub mod cuda_loader;
pub mod profiles;
#[cfg(feature = "rocm")]
pub mod rocm_loader;

use oktin_core::{CoreError, TransformerEngine};
use oktin_hw::HardwareProfile;
use oktin_ipc::{
    IpcError, IpcServer, IpcStream, Method, ModelDescriptor, Request, TokenUsage, format_cancelled,
    format_delta, format_done, format_error, format_models_list, format_pong,
    format_preflight_rejected,
};
use oktin_loader::{MappedModel, ModelFormatLoader, open_model_auto};
use oktin_protocol::{LogLevel, RunReceipt, ZdrMode, ZdrPolicy, oktin_log};
use oktin_scheduler::{BatchScheduler, BatchTicket};
use oktin_tokenizer::BpeTokenizer;
use std::collections::HashMap;
use std::io::{BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
pub struct CudaRuntimeState {
    pub engine: Mutex<Option<oktin_cuda::resident::ResidentCudaEngine>>,
    pub draft_engine: Mutex<Option<oktin_cuda::resident::ResidentCudaEngine>>,
    pub speculative_k: AtomicUsize,
}

#[cfg(feature = "cuda")]
impl CudaRuntimeState {
    pub fn new() -> Self {
        Self {
            engine: Mutex::new(None),
            draft_engine: Mutex::new(None),
            speculative_k: AtomicUsize::new(4),
        }
    }
}

#[cfg(feature = "cuda")]
impl Default for CudaRuntimeState {
    fn default() -> Self {
        Self::new()
    }
}

pub struct DaemonState {
    pub profile: HardwareProfile,
    pub model: Option<Box<dyn ModelFormatLoader>>,
    pub tokenizer: Option<BpeTokenizer>,
    pub model_name: String,
    pub engine: Mutex<TransformerEngine>,
    pub backend_engine: Mutex<Option<Box<dyn oktin_backend::ComputeBackend>>>,
    pub cpu_q4_engine: Mutex<Option<oktin_core::CpuResidentEngine>>,
    #[cfg(feature = "cuda")]
    pub cuda: CudaRuntimeState,
    pub json_mode: AtomicBool,
    pub pending_session_configs: Mutex<HashMap<String, String>>,
    pub governor_mode: Mutex<oktin_hw::governor::GovernorMode>,
    pub live_prefill_chunk: AtomicUsize,
    pub live_yield_ms: AtomicU64,
    pub live_trim_level: AtomicU8,
    pub active_requests: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub batch_scheduler: BatchScheduler,
    pub profiles: Mutex<profiles::ModelProfileRegistry>,
    pub arch_desc: oktin_loader::arch::ArchDescriptor,
    pub zdr: ZdrPolicy,
    pub load_ms: AtomicU64,
}

impl DaemonState {
    pub fn new(profile: HardwareProfile, model: Option<MappedModel>, model_name: String) -> Self {
        let loader = model.map(|m| Box::new(m) as Box<dyn ModelFormatLoader>);
        Self::with_loader(profile, loader, None, model_name)
    }

    pub fn with_loader(
        profile: HardwareProfile,
        model: Option<Box<dyn ModelFormatLoader>>,
        tokenizer: Option<BpeTokenizer>,
        model_name: String,
    ) -> Self {
        // ZDR-by-default (`ZdrMode::Strict`): never spill KV cache blocks to disk unless explicitly opted in.
        let cold_dir = None;
        let mut engine =
            TransformerEngine::from_loader_profile(&profile, model.as_deref(), cold_dir);
        engine.set_allow_prefix_cache(false);

        let arch_desc = model
            .as_deref()
            .map(|m| m.metadata().model_type.as_str())
            .filter(|mt| !mt.is_empty())
            .map(oktin_loader::arch::ModelArch::from_model_type)
            .filter(|a| *a != oktin_loader::arch::ModelArch::Unknown)
            .map(|a| a.descriptor())
            .unwrap_or_else(|| Self::detect_arch(&model_name));
        // Default to 1 because resident engines share a single mutable KV cache and
        // sampling config per daemon instance; callers may opt into 2..=16 explicitly.
        let max_concurrent = std::env::var("OKTIN_MAX_CONCURRENT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
            .unwrap_or(1);
        let mut profile_registry = profiles::ModelProfileRegistry::default();
        if let Some(cfg_path) = std::env::var_os("OKTIN_PROFILES_FILE")
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .map(|home| Path::new(&home).join(".oktin").join("profiles.conf"))
            })
        {
            let _ = profile_registry.load_from_file(&cfg_path);
        }
        Self {
            profile,
            model,
            tokenizer,
            model_name,
            engine: Mutex::new(engine),
            backend_engine: Mutex::new(None),
            cpu_q4_engine: Mutex::new(None),
            #[cfg(feature = "cuda")]
            cuda: CudaRuntimeState::new(),
            json_mode: AtomicBool::new(false),
            pending_session_configs: Mutex::new(HashMap::new()),
            governor_mode: Mutex::new(oktin_hw::governor::GovernorMode::Auto),
            live_prefill_chunk: AtomicUsize::new(32),
            live_yield_ms: AtomicU64::new(0),
            live_trim_level: AtomicU8::new(0),
            active_requests: Mutex::new(HashMap::new()),
            batch_scheduler: BatchScheduler::new(max_concurrent, 32),
            profiles: Mutex::new(profile_registry),
            arch_desc,
            zdr: ZdrPolicy::strict(),
            load_ms: AtomicU64::new(0),
        }
    }

    /// Updates the active ZDR policy. Note that `Strict` and `Ephemeral` unconditionally
    /// block disk KV spill, `runs.jsonl` telemetry, and cross-request prefix cache reuse.
    pub fn set_zdr_policy(&mut self, zdr: ZdrPolicy) {
        if let Ok(mut eng) = self.engine.lock() {
            eng.set_allow_prefix_cache(zdr.allow_prefix_cache);
        }
        self.zdr = zdr;
    }

    fn detect_arch(model_name: &str) -> oktin_loader::arch::ArchDescriptor {
        let lower = model_name.to_ascii_lowercase();
        let arch = if lower.contains("qwen3") && lower.contains("moe") {
            oktin_loader::arch::ModelArch::Qwen3Moe
        } else if lower.contains("qwen3") {
            oktin_loader::arch::ModelArch::Qwen3
        } else if lower.contains("qwen") {
            oktin_loader::arch::ModelArch::Qwen2
        } else if lower.contains("gemma2") || lower.contains("gemma-2") {
            oktin_loader::arch::ModelArch::Gemma2
        } else if lower.contains("gemma") {
            oktin_loader::arch::ModelArch::Gemma3
        } else if lower.contains("phi") {
            oktin_loader::arch::ModelArch::Phi4Mini
        } else if lower.contains("mixtral") {
            oktin_loader::arch::ModelArch::Mixtral
        } else if lower.contains("mistral") {
            oktin_loader::arch::ModelArch::Mistral
        } else if lower.contains("deepseek") {
            oktin_loader::arch::ModelArch::DeepSeek
        } else if lower.contains("llama") || lower.contains("smollm") {
            oktin_loader::arch::ModelArch::Llama
        } else {
            oktin_loader::arch::ModelArch::Qwen2
        };
        arch.descriptor()
    }

    pub fn set_governor_mode(&self, mode: oktin_hw::governor::GovernorMode) {
        if let Ok(mut gm) = self.governor_mode.lock() {
            *gm = mode;
        }
        oktin_hw::governor::apply_os_qos(mode);
        let plan = oktin_hw::governor::sample_live_plan(mode, self.profile.memory.total_mb);
        self.live_prefill_chunk
            .store(plan.prefill_chunk, Ordering::Relaxed);
        self.live_yield_ms.store(plan.yield_ms, Ordering::Relaxed);
        self.live_trim_level
            .store(plan.trim_level.as_u8(), Ordering::Relaxed);
    }

    /// Spawns a lightweight background Elastic Resource Governor monitor thread (<0.1% CPU)
    /// that samples Linux PSI, MemAvailable, and thermal sensors every 500 ms, updates live
    /// prefill/yield hints, and auto-trims KV/scratch memory when pressure reaches High/Critical.
    pub fn start_governor_monitor(self: &Arc<Self>) {
        let state = Arc::clone(self);
        thread::spawn(move || {
            let mut last_auto_trim = Instant::now() - Duration::from_secs(60);
            let mut last_trim_level = oktin_hw::governor::TrimLevel::L0Normal;
            loop {
                thread::sleep(Duration::from_millis(500));
                let mode = state
                    .governor_mode
                    .lock()
                    .map(|g| *g)
                    .unwrap_or(oktin_hw::governor::GovernorMode::Auto);
                let plan =
                    oktin_hw::governor::sample_live_plan(mode, state.profile.memory.total_mb);
                state
                    .live_prefill_chunk
                    .store(plan.prefill_chunk, Ordering::Relaxed);
                state.live_yield_ms.store(plan.yield_ms, Ordering::Relaxed);
                state
                    .live_trim_level
                    .store(plan.trim_level.as_u8(), Ordering::Relaxed);

                if plan.trim_level != last_trim_level
                    && let Ok(mut cq) = state.cpu_q4_engine.try_lock()
                    && let Some(ref mut ce) = *cq
                {
                    ce.set_trim_level(plan.trim_level);
                    last_trim_level = plan.trim_level;
                }

                if plan.trim_level >= oktin_hw::governor::TrimLevel::L3DowngradeOrUnload
                    && last_auto_trim.elapsed() >= Duration::from_secs(5)
                {
                    last_auto_trim = Instant::now();
                    #[cfg(feature = "cuda")]
                    if let Ok(mut cg) = state.cuda.engine.try_lock()
                        && let Some(ref mut ce) = *cg
                    {
                        let freed = ce.trim_memory();
                        if freed > 0 {
                            oktin_log!(
                                LogLevel::Info,
                                "oktin-daemon",
                                "governor_auto_trim",
                                "level={} auto-trimmed {:.1} MiB KV/scratch (psi_some={:.1}%, thermal={:?})",
                                plan.trim_level.as_str(),
                                freed as f64 / (1024.0 * 1024.0),
                                plan.psi_mem_some,
                                plan.thermal_c
                            );
                        }
                    }
                    if let Ok(mut cq) = state.cpu_q4_engine.try_lock()
                        && let Some(ref mut ce) = *cq
                    {
                        ce.clear_kv();
                    }
                    if let Ok(mut eng) = state.engine.try_lock() {
                        eng.clear_session_kv();
                    }
                }
            }
        });
    }

    pub fn set_cpu_q4_engine(&self, engine: oktin_core::CpuResidentEngine) {
        if let Ok(mut g) = self.cpu_q4_engine.lock() {
            *g = Some(engine);
        }
    }

    #[cfg(feature = "cuda")]
    pub fn set_cuda_engine(&self, engine: oktin_cuda::resident::ResidentCudaEngine) {
        if let Ok(mut g) = self.cuda.engine.lock() {
            *g = Some(engine);
        }
    }

    #[cfg(feature = "cuda")]
    pub fn set_draft_cuda_engine(
        &self,
        engine: oktin_cuda::resident::ResidentCudaEngine,
        draft_k: usize,
    ) {
        self.cuda
            .speculative_k
            .store(draft_k.clamp(1, 8), Ordering::SeqCst);
        if let Ok(mut g) = self.cuda.draft_engine.lock() {
            *g = Some(engine);
        }
    }

    pub fn descriptors(&self) -> Vec<ModelDescriptor> {
        let mut list = Vec::new();
        if let Some(m) = &self.model {
            let meta = m.metadata();
            list.push(ModelDescriptor {
                id: self.model_name.clone(),
                context_len: meta.max_position_embeddings.unwrap_or(2048),
                quantization: meta
                    .quantization_method
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", meta.format)),
            });
        }
        for (name, _, _) in discover_installed_models() {
            if !list.iter().any(|d| d.id == name) {
                list.push(ModelDescriptor {
                    id: name,
                    context_len: 2048,
                    quantization: "safetensors".to_string(),
                });
            }
        }
        list
    }

    fn register_request(&self, id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.active_requests.lock() {
            map.insert(id.to_string(), Arc::clone(&flag));
        }
        flag
    }

    fn unregister_request(&self, id: &str) {
        if let Ok(mut map) = self.active_requests.lock() {
            map.remove(id);
        }
    }

    fn cancel_request(&self, target_id: &str) -> bool {
        if let Ok(map) = self.active_requests.lock()
            && let Some(flag) = map.get(target_id)
        {
            flag.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }
}

pub fn daemon_pid_path(socket_path: &std::path::Path) -> std::path::PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(".pid");
    std::path::PathBuf::from(os)
}

pub fn daemon_device_path(socket_path: &std::path::Path) -> std::path::PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(".device");
    std::path::PathBuf::from(os)
}

pub fn normalize_device_label(device: &str) -> Option<&'static str> {
    match device.trim().to_ascii_lowercase().as_str() {
        "cuda" | "gpu" => Some("gpu"),
        "hybrid" => Some("hybrid"),
        "cpu" => Some("cpu"),
        "auto" => Some("auto"),
        _ => None,
    }
}

/// Reads a small regular sidecar file (e.g. `.pid` or `.device`) safely:
/// rejects symlinks, non-regular files (such as FIFOs), and files exceeding `max_bytes`.
pub fn read_sidecar_bounded(path: &Path, max_bytes: usize) -> Option<String> {
    use std::io::Read;
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() || meta.len() > max_bytes as u64 {
        return None;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW | O_NONBLOCK prevents following symlink races or blocking on FIFOs.
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        opts.custom_flags(0x0000_8000 | 0x0000_0800);
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "aarch64", target_arch = "arm"))
        ))]
        opts.custom_flags(0x0002_0000 | 0x0000_0800);
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x0000_0100 | 0x0000_0004);
    }
    let file = opts.open(path).ok()?;
    let mut buf = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    file.take(max_bytes as u64 + 1).read_to_end(&mut buf).ok()?;
    if buf.len() > max_bytes {
        return None;
    }
    String::from_utf8(buf).ok()
}

/// Atomically writes a small private sidecar file (`0600` on Unix) without following symlinks.
pub fn write_sidecar_private(path: &Path, contents: &str) -> std::io::Result<()> {
    static SIDECAR_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = SIDECAR_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}.{nonce}", std::process::id()));
    let tmp_path = std::path::PathBuf::from(tmp_os);
    let _ = std::fs::remove_file(&tmp_path);

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp_path)?;
    file.write_all(contents.as_bytes())?;
    drop(file);
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

pub fn parse_pid(contents: &str) -> Option<u32> {
    let pid: u32 = contents.trim().parse().ok()?;
    (pid > 0).then_some(pid)
}

pub fn serve_server(server: IpcServer, state: Arc<DaemonState>) -> Result<(), IpcError> {
    loop {
        let stream = server.accept()?;
        let state_ref = Arc::clone(&state);
        thread::spawn(move || {
            handle_connection(stream, state_ref);
        });
    }
}

pub fn handle_connection(stream: IpcStream, state: Arc<DaemonState>) {
    let Ok(writer_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let writer = Arc::new(Mutex::new(writer_stream));
    loop {
        match oktin_ipc::read_bounded_ipc_line(&mut reader, oktin_ipc::MAX_IPC_FRAME_BYTES) {
            Ok(None) => break, // EOF
            Ok(Some(line)) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match Request::parse_ndjson_line(trimmed) {
                    Ok(req) => {
                        if req.method == Method::InferStream {
                            // Spawn stream execution so infer.cancel on the same connection is processed immediately.
                            let state_cloned = Arc::clone(&state);
                            let writer_cloned = Arc::clone(&writer);
                            thread::spawn(move || {
                                dispatch_request(req, &state_cloned, &writer_cloned);
                            });
                        } else {
                            dispatch_request(req, &state, &writer);
                        }
                    }
                    Err(err) => {
                        let msg = format_error("unknown", "invalid_request", &err.to_string());
                        let _ = write_ndjson_line(&writer, &msg);
                    }
                }
            }
            Err(_) => break,
        }
    }
}

pub(crate) fn tokenize_words(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .map(|word| {
            let mut h = 5381u32;
            for b in word.bytes() {
                h = ((h << 5).wrapping_add(h)).wrapping_add(b as u32);
            }
            h % 1000
        })
        .collect()
}

/// Returns the current process resident set size (RSS) in MiB.
/// Delegates to `oktin_hw::process_rss_mb()` (Linux `/proc/self/status`, Windows `K32GetProcessMemoryInfo`).
pub fn current_process_rss_mb() -> u64 {
    oktin_hw::process_rss_mb()
}

pub(crate) fn append_daemon_run_receipt(zdr: ZdrPolicy, receipt: RunReceipt) {
    if !zdr.allow_runs_log {
        return;
    }
    let Some(path) = oktin_protocol::default_runs_jsonl_path() else {
        return;
    };
    let _ = oktin_protocol::append_run_receipt(&path, &receipt);
}

pub(crate) fn emit_delta_checked(
    writer: &Arc<Mutex<IpcStream>>,
    req_id: &str,
    piece: &str,
    json_constraint: &mut Option<oktin_core::grammar::JsonConstraint>,
) -> bool {
    if let Some(jc) = json_constraint {
        if !jc.advance_str(piece) {
            return false;
        }
        if write_ndjson_line(writer, &format_delta(req_id, piece)).is_err() {
            return false;
        }
        return !jc.is_complete();
    }
    write_ndjson_line(writer, &format_delta(req_id, piece)).is_ok()
}

mod dispatch;
pub(crate) use dispatch::dispatch_request;

pub(crate) fn write_ndjson_line(writer: &Arc<Mutex<IpcStream>>, line: &str) -> std::io::Result<()> {
    let mut guard = writer
        .lock()
        .map_err(|_| std::io::Error::other("writer mutex poisoned"))?;
    let mut buf = Vec::with_capacity(line.len() + 1);
    buf.extend_from_slice(line.as_bytes());
    buf.push(b'\n');
    guard.write_all(&buf)?;
    guard.flush()?;
    Ok(())
}

pub type LoadedModelBundle = (
    Option<Box<dyn ModelFormatLoader>>,
    Option<BpeTokenizer>,
    String,
);

/// Resolves model path from direct path, model ID in ~/.local/share/oktin/models,
/// or auto-detects the first installed model in ~/.local/share/oktin/models.
pub fn resolve_model_file(name_or_path: &str) -> Option<std::path::PathBuf> {
    let p = Path::new(name_or_path);
    if p.is_file() {
        return Some(p.to_path_buf());
    }
    if p.is_dir()
        && let Some(target) = find_tensor_file_in_dir(p)
    {
        return Some(target);
    }

    // Check ~/.local/share/oktin/models/<name_or_path>
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let base = Path::new(&home).join(".local/share/oktin/models");
        let candidate_dir = base.join(name_or_path);
        if candidate_dir.is_dir()
            && let Some(target) = find_tensor_file_in_dir(&candidate_dir)
        {
            return Some(target);
        }
        let candidate_file = base.join(format!("{name_or_path}.safetensors"));
        if candidate_file.is_file() {
            return Some(candidate_file);
        }
        let candidate_oktin = base.join(format!("{name_or_path}.oktin"));
        if candidate_oktin.is_file() {
            return Some(candidate_oktin);
        }
    }
    None
}

fn find_tensor_file_in_dir(dir: &Path) -> Option<std::path::PathBuf> {
    let sharded_idx = dir.join("model.safetensors.index.json");
    if sharded_idx.is_file() {
        return Some(sharded_idx);
    }
    let default_st = dir.join("model.safetensors");
    if default_st.is_file() {
        return Some(default_st);
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && let Some(ext) = path.extension().and_then(|s| s.to_str())
                && (ext == "safetensors" || ext == "oktin")
            {
                return Some(path);
            }
        }
    }
    None
}

/// Discovers all installed models in ~/.local/share/oktin/models/
pub fn discover_installed_models() -> Vec<(String, std::path::PathBuf, u64)> {
    let mut out = Vec::new();
    let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) else {
        return out;
    };
    let base = Path::new(&home).join(".local/share/oktin/models");
    let Ok(entries) = std::fs::read_dir(base) else {
        return out;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if let Some(tensor_file) = find_tensor_file_in_dir(&path) {
                let is_sharded = tensor_file
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n == "model.safetensors.index.json")
                    .unwrap_or(false);
                let size = if is_sharded {
                    std::fs::read_dir(&path)
                        .ok()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .filter(|e| {
                            e.path()
                                .extension()
                                .and_then(|s| s.to_str())
                                .map(|ext| ext == "safetensors")
                                .unwrap_or(false)
                        })
                        .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                        .sum()
                } else {
                    std::fs::metadata(&tensor_file)
                        .map(|m| m.len())
                        .unwrap_or(0)
                };
                out.push((name, tensor_file, size));
            }
        } else if path.is_file()
            && let Some(ext) = path.extension().and_then(|s| s.to_str())
            && (ext == "safetensors" || ext == "oktin")
        {
            let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&name)
                .to_string();
            out.push((stem, path, size));
        }
    }
    out
}

pub fn load_optional_model_auto(path: Option<&Path>) -> Result<LoadedModelBundle, String> {
    let resolved_path = match path {
        Some(p) => {
            if p.is_file() {
                Some(p.to_path_buf())
            } else if p.is_dir() {
                find_tensor_file_in_dir(p)
            } else {
                resolve_model_file(&p.to_string_lossy())
            }
        }
        None => {
            // Auto-detect first installed model if available
            discover_installed_models()
                .first()
                .map(|(_, p, _)| p.clone())
        }
    };

    match resolved_path {
        Some(p) => {
            let loader = open_model_auto(&p)
                .map_err(|e| format!("failed to load model at {}: {e}", p.display()))?;
            let tokenizer = p.parent().and_then(|dir| {
                let tok_path = dir.join("tokenizer.json");
                if tok_path.is_file() {
                    BpeTokenizer::from_file(&tok_path).ok()
                } else {
                    None
                }
            });
            let name = p
                .parent()
                .and_then(|d| d.file_name())
                .and_then(|s| s.to_str())
                .filter(|&n| n != "models" && !n.is_empty())
                .unwrap_or_else(|| {
                    p.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("custom-model")
                })
                .to_string();
            Ok((Some(loader), tokenizer, name))
        }
        None => Ok((None, None, "oktin-v0.1".to_string())),
    }
}

#[cfg(test)]
mod pid_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_daemon_pid_path_appends_pid_extension() {
        let sock = Path::new("/tmp/oktin/oktin.sock");
        assert_eq!(
            daemon_pid_path(sock),
            Path::new("/tmp/oktin/oktin.sock.pid")
        );
        assert_eq!(
            daemon_device_path(sock),
            Path::new("/tmp/oktin/oktin.sock.device")
        );
        assert_eq!(normalize_device_label("cuda"), Some("gpu"));
        assert_eq!(normalize_device_label("GPU"), Some("gpu"));
        assert_eq!(normalize_device_label(" cpu "), Some("cpu"));
        assert_eq!(normalize_device_label("hybrid"), Some("hybrid"));
        assert_eq!(normalize_device_label("AUTO"), Some("auto"));
        assert_eq!(normalize_device_label("cuda:0"), None);
        assert_eq!(normalize_device_label("mps"), None);
        assert_eq!(normalize_device_label(""), None);
    }

    #[test]
    fn test_sidecar_write_and_bounded_read() {
        let path = std::env::temp_dir().join(format!("oktin_sidecar_{}.test", std::process::id()));
        write_sidecar_private(&path, "cpu").expect("write sidecar");
        assert_eq!(read_sidecar_bounded(&path, 64).as_deref(), Some("cpu"));
        assert_eq!(read_sidecar_bounded(&path, 2), None);
        let _ = std::fs::remove_file(&path);
        assert_eq!(read_sidecar_bounded(&path, 64), None);
    }

    #[test]
    fn test_parse_pid_validates_positive_integers() {
        assert_eq!(parse_pid("12345"), Some(12345));
        assert_eq!(parse_pid("  42\r\n"), Some(42));
        assert_eq!(parse_pid("0"), None);
        assert_eq!(parse_pid("-5"), None);
        assert_eq!(parse_pid(""), None);
        assert_eq!(parse_pid("not-a-pid"), None);
    }
}
