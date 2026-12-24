pub mod calibrate;
pub mod cuda_loader;

use oktin_core::{EngineError, TransformerEngine};
use oktin_hw::HardwareProfile;
use oktin_ipc::{
    format_cancelled, format_delta, format_done, format_error, format_models_list, format_pong,
    format_preflight_rejected, IpcError, IpcServer, IpcStream, Method, ModelDescriptor, Request,
    TokenUsage,
};
use oktin_loader::{open_model_auto, MappedModel, ModelFormatLoader};
use oktin_protocol::RunReceipt;
use oktin_scheduler::{BatchScheduler, BatchTicket};
use oktin_tokenizer::BpeTokenizer;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub struct DaemonState {
    pub profile: HardwareProfile,
    pub model: Option<Box<dyn ModelFormatLoader>>,
    pub tokenizer: Option<BpeTokenizer>,
    pub model_name: String,
    pub engine: Mutex<TransformerEngine>,
    pub backend_engine: Mutex<Option<Box<dyn oktin_backend::ComputeBackend>>>,
    pub cpu_q4_engine: Mutex<Option<oktin_core::CpuResidentEngine>>,
    #[cfg(feature = "cuda")]
    pub cuda_engine: Mutex<Option<oktin_cuda::resident::ResidentCudaEngine>>,
    #[cfg(feature = "cuda")]
    pub draft_cuda_engine: Mutex<Option<oktin_cuda::resident::ResidentCudaEngine>>,
    #[cfg(feature = "cuda")]
    pub speculative_k: std::sync::atomic::AtomicUsize,
    pub json_mode: AtomicBool,
    pub governor_mode: Mutex<oktin_hw::governor::GovernorMode>,
    pub live_prefill_chunk: AtomicUsize,
    pub live_yield_ms: AtomicU64,
    pub live_trim_level: AtomicU8,
    pub active_requests: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub batch_scheduler: BatchScheduler,
    pub arch_desc: oktin_loader::arch::ArchDescriptor,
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
        let cold_dir = oktin_ipc::default_socket_path()
            .parent()
            .map(|p| p.join("oktin_cold_kv"));
        let mut engine =
            TransformerEngine::from_loader_profile(&profile, model.as_deref(), cold_dir);
        let restored = engine.kv_cache_mut().restore_from_disk();
        if restored > 0 {
            eprintln!("[kv] restored {restored} persisted prefix block(s) from disk");
        }

        let arch_desc = Self::detect_arch(&model_name);
        Self {
            profile,
            model,
            tokenizer,
            model_name,
            engine: Mutex::new(engine),
            backend_engine: Mutex::new(None),
            cpu_q4_engine: Mutex::new(None),
            #[cfg(feature = "cuda")]
            cuda_engine: Mutex::new(None),
            #[cfg(feature = "cuda")]
            draft_cuda_engine: Mutex::new(None),
            #[cfg(feature = "cuda")]
            speculative_k: std::sync::atomic::AtomicUsize::new(4),
            json_mode: AtomicBool::new(false),
            governor_mode: Mutex::new(oktin_hw::governor::GovernorMode::Auto),
            live_prefill_chunk: AtomicUsize::new(32),
            live_yield_ms: AtomicU64::new(0),
            live_trim_level: AtomicU8::new(0),
            active_requests: Mutex::new(HashMap::new()),
            batch_scheduler: BatchScheduler::new(1, 32),
            arch_desc,
        }
    }

    fn detect_arch(model_name: &str) -> oktin_loader::arch::ArchDescriptor {
        let lower = model_name.to_ascii_lowercase();
        let arch = if lower.contains("qwen3") && lower.contains("moe") {
            oktin_loader::arch::ModelArch::Qwen3Moe
        } else if lower.contains("qwen3") {
            oktin_loader::arch::ModelArch::Qwen3
        } else if lower.contains("qwen") {
            oktin_loader::arch::ModelArch::Qwen2
        } else if lower.contains("gemma") {
            oktin_loader::arch::ModelArch::Gemma3
        } else if lower.contains("phi") {
            oktin_loader::arch::ModelArch::Phi4Mini
        } else if lower.contains("mistral") || lower.contains("mixtral") {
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

                if plan.trim_level >= oktin_hw::governor::TrimLevel::High
                    && last_auto_trim.elapsed() >= Duration::from_secs(5)
                {
                    last_auto_trim = Instant::now();
                    #[cfg(feature = "cuda")]
                    if let Ok(mut cg) = state.cuda_engine.try_lock() {
                        if let Some(ref mut ce) = *cg {
                            let freed = ce.trim_memory();
                            if freed > 0 {
                                eprintln!(
                                    "[governor] level={} auto-trimmed {:.1} MiB KV/scratch (psi_some={:.1}%, thermal={:?})",
                                    plan.trim_level.as_str(),
                                    freed as f64 / (1024.0 * 1024.0),
                                    plan.psi_mem_some,
                                    plan.thermal_c
                                );
                            }
                        }
                    }
                }
            }
        });
    }

    pub fn set_backend_engine(&self, engine: Box<dyn oktin_backend::ComputeBackend>) {
        if let Ok(mut g) = self.backend_engine.lock() {
            *g = Some(engine);
        }
    }

    pub fn set_cpu_q4_engine(&self, engine: oktin_core::CpuResidentEngine) {
        if let Ok(mut g) = self.cpu_q4_engine.lock() {
            *g = Some(engine);
        }
    }

    #[cfg(feature = "cuda")]
    pub fn set_cuda_engine(&self, engine: oktin_cuda::resident::ResidentCudaEngine) {
        if let Ok(mut g) = self.cuda_engine.lock() {
            *g = Some(engine);
        }
    }

    #[cfg(feature = "cuda")]
    pub fn set_draft_cuda_engine(
        &self,
        engine: oktin_cuda::resident::ResidentCudaEngine,
        draft_k: usize,
    ) {
        self.speculative_k
            .store(draft_k.clamp(1, 8), Ordering::SeqCst);
        if let Ok(mut g) = self.draft_cuda_engine.lock() {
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
        if let Ok(map) = self.active_requests.lock() {
            if let Some(flag) = map.get(target_id) {
                flag.store(true, Ordering::SeqCst);
                return true;
            }
        }
        false
    }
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
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break, // EOF
            Ok(_) => {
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

fn tokenize_words(text: &str) -> Vec<u32> {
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

fn append_daemon_run_receipt(receipt: RunReceipt) {
    let path = if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        std::path::PathBuf::from(xdg)
            .join("oktin")
            .join("runs.jsonl")
    } else if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
    {
        std::path::PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("oktin")
            .join("runs.jsonl")
    } else {
        std::env::temp_dir().join("oktin-runs.jsonl")
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(file, "{}", receipt.to_json_line());
    }
}

fn emit_delta_checked(
    writer: &Arc<Mutex<IpcStream>>,
    req_id: &str,
    piece: &str,
    json_constraint: &mut Option<oktin_core::grammar::JsonConstraint>,
) -> bool {
    if let Some(ref mut jc) = json_constraint {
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

fn dispatch_request(req: Request, state: &DaemonState, writer: &Arc<Mutex<IpcStream>>) {
    match req.method {
        Method::Ping => {
            let _ = write_ndjson_line(writer, &format_pong(&req.id));
        }
        Method::ModelsList => {
            let models = state.descriptors();
            let _ = write_ndjson_line(writer, &format_models_list(&req.id, &models));
        }
        Method::SessionClear => {
            if let Ok(mut engine_guard) = state.engine.lock() {
                engine_guard.clear_session_kv();
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock() {
                if let Some(ref mut ce) = *cq {
                    ce.clear_kv();
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(mut cg) = state.cuda_engine.lock() {
                    if let Some(ref mut ce) = *cg {
                        ce.clear_kv();
                    }
                }
                if let Ok(mut dg) = state.draft_cuda_engine.lock() {
                    if let Some(ref mut de) = *dg {
                        de.clear_kv();
                    }
                }
            }
            let _ = write_ndjson_line(writer, &format_pong(&req.id));
        }
        Method::Trim => {
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
            let mut reclaimed_bytes = 0usize;
            if let Ok(mut engine_guard) = state.engine.lock() {
                let saved = engine_guard.kv_cache_mut().persist_hot_blocks();
                if saved > 0 {
                    eprintln!("[kv] persisted {saved} prefix block(s) to disk before trim");
                }
                engine_guard.clear_session_kv();
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock() {
                if let Some(ref mut ce) = *cq {
                    ce.clear_kv();
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(mut cg) = state.cuda_engine.lock() {
                    if let Some(ref mut ce) = *cg {
                        reclaimed_bytes += ce.trim_memory();
                    }
                }
                if let Ok(mut dg) = state.draft_cuda_engine.lock() {
                    if let Some(ref mut de) = *dg {
                        reclaimed_bytes += de.trim_memory();
                    }
                }
            }
            let _ = write_ndjson_line(writer, &oktin_ipc::format_trimmed(&req.id, reclaimed_bytes));
        }
        Method::ModeSet => {
            let mode_str = req.prompt.as_deref().unwrap_or("");
            let Some(new_mode) = oktin_hw::governor::GovernorMode::parse(mode_str) else {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(
                        &req.id,
                        "invalid_mode",
                        "Expected mode: auto | shared | dedicated",
                    ),
                );
                return;
            };
            state.set_governor_mode(new_mode);
            let plan =
                oktin_hw::governor::sample_live_plan(new_mode, state.profile.memory.total_mb);
            let _ = write_ndjson_line(
                writer,
                &oktin_ipc::format_governor_status(
                    &req.id,
                    plan.mode.as_str(),
                    plan.trim_level.as_str(),
                    plan.prefill_chunk,
                    plan.yield_ms,
                    plan.psi_mem_some,
                    plan.thermal_c,
                ),
            );
        }
        Method::GovernorStatus => {
            let mode = state
                .governor_mode
                .lock()
                .map(|g| *g)
                .unwrap_or(oktin_hw::governor::GovernorMode::Auto);
            let plan = oktin_hw::governor::sample_live_plan(mode, state.profile.memory.total_mb);
            let _ = write_ndjson_line(
                writer,
                &oktin_ipc::format_governor_status(
                    &req.id,
                    plan.mode.as_str(),
                    plan.trim_level.as_str(),
                    plan.prefill_chunk,
                    plan.yield_ms,
                    plan.psi_mem_some,
                    plan.thermal_c,
                ),
            );
        }
        Method::SessionConfig => {
            let mut cfg = oktin_core::cpu_engine::SamplingConfig::default();
            let mut req_json_mode: Option<bool> = None;
            if let Some(spec) = req.prompt.as_deref() {
                for pair in spec.split(';') {
                    if let Some((k, v)) = pair.split_once('=') {
                        match k.trim() {
                            "temperature" => {
                                if let Ok(f) = v.trim().parse::<f32>() {
                                    cfg.temperature = f.clamp(0.0, 2.0);
                                }
                            }
                            "top_p" => {
                                if let Ok(f) = v.trim().parse::<f32>() {
                                    cfg.top_p = f.clamp(0.01, 1.0);
                                }
                            }
                            "top_k" => {
                                if let Ok(n) = v.trim().parse::<usize>() {
                                    cfg.top_k = n;
                                }
                            }
                            "repeat_penalty" => {
                                if let Ok(f) = v.trim().parse::<f32>() {
                                    cfg.repeat_penalty = f.clamp(1.0, 2.0);
                                }
                            }
                            "seed" => {
                                if let Ok(s) = v.trim().parse::<u64>() {
                                    cfg.seed = s;
                                }
                            }
                            "max_tokens" | "num_predict" => {
                                if let Ok(m) = v.trim().parse::<usize>() {
                                    cfg.max_tokens = m.clamp(1, 2048);
                                }
                            }
                            "json_mode" => {
                                req_json_mode = Some(matches!(v.trim(), "1" | "true"));
                            }
                            _ => {}
                        }
                    }
                }
            }
            if let Some(jm) = req_json_mode {
                state.json_mode.store(jm, Ordering::SeqCst);
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock() {
                if let Some(ref mut ce) = *cq {
                    ce.set_sampling(cfg);
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(mut cg) = state.cuda_engine.lock() {
                    if let Some(ref mut ce) = *cg {
                        ce.set_sampling(cfg);
                    }
                }
                if let Ok(mut dg) = state.draft_cuda_engine.lock() {
                    if let Some(ref mut de) = *dg {
                        de.set_sampling(cfg);
                    }
                }
            }
            let _ = write_ndjson_line(writer, &format_pong(&req.id));
        }
        Method::InferCancel => {
            let target = req.target_id.as_deref().unwrap_or("");
            if target.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(&req.id, "missing_target_id", "target_id is required"),
                );
                return;
            }
            let cancelled = state.cancel_request(target);
            if cancelled {
                let _ = write_ndjson_line(writer, &format_cancelled(&req.id, target));
            } else {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(
                        &req.id,
                        "not_found",
                        &format!("active request '{target}' not found"),
                    ),
                );
            }
        }
        Method::InferStream => {
            let prompt = req.prompt.as_deref().unwrap_or("");
            if prompt.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(&req.id, "missing_prompt", "prompt is required"),
                );
                return;
            }

            let cancel_flag = state.register_request(&req.id);
            let started = Instant::now();
            // Acquire a scheduler slot (RAII release on exit/cancel/panic).
            if let Err(reason) = state.batch_scheduler.enqueue(BatchTicket {
                request_id: req.id.clone(),
                tenant_id: "local".to_string(),
                prompt_tokens: prompt.len().div_ceil(4),
                max_new_tokens: 512,
            }) {
                state.unregister_request(&req.id);
                let _ = write_ndjson_line(writer, &format_error(&req.id, "busy", reason));
                return;
            }
            let _slot_guards = {
                #[cfg(feature = "cuda")]
                {
                    if let Ok(cg) = state.cuda_engine.lock() {
                        if let Some(ref ce) = *cg {
                            ce.admit_batch_slots(&state.batch_scheduler)
                        } else {
                            state.batch_scheduler.admit_next_batch()
                        }
                    } else {
                        state.batch_scheduler.admit_next_batch()
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    state.batch_scheduler.admit_next_batch()
                }
            };

            let token_ids = if let Some(tok) = &state.tokenizer {
                let rs = state.arch_desc.chat_role_start;
                if (!rs.is_empty() && prompt.contains(rs)) || prompt.contains("<|im_start|>") {
                    // Already formatted as multi-turn chat prompt; do not double-wrap.
                    tok.encode_with_special(prompt)
                } else {
                    let formatted = if tok.has_special_tokens("<|im_start|>", "<|im_end|>") {
                        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
                    } else {
                        prompt.to_string()
                    };
                    tok.encode_with_special(&formatted)
                }
            } else {
                tokenize_words(prompt)
            };

            if let Some(loader) = &state.model {
                // Consume json_mode once per InferStream across both CPU and CUDA paths
                // so a CPU-only build never leaves the flag stuck on.
                #[cfg_attr(not(feature = "cuda"), allow(unused_mut, unused_variables))]
                let mut json_constraint = state
                    .json_mode
                    .swap(false, Ordering::SeqCst)
                    .then(oktin_core::grammar::JsonConstraint::object);
                let eos_id = state
                    .tokenizer
                    .as_ref()
                    .and_then(|t| t.encode_special("<|im_end|>").or_else(|| t.eos_token_id()))
                    .or_else(|| loader.metadata().eos_token_id);

                #[cfg(feature = "cuda")]
                {
                    let avail_ram_mb = oktin_hw::available_ram_mb();
                    if let Ok(mut cg) = state.cuda_engine.lock() {
                        if let Some(ref mut ce) = *cg {
                            if avail_ram_mb < 512 {
                                let freed = ce.trim_memory();
                                eprintln!(
                                    "[pressure] low host RAM ({avail_ram_mb} MB available); auto-trimmed {:.1} MiB KV/scratch",
                                    freed as f64 / (1024.0 * 1024.0)
                                );
                            }
                            ce.set_governor_hints(
                                state.live_prefill_chunk.load(Ordering::Relaxed),
                                state.live_yield_ms.load(Ordering::Relaxed),
                            );
                            let mut ttft_ms: u64 = 0;
                            let mut first = true;
                            let mut cancelled = false;
                            let max_new = ce.sampling.max_tokens.clamp(1, 2048);
                            let mut draft_guard = if ce.sampling.temperature <= 0.0 {
                                state.draft_cuda_engine.lock().ok()
                            } else {
                                None
                            };
                            let gpu_res = if let Some(draft) =
                                draft_guard.as_mut().and_then(|g| g.as_mut())
                            {
                                let draft_k = state.speculative_k.load(Ordering::SeqCst);
                                ce.generate_speculative_stream(
                                    draft,
                                    &token_ids,
                                    max_new,
                                    eos_id,
                                    draft_k,
                                    |tok_id| {
                                        if cancel_flag.load(Ordering::SeqCst) {
                                            cancelled = true;
                                            return false;
                                        }
                                        if first {
                                            ttft_ms = started.elapsed().as_millis() as u64;
                                            first = false;
                                        }
                                        let piece = if let Some(tok) = &state.tokenizer {
                                            tok.decode(&[tok_id])
                                        } else {
                                            format!("<tok{tok_id}> ")
                                        };
                                        emit_delta_checked(
                                            writer,
                                            &req.id,
                                            &piece,
                                            &mut json_constraint,
                                        )
                                    },
                                )
                                .map(|(c, p, o, stats)| {
                                    if stats.proposed > 0 {
                                        eprintln!(
                                            "[spec] rounds={} proposed={} accepted={} ({:.1}%) avg_emit={:.2}",
                                            stats.rounds,
                                            stats.proposed,
                                            stats.accepted,
                                            stats.acceptance_rate() * 100.0,
                                            stats.avg_tokens_per_round(),
                                        );
                                    }
                                    (c, p, o)
                                })
                            } else {
                                ce.generate_stream_with_cancel(
                                    &token_ids,
                                    max_new,
                                    eos_id,
                                    &mut || cancel_flag.load(Ordering::SeqCst),
                                    |tok_id| {
                                        if cancel_flag.load(Ordering::SeqCst) {
                                            cancelled = true;
                                            return false;
                                        }
                                        if first {
                                            ttft_ms = started.elapsed().as_millis() as u64;
                                            first = false;
                                        }
                                        let piece = if let Some(tok) = &state.tokenizer {
                                            tok.decode(&[tok_id])
                                        } else {
                                            format!("<tok{tok_id}> ")
                                        };
                                        emit_delta_checked(
                                            writer,
                                            &req.id,
                                            &piece,
                                            &mut json_constraint,
                                        )
                                    },
                                )
                            };
                            if cancel_flag.load(Ordering::SeqCst) {
                                cancelled = true;
                            }
                            state.unregister_request(&req.id);
                            if cancelled {
                                let _ =
                                    write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                                return;
                            }
                            match gpu_res {
                                Ok((cached_tokens, _new_prefill, output_tokens)) => {
                                    let total_s = started.elapsed().as_secs_f32();
                                    let total_ms = (total_s * 1000.0) as f64;
                                    let decode_ms = (total_ms - ttft_ms as f64).max(0.0);
                                    let kv_hit_pct = if token_ids.is_empty() {
                                        0.0
                                    } else {
                                        (cached_tokens as f64 / token_ids.len() as f64) * 100.0
                                    };
                                    append_daemon_run_receipt(RunReceipt {
                                        ts_unix_ms: std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .map(|d| d.as_millis() as u64)
                                            .unwrap_or(0),
                                        model: req.model.clone().unwrap_or_default(),
                                        quant: "Q4_G64".to_string(),
                                        kv_mode: "k8v4".to_string(),
                                        backend: "cuda".to_string(),
                                        prompt_tokens: token_ids.len(),
                                        cached_tokens,
                                        output_tokens,
                                        load_ms: 0.0,
                                        ttft_ms: ttft_ms as f64,
                                        decode_ms,
                                        decode_tps: RunReceipt::compute_decode_tps(
                                            output_tokens,
                                            total_s,
                                            ttft_ms,
                                        )
                                            as f64,
                                        kv_hit_pct,
                                        rss_mb: 0,
                                        vram_mb: 0,
                                        stop_reason: "completed".to_string(),
                                    });
                                    let _ = write_ndjson_line(
                                        writer,
                                        &format_done(
                                            &req.id,
                                            TokenUsage {
                                                prompt_tokens: token_ids.len() as u64,
                                                cached_tokens: cached_tokens as u64,
                                                output_tokens: output_tokens as u64,
                                                ttft_ms,
                                            },
                                        ),
                                    );
                                }
                                Err(err) => {
                                    let _ = write_ndjson_line(
                                        writer,
                                        &format_error(&req.id, "cuda_error", &err.to_string()),
                                    );
                                }
                            }
                            return;
                        }
                    }
                }

                if let Ok(mut bg) = state.backend_engine.lock() {
                    if let Some(ref mut be) = *bg {
                        let mut output_tokens: usize = 0;
                        let mut cancelled = false;
                        match be.prefill(&token_ids) {
                            Ok(mut logits) => {
                                let ttft_ms = started.elapsed().as_millis() as u64;
                                let max_new = 512usize;
                                let mut pos = token_ids.len();
                                for _ in 0..max_new {
                                    if cancel_flag.load(Ordering::SeqCst) {
                                        cancelled = true;
                                        break;
                                    }
                                    let next_id = logits
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, v)| v.is_finite())
                                        .max_by(|a, b| a.1.total_cmp(b.1))
                                        .map(|(i, _)| i as u32)
                                        .unwrap_or(0);
                                    output_tokens += 1;
                                    let piece = if let Some(tok) = &state.tokenizer {
                                        tok.decode(&[next_id])
                                    } else {
                                        format!("<tok{next_id}> ")
                                    };
                                    if !emit_delta_checked(
                                        writer,
                                        &req.id,
                                        &piece,
                                        &mut json_constraint,
                                    ) {
                                        cancelled = true;
                                        break;
                                    }
                                    if eos_id == Some(next_id) {
                                        break;
                                    }
                                    match be.decode_step(next_id, pos) {
                                        Ok(l) => {
                                            logits = l;
                                            pos += 1;
                                        }
                                        Err(err) => {
                                            let _ = write_ndjson_line(
                                                writer,
                                                &format_error(&req.id, &err.code, &err.message),
                                            );
                                            state.unregister_request(&req.id);
                                            return;
                                        }
                                    }
                                }
                                state.unregister_request(&req.id);
                                if cancelled {
                                    let _ = write_ndjson_line(
                                        writer,
                                        &format_cancelled(&req.id, &req.id),
                                    );
                                } else {
                                    let _ = write_ndjson_line(
                                        writer,
                                        &format_done(
                                            &req.id,
                                            TokenUsage {
                                                prompt_tokens: token_ids.len() as u64,
                                                cached_tokens: 0,
                                                output_tokens: output_tokens as u64,
                                                ttft_ms,
                                            },
                                        ),
                                    );
                                }
                            }
                            Err(err) => {
                                state.unregister_request(&req.id);
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, &err.code, &err.message),
                                );
                            }
                        }
                        return;
                    }
                }

                if let Ok(mut cq) = state.cpu_q4_engine.lock() {
                    if let Some(ref mut ce) = *cq {
                        ce.set_governor_hints(
                            state.live_prefill_chunk.load(Ordering::Relaxed),
                            state.live_yield_ms.load(Ordering::Relaxed),
                        );
                        let mut ttft_ms: u64 = 0;
                        let mut first = true;
                        let mut cancelled = false;
                        let max_new = ce.sampling.max_tokens.clamp(1, 2048);
                        let (cached_tokens, _new_prefill, output_tokens) =
                            ce.generate_stream(&token_ids, max_new, eos_id, |tok_id| {
                                if cancel_flag.load(Ordering::SeqCst) {
                                    cancelled = true;
                                    return false;
                                }
                                if first {
                                    ttft_ms = started.elapsed().as_millis() as u64;
                                    first = false;
                                }
                                let piece = if let Some(tok) = &state.tokenizer {
                                    tok.decode(&[tok_id])
                                } else {
                                    format!("<tok{tok_id}> ")
                                };
                                emit_delta_checked(writer, &req.id, &piece, &mut json_constraint)
                            });
                        state.unregister_request(&req.id);
                        if cancelled {
                            let _ = write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                        } else {
                            let total_s = started.elapsed().as_secs_f32();
                            let total_ms = (total_s * 1000.0) as f64;
                            let decode_ms = (total_ms - ttft_ms as f64).max(0.0);
                            let kv_hit_pct = if token_ids.is_empty() {
                                0.0
                            } else {
                                (cached_tokens as f64 / token_ids.len() as f64) * 100.0
                            };
                            append_daemon_run_receipt(RunReceipt {
                                ts_unix_ms: std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .map(|d| d.as_millis() as u64)
                                    .unwrap_or(0),
                                model: req.model.clone().unwrap_or_default(),
                                quant: "Q4_G64".to_string(),
                                kv_mode: "k8v4".to_string(),
                                backend: "cpu".to_string(),
                                prompt_tokens: token_ids.len(),
                                cached_tokens,
                                output_tokens,
                                load_ms: 0.0,
                                ttft_ms: ttft_ms as f64,
                                decode_ms,
                                decode_tps: RunReceipt::compute_decode_tps(
                                    output_tokens,
                                    total_s,
                                    ttft_ms,
                                ) as f64,
                                kv_hit_pct,
                                rss_mb: (ce.memory_bytes() / (1024 * 1024)) as u64,
                                vram_mb: 0,
                                stop_reason: "completed".to_string(),
                            });
                            let _ = write_ndjson_line(
                                writer,
                                &format_done(
                                    &req.id,
                                    TokenUsage {
                                        prompt_tokens: token_ids.len() as u64,
                                        cached_tokens: cached_tokens as u64,
                                        output_tokens: output_tokens as u64,
                                        ttft_ms,
                                    },
                                ),
                            );
                        }
                        return;
                    }
                }

                let mut engine_guard = match state.engine.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, "engine_lock_error", "failed to acquire engine"),
                        );
                        state.unregister_request(&req.id);
                        return;
                    }
                };
                let mut ttft_ms: u64 = 0;
                let mut first = true;
                let mut cancelled = false;
                let layer_streaming = matches!(
                    state.profile.policy.madvise,
                    oktin_hw::MadviseHint::Sequential
                );

                let stream_res = engine_guard.generate_stream_with_loader(
                    loader.as_ref(),
                    None,
                    &state.model_name,
                    &token_ids,
                    512,
                    eos_id,
                    layer_streaming,
                    |tok_id| {
                        if cancel_flag.load(Ordering::SeqCst) {
                            cancelled = true;
                            return false;
                        }
                        if first {
                            ttft_ms = started.elapsed().as_millis() as u64;
                            first = false;
                        }
                        let piece = if let Some(tok) = &state.tokenizer {
                            tok.decode(&[tok_id])
                        } else {
                            format!("<tok{tok_id}> ")
                        };
                        emit_delta_checked(writer, &req.id, &piece, &mut json_constraint)
                    },
                );

                state.unregister_request(&req.id);

                if cancelled {
                    let _ = write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                    return;
                }

                match stream_res {
                    Ok((cached_tokens, _new_prefill, output_tokens)) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_done(
                                &req.id,
                                TokenUsage {
                                    prompt_tokens: token_ids.len() as u64,
                                    cached_tokens: cached_tokens as u64,
                                    output_tokens: output_tokens as u64,
                                    ttft_ms,
                                },
                            ),
                        );
                    }
                    Err(EngineError::PreFlightBudgetExceeded {
                        estimated_mb,
                        budget_mb,
                        suggestion,
                    }) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_preflight_rejected(
                                &req.id,
                                &format!(
                                    "ram_budget_exceeded (estimated {estimated_mb} MB > budget {budget_mb} MB)"
                                ),
                                suggestion,
                            ),
                        );
                    }
                    Err(err) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, "engine_forward_error", &err.to_string()),
                        );
                    }
                }
                return;
            }

            state.unregister_request(&req.id);
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "no_model_loaded",
                    "No model weights loaded. Start daemon with --model <name|path> or install one with 'oktin pull <hf-repo>'.",
                ),
            );
        }
        Method::Unknown(other) => {
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "unknown_method",
                    &format!("unsupported method '{other}'"),
                ),
            );
        }
    }
}

fn write_ndjson_line(writer: &Arc<Mutex<IpcStream>>, line: &str) -> std::io::Result<()> {
    let mut guard = writer
        .lock()
        .map_err(|_| std::io::Error::other("writer mutex poisoned"))?;
    guard.write_all(line.as_bytes())?;
    guard.write_all(b"\n")?;
    guard.flush()?;
    Ok(())
}

pub fn load_optional_model(path: Option<&Path>) -> Result<(Option<MappedModel>, String), String> {
    match path {
        Some(p) => {
            let mapped = MappedModel::open(p).map_err(|e| format!("failed to load model: {e}"))?;
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom-model")
                .to_string();
            Ok((Some(mapped), name))
        }
        None => Ok((None, "oktin-v0.1".to_string())),
    }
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
    if p.is_dir() {
        if let Some(target) = find_tensor_file_in_dir(p) {
            return Some(target);
        }
    }

    // Check ~/.local/share/oktin/models/<name_or_path>
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let base = Path::new(&home).join(".local/share/oktin/models");
        let candidate_dir = base.join(name_or_path);
        if candidate_dir.is_dir() {
            if let Some(target) = find_tensor_file_in_dir(&candidate_dir) {
                return Some(target);
            }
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
            if path.is_file() {
                if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                    if ext == "safetensors" || ext == "oktin" {
                        return Some(path);
                    }
                }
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
        } else if path.is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if ext == "safetensors" || ext == "oktin" {
                    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    let stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&name)
                        .to_string();
                    out.push((stem, path, size));
                }
            }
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
