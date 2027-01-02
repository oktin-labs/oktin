pub const DISPLAY_VERSION: &str = env!("OKTIN_DISPLAY_VERSION");

pub mod batching;
pub mod calibrate;
pub mod cold_load;
pub mod cuda_loader;
mod loop_guard;
pub mod noise_shed;
pub mod profiles;
pub mod progress;
pub mod rocm_loader;
pub mod telemetry;

use oktin_core::{CoreError, TransformerEngine};
use oktin_hw::HardwareProfile;
use oktin_ipc::{
    IpcError, IpcServer, IpcStream, Method, ModelDescriptor, Request, TokenUsage, format_cancelled,
    format_delta_into, format_done, format_error, format_models_list, format_pong,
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

/// Plan returned by [`ResidentPrefixBridge::prepare`] before resident prefill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentPrefixPlan {
    /// Block-aligned number of leading prompt tokens safe to reuse (`0` when cold,
    /// cross-session, tombstoned at block 0, or disabled by ZDR).
    pub prefix_reuse_len: usize,
    /// Number of stale trailing blocks tombstoned by this transition.
    pub tombstoned_blocks: usize,
    /// Monotonic invalidation epoch captured at `prepare`; checked on `commit` to ignore
    /// completions that raced with `SessionClear`, `Trim`, model reload, or ZDR changes.
    pub epoch: u64,
}

/// Phase 2A exact prefix-split + tombstone coordinator bridging `oktin-kv`
/// (`RadixPrefixTree` + `KvCacheManager`) into resident CPU and CUDA engines.
pub struct ResidentPrefixBridge {
    kv: oktin_kv::KvCacheManager,
    paged: oktin_kv::paged::PagedKvAllocator,
    active_paged_table: oktin_kv::paged::PagedBlockTable,
    block_cache: oktin_kv::block_hash::BlockPrefixCache,
    active_session: Option<u64>,
    active_blocks: Vec<(u64, u64)>,
    max_radix_tokens: usize,
    epoch: u64,
}

impl Default for ResidentPrefixBridge {
    fn default() -> Self {
        Self::new(16, 65_536)
    }
}

impl ResidentPrefixBridge {
    pub fn new(block_size: usize, max_radix_tokens: usize) -> Self {
        let bsz = block_size.max(1);
        let max_rad = max_radix_tokens.max(bsz);
        let max_blocks = (max_rad / bsz).max(1);
        Self {
            kv: oktin_kv::KvCacheManager::new(
                bsz,
                oktin_kv::KvQuantization::F32,
                16 * 1024 * 1024,
                16 * 1024 * 1024,
                None,
            ),
            paged: oktin_kv::paged::PagedKvAllocator::new(max_blocks, bsz),
            active_paged_table: oktin_kv::paged::PagedBlockTable {
                block_ids: Vec::new(),
                total_tokens: 0,
            },
            block_cache: oktin_kv::block_hash::BlockPrefixCache::new(
                bsz,
                max_blocks,
                false,
                oktin_kv::process_boot_nonce(),
            ),
            active_session: None,
            active_blocks: Vec::new(),
            max_radix_tokens: max_rad,
            epoch: 0,
        }
    }

    #[inline]
    pub fn is_enabled(zdr: &ZdrPolicy) -> bool {
        zdr.mode == ZdrMode::Standard && zdr.allow_prefix_cache
    }

    /// Validates reusable prefix length for `(session_key, tokens)` and tombstones any
    /// modified trailing blocks immediately. Strictly disabled unless
    /// `zdr.mode == ZdrMode::Standard && zdr.allow_prefix_cache`.
    #[inline(never)]
    pub fn prepare(
        &mut self,
        zdr: &ZdrPolicy,
        session_key: u64,
        tokens: &[u32],
    ) -> ResidentPrefixPlan {
        if !Self::is_enabled(zdr) {
            self.block_cache.set_enabled(false);
            self.clear_all();
            return ResidentPrefixPlan {
                epoch: self.epoch,
                ..Default::default()
            };
        }
        self.block_cache.set_enabled(true);
        let block_match = self.block_cache.lookup_prefix(session_key, tokens);
        let block_sz = self.kv.block_size();
        let new_blocks = self.kv.prefix_block_hashes_128(session_key, tokens);
        if self.active_session != Some(session_key) {
            self.active_session = None;
            self.active_blocks.clear();
            return ResidentPrefixPlan {
                epoch: self.epoch,
                ..Default::default()
            };
        }

        let first_diff = self
            .active_blocks
            .iter()
            .zip(new_blocks.iter())
            .take_while(|(a, (b, _))| *a == b)
            .count();

        let mut tombstoned_blocks = 0usize;
        if first_diff < self.active_blocks.len() {
            let stale: Vec<(u64, u64)> = self.active_blocks[first_diff..].to_vec();
            // `invalidate_from_slot` tombstones `stale[0]` and all prefix-chained descendants.
            let _ = self.kv.radix_invalidate_from_slot(session_key, stale[0].0);
            tombstoned_blocks = self.kv.tombstone_blocks(&stale);
            self.active_blocks.truncate(first_diff);
        }

        let kv_live_tokens = self.kv.lookup_prefix_session_len(session_key, tokens);
        let max_aligned = (tokens.len().saturating_sub(1) / block_sz) * block_sz;
        let block_cache_tokens = block_match.matched_blocks.saturating_mul(block_sz);
        let mut prefix_reuse_len = (first_diff * block_sz).min(kv_live_tokens).min(max_aligned);
        if block_cache_tokens > 0 {
            prefix_reuse_len = prefix_reuse_len.min(block_cache_tokens);
        }

        ResidentPrefixPlan {
            prefix_reuse_len,
            tombstoned_blocks,
            epoch: self.epoch,
        }
    }

    /// Records the committed resident prompt blocks after prefill completes cleanly,
    /// skipping commit if an invalidation/clear raced with the in-flight request (`epoch` mismatch).
    #[inline(never)]
    pub fn commit(
        &mut self,
        zdr: &ZdrPolicy,
        session_key: u64,
        expected_epoch: u64,
        tokens: &[u32],
    ) {
        if !Self::is_enabled(zdr) || self.epoch != expected_epoch {
            if !Self::is_enabled(zdr) {
                self.block_cache.set_enabled(false);
            }
            return;
        }
        self.block_cache.set_enabled(true);
        let block_sz = self.kv.block_size();
        let new_blocks = self.kv.prefix_block_hashes_128(session_key, tokens);
        for (idx, &(key, tok_count)) in new_blocks.iter().enumerate() {
            let end = (idx + 1) * block_sz;
            if !self.kv.has_block_128(key) {
                self.kv
                    .insert_block_meta_128(key, tok_count, oktin_kv::KvBlockRole::History);
            }
            self.kv
                .radix_insert_for_session(session_key, &tokens[..end], key.0);
        }
        let _ = self.kv.radix_evict_to_budget(self.max_radix_tokens);
        for &old_id in &self.active_paged_table.block_ids {
            let _ = self.block_cache.evict_block(old_id);
        }
        self.paged.deallocate(&mut self.active_paged_table, false);
        if let Ok(table) = self.paged.allocate_seq(tokens.len()) {
            let mut prefix_hash = None;
            for (idx, &block_id) in table.block_ids.iter().enumerate() {
                let start = idx * block_sz;
                let end = start + block_sz;
                if end <= tokens.len() {
                    prefix_hash = self.block_cache.register_block(
                        prefix_hash,
                        session_key,
                        &tokens[start..end],
                        block_id,
                    );
                }
            }
            self.active_paged_table = table;
        }
        self.active_session = Some(session_key);
        self.active_blocks = new_blocks.into_iter().map(|(k, _)| k).collect();
    }

    /// Clears only the active resident slot tracking (e.g., on cancelled/errored prefill).
    pub fn clear_active(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.active_session = None;
        self.active_blocks.clear();
    }

    /// Invalidates all cached prefix state for `session_key` (e.g., `Method::SessionClear`).
    pub fn invalidate_session(&mut self, session_key: u64) {
        self.epoch = self.epoch.wrapping_add(1);
        let _ = self.kv.radix_invalidate_session(session_key);
        let _ = self.block_cache.invalidate_session(session_key);
        if self.active_session == Some(session_key) {
            let stale = std::mem::take(&mut self.active_blocks);
            let _ = self.kv.tombstone_blocks(&stale);
            self.paged.deallocate(&mut self.active_paged_table, true);
            self.active_session = None;
        }
    }

    /// Clears and tombstones all resident prefix state across every session
    /// (e.g., `Method::Trim`, model reload, governor auto-trim, or ZDR Strict).
    #[inline(never)]
    pub fn clear_all(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.active_session = None;
        self.active_blocks.clear();
        self.block_cache.set_enabled(false);
        self.block_cache.purge_all();
        self.paged.deallocate(&mut self.active_paged_table, true);
        let _ = self.kv.tombstone_all();
    }

    pub fn cached_radix_tokens(&self) -> usize {
        self.kv.radix_cached_tokens()
    }

    pub fn paged_stats(&self) -> oktin_kv::paged::PagedKvStats {
        self.paged.stats()
    }

    pub fn block_prefix_stats(&self) -> oktin_kv::block_hash::BlockPrefixStats {
        self.block_cache.stats()
    }

    /// Registers an immutable server-configured system prompt in the static ZDR-safe tier.
    pub fn register_static_system_prompt(&mut self, tokens: &[u32]) -> usize {
        let block_sz = self.kv.block_size();
        let mut prefix_hash = None;
        let mut registered = 0usize;
        for (idx, chunk) in tokens.chunks_exact(block_sz).enumerate() {
            if let Some(h) = self
                .block_cache
                .register_static_system_block(prefix_hash, chunk, idx)
            {
                prefix_hash = Some(h);
                registered += 1;
            }
        }
        registered
    }

    /// Looks up consecutive static system prompt blocks (safe even under `ZdrMode::Strict`).
    pub fn lookup_static_system_prompt(&mut self, tokens: &[u32]) -> usize {
        self.block_cache
            .lookup_static_system_prefix(tokens)
            .matched_blocks
            .saturating_mul(self.kv.block_size())
    }

    /// Registers request-local ephemeral prefix blocks scoped strictly to `request_id`.
    pub fn register_ephemeral_request_blocks(&mut self, request_id: u64, tokens: &[u32]) -> usize {
        let block_sz = self.kv.block_size();
        let mut prefix_hash = None;
        let mut registered = 0usize;
        for (idx, chunk) in tokens.chunks_exact(block_sz).enumerate() {
            if let Some(h) =
                self.block_cache
                    .register_ephemeral_block(request_id, prefix_hash, chunk, idx)
            {
                prefix_hash = Some(h);
                registered += 1;
            }
        }
        registered
    }

    /// Looks up request-local ephemeral prefix blocks scoped strictly to `request_id`.
    pub fn lookup_ephemeral_request_prefix(&mut self, request_id: u64, tokens: &[u32]) -> usize {
        self.block_cache
            .lookup_ephemeral_prefix(request_id, tokens)
            .matched_blocks
            .saturating_mul(self.kv.block_size())
    }

    /// Deterministically wipes and volatile-zeroizes all ephemeral blocks for `request_id`.
    pub fn wipe_ephemeral_request(&mut self, request_id: u64) -> usize {
        self.block_cache.wipe_ephemeral_request(request_id)
    }
}

/// RAII guard binding an in-flight daemon request to `ContinuousScheduler` and
/// request-local ephemeral prefix teardown. Guarantees zero KV block leaks and
/// deterministic volatile zeroization on completion, cancellation, error, or panic.
pub struct ContinuousSeqGuard<'a> {
    state: &'a DaemonState,
    seq_id: u64,
    admitted: bool,
    completed: bool,
    selected_bucket: Option<usize>,
}

impl<'a> ContinuousSeqGuard<'a> {
    pub fn seq_id(&self) -> u64 {
        self.seq_id
    }

    pub fn selected_bucket(&self) -> Option<usize> {
        self.selected_bucket
    }

    /// Marks the sequence completed in `ContinuousScheduler` and releases its KV blocks.
    pub fn mark_completed(&mut self) {
        if self.completed {
            return;
        }
        self.completed = true;
        if self.admitted
            && let Ok(mut sched) = self.state.continuous_scheduler.lock()
        {
            let batch = oktin_scheduler::continuous::StepBatch {
                is_prefill: false,
                seq_ids: vec![self.seq_id],
                scheduled_tokens: vec![0],
            };
            let _ = sched.postprocess_step(&batch, &[self.seq_id]);
        }
        if let Ok(mut rp) = self.state.resident_prefix.lock() {
            let _ = rp.wipe_ephemeral_request(self.seq_id);
        }
    }
}

impl Drop for ContinuousSeqGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            if self.admitted
                && let Ok(mut sched) = self.state.continuous_scheduler.lock()
            {
                let _ = sched.cancel_sequence(self.seq_id);
            }
            if let Ok(mut rp) = self.state.resident_prefix.lock() {
                let _ = rp.wipe_ephemeral_request(self.seq_id);
            }
        }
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
    pub resident_prefix: Mutex<ResidentPrefixBridge>,
    #[cfg(feature = "cuda")]
    pub cuda: CudaRuntimeState,
    pub json_mode: AtomicBool,
    pub speculative_ngram: AtomicBool,
    pub speculative_adaptive: AtomicBool,
    pub(crate) inference: telemetry::InferenceTelemetry,
    pub speculative_k: AtomicUsize,
    pending_session_configs: Mutex<HashMap<(u64, String), String>>,
    pub governor_mode: Mutex<oktin_hw::governor::GovernorMode>,
    pub live_prefill_chunk: AtomicUsize,
    pub live_yield_ms: AtomicU64,
    pub live_trim_level: AtomicU8,
    active_requests: Mutex<HashMap<String, (u64, Arc<AtomicBool>)>>,
    pub batch_scheduler: BatchScheduler,
    pub continuous_scheduler: Mutex<oktin_scheduler::continuous::ContinuousScheduler>,
    pub next_seq_id: AtomicU64,
    pub model_context: AtomicUsize,
    pub snapshots: std::sync::OnceLock<oktin_backend::PrefixSnapshots>,
    pub batching: std::sync::OnceLock<batching::BatchService>,
    pub profiles: Mutex<profiles::ModelProfileRegistry>,
    pub arch_desc: oktin_loader::arch::ArchDescriptor,
    pub zdr: ZdrPolicy,
    pub shed_noise: bool,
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
        let initial_mode = oktin_hw::governor::GovernorMode::Auto;
        let initial_plan =
            oktin_hw::governor::sample_live_plan(initial_mode, profile.memory.total_mb);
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
            resident_prefix: Mutex::new(ResidentPrefixBridge::default()),
            #[cfg(feature = "cuda")]
            cuda: CudaRuntimeState::new(),
            json_mode: AtomicBool::new(false),
            speculative_ngram: AtomicBool::new(false),
            speculative_adaptive: AtomicBool::new(false),
            inference: telemetry::InferenceTelemetry::default(),
            speculative_k: AtomicUsize::new(4),
            pending_session_configs: Mutex::new(HashMap::new()),
            governor_mode: Mutex::new(initial_mode),
            live_prefill_chunk: AtomicUsize::new(initial_plan.prefill_chunk),
            live_yield_ms: AtomicU64::new(initial_plan.yield_ms),
            live_trim_level: AtomicU8::new(initial_plan.trim_level.as_u8()),
            active_requests: Mutex::new(HashMap::new()),
            batch_scheduler: BatchScheduler::new(1, 32),
            continuous_scheduler: Mutex::new(
                oktin_scheduler::continuous::ContinuousScheduler::new(
                    oktin_scheduler::continuous::ContinuousSchedulerConfig {
                        max_num_seqs: 1,
                        max_num_batched_tokens: 2048,
                        max_queue_depth: 32,
                        total_kv_blocks: 256,
                        block_size: 16,
                    },
                ),
            ),
            next_seq_id: AtomicU64::new(1),
            snapshots: std::sync::OnceLock::new(),
            batching: std::sync::OnceLock::new(),
            model_context: AtomicUsize::new(0),
            profiles: Mutex::new(profile_registry),
            arch_desc,
            zdr: ZdrPolicy::strict(),
            shed_noise: false,
            load_ms: AtomicU64::new(0),
        }
    }

    /// Updates the active ZDR policy. Note that `Strict` and `Ephemeral` unconditionally
    /// block disk KV spill, `runs.jsonl` telemetry, and cross-request prefix cache reuse.
    /// Admits an inference request into `continuous_scheduler` with an RAII lifecycle guard
    /// that guarantees KV block reclamation and ephemeral prefix zeroization on exit.
    pub fn admit_continuous_seq(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> ContinuousSeqGuard<'_> {
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        let mut admitted = false;
        let mut selected_bucket = None;
        if let Ok(mut sched) = self.continuous_scheduler.lock()
            && sched
                .add_sequence(seq_id, prompt_tokens.max(1), max_new_tokens.max(1))
                .is_ok()
        {
            admitted = true;
            // Initial admission step; full step-level batching will consume the returned StepBatch.
            let _ = sched.schedule_step();
            let active = sched.stats().running.max(1);
            selected_bucket = [1usize, 2, 4, 8].into_iter().find(|&b| b >= active);
        }
        ContinuousSeqGuard {
            state: self,
            seq_id,
            admitted,
            completed: false,
            selected_bucket,
        }
    }

    pub fn set_zdr_policy(&mut self, zdr: ZdrPolicy) {
        if !ResidentPrefixBridge::is_enabled(&zdr) || !zdr.allow_kv_spill {
            self.snapshots.take();
            if let Some(service) = self.batching.get() {
                service.revoke_snapshots();
            }
        }
        if let Ok(mut eng) = self.engine.lock() {
            eng.set_allow_prefix_cache(zdr.allow_prefix_cache);
        }
        if !ResidentPrefixBridge::is_enabled(&zdr) {
            if let Ok(mut rp) = self.resident_prefix.lock() {
                rp.clear_all();
            }
            if let Ok(mut cpu_guard) = self.cpu_q4_engine.lock()
                && let Some(ce) = cpu_guard.as_mut()
            {
                ce.clear_kv();
                if zdr.mode != oktin_protocol::ZdrMode::Standard {
                    ce.configure_moe_prewarm(0, zdr.mode);
                }
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(mut cuda_guard) = self.cuda.engine.lock()
                    && let Some(ce) = cuda_guard.as_mut()
                {
                    ce.clear_kv();
                }
                if let Ok(mut draft_guard) = self.cuda.draft_engine.lock()
                    && let Some(de) = draft_guard.as_mut()
                {
                    de.clear_kv();
                }
            }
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
            let mut last_qos: Option<(oktin_hw::governor::GovernorMode, bool)> = None;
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

                // Re-apply OS QoS on mode or desktop-pressure transitions so EcoQoS never
                // stays stuck after startup load clears or mode switches to Dedicated.
                let qos_key = (mode, plan.desktop_pressured);
                if last_qos != Some(qos_key)
                    && oktin_hw::governor::try_apply_os_qos_with_pressure(
                        mode,
                        plan.desktop_pressured,
                    )
                {
                    last_qos = Some(qos_key);
                }

                if plan.trim_level != last_trim_level
                    && let Ok(mut cq) = state.cpu_q4_engine.try_lock()
                    && let Some(ref mut ce) = *cq
                {
                    ce.set_trim_level(plan.trim_level);
                    last_trim_level = plan.trim_level;
                }

                // Auto-trim host RAM scratch/KV strictly on host memory pressure (`memory_trim_level`),
                // preserving GPU VRAM KV caches and captured CUDA graphs (VRAM trim is reserved
                // for explicit `Method::Trim`).
                if plan.memory_trim_level >= oktin_hw::governor::TrimLevel::L3DowngradeOrUnload
                    && last_auto_trim.elapsed() >= Duration::from_secs(5)
                {
                    last_auto_trim = Instant::now();
                    if let Some(batch) = state.batching.get() {
                        drop(batch.request_trim());
                    }
                    #[cfg(feature = "cuda")]
                    {
                        let mut freed = 0usize;
                        if let Ok(mut cg) = state.cuda.engine.try_lock()
                            && let Some(ref mut ce) = *cg
                        {
                            freed += ce.trim_host_ram();
                        }
                        if let Ok(mut dg) = state.cuda.draft_engine.try_lock()
                            && let Some(ref mut de) = *dg
                        {
                            freed += de.trim_host_ram();
                        }
                        if freed > 0 {
                            oktin_log!(
                                LogLevel::Info,
                                "oktin-daemon",
                                "governor_auto_trim",
                                "level={} auto-trimmed {:.1} MiB host scratch (psi_some={:.1}%, thermal={:?})",
                                plan.memory_trim_level.as_str(),
                                freed as f64 / (1024.0 * 1024.0),
                                plan.psi_mem_some,
                                plan.thermal_c
                            );
                        }
                    }
                    if let Ok(mut rp) = state.resident_prefix.lock() {
                        rp.clear_all();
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
        if let Ok(mut rp) = self.resident_prefix.lock() {
            rp.clear_all();
        }
        if let Ok(mut g) = self.cpu_q4_engine.lock() {
            *g = Some(engine);
        }
    }

    #[cfg(feature = "cuda")]
    pub fn set_cuda_engine(&self, engine: oktin_cuda::resident::ResidentCudaEngine) {
        if let Ok(mut rp) = self.resident_prefix.lock() {
            rp.clear_all();
        }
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
        if let Ok(mut rp) = self.resident_prefix.lock() {
            rp.clear_all();
        }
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
                context_len: match self.model_context.load(Ordering::Acquire) {
                    0 => meta.max_position_embeddings.unwrap_or(2048),
                    n => n as u32,
                },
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

    fn register_request(&self, id: &str, session_key: u64) -> Option<Arc<AtomicBool>> {
        let mut map = self.active_requests.lock().ok()?;
        let std::collections::hash_map::Entry::Vacant(slot) = map.entry(id.to_owned()) else {
            return None;
        };
        let flag = Arc::new(AtomicBool::new(false));
        slot.insert((session_key, Arc::clone(&flag)));
        Some(flag)
    }

    fn unregister_request(&self, id: &str) {
        if let Ok(mut map) = self.active_requests.lock() {
            map.remove(id);
        }
    }

    fn cancel_request(&self, target_id: &str) -> bool {
        if let Ok(map) = self.active_requests.lock()
            && let Some((_, flag)) = map.get(target_id)
        {
            // Session clearing and disconnected sockets do not solicit a save.
            if cfg!(feature = "kv-ssd")
                && self.zdr.allow_kv_spill
                && ResidentPrefixBridge::is_enabled(&self.zdr)
                && let Some(svc) = self.batching.get()
                && !flag.load(Ordering::Acquire)
            {
                svc.request_checkpoint(flag);
            }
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

pub const MAX_CTX_LEN: usize = 1_048_576;

pub fn daemon_device_path(socket_path: &std::path::Path) -> std::path::PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(".device");
    std::path::PathBuf::from(os)
}

pub fn daemon_ctx_path(socket_path: &std::path::Path) -> std::path::PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(".ctx");
    std::path::PathBuf::from(os)
}

pub fn daemon_shed_noise_path(socket_path: &std::path::Path) -> std::path::PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(".shed_noise");
    std::path::PathBuf::from(os)
}

/// Validates a `--ctx` value string as a positive integer within `[1, MAX_CTX_LEN]`.
pub fn parse_ctx_value(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--ctx requires a positive integer value".to_string());
    }
    if !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "Invalid --ctx value {raw:?}. Expected an integer between 1 and {MAX_CTX_LEN}."
        ));
    }
    let val = trimmed.parse::<usize>().map_err(|_| {
        format!("Invalid --ctx value {raw:?}. Expected an integer between 1 and {MAX_CTX_LEN}.")
    })?;
    if val == 0 || val > MAX_CTX_LEN {
        return Err(format!(
            "Invalid --ctx value {val}. Expected an integer between 1 and {MAX_CTX_LEN}."
        ));
    }
    Ok(val)
}

/// Parses `--ctx <n>` or `--ctx=<n>` from CLI arguments.
/// Stops at `"--"`, skips values of `value_flags`, rejects duplicates, and validates every value.
pub fn parse_ctx_flag(args: &[String], value_flags: &[&str]) -> Result<Option<usize>, String> {
    let mut found: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg == "--ctx" {
            let next = args.get(i + 1).ok_or_else(|| {
                format!("Missing value for --ctx. Expected an integer between 1 and {MAX_CTX_LEN}.")
            })?;
            let val = parse_ctx_value(next)?;
            if found.is_some() {
                return Err("Duplicate --ctx flag specified.".to_string());
            }
            found = Some(val);
            i += 2;
            continue;
        }
        if let Some(raw) = arg.strip_prefix("--ctx=") {
            let val = parse_ctx_value(raw)?;
            if found.is_some() {
                return Err("Duplicate --ctx flag specified.".to_string());
            }
            found = Some(val);
            i += 1;
            continue;
        }
        if value_flags.contains(&arg) {
            i += 2;
            continue;
        }
        i += 1;
    }
    Ok(found)
}

/// Returns the existing hardcoded default `max_seq` for `(device, quant, has_cuda)`.
/// Matches `cmd_up`: `1024` only on CUDA/GPU/hybrid with `bf16`; `2048` otherwise.
pub fn default_max_seq(device: &str, quant: &str, has_cuda: bool) -> usize {
    let is_gpu = matches!(
        device.trim().to_ascii_lowercase().as_str(),
        "cuda" | "gpu" | "hybrid"
    );
    if has_cuda && is_gpu && quant.trim().eq_ignore_ascii_case("bf16") {
        1024
    } else {
        2048
    }
}

/// Resolves effective KV context length (`max_seq`), preserving `default_max_seq` when `--ctx` is omitted.
pub fn resolve_max_seq(explicit_ctx: Option<usize>, default_max_seq: usize) -> usize {
    explicit_ctx.unwrap_or(default_max_seq)
}

/// Formats a single-line model layer-loading progress update with optional ETA.
pub fn format_load_progress(label: &str, done: usize, total: usize, elapsed_s: f64) -> String {
    let total_safe = total.max(1);
    let done_clamped = done.min(total_safe);
    let pct = (done_clamped.saturating_mul(100)) / total_safe;
    if done_clamped > 0 && done_clamped < total_safe && elapsed_s.is_finite() && elapsed_s > 0.05 {
        let rate = done_clamped as f64 / elapsed_s;
        let eta_s = ((total_safe - done_clamped) as f64 / rate).max(0.0);
        format!(
            "Loading {label} layers: {done_clamped}/{total_safe} ({pct}%) | {elapsed_s:.1}s | ETA {eta_s:.0}s"
        )
    } else {
        format!("Loading {label} layers: {done_clamped}/{total_safe} ({pct}%) | {elapsed_s:.1}s")
    }
}

/// Decides whether a progress line should be emitted now (TTY: 250ms cadence; non-TTY: 10% or 2s).
pub fn should_emit_load_progress(
    is_tty: bool,
    done: usize,
    total: usize,
    last_pct_bucket: usize,
    since_last_ms: u128,
) -> bool {
    if total == 0 {
        return false;
    }
    if done >= total {
        return true;
    }
    if is_tty {
        since_last_ms >= 250
    } else {
        let pct_bucket = (done.saturating_mul(10)) / total;
        pct_bucket > last_pct_bucket || since_last_ms >= 2_000
    }
}

/// Throttled stderr reporter for per-layer CPU (RAM) and GPU (VRAM) model loading.
pub struct LoadProgress {
    label: &'static str,
    total: usize,
    started: std::time::Instant,
    last_emit: std::time::Instant,
    last_pct_bucket: usize,
    max_len: usize,
    is_tty: bool,
    emitted: bool,
    finished: bool,
}

impl LoadProgress {
    pub fn new(label: &'static str, total: usize) -> Self {
        use std::io::{IsTerminal, Write};
        // Ensure preceding stdout banners appear before stderr progress in redirected logs.
        let _ = std::io::stdout().flush();
        let now = std::time::Instant::now();
        Self {
            label,
            total,
            started: now,
            last_emit: now,
            last_pct_bucket: 0,
            max_len: 0,
            is_tty: std::io::stderr().is_terminal(),
            emitted: false,
            finished: false,
        }
    }

    pub fn update(&mut self, done: usize) {
        use std::io::Write;
        if self.total == 0 || self.finished {
            return;
        }
        let now = std::time::Instant::now();
        let since_ms = now.duration_since(self.last_emit).as_millis();
        if !should_emit_load_progress(
            self.is_tty,
            done,
            self.total,
            self.last_pct_bucket,
            since_ms,
        ) {
            return;
        }
        let elapsed_s = now.duration_since(self.started).as_secs_f64();
        let msg = format_load_progress(self.label, done, self.total, elapsed_s);
        let pad = self.max_len.saturating_sub(msg.len());
        self.max_len = self.max_len.max(msg.len());
        self.emitted = true;
        let mut stderr = std::io::stderr().lock();
        if self.is_tty {
            if done >= self.total {
                let _ = writeln!(stderr, "\r{msg}{:pad$}", "");
                self.finished = true;
            } else {
                let _ = write!(stderr, "\r{msg}{:pad$}", "");
            }
        } else {
            let _ = writeln!(stderr, "{msg}");
            if done >= self.total {
                self.finished = true;
            }
        }
        let _ = stderr.flush();
        self.last_emit = now;
        self.last_pct_bucket = (done.saturating_mul(10)) / self.total;
    }
}

impl Drop for LoadProgress {
    fn drop(&mut self) {
        use std::io::Write;
        if self.is_tty && self.emitted && !self.finished {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(stderr);
            let _ = stderr.flush();
        }
    }
}

/// Returns `true` if `explicit_ctx` is `None` or matches the running daemon's `.ctx` sidecar.
pub fn daemon_matches_ctx(socket_path: &Path, explicit_ctx: Option<usize>) -> bool {
    match explicit_ctx {
        None => true,
        Some(req_ctx) => {
            let ctx_path = daemon_ctx_path(socket_path);
            read_sidecar_bounded(&ctx_path, 64)
                .and_then(|s| parse_ctx_value(&s).ok())
                .map(|active| active == req_ctx)
                .unwrap_or(false)
        }
    }
}

/// Returns `true` if the running daemon's `.shed_noise` sidecar matches `requested`.
///
/// Missing sidecars are treated as `false` (default-off), so requesting `--shed-noise`
/// restarts an older or default-off daemon, while an active `--shed-noise` daemon is
/// restarted when a subsequent invocation runs without `--shed-noise`.
pub fn daemon_matches_shed_noise(socket_path: &Path, requested: bool) -> bool {
    let path = daemon_shed_noise_path(socket_path);
    let active = read_sidecar_bounded(&path, 16)
        .map(|s| matches!(s.trim(), "1" | "true"))
        .unwrap_or(false);
    active == requested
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
    static NEXT_SESSION_KEY: AtomicU64 = AtomicU64::new(1);
    let session_key = NEXT_SESSION_KEY.fetch_add(1, Ordering::Relaxed);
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
                                dispatch_request(req, &state_cloned, &writer_cloned, session_key);
                            });
                        } else {
                            dispatch_request(req, &state, &writer, session_key);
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
    if let Ok(mut map) = state.pending_session_configs.lock() {
        map.retain(|(session, _), _| *session != session_key);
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

/// Incremental UTF-8 decoder holding up to 3 trailing bytes across byte-level BPE tokens
/// so multi-token emojis, CJK characters, and accented glyphs stream intact.
#[derive(Default)]
pub(crate) struct Utf8StreamDecoder {
    carry: [u8; 4],
    len: u8,
}

impl Utf8StreamDecoder {
    pub(crate) fn push_bytes(&mut self, bytes: &[u8], out: &mut String) {
        out.clear();
        if self.len == 0 && bytes.is_empty() {
            return;
        }
        if self.len == 0
            && let Ok(valid) = std::str::from_utf8(bytes)
        {
            out.push_str(valid);
            return;
        }
        let carry_len = self.len as usize;
        let total = carry_len + bytes.len();
        let mut stack_buf = [0u8; 128];
        let heap_buf: Vec<u8>;
        let combined: &[u8] = if total <= stack_buf.len() {
            stack_buf[..carry_len].copy_from_slice(&self.carry[..carry_len]);
            stack_buf[carry_len..total].copy_from_slice(bytes);
            &stack_buf[..total]
        } else {
            let mut v = Vec::with_capacity(total);
            v.extend_from_slice(&self.carry[..carry_len]);
            v.extend_from_slice(bytes);
            heap_buf = v;
            &heap_buf
        };
        self.len = 0;

        let mut pos = 0usize;
        while pos < combined.len() {
            match std::str::from_utf8(&combined[pos..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `valid_up_to` is guaranteed valid UTF-8 by `std::str::from_utf8`.
                        let prefix = unsafe {
                            std::str::from_utf8_unchecked(&combined[pos..pos + valid_up_to])
                        };
                        out.push_str(prefix);
                    }
                    pos += valid_up_to;
                    if let Some(err_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        pos += err_len;
                    } else {
                        let rem = &combined[pos..];
                        let n = rem.len().min(3);
                        self.carry[..n].copy_from_slice(&rem[..n]);
                        self.len = n as u8;
                        break;
                    }
                }
            }
        }
    }

    pub(crate) fn flush_lossy(&mut self, out: &mut String) {
        out.clear();
        if self.len > 0 {
            out.push('\u{FFFD}');
            self.len = 0;
        }
    }
}

/// Reusable per-stream token detokenizer, incremental UTF-8 decoder, JSON constraint checker,
/// and NDJSON byte framer (zero steady-state heap allocations per token).
pub(crate) struct StreamEmitter {
    utf8_dec: Utf8StreamDecoder,
    text_buf: String,
    delta_buf: Vec<u8>,
    json_constraint: Option<oktin_core::grammar::JsonConstraint>,
    loop_guard: loop_guard::TokenLoopGuard,
}

impl StreamEmitter {
    pub(crate) fn new(json_constraint: Option<oktin_core::grammar::JsonConstraint>) -> Self {
        Self {
            utf8_dec: Utf8StreamDecoder::default(),
            text_buf: String::with_capacity(64),
            delta_buf: Vec::with_capacity(128),
            json_constraint,
            loop_guard: loop_guard::TokenLoopGuard::new(false),
        }
    }

    pub(crate) fn with_loop_guard(mut self, enabled: bool) -> Self {
        self.loop_guard = loop_guard::TokenLoopGuard::new(enabled);
        self
    }

    pub(crate) fn loop_stopped(&self) -> bool {
        self.loop_guard.tripped()
    }

    pub(crate) fn output_count(&self) -> usize {
        self.loop_guard.observed()
    }

    fn emit_str(&mut self, writer: &Arc<Mutex<IpcStream>>, req_id: &str, piece: &str) -> bool {
        if piece.is_empty() {
            return true;
        }
        if let Some(jc) = &mut self.json_constraint {
            if !jc.advance_str(piece) {
                return false;
            }
            format_delta_into(&mut self.delta_buf, req_id, piece);
            self.delta_buf.push(b'\n');
            if write_ndjson_bytes(writer, &self.delta_buf).is_err() {
                return false;
            }
            return !jc.is_complete();
        }
        format_delta_into(&mut self.delta_buf, req_id, piece);
        self.delta_buf.push(b'\n');
        write_ndjson_bytes(writer, &self.delta_buf).is_ok()
    }

    pub(crate) fn emit_token(
        &mut self,
        writer: &Arc<Mutex<IpcStream>>,
        req_id: &str,
        tokenizer: Option<&BpeTokenizer>,
        tok_id: u32,
    ) -> bool {
        if !self.emit_raw_token(writer, req_id, tokenizer, tok_id) {
            return false;
        }
        !self.loop_guard.observe(tok_id)
    }

    fn emit_raw_token(
        &mut self,
        writer: &Arc<Mutex<IpcStream>>,
        req_id: &str,
        tokenizer: Option<&BpeTokenizer>,
        tok_id: u32,
    ) -> bool {
        if let Some(tok) = tokenizer {
            let Some((raw_bytes, flags)) = tok.token_raw_bytes(tok_id) else {
                return true;
            };
            if (flags & (oktin_tokenizer::TOKEN_FLAG_EOS | oktin_tokenizer::TOKEN_FLAG_SPECIAL))
                != 0
            {
                // Flush any trailing incomplete UTF-8 sequence before skipping a special token
                // so carry bytes cannot bleed across special-token boundaries.
                if !self.flush(writer, req_id) {
                    return false;
                }
                return true;
            }
            self.utf8_dec.push_bytes(raw_bytes, &mut self.text_buf);
            let mut text = std::mem::take(&mut self.text_buf);
            let ok = self.emit_str(writer, req_id, &text);
            text.clear();
            self.text_buf = text;
            ok
        } else {
            let mut text = std::mem::take(&mut self.text_buf);
            text.clear();
            let _ = std::fmt::Write::write_fmt(&mut text, format_args!("<tok{tok_id}> "));
            let ok = self.emit_str(writer, req_id, &text);
            text.clear();
            self.text_buf = text;
            ok
        }
    }

    pub(crate) fn flush(&mut self, writer: &Arc<Mutex<IpcStream>>, req_id: &str) -> bool {
        self.utf8_dec.flush_lossy(&mut self.text_buf);
        if self.text_buf.is_empty() {
            return true;
        }
        let mut text = std::mem::take(&mut self.text_buf);
        let ok = self.emit_str(writer, req_id, &text);
        text.clear();
        self.text_buf = text;
        ok
    }
}

pub(crate) fn format_guarded_done(id: &str, usage: TokenUsage, loop_stopped: bool) -> String {
    let mut line = format_done(id, usage);
    if loop_stopped {
        line.pop();
        line.push_str(",\"stop_reason\":\"loop_guard\"}");
    }
    line
}

mod dispatch;
pub(crate) use dispatch::dispatch_request;

pub(crate) fn write_ndjson_bytes(
    writer: &Arc<Mutex<IpcStream>>,
    buf: &[u8],
) -> std::io::Result<()> {
    let mut guard = writer
        .lock()
        .map_err(|_| std::io::Error::other("writer mutex poisoned"))?;
    guard.write_all(buf)?;
    guard.flush()?;
    Ok(())
}

pub(crate) fn write_ndjson_line(writer: &Arc<Mutex<IpcStream>>, line: &str) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(line.len() + 1);
    buf.extend_from_slice(line.as_bytes());
    buf.push(b'\n');
    write_ndjson_bytes(writer, &buf)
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
            let tok_path = p.with_file_name("tokenizer.json");
            let tokenizer = tok_path
                .is_file()
                .then(|| BpeTokenizer::from_file(tok_path))
                .transpose()?;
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
    fn model_load_propagates_tokenizer_errors_but_allows_absent_file() {
        let dir = std::env::temp_dir().join(format!("oktin_tok_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0; 4]);
        std::fs::write(&path, bytes).unwrap();
        assert!(load_optional_model_auto(Some(&path)).unwrap().1.is_none());
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let err = load_optional_model_auto(Some(&path)).err();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(
            err.expect("invalid tokenizer should fail")
                .contains("tokenizer.json")
        );
    }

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
        assert_eq!(
            daemon_ctx_path(sock),
            Path::new("/tmp/oktin/oktin.sock.ctx")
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

    #[test]
    fn test_parse_and_resolve_ctx() {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let run_vf = ["--system", "--prompt", "--socket", "--device", "--quant"];

        assert_eq!(parse_ctx_flag(&s(&["run", "m"]), &run_vf), Ok(None));
        assert_eq!(
            parse_ctx_flag(&s(&["run", "m", "--ctx", "20480"]), &run_vf),
            Ok(Some(20480))
        );
        assert_eq!(parse_ctx_flag(&s(&["--ctx=8192"]), &run_vf), Ok(Some(8192)));
        assert_eq!(
            parse_ctx_flag(&s(&["--ctx", " 4096 "]), &run_vf),
            Ok(Some(4096))
        );
        // Ignored inside other flag values and after `--`
        assert_eq!(
            parse_ctx_flag(&s(&["run", "m", "--system", "--ctx=0"]), &run_vf),
            Ok(None)
        );
        assert_eq!(
            parse_ctx_flag(&s(&["bench", "--prompt", "--ctx"]), &run_vf),
            Ok(None)
        );
        assert_eq!(
            parse_ctx_flag(&s(&["run", "m", "--", "--ctx", "bad"]), &run_vf),
            Ok(None)
        );
        // Error cases
        assert!(parse_ctx_flag(&s(&["--ctx"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "--q4"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "--socket"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx="]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "0"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "-16"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "+4096"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "abc"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", ""]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", &(MAX_CTX_LEN + 1).to_string()]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", &usize::MAX.to_string()]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "2048", "--ctx", "8192"]), &run_vf).is_err());
        assert!(parse_ctx_flag(&s(&["--ctx", "2048", "--ctx", "bad"]), &run_vf).is_err());
        assert_eq!(parse_ctx_value(&MAX_CTX_LEN.to_string()), Ok(MAX_CTX_LEN));

        // Defaults match cmd_up
        assert_eq!(default_max_seq("cpu", "bf16", true), 2048);
        assert_eq!(default_max_seq("cpu", "q4", true), 2048);
        assert_eq!(default_max_seq("gpu", "bf16", true), 1024);
        assert_eq!(default_max_seq("hybrid", "bf16", true), 1024);
        assert_eq!(default_max_seq("gpu", "bf16", false), 2048);
        assert_eq!(default_max_seq("gpu", "q8", true), 2048);
        assert_eq!(default_max_seq("gpu", "q4", true), 2048);
        assert_eq!(resolve_max_seq(None, 2048), 2048);
        assert_eq!(resolve_max_seq(None, 1024), 1024);
        assert_eq!(resolve_max_seq(Some(20480), 2048), 20480);

        // Sidecar match handles trailing newline and missing file
        let sock =
            std::env::temp_dir().join(format!("oktin_ctx_match_{}.sock", std::process::id()));
        let ctx_path = daemon_ctx_path(&sock);
        let _ = std::fs::remove_file(&ctx_path);
        assert!(daemon_matches_ctx(&sock, None));
        assert!(!daemon_matches_ctx(&sock, Some(4096)));
        write_sidecar_private(&ctx_path, "4096\n").expect("write ctx sidecar");
        assert!(daemon_matches_ctx(&sock, Some(4096)));
        assert!(!daemon_matches_ctx(&sock, Some(2048)));
        let _ = std::fs::remove_file(&ctx_path);
    }

    #[test]
    fn test_daemon_matches_shed_noise_sidecar() {
        let sock = std::env::temp_dir().join(format!(
            "oktin_shed_noise_match_{}.sock",
            std::process::id()
        ));
        let sidecar = daemon_shed_noise_path(&sock);
        let _ = std::fs::remove_file(&sidecar);

        // Missing sidecar defaults to false (off).
        assert!(daemon_matches_shed_noise(&sock, false));
        assert!(!daemon_matches_shed_noise(&sock, true));

        // Explicit "0" matches false, mismatches true.
        write_sidecar_private(&sidecar, "0\n").expect("write shed_noise sidecar 0");
        assert!(daemon_matches_shed_noise(&sock, false));
        assert!(!daemon_matches_shed_noise(&sock, true));

        // Explicit "1" matches true, mismatches false.
        write_sidecar_private(&sidecar, "1\n").expect("write shed_noise sidecar 1");
        assert!(daemon_matches_shed_noise(&sock, true));
        assert!(!daemon_matches_shed_noise(&sock, false));

        let _ = std::fs::remove_file(&sidecar);
    }

    #[test]
    fn test_zdr_strict_blocks_resident_radix_tombstoning() {
        let mut bridge = ResidentPrefixBridge::new(4, 1024);
        let tokens_v1 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let tokens_v2 = [1u32, 2, 3, 4, 5, 99, 7, 8, 9, 10, 11, 12];

        // ZdrMode::Strict and ZdrMode::Ephemeral MUST completely disable prefix reuse & tombstoning.
        let strict = ZdrPolicy::strict();
        let ephemeral = ZdrPolicy::ephemeral();
        for policy in [strict, ephemeral] {
            let plan = bridge.prepare(&policy, 7, &tokens_v1);
            bridge.commit(&policy, 7, plan.epoch, &tokens_v1);
            assert_eq!(bridge.cached_radix_tokens(), 0);
            assert_eq!(plan.prefix_reuse_len, 0);
            assert_eq!(plan.tombstoned_blocks, 0);
        }

        // Standard + allow_prefix_cache enables exact block-aligned reuse & tombstoning.
        let standard = ZdrPolicy::from_flags(ZdrMode::Standard, false, false, true, false, false);
        let p0 = bridge.prepare(&standard, 7, &tokens_v1);
        assert_eq!(p0.prefix_reuse_len, 0);
        bridge.commit(&standard, 7, p0.epoch, &tokens_v1);
        assert_eq!(bridge.cached_radix_tokens(), 12);

        // Modifying 1 token in block 1 (index 5) tombstones blocks 1..=2 and reuses only block 0 (4 tokens).
        let p1 = bridge.prepare(&standard, 7, &tokens_v2);
        assert_eq!(p1.prefix_reuse_len, 4);
        assert_eq!(p1.tombstoned_blocks, 2);
        bridge.commit(&standard, 7, p1.epoch, &tokens_v2);

        // Different session_key (8) MUST NOT reuse session 7's resident prefix.
        let p_other = bridge.prepare(&standard, 8, &tokens_v2);
        assert_eq!(p_other.prefix_reuse_len, 0);

        // SessionClear racing with an in-flight request MUST reject stale epoch commit.
        let p_race = bridge.prepare(&standard, 7, &tokens_v1);
        bridge.invalidate_session(7);
        bridge.commit(&standard, 7, p_race.epoch, &tokens_v1);
        assert_eq!(bridge.cached_radix_tokens(), 0);

        // Runtime DaemonState::set_zdr_policy transition Standard -> Strict clears resident_prefix.
        let mut state = DaemonState::new(
            oktin_hw::HardwareProfile::detect(),
            None,
            "test-model".to_string(),
        );
        state.set_zdr_policy(standard);
        let long_tokens: Vec<u32> = (1..=32).collect();
        {
            let mut rp = state.resident_prefix.lock().unwrap();
            let p = rp.prepare(&state.zdr, 1, &long_tokens);
            rp.commit(&state.zdr, 1, p.epoch, &long_tokens);
            assert!(rp.cached_radix_tokens() > 0);
        }
        state.set_zdr_policy(strict);
        {
            let rp = state.resident_prefix.lock().unwrap();
            assert_eq!(rp.cached_radix_tokens(), 0);
            assert!(!rp.block_prefix_stats().enabled);
            assert_eq!(rp.block_prefix_stats().cached_blocks, 0);
            assert_eq!(rp.paged_stats().used_blocks, 0);
        }
        assert_eq!(
            state.resident_prefix.lock().unwrap().cached_radix_tokens(),
            0
        );
    }

    #[test]
    fn test_utf8_stream_decoder_split_emoji_cjk_invalid_and_eof() {
        let mut dec = Utf8StreamDecoder::default();
        let mut out = String::new();

        // Rocket emoji 🚀 = [0xF0, 0x9F, 0x9A, 0x80] split across two tokens
        dec.push_bytes(&[0xF0, 0x9F], &mut out);
        assert_eq!(out, "");
        dec.push_bytes(&[0x9A, 0x80], &mut out);
        assert_eq!(out, "🚀");

        // CJK "中" = [0xE4, 0xB8, 0xAD] split 1 + 2 bytes with trailing ASCII
        dec.push_bytes(&[0xE4], &mut out);
        assert_eq!(out, "");
        dec.push_bytes(&[0xB8, 0xAD, b'!'], &mut out);
        assert_eq!(out, "中!");

        // Invalid mid-chunk byte 0xFF surrounded by valid ASCII
        dec.push_bytes(b"a\xFFb", &mut out);
        assert_eq!(out, "a\u{FFFD}b");

        // Incomplete trailing sequence flushed lossily at EOF
        dec.push_bytes(&[b'x', 0xF0, 0x9F], &mut out);
        assert_eq!(out, "x");
        dec.flush_lossy(&mut out);
        assert_eq!(out, "\u{FFFD}");
        // Second flush is empty
        dec.flush_lossy(&mut out);
        assert_eq!(out, "");
    }
}

#[cfg(test)]
mod load_progress_tests {
    use super::*;

    #[test]
    fn test_load_progress_formatting_and_throttling() {
        assert_eq!(
            format_load_progress("GPU", 0, 40, 0.0),
            "Loading GPU layers: 0/40 (0%) | 0.0s"
        );
        assert_eq!(
            format_load_progress("GPU", 20, 40, 10.0),
            "Loading GPU layers: 20/40 (50%) | 10.0s | ETA 10s"
        );
        assert_eq!(
            format_load_progress("GPU", 50, 40, 12.0),
            "Loading GPU layers: 40/40 (100%) | 12.0s"
        );
        assert_eq!(
            format_load_progress("GPU", 10, 40, f64::INFINITY),
            "Loading GPU layers: 10/40 (25%) | infs"
        );
        assert_eq!(
            format_load_progress("CPU", 40, 40, 12.34),
            "Loading CPU layers: 40/40 (100%) | 12.3s"
        );
        assert!(!should_emit_load_progress(true, 1, 0, 0, 5_000));
        assert!(should_emit_load_progress(true, 40, 40, 0, 0));
        assert!(!should_emit_load_progress(true, 5, 40, 0, 100));
        assert!(should_emit_load_progress(true, 5, 40, 0, 250));
        assert!(!should_emit_load_progress(false, 1, 40, 0, 500));
        assert!(!should_emit_load_progress(false, 4, 40, 1, 100));
        assert!(should_emit_load_progress(false, 4, 40, 0, 100));
        assert!(should_emit_load_progress(false, 2, 40, 0, 2_000));
    }
}

/// Dedicated-VRAM threshold (MiB) below or equal to which `K8V4` is auto-selected
/// (2048 MiB nominal + driver rounding variance, excluding 3072 MiB 3 GB cards).
pub const LOW_VRAM_K8V4_THRESHOLD_MB: u64 = 2560;

/// Usable AI pool threshold (MiB) below which `Q8` is auto-selected when not using `K8V4`.
pub const MEDIUM_POOL_Q8_THRESHOLD_MB: u64 = 6144;

/// Selects the default KV cache quantization mode when the user did not specify
/// `--kv-quant` / `OKTIN_KV_QUANT`.
///
/// Dedicated-VRAM GPUs with `<= LOW_VRAM_K8V4_THRESHOLD_MB` total VRAM (e.g., 2 GB
/// cards like MX130, allowing for driver rounding variance such as 2049 MiB) default
/// to `K8V4` so longer contexts fit on GPU without misclassifying 3-4 GB cards under
/// display memory pressure. Evaluated before `MEDIUM_POOL_Q8_THRESHOLD_MB` so 2 GB
/// cards do not fall through to `Q8`.
pub fn select_adaptive_kv_mode(
    is_gpu: bool,
    total_vram_mb: u64,
    pool_mb: u64,
) -> oktin_protocol::KvMode {
    if is_gpu && total_vram_mb > 0 && total_vram_mb <= LOW_VRAM_K8V4_THRESHOLD_MB {
        oktin_protocol::KvMode::K8V4
    } else if pool_mb < MEDIUM_POOL_Q8_THRESHOLD_MB {
        oktin_protocol::KvMode::Q8
    } else {
        oktin_protocol::KvMode::Bf16
    }
}

#[cfg(test)]
mod adaptive_kv_guard_tests {
    use super::*;
    use oktin_protocol::KvMode;

    #[test]
    fn test_select_adaptive_kv_mode() {
        // 2 GB class GPUs (including driver rounding variance and zero usable fallback) -> K8V4
        assert_eq!(select_adaptive_kv_mode(true, 2048, 1490), KvMode::K8V4);
        assert_eq!(select_adaptive_kv_mode(true, 2049, 1490), KvMode::K8V4);
        assert_eq!(select_adaptive_kv_mode(true, 2048, 0), KvMode::K8V4);
        assert_eq!(select_adaptive_kv_mode(true, 1024, 512), KvMode::K8V4);

        // 3-6 GB class GPUs under display pressure -> Q8
        assert_eq!(select_adaptive_kv_mode(true, 3072, 1900), KvMode::Q8);
        assert_eq!(select_adaptive_kv_mode(true, 4096, 3000), KvMode::Q8);
        assert_eq!(select_adaptive_kv_mode(true, 6144, 5500), KvMode::Q8);

        // High-VRAM GPU -> Bf16
        assert_eq!(select_adaptive_kv_mode(true, 15360, 14401), KvMode::Bf16);

        // CPU mode and unknown GPU VRAM -> pool_mb threshold
        assert_eq!(select_adaptive_kv_mode(false, 0, 1500), KvMode::Q8);
        assert_eq!(select_adaptive_kv_mode(false, 0, 8192), KvMode::Bf16);
        assert_eq!(select_adaptive_kv_mode(true, 0, 1500), KvMode::Q8);
        assert_eq!(select_adaptive_kv_mode(true, 0, 8192), KvMode::Bf16);

        // Precedence check: <= LOW_VRAM_K8V4_THRESHOLD_MB wins even if pool_mb >= 6144
        assert_eq!(
            select_adaptive_kv_mode(true, LOW_VRAM_K8V4_THRESHOLD_MB, 8192),
            KvMode::K8V4
        );

        // Exact threshold boundaries (2560 vs 2561 MB VRAM, 6143 vs 6144 MB pool)
        assert_eq!(select_adaptive_kv_mode(true, 2560, 1900), KvMode::K8V4);
        assert_eq!(select_adaptive_kv_mode(true, 2561, 1900), KvMode::Q8);
        assert_eq!(select_adaptive_kv_mode(false, 0, 6143), KvMode::Q8);
        assert_eq!(select_adaptive_kv_mode(false, 0, 6144), KvMode::Bf16);
    }

    #[test]
    fn continuous_seq_guard_reclaims_blocks_and_wipes_ephemeral_prefix_on_complete_and_drop() {
        let state = DaemonState::new(
            oktin_hw::HardwareProfile::detect(),
            None,
            "test-model".to_string(),
        );
        let total_blocks = state
            .continuous_scheduler
            .lock()
            .unwrap()
            .stats()
            .total_kv_blocks;

        {
            let mut guard = state.admit_continuous_seq(32, 8);
            assert_eq!(guard.selected_bucket(), Some(1));
            let sid = guard.seq_id();
            {
                let mut rp = state.resident_prefix.lock().unwrap();
                assert_eq!(rp.register_ephemeral_request_blocks(sid, &[9u32; 32]), 2);
                assert_eq!(rp.lookup_ephemeral_request_prefix(sid, &[9u32; 32]), 32);
            }
            guard.mark_completed();
            let mut rp = state.resident_prefix.lock().unwrap();
            assert_eq!(rp.lookup_ephemeral_request_prefix(sid, &[9u32; 32]), 0);
        }
        let st1 = state.continuous_scheduler.lock().unwrap().stats();
        assert_eq!(st1.total_completed, 1);
        assert_eq!(st1.free_kv_blocks, total_blocks);

        let dropped_sid = {
            let guard = state.admit_continuous_seq(48, 16);
            let sid = guard.seq_id();
            let mut rp = state.resident_prefix.lock().unwrap();
            assert_eq!(rp.register_ephemeral_request_blocks(sid, &[42u32; 32]), 2);
            sid
        };
        let st2 = state.continuous_scheduler.lock().unwrap().stats();
        assert_eq!(st2.total_cancelled, 1);
        assert_eq!(st2.free_kv_blocks, total_blocks);
        assert_eq!(
            state
                .resident_prefix
                .lock()
                .unwrap()
                .lookup_ephemeral_request_prefix(dropped_sid, &[42u32; 32]),
            0
        );
    }

    #[test]
    fn zdr_strict_static_system_prompt_bridge_isolated_from_user_sessions() {
        let mut bridge = ResidentPrefixBridge::new(16, 1024);
        let strict = ZdrPolicy::strict();
        let sys_tokens = [77u32; 32];
        assert_eq!(bridge.register_static_system_prompt(&sys_tokens), 2);
        assert_eq!(bridge.lookup_static_system_prompt(&sys_tokens), 32);

        let plan = bridge.prepare(&strict, 1, &sys_tokens);
        assert_eq!(plan.prefix_reuse_len, 0);
    }
}
