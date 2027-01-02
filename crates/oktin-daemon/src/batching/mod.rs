//! One execution owner per model. The socket threads do tokenization and I/O;
//! they never lock an engine or wait for another client's output.
mod config;
mod runner;
mod stream;
#[cfg(test)]
mod tests;

pub use config::{BatchConfig, BatchOptions};
use oktin_backend::{
    KvTransfer, PagedBackend, PagedBatch, PrefixSnapshots, SnapshotConfig,
    math::{SamplingConfig, sample_logits},
};
use oktin_kv::paged::{PagedBlockTable, PagedKvAllocator};
use runner::Runner;
use std::collections::VecDeque;
use std::sync::{
    Arc, Condvar, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[derive(Default)]
struct Queue {
    pending: VecDeque<Job>,
    stopped: bool,
    revoke_snapshots: bool,
    trim: Vec<Trim>,
}

#[derive(Default)]
struct Inbox {
    // Weak request identities cannot be mistaken for a later reuse of an ID.
    checkpoints: Mutex<Vec<std::sync::Weak<AtomicBool>>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    running: AtomicUsize,
    peak: AtomicUsize,
    free: AtomicUsize,
    memory: Mutex<[usize; 4]>,
}

pub struct BatchService {
    inbox: Arc<Inbox>,
    pub config: BatchConfig,
}

#[derive(Debug, PartialEq)]
pub(crate) enum End {
    Done,
    LoopGuard,
    Cancelled,
    Failed(String),
}

/// A slow socket must never block the model thread. The terminal state
/// is independent of buffer space, even with 128 unread tokens.
#[derive(Default)]
struct Delivery {
    cached: AtomicUsize,
    state: Mutex<Pending>,
    ready: Condvar,
}

const OUTPUT_CAPACITY: usize = 128;

struct Pending {
    tokens: VecDeque<u32>,
    terminal: Option<End>,
}

impl Default for Pending {
    fn default() -> Self {
        Self {
            tokens: VecDeque::with_capacity(OUTPUT_CAPACITY),
            terminal: None,
        }
    }
}

impl Delivery {
    fn push(&self, token: u32) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.tokens.len() >= OUTPUT_CAPACITY {
            return false;
        }
        state.tokens.push_back(token);
        self.ready.notify_one();
        true
    }

    fn finish(&self, terminal: End) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .terminal = Some(terminal);
        self.ready.notify_one();
    }

    fn recv(&self) -> Result<u32, End> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self
            .ready
            .wait_while(guard, |s| s.tokens.is_empty() && s.terminal.is_none())
            .unwrap_or_else(|e| e.into_inner());
        if let Some(front) = state.tokens.front_mut() {
            let token = *front;
            oktin_protocol::zeroize_u32(std::slice::from_mut(front));
            state.tokens.pop_front();
            Ok(token)
        } else {
            Err(state.terminal.take().expect("terminal status"))
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let (a, b) = self.tokens.as_mut_slices();
        oktin_protocol::zeroize_u32(a);
        oktin_protocol::zeroize_u32(b);
    }
}

struct Trim(Arc<OnceLock<usize>>);

impl Drop for Trim {
    fn drop(&mut self) {
        // Wake a waiting client even when the executor stops before trimming.
        let _ = self.0.set(0);
    }
}

pub(crate) struct Stream {
    output: Arc<Delivery>,
    pub cancel: Arc<AtomicBool>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

struct Job {
    tokens: Vec<u32>,
    prompt_len: usize,
    checkpoint: usize,
    scope: Option<u64>,
    follow: Option<(Arc<AtomicBool>, usize)>,
    cfg: SamplingConfig,
    rng: u64,
    eos: Option<u32>,
    cancel: Arc<AtomicBool>,
    output: Arc<Delivery>,
    table: PagedBlockTable,
    finished: Option<End>,
    loop_guard: crate::loop_guard::TokenLoopGuard,
}

impl Job {
    fn reservation(&self, block_size: usize) -> usize {
        (self.prompt_len + self.cfg.max_tokens).div_ceil(block_size)
    }

    fn sample(&mut self, logits: &mut [f32]) {
        if self.cancel.load(Ordering::Acquire) {
            self.finished = Some(End::Cancelled);
            return;
        }
        if self.cfg.repeat_penalty > 1. {
            let recent = &self.tokens[self.tokens.len().saturating_sub(128)..];
            let mut seen = Vec::with_capacity(recent.len());
            oktin_core::cpu_engine::apply_repetition_penalty_with_scratch(
                logits,
                recent,
                self.cfg.repeat_penalty,
                &mut seen,
            );
            oktin_protocol::zeroize_u32(&mut seen);
        }
        let next = sample_logits(logits, &self.cfg, &mut self.rng);
        if self.eos == Some(next) {
            self.finished = Some(End::Done);
            return;
        }
        if self.output.push(next) {
            self.tokens.push(next);
            if self.loop_guard.observe(next) {
                self.finished = Some(End::LoopGuard);
            } else if self.tokens.len() - self.prompt_len == self.cfg.max_tokens {
                self.finished = Some(End::Done);
            }
        } else {
            self.finished = Some(End::Failed("output consumer too slow".into()));
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        oktin_protocol::zeroize_u32(&mut self.tokens);
        self.output.finish(
            self.finished
                .take()
                .unwrap_or_else(|| End::Failed("batch executor stopped".into())),
        );
    }
}

impl BatchService {
    fn pair<B: PagedBackend>(
        config: BatchConfig,
        mut backend: B,
    ) -> Result<(Self, Runner<B>), String> {
        let cfg = config.scheduler;
        backend.prepare_paged(cfg.block_size, cfg.total_kv_blocks)?;
        let inbox = Arc::new(Inbox::default());
        inbox.free.store(cfg.total_kv_blocks, Ordering::Relaxed);
        let runner = Runner {
            snapshots: None,
            config: cfg,
            inbox: Arc::clone(&inbox),
            backend,
            active: Vec::new(),
            pages: PagedKvAllocator::new(cfg.total_kv_blocks, cfg.block_size),
            measure: |_| [0; 4],
        };
        Ok((Self { inbox, config }, runner))
    }

    pub(crate) fn start<B: PagedBackend + KvTransfer + 'static>(
        config: BatchConfig,
        backend: B,
        measure: fn(&B) -> [usize; 4],
        cache: Option<(&SnapshotConfig, oktin_protocol::ZdrPolicy)>,
    ) -> Result<Self, String> {
        let (service, mut runner) = Self::pair(config, backend)?;
        if !cfg!(feature = "kv-ssd") && cache.is_some() {
            return Err("rebuild with --features kv-ssd".into());
        }
        runner.snapshots = cache
            .map(|(options, policy)| {
                options.bind(policy, &runner.backend, config.scheduler.block_size)
            })
            .transpose()?;
        runner.measure = measure;
        runner.update_memory();
        std::thread::Builder::new()
            .name("oktin-paged".into())
            .spawn(move || runner.run())
            .map_err(|e| e.to_string())?;
        Ok(service)
    }

    #[cfg(test)]
    fn submit(
        &self,
        prompt: &[u32],
        cfg: SamplingConfig,
        eos: Option<u32>,
        guard_enabled: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Stream, (&'static str, String)> {
        self.submit_scoped(prompt, cfg, eos, guard_enabled, cancel, None)
    }

    pub(crate) fn submit_scoped(
        &self,
        prompt: &[u32],
        cfg: SamplingConfig,
        eos: Option<u32>,
        guard_enabled: bool,
        cancel: Arc<AtomicBool>,
        scope: Option<u64>,
    ) -> Result<Stream, (&'static str, String)> {
        let limit = self.config.max_model_len;
        if prompt.is_empty()
            || cfg.max_tokens == 0
            || cfg.max_tokens > limit.saturating_sub(prompt.len())
        {
            return Err((
                "context_length_exceeded",
                format!(
                    "{} prompt + {} output tokens must fit the {limit}-token context",
                    prompt.len(),
                    cfg.max_tokens
                ),
            ));
        }
        let mut queue = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue.stopped || queue.pending.len() >= self.config.scheduler.max_queue_depth {
            return Err(("busy", "inference queue unavailable or full".into()));
        }
        let mut history = Vec::with_capacity(prompt.len() + cfg.max_tokens);
        history.extend_from_slice(prompt);
        let output = Arc::new(Delivery::default());
        queue.pending.push_back(Job {
            tokens: history,
            prompt_len: prompt.len(),
            checkpoint: 0,
            scope,
            follow: None,
            cfg,
            rng: cfg.seed,
            eos,
            cancel: Arc::clone(&cancel),
            output: Arc::clone(&output),
            table: PagedBlockTable {
                block_ids: Vec::new(),
                total_tokens: 0,
            },
            finished: None,
            loop_guard: crate::loop_guard::TokenLoopGuard::new(guard_enabled),
        });
        self.inbox.wake.notify_one();
        Ok(Stream { output, cancel })
    }

    /// The owner acknowledges only after its last I/O and after dropping
    /// the cache. An owner that shuts down releases the trim waiter on drop.
    pub(crate) fn revoke_snapshots(&self) {
        self.inbox
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .revoke_snapshots = true;
        self.request_trim().wait();
    }

    pub(crate) fn request_checkpoint(&self, flag: &Arc<AtomicBool>) {
        let mut pending = self
            .inbox
            .checkpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pending.retain(|p| p.strong_count() > 0);
        let id = Arc::downgrade(flag);
        if !pending.iter().any(|p| p.ptr_eq(&id)) {
            pending.push(id);
        }
    }

    pub(crate) fn request_trim(&self) -> Arc<OnceLock<usize>> {
        let result = Arc::new(OnceLock::new());
        let mut q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.stopped {
            let _ = result.set(0);
        } else {
            q.trim.push(Trim(Arc::clone(&result)));
            self.inbox.wake.notify_one();
        }
        result
    }

    pub(crate) fn memory(&self) -> [usize; 4] {
        *self.inbox.memory.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn telemetry_gauges(&self) -> (usize, usize, usize, usize) {
        let queue = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        let total = self.config.scheduler.total_kv_blocks;
        let free = self.inbox.free.load(Ordering::Relaxed).min(total);
        (
            self.inbox.running.load(Ordering::Relaxed),
            queue.pending.len(),
            total - free,
            total,
        )
    }

    pub(crate) fn metrics(&self) -> String {
        let (running, waiting, occupied, total) = self.telemetry_gauges();
        format!(
            r#""running":{},"waiting":{},"peak_batch_sequences":{},"free_kv_blocks":{},"occupied_kv_blocks":{},"total_kv_blocks":{},"max_num_seqs":{},"max_model_len":{}"#,
            running,
            waiting,
            self.inbox.peak.load(Ordering::Relaxed),
            total - occupied,
            occupied,
            total,
            self.config.scheduler.max_num_seqs,
            self.config.max_model_len
        )
    }
}

impl Drop for BatchService {
    fn drop(&mut self) {
        self.inbox
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stopped = true;
        self.inbox.wake.notify_one();
    }
}

impl crate::DaemonState {
    /// Move the resident engine into a dedicated model thread. Legacy trim,
    /// prefix reuse, and per-connection sampling must not modify its cache.
    pub fn start_batching(&self, config: BatchConfig) -> Result<(), String> {
        self.start_batching_with_snapshots(config, None)
    }

    pub fn start_batching_with_snapshots(
        &self,
        config: BatchConfig,
        snapshots: Option<&SnapshotConfig>,
    ) -> Result<(), String> {
        if self.batching.get().is_some() {
            return Err("batching already initialized".into());
        }
        let service = self.take_batch_engine(config, snapshots)?;
        self.batching
            .set(service)
            .map_err(|_| "batching already initialized".into())
    }

    fn take_batch_engine(
        &self,
        config: BatchConfig,
        snapshots: Option<&SnapshotConfig>,
    ) -> Result<BatchService, String> {
        let cache = snapshots.map(|s| (s, self.zdr));
        let cpu = self
            .cpu_q4_engine
            .lock()
            .map_err(|_| "CPU engine lock failed")?
            .take();
        if let Some(engine) = cpu {
            return BatchService::start(
                config,
                engine,
                |e| [e.weights_bytes(), e.kv_cache_bytes(), e.scratch_bytes(), 0],
                cache,
            );
        }
        #[cfg(feature = "cuda")]
        {
            let engine = self
                .cuda
                .engine
                .lock()
                .map_err(|_| "CUDA engine lock failed")?
                .take()
                .ok_or("paged batching needs a loaded CPU or full CUDA resident model")?;
            BatchService::start(
                config,
                engine,
                |e| {
                    [
                        e.weights_bytes(),
                        e.kv_cache_bytes(),
                        e.scratch_bytes(),
                        e.total_vram_bytes(),
                    ]
                },
                cache,
            )
        }
        #[cfg(not(feature = "cuda"))]
        Err("paged batching needs a loaded CPU resident model".into())
    }
}
