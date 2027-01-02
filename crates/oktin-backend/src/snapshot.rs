/// A complete aligned attention prefix, in logical order. Page addresses are
/// process-local and never serialized. A stable layout changes whenever any
/// stored field, precision, scale or positional convention changes.
///
/// Contiguous backends take 0..n. Paged backends take arbitrary physical
/// blocks in sequence order. Import publishes a fully usable prefix or fails.
/// A caller must discard any destination touched by a failed device transfer.
pub trait KvTransfer {
    fn kv_layout(&self) -> Result<String, String>;
    fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String>;
    fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String>;
    fn import_kv(
        &mut self,
        block_size: usize,
        blocks: &[usize],
        bytes: &[u8],
    ) -> Result<(), String>;
}

use crate::ComputeBackend;
use oktin_kv::ssd::SsdCache;
use oktin_protocol::{EngineError, ZdrMode, ZdrPolicy};
use std::path::PathBuf;

/// One private deployment scope per cache. The fingerprint must cover the
/// actual weights and the numerical execution profile, not just a model alias.
#[derive(Clone, Debug)]
pub struct SnapshotConfig {
    pub directory: PathBuf,
    pub quota_bytes: u64,
    pub warm_bytes: usize,
    pub scope: String,
    pub fingerprint: [u8; 32],
}

/// A store bound to one backend's layout. Never serialize device addresses.
pub struct PrefixSnapshots {
    store: SsdCache,
    block: usize,
    max_blocks: usize,
    layout: String,
}

impl SnapshotConfig {
    pub fn bind(
        &self,
        policy: ZdrPolicy,
        backend: &dyn KvTransfer,
        block: usize,
    ) -> Result<PrefixSnapshots, String> {
        if policy.mode != ZdrMode::Standard || !policy.allow_prefix_cache || !policy.allow_kv_spill
        {
            return Err(
                "SSD cache requires standard mode, --allow-prefix-cache and --allow-kv-spill"
                    .into(),
            );
        }
        if self.scope.trim().is_empty() || block == 0 {
            return Err("missing private cache scope or block size".into());
        }
        let layout = backend.kv_layout()?;
        let size = backend.kv_block_bytes(block)?;
        let available = self.quota_bytes.saturating_sub(SsdCache::HEADER_BYTES);
        if size == 0 || size as u64 > available {
            return Err("KV block exceeds SSD quota".into());
        }
        let mut namespace = self.fingerprint.to_vec();
        namespace.extend_from_slice(&(self.scope.len() as u64).to_le_bytes());
        namespace.extend_from_slice(self.scope.as_bytes());
        namespace.extend_from_slice(layout.as_bytes());
        let mut store = SsdCache::open(&self.directory, &namespace, block, size, self.quota_bytes)
            .map_err(|e| format!("cannot open SSD KV cache: {e}"))?;
        store.set_ram_budget(self.warm_bytes);
        Ok(PrefixSnapshots {
            store,
            block,
            layout,
            max_blocks: usize::try_from(available / size as u64).unwrap_or(usize::MAX),
        })
    }
}

impl PrefixSnapshots {
    pub fn trim_ram(&self) -> usize {
        self.store.trim_ram()
    }
    pub fn ram_bytes(&self) -> usize {
        self.store.ram_bytes()
    }

    /// Keep a suffix to produce the first logits, including on exact matches.
    pub fn cacheable(&self, prompt_len: usize) -> usize {
        (prompt_len.saturating_sub(1) / self.block).min(self.max_blocks) * self.block
    }

    pub fn lookup(&self, prompt: &[u32]) -> Option<(usize, Vec<u8>)> {
        self.store.load(&prompt[..self.cacheable(prompt.len())])
    }

    pub fn publish(
        &self,
        backend: &mut dyn KvTransfer,
        tokens: &[u32],
        ids: &[usize],
    ) -> Result<(), String> {
        self.extend(backend, tokens, 0, ids)
    }

    /// Transfer only the new physical pages after the last published boundary.
    pub fn extend(
        &self,
        backend: &mut dyn KvTransfer,
        tokens: &[u32],
        start: usize,
        ids: &[usize],
    ) -> Result<(), String> {
        if tokens.is_empty()
            || start >= tokens.len()
            || !start.is_multiple_of(self.block)
            || ids.len().checked_mul(self.block) != Some(tokens.len() - start)
            || ids.len() > self.max_blocks
            || backend.kv_layout()? != self.layout
        {
            return Err("incompatible KV export".into());
        }
        let bytes = backend.export_kv(self.block, ids)?;
        self.store
            .append(tokens, start, &bytes)
            .map_err(|e| e.to_string())
    }

    /// Contiguous backend entry point. The caller supplies one fresh request.
    /// Unlike prefill(), decode_step() always honors an explicit position.
    pub fn prefill(
        &self,
        backend: &mut dyn ComputeBackend,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, usize), EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::new("empty_prompt", "missing prompt"));
        }
        let incompatible = |e| EngineError::new("kv_snapshot", e);
        let transfer = backend
            .kv_transfer()
            .ok_or_else(|| incompatible("no KV transfer".to_string()))?;
        if transfer.kv_layout().map_err(incompatible)? != self.layout {
            return Err(incompatible("KV layout changed".to_string()));
        }
        backend.trim();
        backend.kv_alloc(tokens.len())?;
        let (logits, cached) = if let Some((n, bytes)) = self.lookup(tokens) {
            let ids: Vec<_> = (0..n / self.block).collect();
            let transfer = backend
                .kv_transfer()
                .ok_or_else(|| incompatible("no KV transfer".into()))?;
            transfer
                .import_kv(self.block, &ids, &bytes)
                .map_err(incompatible)?;
            backend
                .restore_prefix_tokens(&tokens[..n])
                .map_err(incompatible)?;
            let mut last = Vec::new();
            for (pos, &token) in tokens.iter().enumerate().skip(n) {
                last = backend.decode_step(token, pos)?;
            }
            (last, n)
        } else {
            (backend.prefill(tokens)?, 0)
        };
        let end = self.cacheable(tokens.len());
        if end > cached
            && let Some(transfer) = backend.kv_transfer()
        {
            let ids: Vec<_> = (0..end / self.block).collect();
            // The cache is disposable. A full disk must not fail generation.
            // Contiguous adapters export a complete range. Persist only the
            // suffix and reuse previously committed blocks.
            if let Ok(data) = transfer.export_kv(self.block, &ids)
                && let Ok(size) = transfer.kv_block_bytes(self.block)
                && let Some(offset) = (cached / self.block).checked_mul(size)
                && let Some(delta) = data.get(offset..)
            {
                let _ = self.store.append(&tokens[..end], cached, delta);
            }
        }
        Ok((logits, cached))
    }
}
