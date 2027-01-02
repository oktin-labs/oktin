use super::*;

/// Full CPU-resident decoder: embedding, all layers and LM head live in RAM.
pub struct CpuResidentEngine {
    pub cfg: CpuModelConfig,
    embed: HostWeight,
    pos_embed: Option<Vec<f32>>,
    embed_norm: Option<(Vec<f32>, Option<Vec<f32>>)>,
    final_norm: Vec<f32>,
    lm_head: Option<HostWeight>,
    score_head: Option<HostWeight>,
    pub layers: Vec<CpuLayer>,
    rope: Rope,
    cached_tokens: Vec<u32>,
    logits_scratch: Vec<f32>,
    decode_scratch: CpuDecodeScratch,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub sampling: SamplingConfig,
    prefill_chunk: usize,
    yield_ms: u64,
    live_hints: Option<std::sync::Arc<oktin_protocol::LiveGovernorHints>>,
    rng_state: u64,
    /// Sparse MoE expert residency cache wired into `forward_tokens` & `set_trim_level`.
    pub moe_cache: crate::moe_cache::MoeExpertCache,
    /// Current OS memory-pressure trim level for MoE eviction.
    pub trim_level: oktin_hw::governor::TrimLevel,
    /// Opt-in `Fast-TurboQuant` FWHT rotated `i8` KV cache enabled across all layers.
    pub use_turbo_kv: bool,
    /// True when the loaded architecture matches a native ternary (BitNet 1.58b) model.
    pub is_native_ternary: bool,
    /// SSD/flash cold-layer streaming plan when model exceeds hot RAM budget (disabled in ZDR strict).
    pub cold_stream_plan: Option<crate::flash_stream::NeuronBundlePlan>,
    has_linear_attention: bool,
    paged: Option<CpuPagedCache>,
}

/// Minimum available host RAM (MiB) required before issuing speculative `MADV_WILLNEED`
/// readahead for the next layer. Below this threshold we skip prefetching to avoid page-cache
/// thrashing or OOM pressure on memory-constrained devices.
const WILLNEED_MIN_AVAIL_RAM_MB: u64 = 1024;

/// Parses the layer index from a tensor name across all supported architecture naming schemes
/// without heap allocation.
#[inline]
pub(crate) fn parse_tensor_layer_index(name: &str) -> Option<usize> {
    const PREFIXES: &[&str] = &[
        "model.layers.",
        "layers.",
        "encoder.layer.",
        "roberta.encoder.layer.",
        "bert.encoder.layer.",
        "blk.",
    ];
    for prefix in PREFIXES {
        if let Some(rest) = name.strip_prefix(prefix)
            && let Some((num, _)) = rest.split_once('.')
            && let Ok(idx) = num.parse::<usize>()
        {
            return Some(idx);
        }
    }
    None
}

/// Groups tensor names by layer index in a single `O(n_tensors)` pass with zero `String` allocations.
pub fn index_tensors_by_layer(
    entries: &[oktin_loader::TensorEntry],
    n_layers: usize,
) -> Vec<Vec<&str>> {
    let mut by_layer = vec![Vec::new(); n_layers];
    for e in entries {
        if let Some(idx) = parse_tensor_layer_index(&e.name)
            && idx < n_layers
        {
            by_layer[idx].push(e.name.as_str());
        }
    }
    by_layer
}

/// Issues `AdviceHint::WillNeed` (`madvise(MADV_WILLNEED)`) for every pre-indexed tensor in
/// `layer_tensors` when available RAM headroom permits.
pub fn advise_layer_slice_willneed(
    loader: &dyn ModelFormatLoader,
    layer_tensors: &[&str],
) -> usize {
    if oktin_loader::release_weights_enabled() {
        return 0;
    }
    let avail_mb = oktin_hw::available_ram_mb();
    if avail_mb < WILLNEED_MIN_AVAIL_RAM_MB {
        return 0;
    }
    let entry_sizes: std::collections::HashMap<&str, u64> = loader
        .tensor_entries()
        .iter()
        .map(|e| (e.name.as_str(), e.byte_len as u64))
        .collect();
    let layer_bytes: u64 = layer_tensors
        .iter()
        .filter_map(|&name| entry_sizes.get(name).copied())
        .sum();
    let required_mb =
        WILLNEED_MIN_AVAIL_RAM_MB.max(layer_bytes.div_ceil(1024 * 1024).saturating_mul(2));
    if avail_mb < required_mb {
        return 0;
    }
    for &name in layer_tensors {
        let _ = loader.advise_tensor(name, AdviceHint::WillNeed);
    }
    layer_tensors.len()
}

impl CpuResidentEngine {
    /// Loads every tensor into RAM (`Q4_G64` when `use_q4`, otherwise BF16).
    pub fn load(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        use_q4: bool,
    ) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy(loader, max_seq, policy)
    }

    /// Loads every tensor into RAM using a full [`CpuQuantPolicy`] (`Q2_I64`–`Q8_G64`, `auto`, `bf16`).
    pub fn load_with_policy(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        policy: CpuQuantPolicy,
    ) -> Result<Self, String> {
        Self::load_with_policy_budget(loader, max_seq, policy, None, false)
    }

    /// Loads every tensor into RAM with an optional `--memory-guard` RAM budget override and ZDR strict flag.
    pub fn load_with_policy_budget(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        policy: CpuQuantPolicy,
        hot_ram_budget_mb_override: Option<u64>,
        zdr_strict: bool,
    ) -> Result<Self, String> {
        Self::load_with_policy_budget_progress(
            loader,
            max_seq,
            policy,
            hot_ram_budget_mb_override,
            zdr_strict,
            None,
        )
    }

    /// Loads every tensor into RAM with an optional per-layer progress callback `(done, total)`.
    #[cold]
    #[inline(never)]
    pub fn load_with_policy_budget_progress(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        policy: CpuQuantPolicy,
        hot_ram_budget_mb_override: Option<u64>,
        zdr_strict: bool,
        mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<Self, String> {
        let t_load_start = std::time::Instant::now();
        let timings = std::cell::RefCell::new(LoadPhaseTimings::default());
        let cfg = CpuModelConfig::from_loader(loader, max_seq)?;
        let entries = loader.tensor_entries();
        let n_layers = loader.metadata().layer_count as usize;
        #[cfg(feature = "bitnet-158")]
        let is_native_ternary = loader
            .metadata()
            .architectures
            .iter()
            .any(|a| crate::bitnet_158::is_native_ternary_arch(a))
            || crate::bitnet_158::is_native_ternary_arch(&loader.metadata().model_type)
            || loader
                .metadata()
                .quantization_method
                .as_deref()
                .is_some_and(crate::bitnet_158::is_native_ternary_arch);
        #[cfg(not(feature = "bitnet-158"))]
        let is_native_ternary = false;
        let total_model_bytes: usize = entries
            .iter()
            .map(|e| loader.weights_slice(&e.name).map(|b| b.len()).unwrap_or(0))
            .fold(0usize, usize::saturating_add);
        let budget_mb = hot_ram_budget_mb_override
            .unwrap_or_else(|| oktin_hw::HardwareProfile::detect().budget.hot_ram_budget_mb);
        let hot_ram_budget = (budget_mb as usize).saturating_mul(1024 * 1024);
        let cold_stream_plan =
            if !zdr_strict && hot_ram_budget > 0 && total_model_bytes > hot_ram_budget {
                let profile = oktin_hw::profile::OktinDeviceProfile::detect(
                    oktin_hw::governor::GovernorMode::Auto,
                    None,
                );
                let (plan, warn) = crate::flash_stream::plan_neuron_bundle_read(
                    profile.storage_class,
                    profile.page_size,
                    profile.fs_sector_size,
                    0,
                    total_model_bytes.min(512 * 1024),
                    None,
                );
                if let Some(msg) = warn {
                    oktin_protocol::oktin_log!(
                        oktin_protocol::LogLevel::Warn,
                        "oktin-core",
                        "flash_stream_fallback",
                        "{msg}"
                    );
                }
                Some(plan)
            } else {
                None
            };
        let find = |cands: &[&str]| -> Result<String, String> {
            cands
                .iter()
                .find(|c| entries.iter().any(|e| e.name == **c))
                .map(|c| c.to_string())
                .ok_or_else(|| format!("missing tensor: {}", cands.join(", ")))
        };
        let matrix = |name: &str, out_dim: usize, in_dim: usize| -> Result<HostWeight, String> {
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let t_read = std::time::Instant::now();
            let bytes = loader
                .weights_slice(name)
                .map_err(|err| format!("read {name}: {err}"))?;
            let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
            timings.borrow_mut().mmap_read += t_read.elapsed();
            let tier = policy.resolve_tensor(name, n_layers);
            let t_q = std::time::Instant::now();
            let mut w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier)?;
            w.repack_q4_auto_tiles();
            timings.borrow_mut().quantize += t_q.elapsed();
            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
            Ok(w)
        };

        let embed_name = find(&[
            "model.embed_tokens.weight",
            "embed_tokens.weight",
            "embeddings.word_embeddings.weight",
            "roberta.embeddings.word_embeddings.weight",
            "bert.embeddings.word_embeddings.weight",
        ])?;
        let embed = matrix(&embed_name, cfg.vocab, cfg.hidden)?;
        let owned_f32 = |e: &oktin_loader::TensorEntry| -> Result<Vec<f32>, String> {
            let start = std::time::Instant::now();
            let raw = loader
                .weights_slice(&e.name)
                .map_err(|err| format!("read {}: {err}", e.name))?;
            let values = decode_tensor_to_f32(&e.name, e.dtype, raw)?;
            timings.borrow_mut().mmap_read += start.elapsed();
            let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
            Ok(values)
        };
        let pos_embed = [
            "embeddings.position_embeddings.weight",
            "roberta.embeddings.position_embeddings.weight",
            "bert.embeddings.position_embeddings.weight",
        ]
        .iter()
        .find_map(|c| owned_f32(entries.iter().find(|e| e.name == *c)?).ok());
        let embed_norm = [
            ("embeddings.LayerNorm.weight", "embeddings.LayerNorm.bias"),
            (
                "roberta.embeddings.LayerNorm.weight",
                "roberta.embeddings.LayerNorm.bias",
            ),
            (
                "bert.embeddings.LayerNorm.weight",
                "bert.embeddings.LayerNorm.bias",
            ),
        ]
        .iter()
        .find_map(|(wn, bn)| {
            let we = entries.iter().find(|e| e.name == *wn)?;
            let w = owned_f32(we).ok()?;
            let b = entries
                .iter()
                .find(|e| e.name == *bn)
                .and_then(|be| owned_f32(be).ok());
            Some((w, b))
        });
        let mut final_norm = if let Ok(norm_name) = find(&["model.norm.weight", "norm.weight"]) {
            let norm_entry = entries
                .iter()
                .find(|e| e.name == norm_name)
                .ok_or_else(|| format!("missing tensor: {norm_name}"))?;
            owned_f32(norm_entry)?
        } else if cfg.is_encoder_post_ln {
            Vec::new()
        } else {
            return Err("missing tensor: model.norm.weight, norm.weight".to_string());
        };
        if cfg.rmsnorm_unit_offset {
            for x in &mut final_norm {
                *x += 1.0;
            }
        }
        let lm_head = if entries.iter().any(|e| e.name == "lm_head.weight") {
            Some(matrix("lm_head.weight", cfg.vocab, cfg.hidden)?)
        } else {
            None
        };
        let score_head = [
            "score.weight",
            "classifier.weight",
            "classifier.out_proj.weight",
        ]
        .iter()
        .find_map(|cand| {
            let entry = entries.iter().find(|e| e.name == *cand)?;
            if entry.shape.len() == 2 && entry.shape[1] == cfg.hidden {
                matrix(cand, entry.shape[0], entry.shape[1]).ok()
            } else {
                None
            }
        });
        let layer_tensors = index_tensors_by_layer(entries, n_layers);
        if n_layers > 0 {
            oktin_hw::check_load_headroom(0, n_layers)?;
            advise_layer_slice_willneed(loader, &layer_tensors[0]);
        }
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            if l > 0 {
                oktin_hw::check_load_headroom(l, n_layers)?;
            }
            // Overlap OS page-cache readahead for layer l+1 with rayon quantization of layer l.
            if l + 1 < n_layers {
                advise_layer_slice_willneed(loader, &layer_tensors[l + 1]);
            }
            layers.push(CpuLayer::load_with_policy_and_cache_timings(
                loader,
                l,
                n_layers,
                policy,
                None,
                None,
                Some(&mut *timings.borrow_mut()),
            )?);
            if let Some(cb) = on_progress.as_deref_mut() {
                cb(l + 1, n_layers);
            }
        }
        if is_native_ternary {
            for layer in &mut layers {
                layer.convert_weights_to_ternary_158();
            }
        }
        if zdr_strict {
            for layer in &mut layers {
                layer.set_zdr_strict(true);
            }
        }
        let rope = Rope::new_with_scaling(
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.rope_theta,
            cfg.rope_scaling,
        );
        oktin_protocol::oktin_log!(
            oktin_protocol::LogLevel::Info,
            "oktin-core",
            "cpu_load_timings",
            "{}",
            timings.into_inner().format_summary(t_load_start.elapsed())
        );
        let is_moe = layers.iter().any(|layer| layer.moe.is_some());
        let mut moe_cache = crate::moe_cache::MoeExpertCache::new(is_moe, 8);
        if zdr_strict {
            moe_cache.configure_prewarm(0, false);
        }
        Ok(Self {
            cfg,
            embed,
            pos_embed,
            embed_norm,
            final_norm,
            lm_head,
            score_head,
            layers,
            rope,
            cached_tokens: Vec::new(),
            logits_scratch: Vec::new(),
            decode_scratch: CpuDecodeScratch::default(),
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            repetition_window: DEFAULT_REPETITION_WINDOW,
            sampling: SamplingConfig::default(),
            prefill_chunk: PREFILL_CHUNK,
            yield_ms: 0,
            live_hints: None,
            rng_state: 42,
            moe_cache,
            trim_level: oktin_hw::governor::TrimLevel::L0Normal,
            use_turbo_kv: false,
            is_native_ternary,
            cold_stream_plan,
            has_linear_attention: loader.metadata().has_linear_attention,
            paged: None,
        })
    }

    /// Enables or disables opt-in `Fast-TurboQuant` FWHT KV rotation on every `CpuLayer`.
    pub fn set_turbo_kv(&mut self, enabled: bool) {
        self.cached_tokens.clear();
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            layer.set_turbo_kv(enabled, idx);
        }
        self.use_turbo_kv = enabled;
    }

    /// Selects the `TurboQuantMode` (`turbo`, `turbo4`, `turbo4qjl`) across every `CpuLayer`.
    pub fn set_turbo_mode(&mut self, mode: crate::kv_turbo::TurboQuantMode) {
        self.cached_tokens.clear();
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            layer.set_turbo_mode(mode, idx);
        }
        self.use_turbo_kv = true;
    }

    /// Enables block-aligned GDN checkpoints only when caller permits prefix caching
    /// (`ZdrMode::Standard --allow-prefix-cache`).
    pub fn set_gdn_prefix_cache(&mut self, allow: bool) {
        for layer in &mut self.layers {
            if let Some(ref mut gdn) = layer.linear_attn {
                gdn.allow_prefix_cache = allow;
                if !allow {
                    gdn.gdn_radix.invalidate_all();
                }
            }
        }
    }

    /// Propagates live OS memory-pressure [`oktin_hw::governor::TrimLevel`] to the MoE cache.
    pub fn set_trim_level(&mut self, level: oktin_hw::governor::TrimLevel) -> usize {
        self.trim_level = level;
        self.moe_cache.apply_trim(level)
    }

    /// Disables cold SSD/flash streaming plans and enables KV zeroize when `--zdr-mode strict` is active.
    pub fn set_zdr_strict(&mut self, strict: bool) {
        if strict {
            self.cold_stream_plan = None;
        }
        self.moe_cache.configure_prewarm(0, !strict);
        for layer in &mut self.layers {
            layer.set_zdr_strict(strict);
        }
    }

    /// Opts in to a maximum number of existing expert-weight bytes per step.
    /// Routing history is held only in RAM and only in standard ZDR mode.
    pub fn configure_moe_prewarm(&mut self, budget_bytes: usize, mode: oktin_protocol::ZdrMode) {
        self.moe_cache
            .configure_prewarm(budget_bytes, mode == oktin_protocol::ZdrMode::Standard);
    }

    /// Seeds optional `(layer, expert, activation_count)` frequencies in memory.
    /// Invalid experts and profiles submitted while prewarming is disabled are ignored.
    /// The caller is responsible for matching the profile to the loaded model.
    pub fn seed_moe_prewarm_profile(&mut self, profile: &[(usize, usize, u64)]) -> usize {
        let mut accepted = 0;
        for &(layer, expert_id, count) in profile {
            let valid = self
                .layers
                .get(layer)
                .and_then(|layer| layer.moe.as_ref())
                .is_some_and(|moe| expert_id < moe.experts.len());
            if valid
                && self
                    .moe_cache
                    .seed_frequency(crate::moe_cache::ExpertKey { layer, expert_id }, count)
            {
                accepted += 1;
            }
        }
        accepted
    }

    fn maybe_prewarm_hot_experts(&mut self) {
        #[cfg(test)]
        {
            self.moe_cache.last_prewarm_bytes = 0;
        }
        if self.moe_cache.prewarm_configured()
            && self.trim_level == oktin_hw::governor::TrimLevel::L0Normal
        {
            self.prewarm_hot_experts(oktin_hw::available_ram_mb());
        }
    }

    fn prewarm_hot_experts(&mut self, available_mb: u64) -> usize {
        let mut remaining = self.moe_cache.prewarm_budget(self.trim_level, available_mb);
        let budget = remaining;
        if remaining > 0 {
            for key in self.moe_cache.hot_experts() {
                let Some(expert) = self
                    .layers
                    .get(key.layer)
                    .and_then(|layer| layer.moe.as_ref())
                    .and_then(|moe| moe.experts.get(key.expert_id))
                else {
                    continue;
                };
                let bytes = expert.memory_bytes();
                if bytes > 0 && bytes <= remaining {
                    expert.touch_pages();
                    remaining -= bytes;
                }
            }
        }
        let touched = budget - remaining;
        #[cfg(test)]
        {
            self.moe_cache.last_prewarm_bytes = touched;
        }
        touched
    }

    fn forward_all_layers_moe(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
    ) {
        self.maybe_prewarm_hot_experts();
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            layer.forward_with_scratch_moe(
                hidden,
                start_pos,
                cfg,
                &self.rope,
                &mut self.decode_scratch,
                Some((&mut self.moe_cache, layer_idx, self.trim_level)),
            );
        }
    }

    /// Compresses a single KV head vector using deterministic per-layer FWHT + Rademacher rotation.
    pub fn turbo_kv_quantize_head(layer_idx: usize, head: &[f32]) -> (Vec<i8>, f32, u64) {
        let seed = 0x517c_c1b7_2722_0a95u64 ^ (layer_idx as u64);
        let rotated = crate::kv_turbo::turbo_rotate(head, seed);
        let (q, scale) = crate::kv_turbo::quantize_rotated_i8(&rotated);
        (q, scale, seed)
    }

    /// Plans a contiguous flash/SSD layer read with explicit `EPERM`/`EINVAL` fallback support.
    #[cold]
    #[inline(never)]
    pub fn plan_cold_layer_stream(
        storage: oktin_hw::profile::StorageClass,
        page_size: usize,
        sector_size: usize,
        offset: usize,
        payload_bytes: usize,
        simulated_direct_err: Option<&str>,
    ) -> (crate::flash_stream::NeuronBundlePlan, Option<String>) {
        crate::flash_stream::plan_neuron_bundle_read(
            storage,
            page_size,
            sector_size,
            offset,
            payload_bytes,
            simulated_direct_err,
        )
    }

    /// Reads an exact cold-layer neuron bundle from `file` using alignment-safe positional I/O.
    pub fn read_cold_layer_bundle(
        file: &std::fs::File,
        offset: u64,
        payload_bytes: usize,
        storage: oktin_hw::profile::StorageClass,
        page_size: usize,
        sector_size: usize,
    ) -> std::io::Result<Vec<u8>> {
        crate::flash_stream::read_neuron_bundle(
            file,
            offset,
            payload_bytes,
            storage,
            page_size,
            sector_size,
        )
    }

    /// Creates a `4 KiB`-aligned double-buffered cold-layer streamer (zero per-bundle heap allocs).
    #[cold]
    #[inline(never)]
    pub fn open_cold_layer_streamer(
        path: &std::path::Path,
        storage: oktin_hw::profile::StorageClass,
        page_size: usize,
        sector_size: usize,
    ) -> std::io::Result<(std::fs::File, crate::flash_stream::DoubleBufferedReader)> {
        let (file, direct_io) = crate::flash_stream::open_direct_or_fallback(path, storage)?;
        let reader = crate::flash_stream::DoubleBufferedReader::new(
            storage,
            page_size,
            sector_size,
            direct_io,
        )?;
        Ok((file, reader))
    }

    /// Executes a native BitNet b1.58 ternary matvec strictly gated by checkpoint metadata.
    #[cfg(feature = "bitnet-158")]
    pub fn run_ternary_matvec_checked(
        arch_name: &str,
        packed: &[u8],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, crate::bitnet_158::BitNetError> {
        crate::bitnet_158::matvec_ternary_checked(arch_name, packed, x, out_dim, in_dim, scale)
    }

    pub fn set_governor_hints(&mut self, prefill_chunk: usize, yield_ms: u64) {
        self.prefill_chunk = if prefill_chunk == 0 {
            PREFILL_CHUNK
        } else {
            prefill_chunk.clamp(8, 256)
        };
        self.yield_ms = yield_ms.min(10);
    }

    pub fn set_live_governor_hints(
        &mut self,
        hints: std::sync::Arc<oktin_protocol::LiveGovernorHints>,
    ) {
        self.live_hints = Some(hints);
    }

    #[cold]
    #[inline(never)]
    fn pace_governor_yield(&self) {
        let yield_us = self
            .live_hints
            .as_deref()
            .map_or(self.yield_ms.saturating_mul(1000), |h| h.yield_us());
        if yield_us == 0 {
            return;
        }
        if yield_us <= 200 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(yield_us));
        }
    }

    pub fn weights_bytes(&self) -> usize {
        self.embed.memory_bytes()
            + self.lm_head.as_ref().map_or(0, |w| w.memory_bytes())
            + self.score_head.as_ref().map_or(0, |w| w.memory_bytes())
            + self.layers.iter().map(|l| l.weights_bytes()).sum::<usize>()
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.kv_cache_bytes())
            .sum::<usize>()
            + self.paged.as_ref().map_or(0, CpuPagedCache::bytes)
    }

    pub fn scratch_bytes(&self) -> usize {
        self.decode_scratch.memory_bytes() + self.logits_scratch.capacity() * 4
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights_bytes() + self.kv_cache_bytes()
    }

    pub fn clear_kv(&mut self) {
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens.clear();
        for l in &mut self.layers {
            l.clear();
        }
        if let Some(paged) = &mut self.paged {
            for layer in &mut paged.layers {
                layer.clear();
            }
        }
        self.decode_scratch.zeroize_and_clear();
        oktin_protocol::zeroize_f32(&mut self.logits_scratch);
        self.logits_scratch.clear();
    }

    /// Truncates the resident KV cache and `cached_tokens` to at most `new_len` tokens.
    ///
    /// Used by Phase 2A exact prefix-split tombstoning so prefill restarts strictly at
    /// the validated block boundary prior to any modified or tombstoned block. Linear-attention
    /// (GDN/Mamba) models cannot roll back recurrent state in-place, so they clear fully.
    pub fn truncate_kv(&mut self, new_len: usize) {
        if new_len == 0 || self.has_linear_attention {
            self.clear_kv();
            return;
        }
        if new_len < self.cached_tokens.len() {
            oktin_protocol::zeroize_u32(&mut self.cached_tokens[new_len..]);
            self.cached_tokens.truncate(new_len);
        }
        let kvd = self.cfg.kv_dim;
        for l in &mut self.layers {
            l.truncate(new_len, kvd);
        }
    }

    pub fn set_sampling(&mut self, cfg: SamplingConfig) {
        self.sampling = cfg;
        self.repetition_penalty = cfg.repeat_penalty;
        self.rng_state = cfg.seed;
    }

    /// Runs a full forward pass over `tokens` skipping `lm_head` and returns normalized final
    /// hidden states `[tokens.len() * cfg.hidden]`. Clears KV cache first so calls are stateless.
    pub fn forward_hidden_all(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.forward_hidden_all_with_causal(tokens, self.cfg.is_causal)
    }

    /// Same as [`Self::forward_hidden_all`] but explicitly overrides causal vs bidirectional attention.
    pub fn forward_hidden_all_with_causal(&mut self, tokens: &[u32], causal: bool) -> Vec<f32> {
        if tokens.is_empty() {
            return Vec::new();
        }
        self.clear_kv();
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = Vec::with_capacity(tokens.len() * h);
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut row = self.embed.row_f32(tok as usize % self.cfg.vocab);
            if let Some(ref pe) = self.pos_embed {
                let p_off = pos.saturating_mul(h);
                if p_off + h <= pe.len() {
                    for (dst, &pv) in row.iter_mut().zip(&pe[p_off..p_off + h]) {
                        *dst += pv;
                    }
                }
            }
            if let Some((ref w, ref b)) = self.embed_norm {
                layernorm_inplace(&mut row, w, b.as_deref(), self.cfg.rms_eps);
            }
            if embed_scale != 1.0 {
                hidden.extend(row.into_iter().map(|v| v * embed_scale));
            } else {
                hidden.extend(row);
            }
        }
        let mut run_cfg = self.cfg.clone();
        run_cfg.is_causal = causal;
        self.forward_all_layers_moe(&mut hidden, 0, &run_cfg);
        if !self.final_norm.is_empty() {
            for row in hidden.chunks_exact_mut(h) {
                rmsnorm_inplace(row, &self.final_norm, self.cfg.rms_eps);
            }
        }
        hidden
    }

    /// Computes a dense pooled embedding vector for `tokens`.
    pub fn embed(
        &mut self,
        tokens: &[u32],
        pooling: oktin_protocol::PoolingMode,
        normalize: bool,
    ) -> Vec<f32> {
        if tokens.is_empty() {
            return vec![0.0f32; self.cfg.hidden];
        }
        let mut hidden = self.forward_hidden_all(tokens);
        let pooled = oktin_backend::math::pool_hidden_states(
            &hidden,
            tokens.len(),
            self.cfg.hidden,
            pooling,
            normalize,
        );
        oktin_protocol::zeroize_f32(&mut hidden);
        pooled
    }

    /// Runs forward pass over `prefix_embeds` (`[n_prefix, hidden]`) followed by `prompt_tokens`,
    /// returning the final hidden state of the last token (for multimodal VLM injection).
    pub fn forward_hidden_prefix(
        &mut self,
        prefix_embeds: &[f32],
        prompt_tokens: &[u32],
    ) -> Vec<f32> {
        let h = self.cfg.hidden;
        if h == 0 || (prefix_embeds.is_empty() && prompt_tokens.is_empty()) {
            return Vec::new();
        }
        let n_prefix = prefix_embeds.len() / h;
        if n_prefix == 0 && prompt_tokens.is_empty() {
            return Vec::new();
        }
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = Vec::with_capacity((n_prefix + prompt_tokens.len()) * h);
        hidden.extend_from_slice(&prefix_embeds[..n_prefix * h]);
        for &tok in prompt_tokens {
            let row = self.embed.row_f32(tok as usize % self.cfg.vocab);
            if embed_scale != 1.0 {
                hidden.extend(row.into_iter().map(|v| v * embed_scale));
            } else {
                hidden.extend(row);
            }
        }
        let cfg = self.cfg.clone();
        self.forward_all_layers_moe(&mut hidden, 0, &cfg);
        let last = hidden[hidden.len() - h..].to_vec();
        oktin_protocol::zeroize_f32(&mut hidden);
        last
    }

    /// Runs full multimodal generation starting from visual `prefix_embeds` (`[n_prefix, hidden]`)
    /// followed by text `prompt_tokens`, preserving the prefix KV states across decode steps
    /// and invalidating `cached_tokens` so subsequent text-only calls cannot match stale slots.
    pub fn generate_stream_with_prefix<F>(
        &mut self,
        prefix_embeds: &[f32],
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        mut on_token: F,
    ) -> (usize, usize, usize)
    where
        F: FnMut(u32) -> bool,
    {
        let h = self.cfg.hidden;
        if h == 0 || (prefix_embeds.is_empty() && prompt_tokens.is_empty()) {
            return (0, 0, 0);
        }
        let max_seq = self.cfg.max_seq;
        let n_prefix = (prefix_embeds.len() / h).min(max_seq.saturating_sub(2));
        let keep_toks = prompt_tokens
            .len()
            .min(max_seq.saturating_sub(n_prefix + 1));
        let prompt = &prompt_tokens[..keep_toks];
        let total_prompt = n_prefix + prompt.len();
        if total_prompt == 0 {
            return (0, 0, 0);
        }
        self.clear_kv();
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = Vec::with_capacity(total_prompt * h);
        hidden.extend_from_slice(&prefix_embeds[..n_prefix * h]);
        for &tok in prompt {
            let row = self.embed.row_f32(tok as usize % self.cfg.vocab);
            if embed_scale != 1.0 {
                hidden.extend(row.into_iter().map(|v| v * embed_scale));
            } else {
                hidden.extend(row);
            }
        }
        let cfg = self.cfg.clone();
        self.forward_all_layers_moe(&mut hidden, 0, &cfg);
        let last = &hidden[(total_prompt - 1) * h..];
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        let normed = [PreparedInput::new_for(
            rmsnorm(last, &self.final_norm, self.cfg.rms_eps),
            lm_w.needs_q4_prep(),
        )];
        if self.logits_scratch.len() != self.cfg.vocab {
            self.logits_scratch.resize(self.cfg.vocab, 0.0);
        }
        lm_w.matmul(&normed, &mut self.logits_scratch);
        oktin_protocol::zeroize_f32(&mut hidden);
        let mut next = sample_logits(&self.logits_scratch, &self.sampling, &mut self.rng_state);
        let mut generated = 0usize;
        for step in 0..max_new_tokens {
            let cur = total_prompt + step;
            if cur >= max_seq || eos_token_id == Some(next) {
                break;
            }
            if !on_token(next) {
                break;
            }
            generated += 1;
            if step + 1 < max_new_tokens && cur + 1 < max_seq {
                next = self.forward_tokens(&[next], cur, true);
            }
        }
        oktin_protocol::zeroize_f32(&mut self.logits_scratch);
        self.cached_tokens.clear();
        (0, total_prompt, generated)
    }

    /// Computes sequence classification / reward / reranker logits using `score_head`
    /// (`score.weight` / `classifier.weight`).
    pub fn classify_or_score(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (out_dim, need_prep) = match self.score_head.as_ref() {
            Some(head) => (head.out_dim(), head.needs_q4_prep()),
            None => {
                return Err("model has no score.weight or classifier.weight head".to_string());
            }
        };
        let mut hidden = self.forward_hidden_all(tokens);
        let h = self.cfg.hidden;
        if hidden.len() < h {
            return Err("empty token sequence for scoring".to_string());
        }
        let last = hidden[hidden.len() - h..].to_vec();
        oktin_protocol::zeroize_f32(&mut hidden);
        let inp = [PreparedInput::new_for(last, need_prep)];
        let mut scores = vec![0.0f32; out_dim];
        let head = self
            .score_head
            .as_ref()
            .ok_or_else(|| "score head missing".to_string())?;
        head.matmul(&inp, &mut scores);
        Ok(scores)
    }

    /// Returns whether this loaded model carries a linear scoring/classification head.
    pub fn has_score_head(&self) -> bool {
        self.score_head.is_some()
    }

    /// Feeds `tokens` at `start_pos..` and returns raw logits for the final token.
    pub fn forward_logits(&mut self, tokens: &[u32], start_pos: usize) -> Vec<f32> {
        if tokens.is_empty() {
            return vec![0.0f32; self.cfg.vocab];
        }
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = Vec::with_capacity(tokens.len() * h);
        for &tok in tokens {
            let row = self.embed.row_f32(tok as usize % self.cfg.vocab);
            if embed_scale != 1.0 {
                hidden.extend(row.into_iter().map(|v| v * embed_scale));
            } else {
                hidden.extend(row);
            }
        }
        let cfg = self.cfg.clone();
        self.forward_all_layers_moe(&mut hidden, start_pos, &cfg);
        let last = &hidden[(tokens.len() - 1) * h..];
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        let normed = [PreparedInput::new_for(
            rmsnorm(last, &self.final_norm, self.cfg.rms_eps),
            lm_w.needs_q4_prep(),
        )];
        let mut logits = vec![0.0f32; self.cfg.vocab];
        lm_w.matmul(&normed, &mut logits);
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            softcap_slice_inplace(&mut logits, cap);
        }
        logits
    }

    /// Feeds `tokens` at positions `start_pos..` and optionally computes next token logits.
    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize, compute_logits: bool) -> u32 {
        if tokens.is_empty() {
            return 0;
        }
        // Stay in the existing pool across projections and attention. Nested
        // operations still consult the elastic worker budget for task sizing.
        run_in_cpu_pool(|| self.forward_tokens_inner(tokens, start_pos, compute_logits))
    }

    fn forward_tokens_inner(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
    ) -> u32 {
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = std::mem::take(&mut self.decode_scratch.hidden_buf);
        hidden.clear();
        hidden.reserve(tokens.len() * h);
        if tokens.len() == 1 {
            self.embed
                .row_f32_into(tokens[0] as usize % self.cfg.vocab, &mut hidden);
            if embed_scale != 1.0 {
                for v in &mut hidden {
                    *v *= embed_scale;
                }
            }
        } else {
            let mut row_tmp = Vec::with_capacity(h);
            for &tok in tokens {
                self.embed
                    .row_f32_into(tok as usize % self.cfg.vocab, &mut row_tmp);
                if embed_scale != 1.0 {
                    hidden.extend(row_tmp.iter().map(|&v| v * embed_scale));
                } else {
                    hidden.extend_from_slice(&row_tmp);
                }
            }
        }
        let cfg = self.cfg.clone();
        self.forward_all_layers_moe(&mut hidden, start_pos, &cfg);
        if !compute_logits {
            self.decode_scratch.hidden_buf = hidden;
            return 0;
        }

        let last = &hidden[(tokens.len() - 1) * h..];
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        rmsnorm_into(
            last,
            &self.final_norm,
            self.cfg.rms_eps,
            &mut self.decode_scratch.normed_buf,
        );
        let normed_ref = self
            .decode_scratch
            .prep
            .prepare(&self.decode_scratch.normed_buf, lm_w.needs_q4_prep());
        if self.logits_scratch.len() != self.cfg.vocab {
            self.logits_scratch.resize(self.cfg.vocab, 0.0);
        }
        lm_w.matmul_single(normed_ref, &mut self.logits_scratch);
        self.decode_scratch.hidden_buf = hidden;
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            softcap_slice_inplace(&mut self.logits_scratch, cap);
        }
        if self.repetition_penalty > 1.0 {
            let win = self.repetition_window;
            let start = self.cached_tokens.len().saturating_sub(win);
            apply_repetition_penalty_with_scratch(
                &mut self.logits_scratch,
                &self.cached_tokens[start..],
                self.repetition_penalty,
                &mut self.decode_scratch.seen_buf,
            );
        }
        sample_logits(&self.logits_scratch, &self.sampling, &mut self.rng_state)
    }

    /// Runs a single batched forward pass over `tokens` starting at `start_pos`, leaving KV caches
    /// populated for `start_pos..start_pos + tokens.len()`, and returns the target model's exact
    /// greedy next token for every row `0..tokens.len()`.
    ///
    /// Mirrors `ResidentCudaEngine::verify_tokens_batch_gpu`: projects all `m` hidden rows through
    /// `rmsnorm` + `lm_head`, applying `final_logit_softcapping` before `apply_repetition_penalty`
    /// on each sequential window (`[cached_tokens..., tokens[..=i]]`).
    pub fn verify_tokens_batch_cpu(&mut self, tokens: &[u32], start_pos: usize) -> Vec<u32> {
        let m = tokens.len().min(self.cfg.max_seq.saturating_sub(start_pos));
        if m == 0 {
            return Vec::new();
        }
        let tokens = &tokens[..m];
        let h = self.cfg.hidden;
        let embed_scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        let mut hidden = std::mem::take(&mut self.decode_scratch.hidden_buf);
        hidden.clear();
        hidden.reserve(m * h);
        let mut row_tmp = Vec::with_capacity(h);
        for &tok in tokens {
            self.embed
                .row_f32_into(tok as usize % self.cfg.vocab, &mut row_tmp);
            if embed_scale != 1.0 {
                hidden.extend(row_tmp.iter().map(|&v| v * embed_scale));
            } else {
                hidden.extend_from_slice(&row_tmp);
            }
        }
        forward_layers_with_scratch(
            &mut self.layers,
            &mut hidden,
            start_pos,
            &self.cfg,
            &self.rope,
            &mut self.decode_scratch,
        );

        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        let need_lm_prep = lm_w.needs_q4_prep();
        if self.logits_scratch.len() != self.cfg.vocab {
            self.logits_scratch.resize(self.cfg.vocab, 0.0);
        }
        let cap = self.cfg.final_logit_softcapping.unwrap_or(0.0);
        let rep = self.repetition_penalty;
        let win = self.repetition_window;
        let mut preds = Vec::with_capacity(m);
        let mut seq_hist = Vec::with_capacity(win);

        for (i, row) in hidden.chunks_exact(h).take(m).enumerate() {
            rmsnorm_into(
                row,
                &self.final_norm,
                self.cfg.rms_eps,
                &mut self.decode_scratch.normed_buf,
            );
            let normed_ref = self
                .decode_scratch
                .prep
                .prepare(&self.decode_scratch.normed_buf, need_lm_prep);
            lm_w.matmul_single(normed_ref, &mut self.logits_scratch);
            if cap > 0.0 {
                softcap_slice_inplace(&mut self.logits_scratch, cap);
            }
            if rep > 1.0 && win > 0 {
                seq_hist.clear();
                let added = i + 1;
                if added < win {
                    let from_cache = (win - added).min(self.cached_tokens.len());
                    let c_start = self.cached_tokens.len() - from_cache;
                    seq_hist.extend_from_slice(&self.cached_tokens[c_start..]);
                    seq_hist.extend_from_slice(&tokens[..added]);
                } else {
                    seq_hist.extend_from_slice(&tokens[added - win..added]);
                }
                apply_repetition_penalty_with_scratch(
                    &mut self.logits_scratch,
                    &seq_hist,
                    rep,
                    &mut self.decode_scratch.seen_buf,
                );
            }
            preds.push(oktin_backend::math::argmax_f32(&self.logits_scratch));
        }
        self.decode_scratch.hidden_buf = hidden;
        preds
    }

    /// Streams tokens using opt-in suffix n-gram self-speculation (greedy-only; falls back to
    /// [`Self::generate_stream`] whenever `temperature > 0.0`).
    /// Guarantees exact autoregressive greedy target parity.
    pub fn generate_ngram_speculative_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        draft_k: usize,
        on_token: F,
    ) -> (usize, usize, usize, oktin_protocol::SpeculativeStats)
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_ngram_speculative_stream_with_policy(
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            oktin_protocol::SpeculativeOptions::fixed(draft_k),
            on_token,
        )
    }

    /// Use measured per-round throughput to select lookahead when `adaptive` is true.
    pub fn generate_ngram_speculative_stream_with_policy<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        options: oktin_protocol::SpeculativeOptions,
        mut on_token: F,
    ) -> (usize, usize, usize, oktin_protocol::SpeculativeStats)
    where
        F: FnMut(u32) -> bool,
    {
        if self.sampling.temperature > 0.0 {
            let (c, p, g) =
                self.generate_stream(prompt_tokens, max_new_tokens, eos_token_id, on_token);
            return (c, p, g, oktin_protocol::SpeculativeStats::default());
        }
        if prompt_tokens.is_empty() {
            return (0, 0, 0, oktin_protocol::SpeculativeStats::default());
        }
        let max_seq = self.cfg.max_seq;
        let sink_buf: Vec<u32>;
        let prompt: &[u32] = if prompt_tokens.len() >= max_seq {
            self.clear_kv();
            let keep_recent = max_seq.saturating_sub(128).max(16);
            let mut sink = crate::kv_sink::StreamingKvSink::new(4, keep_recent);
            for (idx, &tok) in prompt_tokens.iter().enumerate() {
                sink.push(tok, idx < 4);
            }
            sink_buf = sink
                .ordered_rope_positions()
                .into_iter()
                .map(|(slot, _)| slot.token_id)
                .collect();
            &sink_buf
        } else {
            prompt_tokens
        };

        let matched = self
            .cached_tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let common = matched.min(prompt.len() - 1);
        self.cached_tokens.truncate(common);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.layers {
            l.truncate(common, kvd);
        }

        let new_prefill = prompt.len() - common;
        let chunk_sz = self.prefill_chunk.max(1);
        let mut prev_tok = 0u32;
        let mut pos = common;
        while pos < prompt.len() {
            let end = (pos + chunk_sz).min(prompt.len());
            let is_last = end == prompt.len();
            self.cached_tokens.extend_from_slice(&prompt[pos..end]);
            prev_tok = self.forward_tokens(&prompt[pos..end], pos, is_last);
            pos = end;
            if !is_last {
                self.pace_governor_yield();
            }
        }

        let mut stats = oktin_protocol::SpeculativeStats::default();
        let mut emitted = 0usize;
        if max_new_tokens == 0 || prompt.len() >= max_seq || eos_token_id == Some(prev_tok) {
            return (common, new_prefill, emitted, stats);
        }
        emitted += 1;
        if !on_token(prev_tok) {
            return (common, new_prefill, emitted, stats);
        }

        let k = options.draft_k.clamp(1, 8);
        let mut policy = options
            .adaptive
            .then(|| oktin_protocol::AdaptiveSpeculation::new(k));
        let mut ema = oktin_protocol::NgramEma::default();
        let mut estimator = crate::speculative::OnlineAcceptanceEstimator::new();
        let mut sam = crate::speculative::SuffixAutomaton::new();
        let mut draft_tokens = Vec::with_capacity(k);
        let mut verify_input = Vec::with_capacity(k + 1);
        let mut hist = Vec::with_capacity(self.cached_tokens.len() + max_new_tokens);
        hist.extend_from_slice(&self.cached_tokens);
        hist.push(prev_tok);
        sam.extend_slice(&hist);

        while emitted < max_new_tokens {
            let cur_len = self.cached_tokens.len();
            if cur_len + 1 >= max_seq {
                break;
            }
            let room = (max_new_tokens - emitted).min(max_seq - cur_len - 1);
            let policy_k = policy.as_mut().map_or(k, |p| p.next_k());
            let budget_k = if estimator.step_count() >= 2 {
                estimator.recommend_depth(1, 0, policy_k)
            } else {
                policy_k
            };
            let round_k = budget_k.min(room);
            let started = policy.as_ref().map(|_| std::time::Instant::now());
            draft_tokens.clear();
            if round_k > 0 && ema.should_draft() {
                draft_tokens = sam.propose_draft(&hist, round_k);
                if draft_tokens.is_empty() {
                    oktin_protocol::propose_ngram_draft(&hist, 5, 2, round_k, &mut draft_tokens);
                }
            }
            if draft_tokens.is_empty() {
                self.cached_tokens.push(prev_tok);
                let next_tok = self.forward_tokens(&[prev_tok], cur_len, true);
                if let (Some(policy), Some(started)) = (&mut policy, started) {
                    policy.record(
                        round_k,
                        0,
                        0,
                        started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    );
                }
                if eos_token_id == Some(next_tok) {
                    break;
                }
                emitted += 1;
                if !on_token(next_tok) {
                    break;
                }
                hist.push(next_tok);
                sam.extend(next_tok);
                prev_tok = next_tok;
                continue;
            }

            verify_input.clear();
            verify_input.push(prev_tok);
            verify_input.extend_from_slice(&draft_tokens);
            let preds = self.verify_tokens_batch_cpu(&verify_input, cur_len);
            let elapsed =
                started.map(|start| start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            stats.rounds += 1;
            stats.proposed += draft_tokens.len();

            let mut accepted = 0usize;
            let mut stop = false;
            for (i, &d_tok) in draft_tokens.iter().enumerate() {
                let t_tok = preds[i];
                if eos_token_id == Some(t_tok) {
                    stop = true;
                    break;
                }
                emitted += 1;
                stats.emitted += 1;
                if !on_token(t_tok) {
                    stop = true;
                    break;
                }
                hist.push(t_tok);
                sam.extend(t_tok);
                if t_tok == d_tok {
                    accepted += 1;
                    stats.accepted += 1;
                } else {
                    prev_tok = t_tok;
                    break;
                }
                if emitted >= max_new_tokens {
                    stop = true;
                    break;
                }
            }
            if !stop && accepted == draft_tokens.len() && cur_len + accepted + 1 < max_seq {
                let bonus = preds[draft_tokens.len()];
                if eos_token_id == Some(bonus) {
                    stop = true;
                } else {
                    emitted += 1;
                    stats.emitted += 1;
                    if !on_token(bonus) {
                        stop = true;
                    }
                    hist.push(bonus);
                    sam.extend(bonus);
                    prev_tok = bonus;
                }
            }

            let committed_end = cur_len + accepted + 1;
            for &t in &verify_input[..accepted + 1] {
                self.cached_tokens.push(t);
            }
            for l in &mut self.layers {
                l.truncate(committed_end, kvd);
            }
            ema.record(accepted, draft_tokens.len());
            estimator.update(accepted, draft_tokens.len());
            if !stop && let (Some(policy), Some(elapsed)) = (&mut policy, elapsed) {
                policy.record(round_k, draft_tokens.len(), accepted, elapsed);
            }
            if stop {
                break;
            }
        }
        estimator.reset();
        sam.clear();
        oktin_protocol::zeroize_u32(&mut hist);
        oktin_protocol::zeroize_u32(&mut draft_tokens);
        oktin_protocol::zeroize_u32(&mut verify_input);
        (common, new_prefill, emitted, stats)
    }

    /// Streams greedy tokens with longest-common-prefix KV reuse.
    /// Returns `(reused_prefix_tokens, new_prefill_tokens, generated_tokens)`.
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        mut on_token: F,
    ) -> (usize, usize, usize)
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return (0, 0, 0);
        }
        let max_seq = self.cfg.max_seq;
        let sink_buf: Vec<u32>;
        let prompt: &[u32] = if prompt_tokens.len() >= max_seq {
            self.clear_kv();
            let keep_recent = max_seq.saturating_sub(128).max(16);
            let mut sink = crate::kv_sink::StreamingKvSink::new(4, keep_recent);
            for (idx, &tok) in prompt_tokens.iter().enumerate() {
                sink.push(tok, idx < 4);
            }
            sink_buf = sink
                .ordered_rope_positions()
                .into_iter()
                .map(|(slot, _)| slot.token_id)
                .collect();
            &sink_buf
        } else {
            prompt_tokens
        };

        let matched = self
            .cached_tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let common = matched.min(prompt.len() - 1);
        self.cached_tokens.truncate(common);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.layers {
            l.truncate(common, kvd);
        }

        let new_prefill = prompt.len() - common;
        let chunk_sz = self.prefill_chunk.max(1);
        let mut next = 0u32;
        let mut pos = common;
        while pos < prompt.len() {
            let end = (pos + chunk_sz).min(prompt.len());
            let is_last_chunk = end == prompt.len();
            self.cached_tokens.extend_from_slice(&prompt[pos..end]);
            next = self.forward_tokens(&prompt[pos..end], pos, is_last_chunk);
            pos = end;
            if !is_last_chunk && self.yield_ms > 0 {
                if self.yield_ms == 1 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(self.yield_ms));
                }
            }
        }

        let mut generated = 0usize;
        for step in 0..max_new_tokens {
            let cur = prompt.len() + step;
            if cur >= max_seq || eos_token_id == Some(next) {
                break;
            }
            generated += 1;
            if !on_token(next) {
                break;
            }
            if step + 1 < max_new_tokens && cur + 1 < max_seq {
                self.cached_tokens.push(next);
                next = self.forward_tokens(&[next], cur, true);
            }
        }
        (common, new_prefill, generated)
    }
}

impl CpuResidentEngine {
    fn validate_paged_capacity(&self, block_size: usize, num_blocks: usize) -> Result<(), String> {
        let capacity = block_size
            .checked_mul(num_blocks)
            .ok_or("KV capacity overflow")?;
        if block_size == 0 || num_blocks == 0 || capacity > self.cfg.max_seq {
            return Err("invalid paged KV capacity".into());
        }
        block_size
            .checked_mul(self.cfg.kv_dim)
            .ok_or("KV page size overflow")?;
        Ok(())
    }

    fn validate_paged_architecture(&self) -> Result<(), String> {
        if !self.cfg.is_causal
            || self.cfg.is_encoder_post_ln
            || self.pos_embed.is_some()
            || self.embed_norm.is_some()
        {
            return Err("paged inference requires a causal decoder".into());
        }
        if self.has_linear_attention || self.layers.iter().any(|layer| layer.linear_attn.is_some())
        {
            return Err("paged linear attention is not supported".into());
        }
        Ok(())
    }

    fn validate_paged_features(&self) -> Result<(), String> {
        if self.use_turbo_kv || self.layers.iter().any(|layer| layer.turbo_seed != 0) {
            return Err("paged Turbo KV is not supported".into());
        }
        if self
            .layers
            .iter()
            .any(|layer| layer.zdr_strict && layer.moe.is_some())
        {
            return Err("strict paged MoE temporary cleanup is not supported".into());
        }
        Ok(())
    }

    fn validate_paged_dimensions(&self) -> Result<(), String> {
        let cfg = &self.cfg;
        if cfg.hidden == 0
            || cfg.vocab == 0
            || cfg.head_dim == 0
            || cfg.num_heads == 0
            || cfg.num_kv_heads == 0
            || cfg.num_heads.checked_mul(cfg.head_dim) != Some(cfg.q_dim)
            || cfg.num_kv_heads.checked_mul(cfg.head_dim) != Some(cfg.kv_dim)
        {
            return Err("invalid paged model dimensions".into());
        }
        Ok(())
    }

    fn validate_paged_runtime(&self, strict: bool) -> Result<(), String> {
        if self.use_turbo_kv
            || self.layers.iter().any(|layer| {
                layer.turbo_seed != 0
                    || layer.linear_attn.is_some()
                    || (strict && layer.moe.is_some())
            })
        {
            return Err("paged inference configuration changed after preparation".into());
        }
        Ok(())
    }

    fn validate_paged_batch(
        &self,
        batch: &oktin_backend::PagedBatch,
        strict: bool,
    ) -> Result<usize, String> {
        let paged = self
            .paged
            .as_ref()
            .ok_or("paged KV has not been prepared")?;
        if batch.block_size != paged.block_size {
            return Err("paged KV block size mismatch".into());
        }
        self.validate_paged_runtime(strict)?;
        batch.validate(paged.block_size * paged.num_blocks, self.cfg.vocab)?;
        batch
            .logits_rows
            .len()
            .checked_mul(self.cfg.vocab)
            .ok_or_else(|| "logits size overflow".into())
    }

    fn embed_paged_batch(
        &self,
        batch: &oktin_backend::PagedBatch,
        strict: bool,
    ) -> Result<SensitiveF32, String> {
        let h = self.cfg.hidden;
        let len = batch
            .tokens
            .len()
            .checked_mul(h)
            .ok_or("hidden size overflow")?;
        let mut hidden = SensitiveF32::new(Vec::new(), strict);
        hidden
            .try_reserve_exact(len)
            .map_err(|_| "hidden allocation failed")?;
        let scale = if self.cfg.scale_embeddings {
            (h as f32).sqrt()
        } else {
            1.0
        };
        for &token in &batch.tokens {
            let row = SensitiveF32::new(self.embed.row_f32(token as usize), strict);
            hidden.extend(row.iter().map(|&value| value * scale));
        }
        Ok(hidden)
    }

    fn run_paged_layers(
        &mut self,
        batch: &oktin_backend::PagedBatch,
        hidden: &mut [f32],
    ) -> Result<(), String> {
        self.maybe_prewarm_hot_experts();
        // validate_paged_batch established that the cache exists.
        let paged = self.paged.as_mut().expect("validated paged cache");
        for layer in &paged.layers {
            layer.check_append(batch)?;
        }
        let result = run_in_cpu_pool(|| -> Result<(), String> {
            for (idx, (layer, cache)) in self.layers.iter_mut().zip(&mut paged.layers).enumerate() {
                layer.forward_paged(
                    hidden,
                    &self.cfg,
                    &self.rope,
                    &mut self.decode_scratch,
                    (batch, cache),
                    Some((&mut self.moe_cache, idx, self.trim_level)),
                )?;
            }
            Ok(())
        });
        if result.is_err() {
            for layer in &mut paged.layers {
                layer.rollback(batch, self.cfg.kv_dim);
            }
        }
        result
    }

    fn project_paged_logits(
        &self,
        batch: &oktin_backend::PagedBatch,
        hidden: &[f32],
        size: usize,
        strict: bool,
    ) -> Vec<Vec<f32>> {
        if batch.logits_rows.is_empty() {
            return Vec::new();
        }
        let h = self.cfg.hidden;
        let lm = self.lm_head.as_ref().unwrap_or(&self.embed);
        let rows = SensitiveInputs::new(
            batch
                .logits_rows
                .iter()
                .map(|&row| {
                    PreparedInput::new_for(
                        rmsnorm(
                            &hidden[row * h..(row + 1) * h],
                            &self.final_norm,
                            self.cfg.rms_eps,
                        ),
                        lm.needs_q4_prep(),
                    )
                })
                .collect(),
            strict,
        );
        let mut logits = SensitiveF32::new(vec![0.0; size], strict);
        lm.matmul(&rows, &mut logits);
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            softcap_slice_inplace(&mut logits, cap);
        }
        logits
            .chunks_exact(self.cfg.vocab)
            .map(|row| row.to_vec())
            .collect()
    }

    fn forward_paged_batch(
        &mut self,
        batch: &oktin_backend::PagedBatch,
        strict: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        let size = self.validate_paged_batch(batch, strict)?;
        let mut hidden = self.embed_paged_batch(batch, strict)?;
        self.run_paged_layers(batch, &mut hidden)?;
        Ok(self.project_paged_logits(batch, &hidden, size, strict))
    }
}

impl CpuResidentEngine {
    fn validate_snapshot_shape(&self, block_size: usize) -> Result<usize, String> {
        self.validate_paged_architecture()?;
        self.validate_paged_features()?;
        self.validate_paged_dimensions()?;
        if self.layers.is_empty() || block_size == 0 || block_size > self.cfg.max_seq {
            return Err("invalid KV snapshot dimensions".into());
        }
        if let Some(paged) = &self.paged
            && (paged.block_size != block_size || paged.layers.len() != self.layers.len())
        {
            return Err("paged KV block size or layer count mismatch".into());
        }
        block_size
            .checked_mul(self.cfg.kv_dim)
            .and_then(|v| v.checked_mul(self.layers.len()))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "KV snapshot size overflow".into())
    }

    fn validate_snapshot_blocks(
        &self,
        block_size: usize,
        blocks: &[usize],
    ) -> Result<usize, String> {
        let block_bytes = self.validate_snapshot_shape(block_size)?;
        let tokens = blocks
            .len()
            .checked_mul(block_size)
            .ok_or("KV prefix size overflow")?;
        if tokens > self.cfg.max_seq {
            return Err("KV prefix exceeds context capacity".into());
        }
        if let Some(paged) = &self.paged {
            let mut ids = std::collections::HashSet::new();
            for &id in blocks {
                if id >= paged.num_blocks || !ids.insert(id) {
                    return Err("invalid or duplicate KV page".into());
                }
            }
        } else if blocks.iter().copied().ne(0..blocks.len()) {
            return Err("contiguous KV snapshots require consecutive block IDs".into());
        }
        block_bytes
            .checked_mul(blocks.len())
            .ok_or_else(|| "KV snapshot size overflow".into())
    }

    fn export_contiguous_blocks(
        &self,
        block_size: usize,
        blocks: &[usize],
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let hd = self.cfg.head_dim;
        let head_values = blocks
            .len()
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(hd))
            .ok_or("KV prefix size overflow")?;
        for layer in &self.layers {
            if layer.kv.head_dim != hd
                || layer.kv.k.len() != self.cfg.num_kv_heads
                || layer.kv.v.len() != self.cfg.num_kv_heads
                || layer
                    .kv
                    .k
                    .iter()
                    .chain(&layer.kv.v)
                    .any(|head| head.len() < head_values)
            {
                return Err("contiguous KV prefix is not initialized".into());
            }
        }
        for &block in blocks {
            for layer in &self.layers {
                for heads in [&layer.kv.k, &layer.kv.v] {
                    for pos in block * block_size..(block + 1) * block_size {
                        for head in heads {
                            for value in &head[pos * hd..(pos + 1) * hd] {
                                out.extend_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn import_contiguous_blocks(
        &mut self,
        block_size: usize,
        blocks: &[usize],
        bytes: &[u8],
    ) -> Result<(), String> {
        let hd = self.cfg.head_dim;
        let head_values = blocks
            .len()
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(hd))
            .ok_or("KV prefix size overflow")?;
        let make_heads = || -> Result<Vec<Vec<u16>>, String> {
            let mut heads = Vec::new();
            heads
                .try_reserve_exact(self.cfg.num_kv_heads)
                .map_err(|_| "KV allocation failed")?;
            for _ in 0..self.cfg.num_kv_heads {
                let mut head = Vec::new();
                head.try_reserve_exact(head_values)
                    .map_err(|_| "KV allocation failed")?;
                head.resize(head_values, 0);
                heads.push(head);
            }
            Ok(heads)
        };
        let mut caches = Vec::new();
        caches
            .try_reserve_exact(self.layers.len())
            .map_err(|_| "KV allocation failed")?;
        for _ in &self.layers {
            caches.push(HeadMajorKv {
                k: make_heads()?,
                v: make_heads()?,
                head_dim: hd,
            });
        }
        let (chunks, remainder) = bytes.as_chunks::<2>();
        let mut input = chunks.iter();
        for &block in blocks {
            for cache in &mut caches {
                for heads in [&mut cache.k, &mut cache.v] {
                    for pos in block * block_size..(block + 1) * block_size {
                        for head in heads.iter_mut() {
                            for value in &mut head[pos * hd..(pos + 1) * hd] {
                                let raw = input.next().ok_or("invalid KV snapshot size")?;
                                *value = u16::from_le_bytes([raw[0], raw[1]]);
                            }
                        }
                    }
                }
            }
        }
        if !remainder.is_empty() || input.next().is_some() {
            return Err("invalid KV snapshot size".into());
        }
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens.clear();
        for (layer, cache) in self.layers.iter_mut().zip(caches) {
            layer.clear();
            layer.kv = cache;
        }
        Ok(())
    }
}

impl oktin_backend::KvTransfer for CpuResidentEngine {
    fn kv_layout(&self) -> Result<String, String> {
        // Architecture-specific recurrent/positional state is not represented by KV pages.
        self.validate_snapshot_shape(self.paged.as_ref().map_or(1, |p| p.block_size))?;
        let c = &self.cfg;
        Ok(format!(
            "cpu:{}:bf16:v1:layers={}:hidden={}:q={}:kv={}:heads={}:kv_heads={}:head_dim={}:rotary={}:rope={:08x}",
            if self.paged.is_some() {
                "paged"
            } else {
                "head-major"
            },
            self.layers.len(),
            c.hidden,
            c.q_dim,
            c.kv_dim,
            c.num_heads,
            c.num_kv_heads,
            c.head_dim,
            c.rotary_dim,
            c.rope_theta.to_bits()
        ))
    }

    fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String> {
        self.validate_snapshot_shape(block_size)
    }

    #[cold]
    #[inline(never)]
    fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String> {
        let len = self.validate_snapshot_blocks(block_size, blocks)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| "KV snapshot allocation failed")?;
        if let Some(paged) = &self.paged {
            paged.export_blocks(blocks, &mut out)?;
        } else if !blocks.is_empty() {
            self.export_contiguous_blocks(block_size, blocks, &mut out)?;
        }
        Ok(out)
    }

    #[cold]
    #[inline(never)]
    fn import_kv(
        &mut self,
        block_size: usize,
        blocks: &[usize],
        bytes: &[u8],
    ) -> Result<(), String> {
        let len = self.validate_snapshot_blocks(block_size, blocks)?;
        if bytes.len() != len {
            return Err("invalid KV snapshot size".into());
        }
        if let Some(paged) = &mut self.paged {
            paged.import_blocks(blocks, self.cfg.kv_dim, bytes)
        } else {
            self.import_contiguous_blocks(block_size, blocks, bytes)
        }
    }
}

impl oktin_backend::PagedBackend for CpuResidentEngine {
    fn prepare_paged(&mut self, block_size: usize, num_blocks: usize) -> Result<(), String> {
        self.validate_paged_capacity(block_size, num_blocks)?;
        self.validate_paged_architecture()?;
        self.validate_paged_features()?;
        self.validate_paged_dimensions()?;
        self.paged = Some(CpuPagedCache::new(
            block_size,
            num_blocks,
            self.layers.len(),
        ));
        Ok(())
    }

    fn forward_batch(
        &mut self,
        batch: &oktin_backend::PagedBatch,
    ) -> Result<Vec<Vec<f32>>, String> {
        let strict = self.layers.iter().any(|layer| layer.zdr_strict);
        let result = self.forward_paged_batch(batch, strict);
        if strict {
            self.decode_scratch.zeroize_and_clear();
            zeroize_vec_f32(&mut self.logits_scratch);
        }
        result
    }

    fn clear_pages(&mut self, block_size: usize, blocks: &[usize]) -> Result<(), String> {
        let result = (|| {
            let paged = self
                .paged
                .as_mut()
                .ok_or("paged KV has not been prepared")?;
            if block_size != paged.block_size {
                return Err("paged KV block size mismatch".into());
            }
            paged.clear_pages(blocks)
        })();
        if self.layers.iter().any(|layer| layer.zdr_strict) {
            self.decode_scratch.zeroize_and_clear();
            zeroize_vec_f32(&mut self.logits_scratch);
        }
        result
    }

    fn trim_paged_scratch(&mut self) -> usize {
        let before = self.scratch_bytes();
        self.decode_scratch.zeroize_and_clear();
        self.decode_scratch = CpuDecodeScratch::default();
        zeroize_vec_f32(&mut self.logits_scratch);
        self.logits_scratch = Vec::new();
        before
    }
}

impl oktin_backend::ComputeBackend for CpuResidentEngine {
    fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
        Some(self)
    }

    fn restore_prefix_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if self.paged.is_some() || tokens.len() > self.cfg.max_seq {
            return Err("invalid contiguous KV token history".into());
        }
        let count = tokens
            .len()
            .checked_mul(self.cfg.head_dim)
            .ok_or("KV prefix size overflow")?;
        if self.layers.iter().any(|layer| {
            layer.kv.head_dim != self.cfg.head_dim
                || layer.kv.k.len() != self.cfg.num_kv_heads
                || layer.kv.v.len() != self.cfg.num_kv_heads
                || layer
                    .kv
                    .k
                    .iter()
                    .chain(&layer.kv.v)
                    .any(|head| head.len() != count)
        }) {
            return Err("token history does not match the contiguous KV prefix".into());
        }
        let mut history = Vec::new();
        history
            .try_reserve_exact(tokens.len())
            .map_err(|_| "token history allocation failed")?;
        history.extend_from_slice(tokens);
        oktin_protocol::zeroize_u32(&mut self.cached_tokens);
        self.cached_tokens = history;
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "cpu"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "prefill requires at least 1 token",
            ));
        }
        self.clear_kv();
        let logits = self.forward_logits(tokens, 0);
        self.cached_tokens.extend_from_slice(tokens);
        Ok(logits)
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        let logits = self.forward_logits(&[token_id], pos);
        if self.cached_tokens.len() == pos {
            self.cached_tokens.push(token_id);
        }
        Ok(logits)
    }

    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
        if seq_len > self.cfg.max_seq {
            return Err(oktin_protocol::EngineError::new(
                "kv_overflow",
                format!(
                    "requested seq_len {seq_len} exceeds max_seq {}",
                    self.cfg.max_seq
                ),
            ));
        }
        let kv_dim = self.cfg.kv_dim;
        // 2 tensors (K + V) * 2 bytes/element (BF16) = 4 bytes per element per token.
        Ok(self.layers.len() * seq_len * kv_dim * 4)
    }

    fn trim(&mut self) -> usize {
        let before = self.memory_bytes();
        self.cached_tokens.clear();
        for l in &mut self.layers {
            l.clear_and_shrink();
        }
        before.saturating_sub(self.memory_bytes())
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        oktin_backend::BackendStats {
            active_kv_bytes: (self.layers.len() * self.cached_tokens.len() * self.cfg.kv_dim * 4
                + self.paged.as_ref().map_or(0, CpuPagedCache::bytes))
                as u64,
            weights_bytes: self.memory_bytes() as u64,
            gpu_layers: 0,
            cpu_layers: self.layers.len(),
        }
    }

    fn supported_capabilities(&self) -> Vec<oktin_protocol::ModelCapability> {
        let mut caps = vec![
            oktin_protocol::ModelCapability::TextGeneration,
            oktin_protocol::ModelCapability::Embedding,
        ];
        if self.score_head.is_some() {
            caps.push(oktin_protocol::ModelCapability::Rerank);
            caps.push(oktin_protocol::ModelCapability::Classification);
        }
        if self.has_linear_attention {
            caps.push(oktin_protocol::ModelCapability::HybridLinear);
        }
        caps
    }

    fn forward_hidden(
        &mut self,
        tokens: &[u32],
        causal: bool,
    ) -> Result<(Vec<f32>, usize, usize), oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "forward_hidden requires at least 1 token",
            ));
        }
        let hidden = self.forward_hidden_all_with_causal(tokens, causal);
        Ok((hidden, tokens.len(), self.cfg.hidden))
    }

    fn score_sequence(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.classify_or_score(tokens)
            .map_err(|e| oktin_protocol::EngineError::new("score_error", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_matrix(out_dim: usize, in_dim: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let val = (((r * 31 + c * 17) % 100) as f32 - 50.0) * 0.02;
                raw.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        raw
    }

    #[test]
    fn simd_q4_matches_scalar_and_batched_matches_single() {
        let (od, id) = (96, 256);
        let raw = bf16_matrix(od, id);
        let w = HostWeight::from_bf16(&raw, od, id, true);
        let xs: Vec<PreparedInput> = (0..3)
            .map(|t| {
                PreparedInput::new((0..id).map(|i| ((i + t * 7) as f32 * 0.03).sin()).collect())
            })
            .collect();

        let mut batched = vec![0.0f32; 3 * od];
        w.matmul(&xs, &mut batched);
        let HostWeight::Q4(m) = &w else {
            panic!("expected Q4 weight")
        };
        for (t, x) in xs.iter().enumerate() {
            let mut single = vec![0.0f32; od];
            w.matmul(std::slice::from_ref(x), &mut single);
            for r in 0..od {
                let scalar = dot_q4_g64_row(
                    &m.packed[r * id / 2..(r + 1) * id / 2],
                    &m.scales[r * id / 64..(r + 1) * id / 64],
                    &x.x,
                );
                assert!(
                    (single[r] - scalar).abs() < 1e-1,
                    "simd vs scalar row {r}: single={} scalar={}",
                    single[r],
                    scalar
                );
                assert!(
                    (batched[t * od + r] - single[r]).abs() < 1e-4,
                    "batched row {r}"
                );
            }
        }
    }

    #[test]
    fn q4_row_dequant_matches_dot() {
        let (od, id) = (4, 128);
        let w = HostWeight::from_bf16(&bf16_matrix(od, id), od, id, true);
        let x = PreparedInput::new((0..id).map(|i| (i as f32 * 0.05).cos()).collect());
        for r in 0..od {
            let row = w.row_f32(r);
            let expect: f32 = row.iter().zip(&x.x).map(|(a, b)| a * b).sum();
            let got = w.dot_row(r, x.as_ref());
            assert!(
                (got - expect).abs() < 5e-2,
                "row {r}: got={got} expect={expect}"
            );
        }
    }

    #[test]
    fn repetition_penalty_matches_cuda_semantics() {
        let mut logits = vec![2.0, -2.0, 1.0];
        let mut seen = Vec::new();
        apply_repetition_penalty_with_scratch(&mut logits, &[0, 1, 0], 2.0, &mut seen);
        assert_eq!(logits, vec![1.0, -4.0, 1.0]);
    }

    #[test]
    fn sampling_greedy_and_stochastic_work() {
        let logits = vec![0.1, 5.0, 4.8, -1.0];
        let mut rng = 12345u64;
        assert_eq!(
            sample_logits(&logits, &SamplingConfig::default(), &mut rng),
            1
        );

        let stochastic = SamplingConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 2,
            repeat_penalty: 1.1,
            seed: 99,
            max_tokens: 512,
        };
        let mut rng2 = stochastic.seed;
        for _ in 0..16 {
            let tok = sample_logits(&logits, &stochastic, &mut rng2);
            assert!(
                tok == 1 || tok == 2,
                "top_k=2 must pick from top 2: got {tok}"
            );
        }

        // top_k == 0 disables top-k truncation (must not cap at 64).
        let mut wide = vec![-100.0f32; 128];
        wide[120] = 10.0;
        let no_topk = SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            ..Default::default()
        };
        assert_eq!(sample_logits(&wide, &no_topk, &mut rng2), 120);

        // NaN logits must be ignored rather than winning argmax/sampling.
        let with_nan = vec![f32::NAN, 1.0, 5.0, f32::NEG_INFINITY];
        assert_eq!(
            sample_logits(&with_nan, &SamplingConfig::default(), &mut rng2),
            2
        );
        assert_eq!(sample_logits(&with_nan, &no_topk, &mut rng2), 2);
    }

    #[test]
    fn test_t07_engine_wiring_helpers() {
        // U1: Fast-TurboQuant KV head compression roundtrip & memory savings
        let head: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.19).sin() * if i == 5 { 6.0 } else { 0.7 })
            .collect();
        let (q, sc, seed) = CpuResidentEngine::turbo_kv_quantize_head(3, &head);
        assert_eq!(q.len(), 128);
        assert!(q.len() < std::mem::size_of_val(head.as_slice()));
        let dq = crate::kv_turbo::dequantize_rotated_i8(&q, sc);
        let rec = crate::kv_turbo::turbo_unrotate(&dq, head.len(), seed);
        let rmse = (head
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / head.len() as f32)
            .sqrt();
        assert!(rmse < 0.05, "turbo KV RMSE too high: {rmse}");

        // U2: Flash streamer EPERM/EINVAL fallback plan
        let (plan, warn) = CpuResidentEngine::plan_cold_layer_stream(
            oktin_hw::profile::StorageClass::Nvme,
            4096,
            512,
            8192,
            128 * 1024,
            Some("EPERM"),
        );
        assert!(warn.is_some());
        assert_eq!(
            plan.strategy,
            oktin_hw::profile::IoStrategy::PosixPreadMadvise
        );
        assert_eq!(plan.bundle_offset % 4096, 0);

        // BitNet b1.58: refuse dense model cleanly, accept native ternary
        #[cfg(feature = "bitnet-158")]
        {
            let packed = crate::bitnet_158::pack_ternary_2bit(&[1, -1, 0, 1]);
            assert!(
                CpuResidentEngine::run_ternary_matvec_checked(
                    "Qwen2ForCausalLM",
                    &packed,
                    &[1.0, 2.0, 3.0, 4.0],
                    1,
                    4,
                    1.0,
                )
                .is_err()
            );
            let y = CpuResidentEngine::run_ternary_matvec_checked(
                "BitNetForCausalLM",
                &packed,
                &[1.0, 2.0, 3.0, 4.0],
                1,
                4,
                1.0,
            )
            .expect("native ternary");
            assert!((y[0] - 3.0).abs() < 1e-6);
        }
    }

    fn make_test_engine() -> CpuResidentEngine {
        make_test_engine_with_quant(false)
    }

    fn attach_test_moe(engine: &mut CpuResidentEngine) {
        let hidden = engine.cfg.hidden;
        let inter = engine.cfg.inter_dim;
        let weight = |rows, cols| HostWeight::Bf16 {
            data: [0u8, 0x3f].repeat(rows * cols),
            out_dim: rows,
            in_dim: cols,
        };
        let expert = || CpuMoeExpert {
            gate_w: weight(inter, hidden),
            up_w: weight(inter, hidden),
            down_w: weight(hidden, inter),
        };
        engine.layers[0].moe = Some(CpuMoeBlock {
            router: vec![0.1; 2 * hidden],
            num_experts: 2,
            hidden,
            top_k: 1,
            norm_topk_prob: true,
            experts: vec![expert(), expert()],
        });
        engine.moe_cache = crate::moe_cache::MoeExpertCache::new(true, 8);
    }

    #[test]
    fn inference_prewarms_recorded_hot_experts_without_changing_results() {
        let mut enabled = make_test_engine();
        let mut reference = make_test_engine();
        attach_test_moe(&mut enabled);
        attach_test_moe(&mut reference);
        enabled.configure_moe_prewarm(100_000, oktin_protocol::ZdrMode::Standard);
        assert_eq!(
            enabled.forward_logits(&[1], 0),
            reference.forward_logits(&[1], 0)
        );
        assert!(!enabled.moe_cache.hot_experts().is_empty());
        assert_eq!(
            enabled.forward_logits(&[2], 1),
            reference.forward_logits(&[2], 1)
        );
        if enabled
            .moe_cache
            .prewarm_budget(enabled.trim_level, oktin_hw::available_ram_mb())
            > 0
        {
            assert!(enabled.moe_cache.last_prewarm_bytes > 0);
        } else {
            assert!(enabled.prewarm_hot_experts(8192) > 0);
        }
        enabled.set_trim_level(oktin_hw::governor::TrimLevel::L2EvictColdKv);
        enabled.forward_logits(&[3], 2);
        assert_eq!(enabled.moe_cache.last_prewarm_bytes, 0);
        assert!(enabled.moe_cache.hot_experts().is_empty());
        enabled.set_zdr_strict(true);
        enabled.forward_logits(&[4], 3);
        assert!(enabled.moe_cache.hot_experts().is_empty());
        assert_eq!(enabled.moe_cache.resident_count(), 0);
    }

    #[test]
    fn prewarm_retains_history_when_a_one_byte_budget_is_increased() {
        let mut engine = make_test_engine();
        attach_test_moe(&mut engine);
        engine.configure_moe_prewarm(1, oktin_protocol::ZdrMode::Standard);
        engine.forward_logits(&[1], 0);

        // A one-byte budget cannot fit this expert, but its activation still
        // becomes useful as soon as the caller increases the budget.
        engine.configure_moe_prewarm(100_000, oktin_protocol::ZdrMode::Standard);
        assert!(engine.prewarm_hot_experts(8192) > 0);
    }

    #[test]
    fn warm_start_profiles_are_memory_only_validated_and_disabled_by_strict_zdr() {
        let mut engine = make_test_engine();
        attach_test_moe(&mut engine);
        engine.configure_moe_prewarm(100_000, oktin_protocol::ZdrMode::Standard);
        assert_eq!(
            engine.seed_moe_prewarm_profile(&[(0, 1, 50), (100, 0, 3), (0, 9, 2)]),
            1
        );
        assert_eq!(
            engine.moe_cache.hot_experts()[0],
            crate::moe_cache::ExpertKey {
                layer: 0,
                expert_id: 1
            }
        );
        assert!(engine.prewarm_hot_experts(8192) > 0);
        engine.configure_moe_prewarm(100_000, oktin_protocol::ZdrMode::Strict);
        assert!(engine.moe_cache.hot_experts().is_empty());
        assert_eq!(engine.seed_moe_prewarm_profile(&[(0, 1, 50)]), 0);
    }

    #[test]
    fn paged_inference_also_uses_the_bounded_prewarm_path() {
        use oktin_backend::{PagedBackend, PagedBatch};
        let mut engine = make_test_engine();
        attach_test_moe(&mut engine);
        engine.configure_moe_prewarm(100_000, oktin_protocol::ZdrMode::Standard);
        engine.prepare_paged(2, 8).unwrap();
        let batch = |token, position| PagedBatch {
            block_size: 2,
            tokens: vec![token],
            positions: vec![position],
            seq_indices: vec![0],
            block_tables: vec![vec![3]],
            logits_rows: vec![0],
        };
        engine.forward_batch(&batch(1, 0)).unwrap();
        assert!(!engine.moe_cache.hot_experts().is_empty());
        engine.forward_batch(&batch(2, 1)).unwrap();
        if engine
            .moe_cache
            .prewarm_budget(engine.trim_level, oktin_hw::available_ram_mb())
            > 0
        {
            assert!(engine.moe_cache.last_prewarm_bytes > 0);
            assert!(engine.moe_cache.last_prewarm_bytes <= 100_000);
        }
        engine.configure_moe_prewarm(1, oktin_protocol::ZdrMode::Standard);
        assert_eq!(engine.prewarm_hot_experts(8192), 0);
    }

    #[test]
    fn dense_models_bypass_prewarming_even_when_requested() {
        let mut engine = make_test_engine();
        engine.configure_moe_prewarm(100_000, oktin_protocol::ZdrMode::Standard);
        assert!(!engine.moe_cache.prewarm_configured());
        assert_eq!(engine.seed_moe_prewarm_profile(&[(0, 0, 42)]), 0);
        engine.forward_logits(&[1], 0);
        assert_eq!(engine.moe_cache.last_prewarm_bytes, 0);
    }

    #[test]
    fn prewarm_touches_all_weight_formats_without_changing_values() {
        let raw = [0u8, 0x3f].repeat(64);
        let weights = [
            HostWeight::from_bf16(&raw, 1, 64, false),
            HostWeight::from_bf16(&raw, 1, 64, true),
            HostWeight::from_bf16_with_tier(&raw, 1, 64, Some(QuantTier::Q3I64)).unwrap(),
            HostWeight::from_bf16(&raw, 1, 64, false).to_ternary_158(),
        ];
        for weight in &weights {
            let before = weight.row_f32(0);
            weight.touch_pages();
            assert_eq!(weight.row_f32(0), before);
        }
    }

    fn make_test_engine_with_quant(use_q4: bool) -> CpuResidentEngine {
        let hidden = if use_q4 { 64 } else { 16 };
        let (q_dim, kv_dim, inter_dim, vocab) =
            (hidden, hidden / 2, if use_q4 { 64 } else { 8 }, 16);
        let (n_h, n_kv, hd) = (4usize, 2, hidden / 4);
        let cfg = CpuModelConfig {
            hidden,
            q_dim,
            kv_dim,
            inter_dim,
            vocab,
            num_heads: n_h,
            num_kv_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 64,
            rmsnorm_unit_offset: false,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: Some(30.0),
            is_moe: false,
            is_causal: true,
            is_encoder_post_ln: false,
            rope_scaling: RopeScaling::None,
        };
        let make_w = |rows: usize, cols: usize, seed: usize| -> HostWeight {
            let bytes: Vec<u8> = (0..rows * cols)
                .map(|i| (((i * 7 + seed) % 11) as f32 - 5.0) * 0.09)
                .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            HostWeight::from_bf16(&bytes, rows, cols, use_q4)
        };
        {
            let make_layer = || CpuLayer {
                in_norm: vec![1.0f32; hidden],
                in_norm_b: None,
                q_w: make_w(q_dim, hidden, 1),
                q_b: None,
                q_norm: None,
                k_w: make_w(kv_dim, hidden, 2),
                k_b: None,
                k_norm: None,
                v_w: make_w(kv_dim, hidden, 3),
                v_b: None,
                o_w: make_w(hidden, q_dim, 4),
                o_b: None,
                post_norm: vec![1.0f32; hidden],
                post_norm_b: None,
                pre_ffn_norm: None,
                post_ffn_norm: None,
                gate_w: make_w(inter_dim, hidden, 5),
                up_w: make_w(inter_dim, hidden, 6),
                up_b: None,
                down_w: make_w(hidden, inter_dim, 7),
                down_b: None,
                has_gate: true,
                attn_output_gate: false,
                moe: None,
                linear_attn: None,
                kv: HeadMajorKv::default(),
                turbo_seed: 0,
                turbo_mode: crate::kv_turbo::TurboQuantMode::I8,
                turbo_n_kv: 0,
                turbo_padded_hd: 0,
                zdr_strict: false,
                k_turbo: Vec::new(),
                k_turbo_scale: Vec::new(),
                v_turbo: Vec::new(),
                v_turbo_scale: Vec::new(),
                k_turbo_blocks: Vec::new(),
                v_turbo_blocks: Vec::new(),
            };
            CpuResidentEngine {
                rope: Rope::new(hd, cfg.rope_theta),
                embed: make_w(vocab, hidden, 9),
                pos_embed: None,
                embed_norm: None,
                layers: vec![make_layer(), make_layer()],
                final_norm: vec![1.0f32; hidden],
                lm_head: Some(make_w(vocab, hidden, 11)),
                score_head: None,
                cfg: cfg.clone(),
                sampling: SamplingConfig {
                    temperature: 0.0,
                    ..SamplingConfig::default()
                },
                rng_state: 42,
                repetition_penalty: 1.15,
                repetition_window: 8,
                cached_tokens: Vec::new(),
                decode_scratch: CpuDecodeScratch::default(),
                logits_scratch: Vec::new(),
                prefill_chunk: 8,
                yield_ms: 0,
                live_hints: None,
                moe_cache: crate::moe_cache::MoeExpertCache::new(false, 8),
                trim_level: oktin_hw::governor::TrimLevel::L0Normal,
                use_turbo_kv: false,
                is_native_ternary: false,
                cold_stream_plan: None,
                has_linear_attention: false,
                paged: None,
            }
        }
    }

    #[test]
    fn snapshot_restores_a_prefix_on_different_pages() {
        use oktin_backend::{KvTransfer, PagedBackend, PagedBatch};
        let mut engine = make_test_engine();
        engine.prepare_paged(2, 8).unwrap();
        let batch = |tokens: Vec<u32>, positions: Vec<usize>, pages: Vec<usize>| PagedBatch {
            block_size: 2,
            seq_indices: vec![0; tokens.len()],
            tokens,
            positions,
            block_tables: vec![pages],
            logits_rows: vec![],
        };
        engine
            .forward_batch(&batch(vec![1, 2, 3, 4], vec![0, 1, 2, 3], vec![4, 1]))
            .unwrap();
        engine
            .forward_batch(&batch(vec![8, 9], vec![0, 1], vec![6]))
            .unwrap();
        let unrelated = engine.export_kv(2, &[6]).unwrap();
        let snapshot = engine.export_kv(2, &[4, 1]).unwrap();
        assert_eq!(snapshot.len(), 2 * engine.kv_block_bytes(2).unwrap());
        engine.import_kv(2, &[5, 2], &snapshot).unwrap();
        assert_eq!(engine.export_kv(2, &[5, 2]).unwrap(), snapshot);
        assert_eq!(engine.export_kv(2, &[6]).unwrap(), unrelated);
        let continuation = PagedBatch {
            logits_rows: vec![0],
            ..batch(vec![5], vec![4], vec![5, 2, 7])
        };
        let got = engine.forward_batch(&continuation).unwrap();
        let expected = make_test_engine().forward_logits(&[1, 2, 3, 4, 5], 0);
        assert_logits_close(&got, &[expected]);
    }

    #[test]
    fn snapshot_rejects_bad_pages_and_bytes_without_modifying_live_pages() {
        use oktin_backend::{KvTransfer, PagedBackend, PagedBatch};
        let mut engine = make_test_engine();
        engine.prepare_paged(2, 8).unwrap();
        engine
            .forward_batch(&PagedBatch {
                block_size: 2,
                tokens: vec![1, 2, 3],
                positions: vec![0, 1, 2],
                seq_indices: vec![0, 0, 0],
                block_tables: vec![vec![4, 1]],
                logits_rows: vec![],
            })
            .unwrap();
        let good = engine.export_kv(2, &[4]).unwrap();
        assert!(engine.export_kv(2, &[1]).is_err());
        assert!(engine.export_kv(2, &[8]).is_err());
        assert!(engine.export_kv(1, &[4]).is_err());
        assert!(engine.import_kv(2, &[4], &good[..good.len() - 1]).is_err());
        assert!(
            engine
                .import_kv(2, &[4, 4], &[good.clone(), good.clone()].concat())
                .is_err()
        );
        assert!(engine.import_kv(2, &[8], &good).is_err());
        assert_eq!(engine.export_kv(2, &[4]).unwrap(), good);
    }

    #[test]
    fn snapshot_restores_contiguous_cpu_cache_and_reset() {
        use oktin_backend::KvTransfer;
        let mut source = make_test_engine();
        source.forward_logits(&[1, 2, 3, 4], 0);
        let snapshot = source.export_kv(2, &[0, 1]).unwrap();
        let mut restored = make_test_engine();
        restored.import_kv(2, &[0, 1], &snapshot).unwrap();
        let got = restored.forward_logits(&[5], 4);
        let expected = make_test_engine().forward_logits(&[1, 2, 3, 4, 5], 0);
        assert_logits_close(&[got], &[expected]);
        assert!(source.export_kv(2, &[1, 0]).is_err());
        assert!(
            source
                .import_kv(2, &[1], &snapshot[..snapshot.len() / 2])
                .is_err()
        );
        restored.import_kv(2, &[], &[]).unwrap();
        assert!(restored.export_kv(2, &[0]).is_err());
    }

    #[test]
    fn snapshot_restores_cpu_token_history_for_continued_decoding() {
        use oktin_backend::{ComputeBackend, KvTransfer};
        let mut source = make_test_engine();
        source.prefill(&[1, 2, 3, 4]).unwrap();
        let snapshot = source.export_kv(2, &[0, 1]).unwrap();
        let mut restored = make_test_engine();
        restored.import_kv(2, &[0, 1], &snapshot).unwrap();
        assert!(restored.restore_prefix_tokens(&[1, 2]).is_err());
        restored.restore_prefix_tokens(&[1, 2, 3, 4]).unwrap();
        restored.decode_step(5, 4).unwrap();
        assert_eq!(restored.cached_tokens, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn paged_mixed_batch_matches_isolated_cpu_sequences() {
        assert_paged_parity(false);
        assert_paged_parity(true);
    }

    fn assert_paged_parity(use_q4: bool) {
        use oktin_backend::{PagedBackend, PagedBatch};

        let mut engine = make_test_engine_with_quant(use_q4);
        let mut a = make_test_engine_with_quant(use_q4);
        let mut b = make_test_engine_with_quant(use_q4);
        engine.prepare_paged(2, 8).unwrap();
        let first = PagedBatch {
            block_size: 2,
            tokens: vec![1, 2, 3, 4, 5],
            positions: vec![0, 1, 2, 0, 1],
            seq_indices: vec![0, 0, 0, 1, 1],
            block_tables: vec![vec![4, 1], vec![6]],
            logits_rows: vec![0, 1, 2, 3, 4],
        };
        let got = engine.forward_batch(&first).unwrap();
        let expected = vec![
            a.forward_logits(&[1], 0),
            a.forward_logits(&[2], 1),
            a.forward_logits(&[3], 2),
            b.forward_logits(&[4], 0),
            b.forward_logits(&[5], 1),
        ];
        assert_logits_close(&got, &expected);

        // The active sequence order changes, with a decode row packed alongside
        // two new prefill rows and two additional non-adjacent physical pages.
        let second = PagedBatch {
            block_size: 2,
            tokens: vec![6, 7, 8],
            positions: vec![2, 3, 4],
            seq_indices: vec![0, 1, 1],
            block_tables: vec![vec![6, 0], vec![4, 1, 7]],
            logits_rows: vec![0, 1, 2],
        };
        let got = engine.forward_batch(&second).unwrap();
        let expected = vec![
            b.forward_logits(&[6], 2),
            a.forward_logits(&[7], 3),
            a.forward_logits(&[8], 4),
        ];
        assert_logits_close(&got, &expected);

        // Releasing one sequence must not disturb another, even if its pages
        // are immediately recycled in a different order by a new sequence.
        engine.clear_pages(2, &[4, 1, 7]).unwrap();
        let third = PagedBatch {
            block_size: 2,
            tokens: vec![9, 10, 11, 12],
            positions: vec![0, 1, 2, 3],
            seq_indices: vec![0, 0, 0, 1],
            block_tables: vec![vec![1, 4], vec![6, 0]],
            logits_rows: vec![2, 3],
        };
        let got = engine.forward_batch(&third).unwrap();
        let mut c = make_test_engine_with_quant(use_q4);
        let expected = vec![
            c.forward_logits(&[9, 10, 11], 0),
            b.forward_logits(&[12], 3),
        ];
        assert_logits_close(&got, &expected);
    }

    #[test]
    fn paged_rejects_missing_prefix_without_poisoning_pages() {
        use oktin_backend::{PagedBackend, PagedBatch};
        let mut engine = make_test_engine();
        engine.prepare_paged(2, 8).unwrap();
        let batch = |token, position| PagedBatch {
            block_size: 2,
            tokens: vec![token],
            positions: vec![position],
            seq_indices: vec![0],
            block_tables: vec![vec![3, 5]],
            logits_rows: vec![0],
        };
        assert!(engine.forward_batch(&batch(3, 2)).is_err());
        assert!(engine.forward_batch(&batch(2, 1)).is_err());
        engine.forward_batch(&batch(1, 0)).unwrap();
        assert!(engine.forward_batch(&batch(1, 0)).is_err());
        assert!(engine.forward_batch(&batch(3, 2)).is_err());
        assert!(engine.clear_pages(2, &[8]).is_err());
        engine.forward_batch(&batch(2, 1)).unwrap();
        let got = engine.forward_batch(&batch(3, 2)).unwrap();
        let mut reference = make_test_engine();
        assert_logits_close(&got, &[reference.forward_logits(&[1, 2, 3], 0)]);
    }

    #[test]
    fn paged_strict_wipes_scratch_after_success_errors_and_clear() {
        use oktin_backend::{PagedBackend, PagedBatch};
        let mut engine = make_test_engine_with_quant(true);
        engine.set_zdr_strict(true);
        engine.prepare_paged(2, 8).unwrap();
        let batch = |tokens: Vec<u32>, positions: Vec<usize>| PagedBatch {
            block_size: 2,
            seq_indices: vec![0; tokens.len()],
            tokens,
            positions,
            block_tables: vec![vec![3, 5]],
            logits_rows: vec![0],
        };
        engine
            .forward_batch(&batch(vec![1, 2], vec![0, 1]))
            .unwrap();
        assert_scratch_wiped(&engine.decode_scratch);
        // Force a missing-page error after Q/K/V projection has populated scratch.
        let bad = PagedBatch {
            block_size: 2,
            tokens: vec![3],
            positions: vec![2],
            seq_indices: vec![0],
            block_tables: vec![vec![4, 5]],
            logits_rows: vec![0],
        };
        assert!(engine.forward_batch(&bad).is_err());
        assert_scratch_wiped(&engine.decode_scratch);
        engine.decode_scratch.q = vec![42.0; 8];
        engine.clear_pages(2, &[3]).unwrap();
        assert_scratch_wiped(&engine.decode_scratch);
    }

    fn assert_scratch_wiped(scratch: &CpuDecodeScratch) {
        for buffer in [
            &scratch.q,
            &scratch.k,
            &scratch.v,
            &scratch.attn,
            &scratch.proj,
            &scratch.fused,
            &scratch.normed_buf,
        ] {
            assert!(buffer.is_empty(), "strict scratch must be cleared");
            // zeroize_and_clear initialized and overwrote the full capacity before clearing.
            for i in 0..buffer.capacity() {
                // SAFETY: this test only reads the allocation just initialized by
                // zeroize_and_clear; f32 has no destructor and every bit pattern is valid.
                assert_eq!(
                    unsafe { *buffer.as_ptr().add(i) },
                    0.0,
                    "scratch retained data"
                );
            }
        }
    }

    #[test]
    fn paged_trim_releases_scratch_without_losing_live_context() {
        use oktin_backend::{PagedBackend, PagedBatch};
        let mut engine = make_test_engine_with_quant(true);
        engine.prepare_paged(2, 8).unwrap();
        let batch = |token, pos| PagedBatch {
            block_size: 2,
            tokens: vec![token],
            positions: vec![pos],
            seq_indices: vec![0],
            block_tables: vec![vec![3]],
            logits_rows: vec![0],
        };
        engine.forward_batch(&batch(1, 0)).unwrap();
        let retained_kv = engine.kv_cache_bytes();
        assert!(retained_kv > 0);
        assert!(engine.trim_paged_scratch() > 0);
        assert_eq!(engine.scratch_bytes(), 0);
        assert_eq!(engine.kv_cache_bytes(), retained_kv);
        let got = engine.forward_batch(&batch(2, 1)).unwrap();
        let mut reference = make_test_engine_with_quant(true);
        assert_logits_close(&got, &[reference.forward_logits(&[1, 2], 0)]);
    }

    #[test]
    fn paged_rejects_unsupported_model_modes() {
        use oktin_backend::PagedBackend;
        let mut engine = make_test_engine();
        assert!(engine.prepare_paged(0, 1).is_err());
        assert!(engine.prepare_paged(2, 33).is_err());
        engine.cfg.is_causal = false;
        assert!(engine.prepare_paged(2, 8).is_err());
        engine.cfg.is_causal = true;
        engine.has_linear_attention = true;
        assert!(engine.prepare_paged(2, 8).is_err());
        engine.has_linear_attention = false;
        engine.set_turbo_kv(true);
        assert!(engine.prepare_paged(2, 8).is_err());
        engine.set_turbo_kv(false);
        engine.layers[0].moe = Some(CpuMoeBlock {
            router: Vec::new(),
            num_experts: 0,
            hidden: 0,
            top_k: 0,
            norm_topk_prob: false,
            experts: Vec::new(),
        });
        engine.set_zdr_strict(true);
        assert!(engine.prepare_paged(2, 8).is_err());
        engine.set_zdr_strict(false);
        assert!(engine.prepare_paged(2, 8).is_ok());
        assert!(engine.clear_pages(4, &[0]).is_err());
    }

    fn assert_logits_close(got: &[Vec<f32>], expected: &[Vec<f32>]) {
        assert_eq!(got.len(), expected.len());
        for (row, (got, expected)) in got.iter().zip(expected).enumerate() {
            assert_eq!(got.len(), expected.len());
            for (col, (got, expected)) in got.iter().zip(expected).enumerate() {
                assert!(
                    (got - expected).abs() < 1e-4,
                    "logit mismatch at ({row}, {col}): {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn adaptive_ngram_keeps_exact_cpu_greedy_output_and_stop_behavior() {
        let prompt = [1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        for (limit, eos) in [(24, None), (6, None), (24, Some(3))] {
            let mut reference = make_test_engine();
            let mut expected = Vec::new();
            reference.generate_stream(&prompt, 24, eos, |token| {
                expected.push(token);
                expected.len() < limit
            });
            let mut adaptive = make_test_engine();
            let mut actual = Vec::new();
            adaptive.generate_ngram_speculative_stream_with_policy(
                &prompt,
                24,
                eos,
                oktin_protocol::SpeculativeOptions {
                    draft_k: 8,
                    adaptive: true,
                },
                |token| {
                    actual.push(token);
                    actual.len() < limit
                },
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn adaptive_ngram_retains_the_existing_sampling_fallback() {
        let prompt = [1u32, 2, 1, 2, 1, 2];
        let mut reference = make_test_engine();
        let mut adaptive = make_test_engine();
        reference.sampling.temperature = 0.6;
        adaptive.sampling.temperature = 0.6;
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        reference.generate_stream(&prompt, 12, None, |token| {
            expected.push(token);
            true
        });
        let (_, _, _, stats) = adaptive.generate_ngram_speculative_stream_with_policy(
            &prompt,
            12,
            None,
            oktin_protocol::SpeculativeOptions {
                draft_k: 4,
                adaptive: true,
            },
            |token| {
                actual.push(token);
                true
            },
        );
        assert_eq!(actual, expected);
        assert_eq!(stats.rounds, 0);
    }

    #[test]
    fn test_ngram_speculative_cpu_exact_greedy_parity() {
        let make_engine = make_test_engine;
        let cfg = make_engine().cfg;
        // Repeating prompt forces n-gram proposals to trigger immediately.
        let prompt = [1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        let mut eng_ref = make_engine();
        let mut ref_out = Vec::new();
        eng_ref.generate_stream(&prompt, 12, None, |t| {
            ref_out.push(t);
            true
        });

        let mut eng_spec = make_engine();
        let mut spec_out = Vec::new();
        let (_c, _p, g, stats) =
            eng_spec.generate_ngram_speculative_stream(&prompt, 12, None, 4, |t| {
                spec_out.push(t);
                true
            });
        assert_eq!(g, ref_out.len());
        assert_eq!(spec_out, ref_out, "n-gram greedy parity mismatch");

        // Phase 2A tombstone prefix-split exact parity vs cold prefill:
        // Warm up prompt_a (3 blocks of 4 tokens = 12 tokens), then modify 1 token in block 1
        // (index 5), truncate_kv strictly to block 1 boundary (4 tokens), and verify bit-exact
        // greedy output parity against a completely cold prefill of prompt_b.
        let prompt_a = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let prompt_b = [1u32, 2, 3, 4, 5, 13, 7, 8, 9, 10, 11, 12];
        let mut eng_warm = make_engine();
        eng_warm.generate_stream(&prompt_a, 4, None, |_| true);
        eng_warm.truncate_kv(4);
        let mut warm_out = Vec::new();
        let (reused, _new_pf, _) = eng_warm.generate_stream(&prompt_b, 8, None, |t| {
            warm_out.push(t);
            true
        });
        assert_eq!(reused, 4, "must reuse strictly block 0 (4 tokens)");

        let mut eng_cold = make_engine();
        let mut cold_out = Vec::new();
        eng_cold.generate_stream(&prompt_b, 8, None, |t| {
            cold_out.push(t);
            true
        });
        assert_eq!(
            warm_out, cold_out,
            "tombstoned prefix-split prefill must match cold prefill bit-for-bit"
        );
        assert!(
            eng_spec.cached_tokens.len() >= eng_ref.cached_tokens.len()
                && eng_spec.cached_tokens.len() <= prompt.len() + spec_out.len()
        );
        assert_eq!(
            &eng_spec.cached_tokens[..eng_ref.cached_tokens.len()],
            &eng_ref.cached_tokens[..]
        );
        assert!(stats.rounds > 0 && stats.proposed > 0);

        // max_seq boundary: bonus token must never emit past max_seq (parity with generate_stream).
        let mut eng_ref_b = make_engine();
        let mut eng_spec_b = make_engine();
        let long_prompt: Vec<u32> = (0..62).map(|i| (i % 5) as u32 + 1).collect();
        let mut ref_b = Vec::new();
        eng_ref_b.generate_stream(&long_prompt, 10, None, |t| {
            ref_b.push(t);
            true
        });
        let mut spec_b = Vec::new();
        eng_spec_b.generate_ngram_speculative_stream(&long_prompt, 10, None, 4, |t| {
            spec_b.push(t);
            true
        });
        assert_eq!(spec_b, ref_b, "max_seq boundary bonus parity mismatch");
        assert!(long_prompt.len() + spec_b.len() <= cfg.max_seq);
    }

    #[test]
    fn test_read_cold_layer_bundle_aligned_temp_file() {
        use std::io::Write;

        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let path = std::env::temp_dir().join(format!(
            "oktin_cpu_resident_bundle_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let guard = TempFileGuard(path.clone());
        let data: Vec<u8> = (0..(16 * 1024)).map(|i| ((i * 37) % 251) as u8).collect();
        {
            let mut f = std::fs::File::create(&guard.0).expect("create temp file");
            f.write_all(&data).expect("write temp file");
            f.sync_all().expect("sync temp file");
        }

        let file = std::fs::File::open(&guard.0).expect("open temp file");
        let got_aligned = CpuResidentEngine::read_cold_layer_bundle(
            &file,
            4096,
            4096,
            oktin_hw::profile::StorageClass::Nvme,
            4096,
            4096,
        )
        .expect("aligned bundle read");
        assert_eq!(got_aligned, data[4096..8192]);

        let got_unaligned = CpuResidentEngine::read_cold_layer_bundle(
            &file,
            4200,
            1000,
            oktin_hw::profile::StorageClass::Ufs,
            4096,
            512,
        )
        .expect("unaligned bundle read");
        assert_eq!(got_unaligned, data[4200..5200]);

        let err = CpuResidentEngine::read_cold_layer_bundle(
            &file,
            data.len() as u64,
            16,
            oktin_hw::profile::StorageClass::Nvme,
            4096,
            4096,
        )
        .expect_err("OOB bundle read must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn mock_xlm_roberta_bge_m3_encoder_loads_and_embeds() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};

        struct MockEncoder {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockEncoder {
            fn format(&self) -> ModelFormat {
                ModelFormat::SafeTensors
            }
            fn metadata(&self) -> &ModelMetadata {
                &self.meta
            }
            fn tensor_entries(&self) -> &[TensorEntry] {
                &self.entries
            }
            fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
                let e = self
                    .entries
                    .iter()
                    .find(|e| e.name == name)
                    .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
                let s = e.data_offset as usize;
                Ok(&self.data[s..s + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }

        let h = 8usize;
        let id = 16usize;
        let vocab = 16usize;
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, fill: f32| {
            let n: usize = shape.iter().product();
            let offset = data.len() as u64;
            for i in 0..n {
                let v = fill + ((i % 5) as f32 - 2.0) * 0.05;
                data.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::BF16,
                shape,
                data_offset: offset,
                byte_len: n * 2,
                quant_meta: None,
            });
        };

        push("embeddings.word_embeddings.weight", vec![vocab, h], 0.1);
        push("embeddings.position_embeddings.weight", vec![16, h], 0.01);
        push("embeddings.LayerNorm.weight", vec![h], 1.0);
        push("embeddings.LayerNorm.bias", vec![h], 0.0);
        push(
            "encoder.layer.0.attention.self.query.weight",
            vec![h, h],
            0.05,
        );
        push("encoder.layer.0.attention.self.query.bias", vec![h], 0.0);
        push(
            "encoder.layer.0.attention.self.key.weight",
            vec![h, h],
            0.05,
        );
        push("encoder.layer.0.attention.self.key.bias", vec![h], 0.0);
        push(
            "encoder.layer.0.attention.self.value.weight",
            vec![h, h],
            0.05,
        );
        push("encoder.layer.0.attention.self.value.bias", vec![h], 0.0);
        push(
            "encoder.layer.0.attention.output.dense.weight",
            vec![h, h],
            0.05,
        );
        push("encoder.layer.0.attention.output.dense.bias", vec![h], 0.0);
        push(
            "encoder.layer.0.attention.output.LayerNorm.weight",
            vec![h],
            1.0,
        );
        push(
            "encoder.layer.0.attention.output.LayerNorm.bias",
            vec![h],
            0.0,
        );
        push(
            "encoder.layer.0.intermediate.dense.weight",
            vec![id, h],
            0.05,
        );
        push("encoder.layer.0.intermediate.dense.bias", vec![id], 0.0);
        push("encoder.layer.0.output.dense.weight", vec![h, id], 0.05);
        push("encoder.layer.0.output.dense.bias", vec![h], 0.0);
        push("encoder.layer.0.output.LayerNorm.weight", vec![h], 1.0);
        push("encoder.layer.0.output.LayerNorm.bias", vec![h], 0.0);

        let loader = MockEncoder {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "xlm-roberta".to_string(),
                hidden_size: h as u32,
                layer_count: 1,
                vocab_size: vocab as u32,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                intermediate_size: id as u32,
                is_causal: false,
                rms_norm_eps: 1e-5,
                ..ModelMetadata::default()
            },
            entries,
            data,
        };

        let mut engine = CpuResidentEngine::load(&loader, 16, false)
            .expect("XLM-RoBERTa / BGE-M3 encoder must load");
        assert!(!engine.cfg.is_causal);
        assert!(engine.cfg.is_encoder_post_ln);
        let emb = engine.embed(&[1, 3, 5], oktin_protocol::PoolingMode::Mean, true);
        assert_eq!(emb.len(), h);
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        // Fase 3: verify turbo KV toggle, ZDR strict cold-stream guard, and trim level propagation.
        engine.set_turbo_kv(true);
        let emb_turbo = engine.embed(&[1, 3, 5], oktin_protocol::PoolingMode::Mean, true);
        assert_eq!(emb_turbo.len(), h);
        let cos: f32 = emb.iter().zip(&emb_turbo).map(|(a, b)| a * b).sum();
        assert!(
            cos > 0.99,
            "turbo KV encoder embedding drifted from BF16: cos={cos}"
        );

        engine.cold_stream_plan = Some(crate::flash_stream::NeuronBundlePlan {
            bundle_offset: 0,
            bundle_len: 4096,
            aligned_read_len: 4096,
            strategy: oktin_hw::profile::IoStrategy::PosixPreadMadvise,
        });
        engine.set_zdr_strict(true);
        assert!(engine.cold_stream_plan.is_none());

        engine.moe_cache = crate::moe_cache::MoeExpertCache::new(true, 4);
        for eid in 0..4 {
            engine.moe_cache.record_activation(
                0,
                eid,
                0.5,
                oktin_hw::governor::TrimLevel::L0Normal,
            );
        }
        assert_eq!(engine.moe_cache.resident_count(), 4);
        let evicted = engine.set_trim_level(oktin_hw::governor::TrimLevel::L4RejectNew);
        assert!(evicted >= 3);
        assert_eq!(engine.moe_cache.resident_count(), 1);
    }

    #[cfg(feature = "bitnet-158")]
    #[test]
    fn mock_bitnet_158_loads_and_runs_ternary_forward() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};
        struct MockBitNet {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockBitNet {
            fn format(&self) -> ModelFormat {
                ModelFormat::SafeTensors
            }
            fn metadata(&self) -> &ModelMetadata {
                &self.meta
            }
            fn tensor_entries(&self) -> &[TensorEntry] {
                &self.entries
            }
            fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
                let e = self
                    .entries
                    .iter()
                    .find(|e| e.name == name)
                    .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
                let s = e.data_offset as usize;
                Ok(&self.data[s..s + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }
        let h = 64usize;
        let id = 64usize;
        let vocab = 16usize;
        let mut data = Vec::<u8>::new();
        let mut entries = Vec::<TensorEntry>::new();
        let mut push_f32 = |name: &str, shape: Vec<usize>, vals: &[f32]| {
            let offset = data.len() as u64;
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::F32,
                shape,
                data_offset: offset,
                byte_len: vals.len() * 4,
                quant_meta: None,
            });
        };
        let ones = |n: usize| vec![1.0f32; n];
        let pat = |n: usize| {
            (0..n)
                .map(|i| match i % 3 {
                    0 => 0.5f32,
                    1 => -0.5f32,
                    _ => 0.0f32,
                })
                .collect::<Vec<_>>()
        };
        push_f32("model.embed_tokens.weight", vec![vocab, h], &pat(vocab * h));
        push_f32("model.norm.weight", vec![h], &ones(h));
        push_f32("model.layers.0.input_layernorm.weight", vec![h], &ones(h));
        push_f32(
            "model.layers.0.post_attention_layernorm.weight",
            vec![h],
            &ones(h),
        );
        for suffix in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            push_f32(
                &format!("model.layers.0.{suffix}"),
                vec![id, h],
                &pat(id * h),
            );
        }

        let loader = MockBitNet {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "bitnet".to_string(),
                architectures: vec!["BitNetForCausalLM".to_string()],
                hidden_size: h as u32,
                layer_count: 1,
                vocab_size: vocab as u32,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                intermediate_size: id as u32,
                is_causal: true,
                rms_norm_eps: 1e-5,
                ..ModelMetadata::default()
            },
            entries,
            data,
        };

        let mut engine =
            CpuResidentEngine::load(&loader, 16, false).expect("BitNet b1.58 model must load");
        assert!(engine.is_native_ternary);
        assert!(matches!(
            engine.layers[0].q_w,
            HostWeight::Ternary158 { .. }
        ));
        let logits = engine.forward_logits(&[1, 2, 3], 0);
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(logits.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_pr4_layer_willneed_indexing_and_prefixes() {
        let make_entry = |name: &str| oktin_loader::TensorEntry {
            name: name.to_string(),
            dtype: oktin_loader::TensorDtype::BF16,
            shape: vec![64, 64],
            data_offset: 0,
            byte_len: 64 * 64 * 2,
            quant_meta: None,
        };
        let entries = vec![
            make_entry("model.embed_tokens.weight"),
            make_entry("model.layers.0.self_attn.q_proj.weight"),
            make_entry("model.layers.1.mlp.down_proj.weight"),
            make_entry("layers.1.self_attn.k_proj.weight"),
            make_entry("blk.0.attn_q.weight"),
            make_entry("roberta.encoder.layer.2.attention.self.query.weight"),
            make_entry("bert.encoder.layer.2.output.dense.weight"),
            make_entry("encoder.layer.0.intermediate.dense.weight"),
            make_entry("model.layers.10.self_attn.v_proj.weight"),
        ];

        // n_layers == 0
        assert!(index_tensors_by_layer(&entries, 0).is_empty());

        // n_layers == 1
        let one = index_tensors_by_layer(&entries, 1);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].len(), 3); // model.layers.0, blk.0, encoder.layer.0

        // n_layers == 3 (ensures layer 10 is excluded and doesn't prefix-match layer 1)
        let three = index_tensors_by_layer(&entries, 3);
        assert_eq!(three[0].len(), 3);
        assert_eq!(three[1].len(), 2);
        assert_eq!(three[2].len(), 2); // roberta + bert
        assert_eq!(parse_tensor_layer_index("model.embed_tokens.weight"), None);
        assert_eq!(parse_tensor_layer_index("blk.7.ffn_down.weight"), Some(7));
        assert_eq!(
            parse_tensor_layer_index("roberta.encoder.layer.4.output.dense.weight"),
            Some(4)
        );
        assert_eq!(
            parse_tensor_layer_index("bert.encoder.layer.11.attention.self.key.weight"),
            Some(11)
        );
    }
}
