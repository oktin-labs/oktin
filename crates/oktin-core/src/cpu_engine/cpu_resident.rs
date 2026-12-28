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
        let cfg = CpuModelConfig::from_loader(loader, max_seq)?;
        let entries = loader.tensor_entries();
        let n_layers = loader.metadata().layer_count as usize;
        let is_moe = entries.iter().any(|e| {
            e.name.contains("experts.")
                || e.name.contains("block_sparse_moe")
                || e.name.contains(".mlp.gate.")
        });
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
            let bytes = loader
                .weights_slice(name)
                .map_err(|err| format!("read {name}: {err}"))?;
            let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
            let tier = policy.resolve_tensor(name, n_layers);
            let w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier)?;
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
        let pos_embed = [
            "embeddings.position_embeddings.weight",
            "roberta.embeddings.position_embeddings.weight",
            "bert.embeddings.position_embeddings.weight",
        ]
        .iter()
        .find_map(|c| {
            let e = entries.iter().find(|e| e.name == *c)?;
            decode_tensor_to_f32(&e.name, e.dtype, loader.weights_slice(&e.name).ok()?).ok()
        });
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
            let w = decode_tensor_to_f32(&we.name, we.dtype, loader.weights_slice(&we.name).ok()?)
                .ok()?;
            let b = entries.iter().find(|e| e.name == *bn).and_then(|be| {
                decode_tensor_to_f32(&be.name, be.dtype, loader.weights_slice(&be.name).ok()?).ok()
            });
            Some((w, b))
        });
        let mut final_norm = if let Ok(norm_name) = find(&["model.norm.weight", "norm.weight"]) {
            let norm_entry = entries
                .iter()
                .find(|e| e.name == norm_name)
                .ok_or_else(|| format!("missing tensor: {norm_name}"))?;
            decode_tensor_to_f32(
                &norm_name,
                norm_entry.dtype,
                loader
                    .weights_slice(&norm_name)
                    .map_err(|e| format!("read {norm_name}: {e}"))?,
            )?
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
        let mut layers = (0..n_layers)
            .map(|l| {
                oktin_hw::check_load_headroom(l, n_layers)?;
                CpuLayer::load_with_policy(loader, l, n_layers, policy)
            })
            .collect::<Result<Vec<_>, _>>()?;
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
        let rope = Rope::new_partial(cfg.head_dim, cfg.rotary_dim, cfg.rope_theta);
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
            rng_state: 42,
            moe_cache: crate::moe_cache::MoeExpertCache::new(is_moe, 8),
            trim_level: oktin_hw::governor::TrimLevel::L0Normal,
            use_turbo_kv: false,
            is_native_ternary,
            cold_stream_plan,
            has_linear_attention: loader.metadata().has_linear_attention,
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
        for layer in &mut self.layers {
            layer.set_zdr_strict(strict);
        }
    }

    fn forward_all_layers_moe(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
    ) {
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

    /// Executes a native BitNet b1.58 ternary matvec strictly gated by checkpoint metadata.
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
        self.prefill_chunk = prefill_chunk.clamp(8, 256);
        self.yield_ms = yield_ms.min(10);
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
    }

    pub fn scratch_bytes(&self) -> usize {
        self.decode_scratch.memory_bytes() + self.logits_scratch.capacity() * 4
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights_bytes() + self.kv_cache_bytes()
    }

    pub fn clear_kv(&mut self) {
        self.cached_tokens.clear();
        for l in &mut self.layers {
            l.clear();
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
            for l in &mut logits {
                *l = softcap(*l, cap);
            }
        }
        logits
    }

    /// Feeds `tokens` at positions `start_pos..` and optionally computes next token logits.
    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize, compute_logits: bool) -> u32 {
        if tokens.is_empty() {
            return 0;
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
        if !compute_logits {
            return 0;
        }

        let last = &hidden[(tokens.len() - 1) * h..];
        let lm_w = self.lm_head.as_ref().unwrap_or(&self.embed);
        let normed = [PreparedInput::new_for(
            rmsnorm(last, &self.final_norm, self.cfg.rms_eps),
            lm_w.needs_q4_prep(),
        )];
        if self.logits_scratch.len() != self.cfg.vocab {
            self.logits_scratch.resize(self.cfg.vocab, 0.0);
        }
        lm_w.matmul(&normed, &mut self.logits_scratch);
        if let Some(cap) = self.cfg.final_logit_softcapping
            && cap > 0.0
        {
            for l in &mut self.logits_scratch {
                *l = softcap(*l, cap);
            }
        }
        if self.repetition_penalty > 1.0 {
            let win = self.repetition_window;
            let start = self.cached_tokens.len().saturating_sub(win);
            apply_repetition_penalty(
                &mut self.logits_scratch,
                &self.cached_tokens[start..],
                self.repetition_penalty,
            );
        }
        sample_logits(&self.logits_scratch, &self.sampling, &mut self.rng_state)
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
                std::thread::sleep(std::time::Duration::from_millis(self.yield_ms));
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

impl oktin_backend::ComputeBackend for CpuResidentEngine {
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
        Ok(self.forward_logits(tokens, 0))
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        Ok(self.forward_logits(&[token_id], pos))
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
            active_kv_bytes: (self.layers.len() * self.cached_tokens.len() * self.cfg.kv_dim * 4)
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
            let got = w.dot_row(r, &x);
            assert!(
                (got - expect).abs() < 5e-2,
                "row {r}: got={got} expect={expect}"
            );
        }
    }

    #[test]
    fn repetition_penalty_matches_cuda_semantics() {
        let mut logits = vec![2.0, -2.0, 1.0];
        apply_repetition_penalty(&mut logits, &[0, 1, 0], 2.0);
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
}
