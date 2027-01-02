use super::*;

#[inline(never)]
fn log_resident_prefix_telemetry(
    backend: &str,
    prefix_hit_tokens: usize,
    prefix_total_tokens: usize,
    tombstoned_blocks: usize,
) {
    if std::env::var("OKTIN_LOAD_TIMING").ok().as_deref() == Some("1") {
        oktin_log!(
            LogLevel::Info,
            "oktin-daemon",
            "resident_prefix_tombstone",
            "backend={backend} prefix_hit_tokens={prefix_hit_tokens} prefix_total_tokens={prefix_total_tokens} tombstoned_blocks={tombstoned_blocks}"
        );
    }
}

pub(crate) fn dispatch_request(
    req: Request,
    state: &DaemonState,
    writer: &Arc<Mutex<IpcStream>>,
    session_key: u64,
) {
    match req.method {
        Method::Ping => {
            let _ = write_ndjson_line(writer, &format_pong(&req.id));
        }
        Method::ModelsList => {
            let models = state.descriptors();
            let _ = write_ndjson_line(writer, &format_models_list(&req.id, &models));
        }
        Method::SessionClear => {
            if let Ok(mut map) = state.pending_session_configs.lock() {
                map.retain(|(session, _), _| *session != session_key);
            }
            if state.batching.get().is_some()
                && let Ok(active) = state.active_requests.lock()
            {
                for (session, flag) in active.values() {
                    if *session == session_key {
                        flag.store(true, Ordering::Release);
                    }
                }
            }
            if let Ok(mut rp) = state.resident_prefix.lock() {
                rp.invalidate_session(session_key);
            }
            if let Ok(mut engine_guard) = state.engine.lock() {
                engine_guard.clear_session_kv();
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock()
                && let Some(ref mut ce) = *cq
            {
                ce.clear_kv();
            }
            if let Ok(mut bg) = state.backend_engine.lock()
                && let Some(ref mut be) = *bg
            {
                be.trim();
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(mut cg) = state.cuda.engine.lock()
                    && let Some(ref mut ce) = *cg
                {
                    ce.clear_kv();
                }
                if let Ok(mut dg) = state.cuda.draft_engine.lock()
                    && let Some(ref mut de) = *dg
                {
                    de.clear_kv();
                }
            }
            let _ = write_ndjson_line(writer, &format_pong(&req.id));
        }
        Method::Trim => {
            let mut reclaimed_bytes = state
                .batching
                .get()
                .map(|b| *b.request_trim().wait())
                .unwrap_or(0);
            if let Some(cache) = state.snapshots.get() {
                reclaimed_bytes = reclaimed_bytes.saturating_add(cache.trim_ram());
            }
            if let Ok(mut rp) = state.resident_prefix.lock() {
                rp.clear_all();
            }
            if let Ok(mut engine_guard) = state.engine.lock() {
                if state.zdr.allow_kv_spill {
                    let saved = engine_guard.kv_cache_mut().persist_hot_blocks();
                    if saved > 0 {
                        oktin_log!(
                            LogLevel::Info,
                            "oktin-daemon",
                            "kv_persist_trim",
                            "persisted {saved} prefix block(s) to disk before trim"
                        );
                    }
                }
                engine_guard.clear_session_kv();
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock()
                && let Some(ref mut ce) = *cq
            {
                ce.clear_kv();
            }
            if let Ok(mut bg) = state.backend_engine.lock()
                && let Some(ref mut be) = *bg
            {
                reclaimed_bytes += be.trim();
            }
            #[cfg(feature = "cuda")]
            {
                if let Ok(mut cg) = state.cuda.engine.lock()
                    && let Some(ref mut ce) = *cg
                {
                    reclaimed_bytes += ce.trim_memory();
                }
                if let Ok(mut dg) = state.cuda.draft_engine.lock()
                    && let Some(ref mut de) = *dg
                {
                    reclaimed_bytes += de.trim_memory();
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
            let tid = req.target_id.as_deref().unwrap_or("");
            if !tid.is_empty() || state.batching.get().is_some() {
                let key = (session_key, tid.to_string());
                let mut map = state
                    .pending_session_configs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if !map.contains_key(&key) && map.len() >= 256 {
                    drop(map);
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(&req.id, "busy", "too many pending request configurations"),
                    );
                    return;
                }
                map.insert(key, req.prompt.unwrap_or_default());
                drop(map);
                let _ = write_ndjson_line(writer, &format_pong(&req.id));
                return;
            }
            let (cfg, req_json_mode) = parse_sampling_spec(req.prompt.as_deref().unwrap_or(""));
            if let Some(jm) = req_json_mode {
                state.json_mode.store(jm, Ordering::SeqCst);
            }
            apply_sampling_to_engines(state, cfg);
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
            let raw_prompt = req.prompt.as_deref().unwrap_or("");
            if raw_prompt.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(&req.id, "missing_prompt", "prompt is required"),
                );
                return;
            }

            struct ZeroizeStringGuard(Option<String>, bool);
            impl Drop for ZeroizeStringGuard {
                #[inline(never)]
                fn drop(&mut self) {
                    if self.1
                        && let Some(ref mut buf) = self.0
                    {
                        // SAFETY: zeroizing all UTF-8 bytes to 0x00 keeps valid UTF-8 before drop.
                        unsafe { oktin_protocol::zeroize_bytes(buf.as_bytes_mut()) };
                    }
                }
            }
            let zdr_zeroize = state.zdr.mode != ZdrMode::Standard;
            let _shed_prompt_guard = if state.shed_noise {
                let (shed_out, stats) = crate::noise_shed::shed_noise(raw_prompt);
                if std::env::var("OKTIN_LOAD_TIMING").ok().as_deref() == Some("1") {
                    oktin_log!(
                        LogLevel::Info,
                        "oktin-daemon",
                        "noise_shed",
                        "shed_spans={} bytes_before={} bytes_after={}",
                        stats.shed_spans,
                        stats.bytes_before,
                        stats.bytes_after
                    );
                }
                match shed_out {
                    std::borrow::Cow::Owned(s) => ZeroizeStringGuard(Some(s), zdr_zeroize),
                    std::borrow::Cow::Borrowed(_) => ZeroizeStringGuard(None, false),
                }
            } else {
                ZeroizeStringGuard(None, false)
            };
            let prompt: &str = _shed_prompt_guard.0.as_deref().unwrap_or(raw_prompt);

            let Some(cancel_flag) = state.register_request(&req.id, session_key) else {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(
                        &req.id,
                        "duplicate_request",
                        "request ID is already running",
                    ),
                );
                return;
            };
            let started = Instant::now();
            // Resolve alias/profile overrides without holding the mutex during inference.
            let profile_key = req.model.as_deref().unwrap_or(&state.model_name);
            let profile_overrides = state
                .profiles
                .lock()
                .ok()
                .map(|mut reg| reg.resolve(profile_key).overrides)
                .unwrap_or_default();
            let per_req_spec = state.pending_session_configs.lock().ok().and_then(|mut m| {
                m.remove(&(session_key, req.id.clone()))
                    .or_else(|| m.remove(&(session_key, String::new())))
            });
            if state.batching.get().is_some() && prompt.contains("[image:data:image/") {
                state.unregister_request(&req.id);
                let _ = write_ndjson_line(
                    writer,
                    &format_error(
                        &req.id,
                        "unsupported_modality",
                        "paged batching accepts text only",
                    ),
                );
                return;
            }
            let mut default_cfg = oktin_core::cpu_engine::SamplingConfig::default();
            if let Some(n) = std::env::var("OKTIN_MAX_TOKENS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
            {
                default_cfg.max_tokens = n;
            }
            let sys = req.system.as_deref().filter(|s| !s.is_empty()).or_else(|| {
                profile_overrides
                    .system_hint
                    .as_deref()
                    .filter(|s| !s.is_empty())
            });
            let token_ids = if let Some(tok) = &state.tokenizer {
                let rs = state.arch_desc.chat_role_start;
                let p_trimmed = prompt.trim_start();
                if (!rs.is_empty() && p_trimmed.starts_with(rs))
                    || p_trimmed.starts_with("<|im_start|>")
                {
                    // Already formatted as multi-turn chat prompt; do not double-wrap.
                    tok.encode_with_special(prompt)
                } else {
                    let mut formatted = if tok.has_special_tokens("<|im_start|>", "<|im_end|>") {
                        if let Some(s) = sys {
                            format!(
                                "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                            )
                        } else {
                            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
                        }
                    } else if tok.has_special_tokens("<|user|>", "<|end|>") {
                        if let Some(s) = sys {
                            format!("<|system|>{s}<|end|><|user|>{prompt}<|end|><|assistant|>")
                        } else {
                            format!("<|user|>{prompt}<|end|><|assistant|>")
                        }
                    } else if tok.has_special_tokens("<start_of_turn>", "<end_of_turn>") {
                        if let Some(s) = sys {
                            format!(
                                "<start_of_turn>user\n{s}\n\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
                            )
                        } else {
                            format!(
                                "<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
                            )
                        }
                    } else if tok.has_special_tokens("<|start_header_id|>", "<|eot_id|>") {
                        if let Some(s) = sys {
                            format!(
                                "<|start_header_id|>system<|end_header_id|>\n\n{s}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                            )
                        } else {
                            format!(
                                "<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                            )
                        }
                    } else if let Some(s) = sys {
                        format!("{s}\n\n{prompt}")
                    } else {
                        prompt.to_string()
                    };
                    let ids = tok.encode_with_special(&formatted);
                    if zdr_zeroize {
                        // SAFETY: zeroizing all bytes to 0x00 keeps valid UTF-8 before drop.
                        unsafe { oktin_protocol::zeroize_bytes(formatted.as_bytes_mut()) };
                    }
                    ids
                }
            } else if let Some(s) = sys {
                tokenize_words(&format!("{s}\n\n{prompt}"))
            } else {
                tokenize_words(prompt)
            };

            let _token_ids_guard = {
                struct ZeroizeU32Guard(Vec<u32>, bool);
                impl std::ops::Deref for ZeroizeU32Guard {
                    type Target = [u32];
                    fn deref(&self) -> &[u32] {
                        &self.0
                    }
                }
                impl Drop for ZeroizeU32Guard {
                    fn drop(&mut self) {
                        if self.1 {
                            oktin_protocol::zeroize_u32(&mut self.0);
                        }
                    }
                }
                ZeroizeU32Guard(token_ids, state.zdr.mode != ZdrMode::Standard)
            };
            let token_ids: &[u32] = &_token_ids_guard;

            // Only defaults shrink to the remaining context. Parse explicit
            // request limits once, after that adjustment, and validate on submit.
            let mut base_cfg = apply_profile_overrides(default_cfg, &profile_overrides);
            if let Some(service) = state.batching.get() {
                base_cfg.max_tokens = base_cfg
                    .max_tokens
                    .min(service.config.max_model_len.saturating_sub(token_ids.len()));
            }
            let (effective_cfg, req_json_mode) = parse_sampling_spec_with_base(
                per_req_spec.as_deref().unwrap_or_default(),
                base_cfg,
            );
            let guard_enabled = per_req_spec
                .as_deref()
                .unwrap_or_default()
                .split(';')
                .filter_map(|pair| pair.split_once('='))
                .filter(|(k, _)| k.trim() == "loop_guard")
                .map(|(_, v)| matches!(v.trim(), "1" | "true"))
                .next_back()
                .unwrap_or(false);
            let role_end = state.arch_desc.chat_role_end;
            let eos_id = state
                .tokenizer
                .as_ref()
                .and_then(|t| {
                    (!role_end.is_empty())
                        .then(|| t.encode_special(role_end))
                        .flatten()
                        .or_else(|| t.encode_special("<|im_end|>"))
                        .or_else(|| t.eos_token_id())
                })
                .or_else(|| {
                    state
                        .model
                        .as_ref()
                        .and_then(|loader| loader.metadata().eos_token_id)
                });

            if let Some(service) = state.batching.get() {
                if let Some(vocab) = state
                    .model
                    .as_ref()
                    .map(|m| m.metadata().vocab_size)
                    .filter(|n| *n > 0)
                    && token_ids.iter().any(|id| *id as usize >= vocab as usize)
                {
                    state.unregister_request(&req.id);
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(&req.id, "invalid_token", "token exceeds model vocabulary"),
                    );
                    return;
                }
                let json = req_json_mode
                    .unwrap_or(false)
                    .then(oktin_core::grammar::JsonConstraint::object);
                let scope = (state.zdr.mode == ZdrMode::Standard && state.zdr.allow_prefix_cache)
                    .then_some(session_key);
                match service.submit_scoped(
                    token_ids,
                    effective_cfg,
                    eos_id,
                    guard_enabled,
                    cancel_flag,
                    scope,
                ) {
                    Ok(stream) => stream.emit(
                        state,
                        writer,
                        &req.id,
                        StreamEmitter::new(json),
                        token_ids.len(),
                        started,
                    ),
                    Err((code, reason)) => {
                        let _ = write_ndjson_line(writer, &format_error(&req.id, code, &reason));
                    }
                }
                state.unregister_request(&req.id);
                return;
            }

            let effective_max_tokens = effective_cfg.max_tokens.clamp(1, 2048);
            let mut continuous_guard =
                state.admit_continuous_seq(token_ids.len(), effective_max_tokens);
            // Acquire a scheduler slot (blocks on Condvar until admitted; RAII release on exit/cancel/panic).
            let _slot_guard = match state.batch_scheduler.acquire_slot(BatchTicket {
                request_id: req.id.clone(),
                tenant_id: "local".to_string(),
                prompt_tokens: token_ids.len(),
                max_new_tokens: effective_max_tokens,
            }) {
                Ok(g) => g,
                Err(reason) => {
                    state.unregister_request(&req.id);
                    let _ = write_ndjson_line(writer, &format_error(&req.id, "busy", reason));
                    return;
                }
            };

            if let Some(loader) = &state.model {
                // On macOS, pthread QoS is per-thread; apply active governor QoS on this
                // request-serving thread as well as on startup.
                #[cfg(target_os = "macos")]
                {
                    let mode = state
                        .governor_mode
                        .lock()
                        .map(|g| *g)
                        .unwrap_or(oktin_hw::governor::GovernorMode::Auto);
                    oktin_hw::governor::apply_os_qos(mode);
                }
                apply_sampling_to_engines(state, effective_cfg);
                // Consume json_mode once per InferStream across both CPU and CUDA paths
                // so a CPU-only build never leaves the flag stuck on.
                let global_json_mode = state.json_mode.swap(false, Ordering::SeqCst);
                let use_json_mode = req_json_mode.unwrap_or(global_json_mode);
                let json_constraint =
                    use_json_mode.then(oktin_core::grammar::JsonConstraint::object);
                let mut emitter =
                    StreamEmitter::new(json_constraint).with_loop_guard(guard_enabled);
                #[cfg(feature = "cuda")]
                {
                    let avail_ram_mb = oktin_hw::available_ram_mb();
                    if let Ok(mut cg) = state.cuda.engine.lock()
                        && let Some(ref mut ce) = *cg
                    {
                        let prefix_plan = state
                            .resident_prefix
                            .lock()
                            .map(|mut rp| rp.prepare(&state.zdr, session_key, token_ids))
                            .unwrap_or_default();
                        if prefix_plan.prefix_reuse_len == 0 {
                            ce.clear_kv();
                        } else {
                            ce.truncate_kv(prefix_plan.prefix_reuse_len);
                        }
                        log_resident_prefix_telemetry(
                            "cuda",
                            prefix_plan.prefix_reuse_len,
                            token_ids.len(),
                            prefix_plan.tombstoned_blocks,
                        );
                        if avail_ram_mb < 512 {
                            let freed = ce.trim_host_ram();
                            oktin_log!(
                                LogLevel::Warn,
                                "oktin-daemon",
                                "pressure_auto_trim",
                                "low host RAM ({avail_ram_mb} MB available); auto-trimmed {:.1} MiB host scratch (preserved CUDA graphs & VRAM KV)",
                                freed as f64 / (1024.0 * 1024.0)
                            );
                        }
                        ce.set_governor_hints(
                            state.live_prefill_chunk.load(Ordering::Relaxed),
                            state.live_yield_ms.load(Ordering::Relaxed),
                        );
                        let mut ttft_ms: u64 = 0;
                        let mut ttft_us: u64 = 0;
                        let mut first = true;
                        let mut cancelled = false;
                        let max_new = ce.sampling.max_tokens.clamp(1, 2048);
                        let mut draft_guard = if ce.sampling.temperature <= 0.0 {
                            state.cuda.draft_engine.lock().ok()
                        } else {
                            None
                        };
                        if let Some(ref mut draft) = draft_guard.as_mut().and_then(|g| g.as_mut()) {
                            if prefix_plan.prefix_reuse_len == 0 {
                                draft.clear_kv();
                            } else {
                                draft.truncate_kv(prefix_plan.prefix_reuse_len);
                            }
                        }
                        let gpu_res =
                            if let Some(draft) = draft_guard.as_mut().and_then(|g| g.as_mut()) {
                                let draft_k = state.cuda.speculative_k.load(Ordering::SeqCst);
                                ce.generate_speculative_stream_with_policy(
                                draft,
                                token_ids,
                                max_new,
                                eos_id,
                                oktin_protocol::SpeculativeOptions {
                                    draft_k,
                                    adaptive: state.speculative_adaptive.load(Ordering::Relaxed),
                                },
                                |tok_id| {
                                    if cancel_flag.load(Ordering::SeqCst) {
                                        cancelled = true;
                                        return false;
                                    }
                                    if first {
                                        ttft_us = crate::telemetry::elapsed_us(started);
                                        ttft_ms = ttft_us / 1_000;
                                        first = false;
                                    }
                                    emitter.emit_token(
                                        writer,
                                        &req.id,
                                        state.tokenizer.as_ref(),
                                        tok_id,
                                    )
                                },
                            )
                            .map(|(c, p, o, stats)| {
                                state.inference.speculative(&stats);
                                if stats.proposed > 0 {
                                    oktin_log!(
                                        LogLevel::Info,
                                        "oktin-daemon",
                                        "speculative_stats",
                                        "rounds={} proposed={} accepted={} ({:.1}%) avg_emit={:.2}",
                                        stats.rounds,
                                        stats.proposed,
                                        stats.accepted,
                                        stats.acceptance_rate() * 100.0,
                                        stats.avg_tokens_per_round(),
                                    );
                                }
                                (c, p, o)
                            })
                            } else if state.speculative_ngram.load(Ordering::Relaxed)
                                && ce.sampling.temperature <= 0.0
                                && ce.cpu_layer_count() == 0
                            {
                                let draft_k = state.speculative_k.load(Ordering::SeqCst);
                                ce.generate_ngram_speculative_stream_with_policy(
                                token_ids,
                                max_new,
                                eos_id,
                                oktin_protocol::SpeculativeOptions {
                                    draft_k,
                                    adaptive: state.speculative_adaptive.load(Ordering::Relaxed),
                                },
                                &mut || cancel_flag.load(Ordering::SeqCst),
                                |tok_id| {
                                    if cancel_flag.load(Ordering::SeqCst) {
                                        cancelled = true;
                                        return false;
                                    }
                                    if first {
                                        ttft_us = crate::telemetry::elapsed_us(started);
                                        ttft_ms = ttft_us / 1_000;
                                        first = false;
                                    }
                                    emitter.emit_token(
                                        writer,
                                        &req.id,
                                        state.tokenizer.as_ref(),
                                        tok_id,
                                    )
                                },
                            )
                            .map(|(c, p, o, stats)| {
                                state.inference.speculative(&stats);
                                if stats.proposed > 0 {
                                    oktin_log!(
                                        LogLevel::Info,
                                        "oktin-daemon",
                                        "ngram_speculative_stats",
                                        "rounds={} proposed={} accepted={} ({:.1}%) avg_emit={:.2}",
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
                                    token_ids,
                                    max_new,
                                    eos_id,
                                    &mut || cancel_flag.load(Ordering::SeqCst),
                                    |tok_id| {
                                        if cancel_flag.load(Ordering::SeqCst) {
                                            cancelled = true;
                                            return false;
                                        }
                                        if first {
                                            ttft_us = crate::telemetry::elapsed_us(started);
                                            ttft_ms = ttft_us / 1_000;
                                            first = false;
                                        }
                                        emitter.emit_token(
                                            writer,
                                            &req.id,
                                            state.tokenizer.as_ref(),
                                            tok_id,
                                        )
                                    },
                                )
                            };
                        if cancel_flag.load(Ordering::SeqCst) {
                            cancelled = true;
                        }
                        state.unregister_request(&req.id);
                        if cancelled {
                            if let Ok(mut rp) = state.resident_prefix.lock() {
                                rp.clear_active();
                            }
                            ce.clear_kv();
                            if let Some(ref mut draft) =
                                draft_guard.as_mut().and_then(|g| g.as_mut())
                            {
                                draft.clear_kv();
                            }
                            let _ = write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                            return;
                        }
                        match gpu_res {
                            Ok((cached_tokens, _new_prefill, output_tokens)) => {
                                let output_tokens = if emitter.loop_stopped() {
                                    emitter.output_count()
                                } else {
                                    output_tokens
                                };
                                state.inference.completed(
                                    token_ids.len(),
                                    cached_tokens,
                                    output_tokens,
                                    ttft_us,
                                    crate::telemetry::elapsed_us(started),
                                );
                                if ResidentPrefixBridge::is_enabled(&state.zdr) {
                                    if let Ok(mut rp) = state.resident_prefix.lock() {
                                        rp.commit(
                                            &state.zdr,
                                            session_key,
                                            prefix_plan.epoch,
                                            token_ids,
                                        );
                                    }
                                } else {
                                    ce.clear_kv();
                                    if let Some(ref mut draft) =
                                        draft_guard.as_mut().and_then(|g| g.as_mut())
                                    {
                                        draft.clear_kv();
                                    }
                                }
                                let _ = emitter.flush(writer, &req.id);
                                let total_s = started.elapsed().as_secs_f32();
                                let total_ms = (total_s * 1000.0) as f64;
                                let decode_ms = (total_ms - ttft_ms as f64).max(0.0);
                                let kv_hit_pct = if token_ids.is_empty() {
                                    0.0
                                } else {
                                    (cached_tokens as f64 / token_ids.len() as f64) * 100.0
                                };
                                let vram_mb = (ce.total_vram_bytes() / (1024 * 1024)) as u64;
                                let rss_mb = current_process_rss_mb();
                                let peak_rss_mb = oktin_hw::peak_process_rss_mb();
                                let weights_mb = ce.weights_bytes() as f64 / (1024.0 * 1024.0);
                                let kv_cache_mb = ce.kv_cache_bytes() as f64 / (1024.0 * 1024.0);
                                let scratch_mb = ce.scratch_bytes() as f64 / (1024.0 * 1024.0);
                                let load_ms = f64::from_bits(state.load_ms.load(Ordering::Relaxed));
                                append_daemon_run_receipt(
                                    state.zdr,
                                    RunReceipt {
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
                                        load_ms,
                                        ttft_ms: ttft_ms as f64,
                                        decode_ms,
                                        decode_tps: RunReceipt::compute_decode_tps(
                                            output_tokens,
                                            total_s,
                                            ttft_ms,
                                        )
                                            as f64,
                                        kv_hit_pct,
                                        rss_mb,
                                        peak_rss_mb,
                                        vram_mb,
                                        weights_mb,
                                        kv_cache_mb,
                                        scratch_mb,
                                        stop_reason: if emitter.loop_stopped() {
                                            "loop_guard"
                                        } else {
                                            "completed"
                                        }
                                        .to_string(),
                                    },
                                );
                                continuous_guard.mark_completed();
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_guarded_done(
                                        &req.id,
                                        TokenUsage {
                                            prompt_tokens: token_ids.len() as u64,
                                            cached_tokens: cached_tokens as u64,
                                            output_tokens: output_tokens as u64,
                                            ttft_ms,
                                        },
                                        emitter.loop_stopped(),
                                    ),
                                );
                            }
                            Err(err) => {
                                if let Ok(mut rp) = state.resident_prefix.lock() {
                                    rp.clear_active();
                                }
                                ce.clear_kv();
                                if let Some(ref mut draft) =
                                    draft_guard.as_mut().and_then(|g| g.as_mut())
                                {
                                    draft.clear_kv();
                                }
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, "cuda_error", &err.to_string()),
                                );
                            }
                        }
                        return;
                    }
                }

                if let Ok(mut bg) = state.backend_engine.lock()
                    && let Some(ref mut be) = *bg
                {
                    let mut output_tokens: usize = 0;
                    let mut cancelled = false;
                    let prefill = if cfg!(feature = "kv-ssd")
                        && state.zdr.allow_kv_spill
                        && ResidentPrefixBridge::is_enabled(&state.zdr)
                        && let Some(cache) = state.snapshots.get()
                    {
                        cache.prefill(be.as_mut(), token_ids)
                    } else {
                        be.trim();
                        be.prefill(token_ids).map(|logits| (logits, 0))
                    };
                    match prefill {
                        Ok((mut logits, cached)) => {
                            let mut ttft_ms = 0u64;
                            let mut ttft_us = 0u64;
                            let max_new = effective_max_tokens;
                            let mut pos = token_ids.len();
                            for _ in 0..max_new {
                                if cancel_flag.load(Ordering::SeqCst) {
                                    cancelled = true;
                                    break;
                                }
                                let next_id = oktin_backend::math::argmax_f32(&logits);
                                if eos_id == Some(next_id) {
                                    break;
                                }
                                if output_tokens == 0 {
                                    ttft_us = crate::telemetry::elapsed_us(started);
                                    ttft_ms = ttft_us / 1_000;
                                }
                                output_tokens += 1;
                                if !emitter.emit_token(
                                    writer,
                                    &req.id,
                                    state.tokenizer.as_ref(),
                                    next_id,
                                ) {
                                    cancelled = !emitter.loop_stopped();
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
                                let _ =
                                    write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                            } else {
                                state.inference.completed(
                                    token_ids.len(),
                                    cached,
                                    output_tokens,
                                    ttft_us,
                                    crate::telemetry::elapsed_us(started),
                                );
                                let _ = emitter.flush(writer, &req.id);
                                continuous_guard.mark_completed();
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_guarded_done(
                                        &req.id,
                                        TokenUsage {
                                            prompt_tokens: token_ids.len() as u64,
                                            cached_tokens: cached as u64,
                                            output_tokens: output_tokens as u64,
                                            ttft_ms,
                                        },
                                        emitter.loop_stopped(),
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

                if let Ok(mut cq) = state.cpu_q4_engine.lock()
                    && let Some(ref mut ce) = *cq
                {
                    let prefix_plan = state
                        .resident_prefix
                        .lock()
                        .map(|mut rp| rp.prepare(&state.zdr, session_key, token_ids))
                        .unwrap_or_default();
                    if prefix_plan.prefix_reuse_len == 0 {
                        ce.clear_kv();
                    } else {
                        ce.truncate_kv(prefix_plan.prefix_reuse_len);
                    }
                    log_resident_prefix_telemetry(
                        "cpu",
                        prefix_plan.prefix_reuse_len,
                        token_ids.len(),
                        prefix_plan.tombstoned_blocks,
                    );
                    ce.set_governor_hints(
                        state.live_prefill_chunk.load(Ordering::Relaxed),
                        state.live_yield_ms.load(Ordering::Relaxed),
                    );
                    let mut ttft_ms: u64 = 0;
                    let mut ttft_us: u64 = 0;
                    let mut first = true;
                    let mut cancelled = false;
                    let max_new = ce.sampling.max_tokens.clamp(1, 2048);
                    #[cfg(feature = "vision")]
                    let vis_prefix: Option<(Vec<f32>, Vec<u32>)> = if let Some(start) =
                        prompt.find("[image:data:image/")
                        && let Some(end_rel) = prompt[start..].find(']')
                        && let Some(loader) = state.model.as_ref()
                        && oktin_core::vision::VisionProjector::is_vision_loader(loader.as_ref())
                    {
                        let raw = prompt;
                        let uri = &raw[start + 7..start + end_rel];
                        let zeroize = state.zdr.mode != ZdrMode::Standard;
                        let vp = match oktin_core::vision::VisionProjector::from_loader(
                            loader.as_ref(),
                            ce.cfg.hidden,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                state.unregister_request(&req.id);
                                if let Ok(mut rp) = state.resident_prefix.lock() {
                                    rp.clear_active();
                                }
                                ce.clear_kv();
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, "vision_error", &e),
                                );
                                return;
                            }
                        };
                        let (vis_embeds, _np) = match vp.encode_image_base64(uri, zeroize) {
                            Ok(r) => r,
                            Err(e) => {
                                state.unregister_request(&req.id);
                                if let Ok(mut rp) = state.resident_prefix.lock() {
                                    rp.clear_active();
                                }
                                ce.clear_kv();
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, "vision_error", &e),
                                );
                                return;
                            }
                        };
                        let mut stripped = String::with_capacity(raw.len());
                        stripped.push_str(&raw[..start]);
                        stripped.push_str(&raw[start + end_rel + 1..]);
                        let clean_toks = if let Some(ref tok) = state.tokenizer {
                            tok.encode_with_special(stripped.trim())
                        } else {
                            tokenize_words(stripped.trim())
                        };
                        Some((vis_embeds, clean_toks))
                    } else {
                        None
                    };
                    let mut on_cpu_tok = |tok_id: u32| -> bool {
                        if cancel_flag.load(Ordering::SeqCst) {
                            cancelled = true;
                            return false;
                        }
                        if first {
                            ttft_us = crate::telemetry::elapsed_us(started);
                            ttft_ms = ttft_us / 1_000;
                            first = false;
                        }
                        emitter.emit_token(writer, &req.id, state.tokenizer.as_ref(), tok_id)
                    };
                    #[cfg_attr(not(feature = "vision"), allow(unused_mut))]
                    let mut used_vision = false;
                    let (cached_tokens, _new_prefill, output_tokens) = {
                        #[cfg(feature = "vision")]
                        if let Some((mut vis_embeds, mut clean_toks)) = vis_prefix {
                            used_vision = true;
                            let res = ce.generate_stream_with_prefix(
                                &vis_embeds,
                                &clean_toks,
                                max_new,
                                eos_id,
                                &mut on_cpu_tok,
                            );
                            if state.zdr.mode != ZdrMode::Standard {
                                oktin_protocol::zeroize_f32(&mut vis_embeds);
                                oktin_protocol::zeroize_u32(&mut clean_toks);
                            }
                            res
                        } else if state.speculative_ngram.load(Ordering::Relaxed)
                            && ce.sampling.temperature <= 0.0
                        {
                            let draft_k = state.speculative_k.load(Ordering::SeqCst);
                            let (c, p, o, stats) = ce
                                .generate_ngram_speculative_stream_with_policy(
                                    token_ids,
                                    max_new,
                                    eos_id,
                                    oktin_protocol::SpeculativeOptions {
                                        draft_k,
                                        adaptive: state
                                            .speculative_adaptive
                                            .load(Ordering::Relaxed),
                                    },
                                    &mut on_cpu_tok,
                                );
                            state.inference.speculative(&stats);
                            if stats.proposed > 0 {
                                oktin_log!(
                                    LogLevel::Info,
                                    "oktin-daemon",
                                    "ngram_speculative_stats",
                                    "rounds={} proposed={} accepted={} ({:.1}%) avg_emit={:.2}",
                                    stats.rounds,
                                    stats.proposed,
                                    stats.accepted,
                                    stats.acceptance_rate() * 100.0,
                                    stats.avg_tokens_per_round(),
                                );
                            }
                            (c, p, o)
                        } else {
                            ce.generate_stream(token_ids, max_new, eos_id, &mut on_cpu_tok)
                        }
                        #[cfg(not(feature = "vision"))]
                        if state.speculative_ngram.load(Ordering::Relaxed)
                            && ce.sampling.temperature <= 0.0
                        {
                            let draft_k = state.speculative_k.load(Ordering::SeqCst);
                            let (c, p, o, stats) = ce
                                .generate_ngram_speculative_stream_with_policy(
                                    token_ids,
                                    max_new,
                                    eos_id,
                                    oktin_protocol::SpeculativeOptions {
                                        draft_k,
                                        adaptive: state
                                            .speculative_adaptive
                                            .load(Ordering::Relaxed),
                                    },
                                    &mut on_cpu_tok,
                                );
                            state.inference.speculative(&stats);
                            if stats.proposed > 0 {
                                oktin_log!(
                                    LogLevel::Info,
                                    "oktin-daemon",
                                    "ngram_speculative_stats",
                                    "rounds={} proposed={} accepted={} ({:.1}%) avg_emit={:.2}",
                                    stats.rounds,
                                    stats.proposed,
                                    stats.accepted,
                                    stats.acceptance_rate() * 100.0,
                                    stats.avg_tokens_per_round(),
                                );
                            }
                            (c, p, o)
                        } else {
                            ce.generate_stream(token_ids, max_new, eos_id, &mut on_cpu_tok)
                        }
                    };
                    let output_tokens = if emitter.loop_stopped() {
                        emitter.output_count()
                    } else {
                        output_tokens
                    };
                    state.unregister_request(&req.id);
                    if cancelled {
                        if let Ok(mut rp) = state.resident_prefix.lock() {
                            rp.clear_active();
                        }
                        ce.clear_kv();
                        let _ = write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                    } else {
                        state.inference.completed(
                            token_ids.len(),
                            cached_tokens,
                            output_tokens,
                            ttft_us,
                            crate::telemetry::elapsed_us(started),
                        );
                        if used_vision {
                            if let Ok(mut rp) = state.resident_prefix.lock() {
                                rp.clear_active();
                            }
                        } else if ResidentPrefixBridge::is_enabled(&state.zdr)
                            && let Ok(mut rp) = state.resident_prefix.lock()
                        {
                            rp.commit(&state.zdr, session_key, prefix_plan.epoch, token_ids);
                        }
                        let _ = emitter.flush(writer, &req.id);
                        let total_s = started.elapsed().as_secs_f32();
                        let total_ms = (total_s * 1000.0) as f64;
                        let decode_ms = (total_ms - ttft_ms as f64).max(0.0);
                        let kv_hit_pct = if token_ids.is_empty() {
                            0.0
                        } else {
                            (cached_tokens as f64 / token_ids.len() as f64) * 100.0
                        };
                        let load_ms = f64::from_bits(state.load_ms.load(Ordering::Relaxed));
                        append_daemon_run_receipt(
                            state.zdr,
                            RunReceipt {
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
                                load_ms,
                                ttft_ms: ttft_ms as f64,
                                decode_ms,
                                decode_tps: RunReceipt::compute_decode_tps(
                                    output_tokens,
                                    total_s,
                                    ttft_ms,
                                ) as f64,
                                kv_hit_pct,
                                rss_mb: (ce.memory_bytes() / (1024 * 1024)) as u64,
                                peak_rss_mb: oktin_hw::peak_process_rss_mb(),
                                vram_mb: 0,
                                weights_mb: ce.weights_bytes() as f64 / (1024.0 * 1024.0),
                                kv_cache_mb: ce.kv_cache_bytes() as f64 / (1024.0 * 1024.0),
                                scratch_mb: ce.scratch_bytes() as f64 / (1024.0 * 1024.0),
                                stop_reason: if emitter.loop_stopped() {
                                    "loop_guard"
                                } else {
                                    "completed"
                                }
                                .to_string(),
                            },
                        );
                        if !ResidentPrefixBridge::is_enabled(&state.zdr) {
                            ce.clear_kv();
                        }
                        continuous_guard.mark_completed();
                        let _ = write_ndjson_line(
                            writer,
                            &format_guarded_done(
                                &req.id,
                                TokenUsage {
                                    prompt_tokens: token_ids.len() as u64,
                                    cached_tokens: cached_tokens as u64,
                                    output_tokens: output_tokens as u64,
                                    ttft_ms,
                                },
                                emitter.loop_stopped(),
                            ),
                        );
                    }
                    return;
                }

                let Ok(mut engine_guard) = state.engine.lock() else {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(&req.id, "engine_lock_error", "failed to acquire engine"),
                    );
                    state.unregister_request(&req.id);
                    return;
                };
                let mut ttft_ms: u64 = 0;
                let mut ttft_us: u64 = 0;
                let mut first = true;
                let mut cancelled = false;
                let layer_streaming = matches!(
                    state.profile.policy.madvise,
                    oktin_hw::MadviseHint::Sequential
                );

                // Match the connection scope used by the resident CPU and CUDA paths.
                let scope = engine_guard
                    .allow_prefix_cache()
                    .then(|| session_key.to_string());
                let stream_res = engine_guard.generate_stream_with_loader(
                    loader.as_ref(),
                    oktin_core::GenerateStreamParams {
                        tenant_id: scope.as_deref(),
                        model_id: &state.model_name,
                        prompt_tokens: token_ids,
                        max_new_tokens: effective_max_tokens,
                        eos_token_id: eos_id,
                        layer_streaming,
                    },
                    |tok_id| {
                        if cancel_flag.load(Ordering::SeqCst) {
                            cancelled = true;
                            return false;
                        }
                        if first {
                            ttft_us = crate::telemetry::elapsed_us(started);
                            ttft_ms = ttft_us / 1_000;
                            first = false;
                        }
                        emitter.emit_token(writer, &req.id, state.tokenizer.as_ref(), tok_id)
                    },
                );

                state.unregister_request(&req.id);

                if cancelled {
                    let _ = write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
                    return;
                }

                match stream_res {
                    Ok((cached_tokens, _new_prefill, output_tokens)) => {
                        let output_tokens = if emitter.loop_stopped() {
                            emitter.output_count()
                        } else {
                            output_tokens
                        };
                        state.inference.completed(
                            token_ids.len(),
                            cached_tokens,
                            output_tokens,
                            ttft_us,
                            crate::telemetry::elapsed_us(started),
                        );
                        let _ = emitter.flush(writer, &req.id);
                        continuous_guard.mark_completed();
                        let _ = write_ndjson_line(
                            writer,
                            &format_guarded_done(
                                &req.id,
                                TokenUsage {
                                    prompt_tokens: token_ids.len() as u64,
                                    cached_tokens: cached_tokens as u64,
                                    output_tokens: output_tokens as u64,
                                    ttft_ms,
                                },
                                emitter.loop_stopped(),
                            ),
                        );
                    }
                    Err(CoreError::PreFlightBudgetExceeded {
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
        Method::MemoryStats => {
            let load_ms = f64::from_bits(state.load_ms.load(Ordering::Relaxed));
            let peak_rss_mb = oktin_hw::peak_process_rss_mb();
            let mut weights_mb = 0.0f64;
            let mut kv_cache_mb = 0.0f64;
            let mut scratch_mb = 0.0f64;
            let mut vram_mb = 0u64;
            let mut memory_available = true;
            if let Some(service) = state.batching.get() {
                let [weights, kv, scratch, vram] = service.memory();
                weights_mb = weights as f64 / 1048576.;
                kv_cache_mb = kv as f64 / 1048576.;
                scratch_mb = scratch as f64 / 1048576.;
                vram_mb = (vram / 1048576) as u64;
            } else {
                // Metrics must not wait behind a model lock held for a whole request.
                #[cfg(feature = "cuda")]
                match state.cuda.engine.try_lock() {
                    Ok(cg) => {
                        if let Some(ref ce) = *cg {
                            weights_mb = ce.weights_bytes() as f64 / 1048576.;
                            kv_cache_mb = ce.kv_cache_bytes() as f64 / 1048576.;
                            scratch_mb = ce.scratch_bytes() as f64 / 1048576.;
                            vram_mb = (ce.total_vram_bytes() / 1048576) as u64;
                        }
                    }
                    Err(_) => memory_available = false,
                }
                if weights_mb == 0.0 {
                    match state.backend_engine.try_lock() {
                        Ok(bg) => {
                            if let Some(ref be) = *bg {
                                let stats = be.stats();
                                weights_mb = stats.weights_bytes as f64 / 1048576.;
                                kv_cache_mb = stats.active_kv_bytes as f64 / 1048576.;
                                vram_mb = stats.weights_bytes.saturating_add(stats.active_kv_bytes)
                                    / 1048576;
                            }
                        }
                        Err(_) => memory_available = false,
                    }
                }
                if weights_mb == 0.0 {
                    match state.cpu_q4_engine.try_lock() {
                        Ok(cq) => {
                            if let Some(ref ce) = *cq {
                                weights_mb = ce.weights_bytes() as f64 / 1048576.;
                                kv_cache_mb = ce.kv_cache_bytes() as f64 / 1048576.;
                                scratch_mb = ce.scratch_bytes() as f64 / 1048576.;
                            }
                        }
                        Err(_) => memory_available = false,
                    }
                }
            }
            let mut line = oktin_ipc::format_memory_stats(
                &req.id,
                load_ms,
                weights_mb,
                kv_cache_mb,
                scratch_mb,
                peak_rss_mb,
                vram_mb,
            );
            line.pop();
            if let Some(service) = state.batching.get() {
                line.push(',');
                line.push_str(&service.metrics());
            }
            line.push_str(&format!(
                ",\"memory_snapshot_available\":{memory_available}"
            ));
            if cfg!(feature = "inference-metrics") {
                line.push_str(",\"inference\":");
                line.push_str(&crate::telemetry::snapshot(state));
            }
            line.push('}');
            let _ = write_ndjson_line(writer, &line);
        }
        Method::Embed => {
            if let Ok(mut rp) = state.resident_prefix.lock() {
                rp.clear_active();
            }
            let input = req.prompt.as_deref().unwrap_or("");
            if input.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(&req.id, "missing_input", "prompt/input is required"),
                );
                return;
            }
            let opts = req.system.as_deref().unwrap_or("");
            let mut pooling = oktin_protocol::PoolingMode::Mean;
            let mut normalize = true;
            for part in opts.split(';') {
                if let Some((k, v)) = part.split_once('=') {
                    match k.trim() {
                        "pooling" => {
                            if let Some(p) = oktin_protocol::PoolingMode::parse(v) {
                                pooling = p;
                            }
                        }
                        "normalize" => {
                            normalize = !matches!(v.trim(), "0" | "false" | "no");
                        }
                        _ => {}
                    }
                }
            }
            let mut token_ids = if let Some(tok) = &state.tokenizer {
                tok.encode_with_special(input)
            } else {
                tokenize_words(input)
            };
            let prompt_tokens = token_ids.len();
            let zeroize = state.zdr.mode != ZdrMode::Standard;
            #[cfg(feature = "cuda")]
            if let Ok(mut eg) = state.cuda.engine.lock()
                && let Some(ref mut ce) = *eg
            {
                match ce.embed(&token_ids, pooling, normalize) {
                    Ok(mut vec) => {
                        let _ = write_ndjson_line(
                            writer,
                            &oktin_ipc::format_embedding(&req.id, &vec, prompt_tokens),
                        );
                        if zeroize {
                            oktin_protocol::zeroize_f32(&mut vec);
                        }
                    }
                    Err(err) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, "embed_cuda_error", &err.to_string()),
                        );
                    }
                }
                if zeroize {
                    oktin_protocol::zeroize_u32(&mut token_ids);
                }
                return;
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock()
                && let Some(ref mut ce) = *cq
            {
                let mut vec = ce.embed(&token_ids, pooling, normalize);
                let _ = write_ndjson_line(
                    writer,
                    &oktin_ipc::format_embedding(&req.id, &vec, prompt_tokens),
                );
                if zeroize {
                    oktin_protocol::zeroize_f32(&mut vec);
                    oktin_protocol::zeroize_u32(&mut token_ids);
                }
                return;
            }
            if let Ok(mut bg) = state.backend_engine.lock()
                && let Some(ref mut be) = *bg
            {
                match be.embed(&token_ids, pooling, normalize) {
                    Ok(mut vec) => {
                        let _ = write_ndjson_line(
                            writer,
                            &oktin_ipc::format_embedding(&req.id, &vec, prompt_tokens),
                        );
                        if zeroize {
                            oktin_protocol::zeroize_f32(&mut vec);
                        }
                    }
                    Err(err) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, &err.code, &err.message),
                        );
                    }
                }
                if zeroize {
                    oktin_protocol::zeroize_u32(&mut token_ids);
                }
                return;
            }
            if zeroize {
                oktin_protocol::zeroize_u32(&mut token_ids);
            }
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "embed_unavailable",
                    "Embeddings currently require a CPU or ComputeBackend engine; restart daemon with '--device cpu'.",
                ),
            );
        }
        Method::Rerank | Method::Score => {
            if let Ok(mut rp) = state.resident_prefix.lock() {
                rp.clear_active();
            }
            let query = req.system.as_deref().unwrap_or("");
            let docs_raw = req.prompt.as_deref().unwrap_or("");
            let docs = if docs_raw.trim_start().starts_with('{')
                || docs_raw.trim_start().starts_with('[')
            {
                oktin_ipc::extract_json_string_array(docs_raw, "documents")
            } else if docs_raw.is_empty() {
                Vec::new()
            } else {
                vec![docs_raw.to_string()]
            };
            if docs.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(&req.id, "missing_documents", "documents are required"),
                );
                return;
            }
            let zeroize = state.zdr.mode != ZdrMode::Standard;
            #[cfg(feature = "cuda")]
            if let Ok(mut eg) = state.cuda.engine.lock()
                && let Some(ref mut ce) = *eg
            {
                let mut total_toks = 0usize;
                let mut scored: Vec<(usize, f32)> = Vec::with_capacity(docs.len());
                if ce.has_score_head() {
                    for (idx, doc) in docs.iter().enumerate() {
                        let pair = format!("{query}\n\n{doc}");
                        let mut toks = if let Some(tok) = &state.tokenizer {
                            tok.encode_with_special(&pair)
                        } else {
                            tokenize_words(&pair)
                        };
                        total_toks += toks.len();
                        let s = match ce.classify_or_score(&toks) {
                            Ok(mut logits) => {
                                let score = logits
                                    .first()
                                    .copied()
                                    .map(oktin_backend::math::sigmoid_f32)
                                    .unwrap_or(0.0);
                                if zeroize {
                                    oktin_protocol::zeroize_f32(&mut logits);
                                }
                                score
                            }
                            Err(err) => {
                                if zeroize {
                                    oktin_protocol::zeroize_u32(&mut toks);
                                }
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, "rerank_cuda_error", &err.to_string()),
                                );
                                return;
                            }
                        };
                        if zeroize {
                            oktin_protocol::zeroize_u32(&mut toks);
                        }
                        scored.push((idx, s));
                    }
                } else {
                    let mut q_toks = if let Some(tok) = &state.tokenizer {
                        tok.encode_with_special(query)
                    } else {
                        tokenize_words(query)
                    };
                    total_toks += q_toks.len();
                    let mut q_emb = match ce.embed(&q_toks, oktin_protocol::PoolingMode::Mean, true)
                    {
                        Ok(v) => v,
                        Err(err) => {
                            if zeroize {
                                oktin_protocol::zeroize_u32(&mut q_toks);
                            }
                            let _ = write_ndjson_line(
                                writer,
                                &format_error(&req.id, "rerank_cuda_error", &err.to_string()),
                            );
                            return;
                        }
                    };
                    if zeroize {
                        oktin_protocol::zeroize_u32(&mut q_toks);
                    }
                    for (idx, doc) in docs.iter().enumerate() {
                        let mut d_toks = if let Some(tok) = &state.tokenizer {
                            tok.encode_with_special(doc)
                        } else {
                            tokenize_words(doc)
                        };
                        total_toks += d_toks.len();
                        let sim = match ce.embed(&d_toks, oktin_protocol::PoolingMode::Mean, true) {
                            Ok(mut d_emb) => {
                                let s = oktin_backend::math::cosine_similarity(&q_emb, &d_emb);
                                if zeroize {
                                    oktin_protocol::zeroize_f32(&mut d_emb);
                                }
                                s
                            }
                            Err(err) => {
                                if zeroize {
                                    oktin_protocol::zeroize_u32(&mut d_toks);
                                    oktin_protocol::zeroize_f32(&mut q_emb);
                                }
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, "rerank_cuda_error", &err.to_string()),
                                );
                                return;
                            }
                        };
                        if zeroize {
                            oktin_protocol::zeroize_u32(&mut d_toks);
                        }
                        scored.push((idx, sim));
                    }
                    if zeroize {
                        oktin_protocol::zeroize_f32(&mut q_emb);
                    }
                }
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let _ = write_ndjson_line(
                    writer,
                    &oktin_ipc::format_rerank_scores(&req.id, &scored, total_toks),
                );
                return;
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock()
                && let Some(ref mut ce) = *cq
            {
                let mut total_toks = 0usize;
                let mut scored: Vec<(usize, f32)> = Vec::with_capacity(docs.len());
                if ce.has_score_head() {
                    for (idx, doc) in docs.iter().enumerate() {
                        let pair = format!("{query}\n\n{doc}");
                        let mut toks = if let Some(tok) = &state.tokenizer {
                            tok.encode_with_special(&pair)
                        } else {
                            tokenize_words(&pair)
                        };
                        total_toks += toks.len();
                        let s = match ce.classify_or_score(&toks) {
                            Ok(mut logits) => {
                                let score = logits
                                    .first()
                                    .copied()
                                    .map(oktin_backend::math::sigmoid_f32)
                                    .unwrap_or(0.0);
                                if zeroize {
                                    oktin_protocol::zeroize_f32(&mut logits);
                                }
                                score
                            }
                            Err(err) => {
                                if zeroize {
                                    oktin_protocol::zeroize_u32(&mut toks);
                                }
                                let _ = write_ndjson_line(
                                    writer,
                                    &format_error(&req.id, "rerank_cpu_error", &err.to_string()),
                                );
                                return;
                            }
                        };
                        if zeroize {
                            oktin_protocol::zeroize_u32(&mut toks);
                        }
                        scored.push((idx, s));
                    }
                } else {
                    // Fallback: cosine similarity between query and document embeddings.
                    let mut q_toks = if let Some(tok) = &state.tokenizer {
                        tok.encode_with_special(query)
                    } else {
                        tokenize_words(query)
                    };
                    total_toks += q_toks.len();
                    let mut q_emb = ce.embed(&q_toks, oktin_protocol::PoolingMode::Mean, true);
                    if zeroize {
                        oktin_protocol::zeroize_u32(&mut q_toks);
                    }
                    for (idx, doc) in docs.iter().enumerate() {
                        let mut d_toks = if let Some(tok) = &state.tokenizer {
                            tok.encode_with_special(doc)
                        } else {
                            tokenize_words(doc)
                        };
                        total_toks += d_toks.len();
                        let mut d_emb = ce.embed(&d_toks, oktin_protocol::PoolingMode::Mean, true);
                        let sim = oktin_backend::math::cosine_similarity(&q_emb, &d_emb);
                        if zeroize {
                            oktin_protocol::zeroize_u32(&mut d_toks);
                            oktin_protocol::zeroize_f32(&mut d_emb);
                        }
                        scored.push((idx, sim));
                    }
                    if zeroize {
                        oktin_protocol::zeroize_f32(&mut q_emb);
                    }
                }
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let _ = write_ndjson_line(
                    writer,
                    &oktin_ipc::format_rerank_scores(&req.id, &scored, total_toks),
                );
                return;
            }
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "rerank_unavailable",
                    "No loaded CPU or CUDA engine is available for reranking.",
                ),
            );
        }
        Method::Classify => {
            if let Ok(mut rp) = state.resident_prefix.lock() {
                rp.clear_active();
            }
            let input = req.prompt.as_deref().unwrap_or("");
            if input.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(&req.id, "missing_input", "prompt/input is required"),
                );
                return;
            }
            let mut token_ids = if let Some(tok) = &state.tokenizer {
                tok.encode_with_special(input)
            } else {
                tokenize_words(input)
            };
            let zeroize = state.zdr.mode != ZdrMode::Standard;
            #[cfg(feature = "cuda")]
            if let Ok(mut eg) = state.cuda.engine.lock()
                && let Some(ref mut ce) = *eg
            {
                if !ce.has_score_head() {
                    if zeroize {
                        oktin_protocol::zeroize_u32(&mut token_ids);
                    }
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(
                            &req.id,
                            "classify_unsupported",
                            "model has no score.weight or classifier.weight head",
                        ),
                    );
                    return;
                }
                match ce.classify_or_score(&token_ids) {
                    Ok(mut logits) => {
                        if logits.len() > 1 {
                            oktin_backend::math::softmax_inplace(&mut logits);
                        }
                        let scores: Vec<(String, usize, f32)> = logits
                            .iter()
                            .enumerate()
                            .map(|(i, &s)| (format!("LABEL_{i}"), i, s))
                            .collect();
                        let _ = write_ndjson_line(
                            writer,
                            &oktin_ipc::format_classification(&req.id, &scores, token_ids.len()),
                        );
                        if zeroize {
                            oktin_protocol::zeroize_f32(&mut logits);
                        }
                    }
                    Err(e) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, "classify_cuda_error", &e.to_string()),
                        );
                    }
                }
                if zeroize {
                    oktin_protocol::zeroize_u32(&mut token_ids);
                }
                return;
            }
            if let Ok(mut cq) = state.cpu_q4_engine.lock()
                && let Some(ref mut ce) = *cq
            {
                match ce.classify_or_score(&token_ids) {
                    Ok(mut logits) => {
                        if logits.len() > 1 {
                            oktin_backend::math::softmax_inplace(&mut logits);
                        }
                        let scores: Vec<(String, usize, f32)> = logits
                            .iter()
                            .enumerate()
                            .map(|(i, &s)| (format!("LABEL_{i}"), i, s))
                            .collect();
                        let _ = write_ndjson_line(
                            writer,
                            &oktin_ipc::format_classification(&req.id, &scores, token_ids.len()),
                        );
                        if zeroize {
                            oktin_protocol::zeroize_f32(&mut logits);
                        }
                    }
                    Err(e) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, "classify_unsupported", &e),
                        );
                    }
                }
                if zeroize {
                    oktin_protocol::zeroize_u32(&mut token_ids);
                }
                return;
            }
            if zeroize {
                oktin_protocol::zeroize_u32(&mut token_ids);
            }
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "classify_unavailable",
                    "Classification requires a loaded CPU or CUDA engine with score.weight/classifier.weight.",
                ),
            );
        }
        Method::Transcribe => {
            #[cfg(not(feature = "audio"))]
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "feature_disabled",
                    "audio transcription requires compiling with '--features audio'",
                ),
            );
            #[cfg(feature = "audio")]
            {
                let Some(ref loader) = state.model else {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(
                            &req.id,
                            "audio_model_required",
                            "load a Whisper or audio-language model to transcribe audio",
                        ),
                    );
                    return;
                };
                if !oktin_core::audio::WhisperModel::is_whisper_loader(loader.as_ref()) {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(
                            &req.id,
                            "audio_model_required",
                            "loaded model does not expose Whisper encoder/decoder tensors",
                        ),
                    );
                    return;
                }
                let input = req.prompt.as_deref().unwrap_or("");
                if input.is_empty() {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(&req.id, "missing_audio", "base64 WAV audio is required"),
                    );
                    return;
                }
                let mut wav_bytes = match decode_base64_simple(input) {
                    Ok(b) => b,
                    Err(e) => {
                        let _ =
                            write_ndjson_line(writer, &format_error(&req.id, "invalid_audio", &e));
                        return;
                    }
                };
                let zeroize = state.zdr.mode != ZdrMode::Standard;
                let res = oktin_core::audio::WhisperModel::from_loader(loader.as_ref())
                    .and_then(|wm| wm.transcribe_wav(&wav_bytes, 64, zeroize));
                if zeroize {
                    oktin_protocol::zeroize_bytes(&mut wav_bytes);
                }
                match res {
                    Ok(mut toks) => {
                        let text = if let Some(ref tok) = state.tokenizer {
                            tok.decode(&toks)
                        } else {
                            toks.iter()
                                .map(|t| t.to_string())
                                .collect::<Vec<_>>()
                                .join(" ")
                        };
                        if zeroize {
                            oktin_protocol::zeroize_u32(&mut toks);
                        }
                        let line = oktin_ipc::format_transcription(&req.id, &text, None);
                        let _ = write_ndjson_line(writer, &line);
                    }
                    Err(e) => {
                        let _ = write_ndjson_line(
                            writer,
                            &format_error(&req.id, "transcribe_failed", &e),
                        );
                    }
                }
            }
        }
        Method::Tokenize => {
            let input = req.prompt.as_deref().unwrap_or("");
            let mut toks = if let Some(ref tok) = state.tokenizer {
                tok.encode_with_special(input)
            } else {
                tokenize_words(input)
            };
            let line = oktin_ipc::format_tokens(&req.id, &toks);
            if state.zdr.mode != ZdrMode::Standard {
                oktin_protocol::zeroize_u32(&mut toks);
            }
            let _ = write_ndjson_line(writer, &line);
        }
        Method::Detokenize => {
            let input = req.prompt.as_deref().unwrap_or("");
            let mut toks: Vec<u32> = input
                .split([',', ' ', '\n', '\t'])
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect();
            let Some(ref tok) = state.tokenizer else {
                if state.zdr.mode != ZdrMode::Standard {
                    oktin_protocol::zeroize_u32(&mut toks);
                }
                let _ = write_ndjson_line(
                    writer,
                    &format_error(
                        &req.id,
                        "tokenizer_unavailable",
                        "no tokenizer is loaded for detokenize",
                    ),
                );
                return;
            };
            let text = tok.decode(&toks);
            let line = oktin_ipc::format_detokenize(&req.id, &text);
            if state.zdr.mode != ZdrMode::Standard {
                oktin_protocol::zeroize_u32(&mut toks);
            }
            let _ = write_ndjson_line(writer, &line);
        }
        Method::ProfileSet => {
            let name = req.model.as_deref().unwrap_or("").trim();
            let spec = req.prompt.as_deref().unwrap_or("");
            if name.is_empty() {
                let _ = write_ndjson_line(
                    writer,
                    &format_error(
                        &req.id,
                        "missing_profile_name",
                        "model field (profile name) is required",
                    ),
                );
                return;
            }
            let result = match state.profiles.lock() {
                Ok(mut reg) => reg.register_spec(name, spec),
                Err(_) => {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(
                            &req.id,
                            "profile_lock_error",
                            "failed to acquire profile registry",
                        ),
                    );
                    return;
                }
            };
            match result {
                Ok(()) => {
                    let line = format!(
                        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"profile_set\",\"name\":\"{}\"}}",
                        oktin_ipc::escape_json(&req.id),
                        oktin_ipc::escape_json(name),
                    );
                    let _ = write_ndjson_line(writer, &line);
                }
                Err(err) => {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(&req.id, "profile_set_failed", &err.to_string()),
                    );
                }
            }
        }
        Method::ProfileList => {
            let line = match state.profiles.lock() {
                Ok(reg) => {
                    let items: Vec<String> = reg
                        .list_profiles()
                        .into_iter()
                        .map(|p| {
                            let ttl = p
                                .ttl
                                .map(|d| d.as_secs().to_string())
                                .unwrap_or_else(|| "null".to_string());
                            let max_tokens = p
                                .overrides
                                .max_tokens
                                .map(|v| v.to_string())
                                .unwrap_or_else(|| "null".to_string());
                            let temperature = p
                                .overrides
                                .temperature
                                .filter(|v| v.is_finite())
                                .map(|v| format!("{v}"))
                                .unwrap_or_else(|| "null".to_string());
                            let top_p = p
                                .overrides
                                .top_p
                                .filter(|v| v.is_finite())
                                .map(|v| format!("{v}"))
                                .unwrap_or_else(|| "null".to_string());
                            let system_hint = p
                                .overrides
                                .system_hint
                                .as_deref()
                                .map(|s| format!("\"{}\"", oktin_ipc::escape_json(s)))
                                .unwrap_or_else(|| "null".to_string());
                            format!(
                                "{{\"name\":\"{}\",\"target_model\":\"{}\",\"pinned\":{},\"ttl_secs\":{ttl},\"max_tokens\":{max_tokens},\"temperature\":{temperature},\"top_p\":{top_p},\"system_hint\":{system_hint}}}",
                                oktin_ipc::escape_json(&p.name),
                                oktin_ipc::escape_json(&p.target_model),
                                p.pinned,
                            )
                        })
                        .collect();
                    format!(
                        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"profiles\",\"profiles\":[{}]}}",
                        oktin_ipc::escape_json(&req.id),
                        items.join(","),
                    )
                }
                Err(_) => format_error(
                    &req.id,
                    "profile_lock_error",
                    "failed to acquire profile registry",
                ),
            };
            let _ = write_ndjson_line(writer, &line);
        }
        Method::Point => {
            let _ = write_ndjson_line(
                writer,
                &format_error(
                    &req.id,
                    "unsupported_task",
                    "point requires a vision worker",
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

fn apply_profile_overrides(
    mut cfg: oktin_core::cpu_engine::SamplingConfig,
    overrides: &profiles::ProfileOverrides,
) -> oktin_core::cpu_engine::SamplingConfig {
    if let Some(m) = overrides.max_tokens {
        cfg.max_tokens = m;
    }
    if let Some(t) = overrides.temperature {
        cfg.temperature = t.clamp(0.0, 2.0);
    }
    if let Some(p) = overrides.top_p {
        cfg.top_p = p.clamp(0.01, 1.0);
    }
    cfg
}

fn parse_sampling_spec(spec: &str) -> (oktin_core::cpu_engine::SamplingConfig, Option<bool>) {
    parse_sampling_spec_with_base(spec, oktin_core::cpu_engine::SamplingConfig::default())
}

fn parse_sampling_spec_with_base(
    spec: &str,
    mut cfg: oktin_core::cpu_engine::SamplingConfig,
) -> (oktin_core::cpu_engine::SamplingConfig, Option<bool>) {
    let mut req_json_mode: Option<bool> = None;
    for pair in spec.split(';') {
        if let Some((k, v)) = pair.split_once('=') {
            match k.trim() {
                "temperature" => {
                    if let Ok(f) = v.trim().parse::<f32>()
                        && f.is_finite()
                    {
                        cfg.temperature = f.clamp(0.0, 2.0);
                    }
                }
                "top_p" => {
                    if let Ok(f) = v.trim().parse::<f32>()
                        && f.is_finite()
                    {
                        cfg.top_p = f.clamp(0.01, 1.0);
                    }
                }
                "top_k" => {
                    if let Ok(n) = v.trim().parse::<usize>() {
                        cfg.top_k = n;
                    }
                }
                "repeat_penalty" => {
                    if let Ok(f) = v.trim().parse::<f32>()
                        && f.is_finite()
                    {
                        cfg.repeat_penalty = f.clamp(1.0, 2.0);
                    }
                }
                "seed" => {
                    if let Ok(s) = v.trim().parse::<u64>() {
                        cfg.seed = s;
                    }
                }
                "max_tokens" | "num_predict" => {
                    cfg.max_tokens = v.trim().parse().unwrap_or(0);
                }
                "json_mode" => {
                    req_json_mode = Some(matches!(v.trim(), "1" | "true"));
                }
                _ => {}
            }
        }
    }
    (cfg, req_json_mode)
}

fn apply_sampling_to_engines(state: &DaemonState, cfg: oktin_core::cpu_engine::SamplingConfig) {
    if let Ok(mut cq) = state.cpu_q4_engine.lock()
        && let Some(ref mut ce) = *cq
    {
        ce.set_sampling(cfg);
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(mut cg) = state.cuda.engine.lock()
            && let Some(ref mut ce) = *cg
        {
            ce.set_sampling(cfg);
        }
        if let Ok(mut dg) = state.cuda.draft_engine.lock()
            && let Some(ref mut de) = *dg
        {
            de.set_sampling(cfg);
        }
    }
}

#[cfg(feature = "audio")]
fn decode_base64_simple(input: &str) -> Result<Vec<u8>, String> {
    oktin_core::vision::decode_base64(input)
}
