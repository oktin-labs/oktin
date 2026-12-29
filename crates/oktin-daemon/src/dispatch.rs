use super::*;

pub(crate) fn dispatch_request(req: Request, state: &DaemonState, writer: &Arc<Mutex<IpcStream>>) {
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
            let mut reclaimed_bytes = 0usize;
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
            if let Some(tid) = req.target_id.as_deref().filter(|s| !s.is_empty())
                && let Some(spec) = req.prompt.as_deref()
            {
                if let Ok(mut map) = state.pending_session_configs.lock() {
                    if map.len() >= 256
                        && let Some(evict_key) = map.keys().next().cloned()
                    {
                        map.remove(&evict_key);
                    }
                    map.insert(tid.to_string(), spec.to_string());
                }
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
            // Resolve alias/profile overrides without holding the mutex during inference.
            let profile_key = req.model.as_deref().unwrap_or(&state.model_name);
            let profile_overrides = state
                .profiles
                .lock()
                .ok()
                .map(|mut reg| reg.resolve(profile_key).overrides)
                .unwrap_or_default();
            let per_req_spec = state
                .pending_session_configs
                .lock()
                .ok()
                .and_then(|mut m| m.remove(&req.id));
            let profile_base_cfg = apply_profile_overrides(
                oktin_core::cpu_engine::SamplingConfig::default(),
                &profile_overrides,
            );
            let (effective_cfg, req_json_mode) = if let Some(spec) = per_req_spec {
                parse_sampling_spec_with_base(&spec, profile_base_cfg)
            } else {
                (profile_base_cfg, None)
            };
            let effective_max_tokens = effective_cfg.max_tokens.clamp(1, 2048);
            // Acquire a scheduler slot (blocks on Condvar until admitted; RAII release on exit/cancel/panic).
            let _slot_guard = match state.batch_scheduler.acquire_slot(BatchTicket {
                request_id: req.id.clone(),
                tenant_id: "local".to_string(),
                prompt_tokens: prompt.len().div_ceil(4),
                max_new_tokens: effective_max_tokens,
            }) {
                Ok(g) => g,
                Err(reason) => {
                    state.unregister_request(&req.id);
                    let _ = write_ndjson_line(writer, &format_error(&req.id, "busy", reason));
                    return;
                }
            };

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
                    let formatted = if tok.has_special_tokens("<|im_start|>", "<|im_end|>") {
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
                    tok.encode_with_special(&formatted)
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

            if let Some(loader) = &state.model {
                apply_sampling_to_engines(state, effective_cfg);
                let global_json_mode = state.json_mode.swap(false, Ordering::SeqCst);
                let use_json_mode = req_json_mode.unwrap_or(global_json_mode);
                #[cfg_attr(not(feature = "cuda"), allow(unused_mut, unused_variables))]
                let mut json_constraint =
                    use_json_mode.then(oktin_core::grammar::JsonConstraint::object);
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
                    .or_else(|| loader.metadata().eos_token_id);

                #[cfg(feature = "cuda")]
                {
                    let avail_ram_mb = oktin_hw::available_ram_mb();
                    if let Ok(mut cg) = state.cuda.engine.lock()
                        && let Some(ref mut ce) = *cg
                    {
                        if !state.zdr.allow_prefix_cache {
                            ce.clear_kv();
                        }
                        if avail_ram_mb < 512 {
                            let freed = ce.trim_memory();
                            oktin_log!(
                                LogLevel::Warn,
                                "oktin-daemon",
                                "pressure_auto_trim",
                                "low host RAM ({avail_ram_mb} MB available); auto-trimmed {:.1} MiB KV/scratch",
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
                            state.cuda.draft_engine.lock().ok()
                        } else {
                            None
                        };
                        if !state.zdr.allow_prefix_cache
                            && let Some(ref mut draft) =
                                draft_guard.as_mut().and_then(|g| g.as_mut())
                        {
                            draft.clear_kv();
                        }
                        let gpu_res =
                            if let Some(draft) = draft_guard.as_mut().and_then(|g| g.as_mut()) {
                                let draft_k = state.cuda.speculative_k.load(Ordering::SeqCst);
                                ce.generate_speculative_stream(
                                draft,
                                token_ids,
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
                            let _ = write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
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
                                        stop_reason: "completed".to_string(),
                                    },
                                );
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

                if let Ok(mut bg) = state.backend_engine.lock()
                    && let Some(ref mut be) = *bg
                {
                    let mut output_tokens: usize = 0;
                    let mut cancelled = false;
                    // Reset backend KV state per request for ZDR isolation and clean seq_pos.
                    be.trim();
                    match be.prefill(token_ids) {
                        Ok(mut logits) => {
                            let ttft_ms = started.elapsed().as_millis() as u64;
                            let max_new = effective_max_tokens;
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
                                let _ =
                                    write_ndjson_line(writer, &format_cancelled(&req.id, &req.id));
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

                if let Ok(mut cq) = state.cpu_q4_engine.lock()
                    && let Some(ref mut ce) = *cq
                {
                    if !state.zdr.allow_prefix_cache {
                        ce.clear_kv();
                    }
                    ce.set_governor_hints(
                        state.live_prefill_chunk.load(Ordering::Relaxed),
                        state.live_yield_ms.load(Ordering::Relaxed),
                    );
                    let mut ttft_ms: u64 = 0;
                    let mut first = true;
                    let mut cancelled = false;
                    let max_new = ce.sampling.max_tokens.clamp(1, 2048);
                    #[cfg(feature = "vision")]
                    let vis_prefix: Option<(Vec<f32>, Vec<u32>)> = if let Some(raw) =
                        req.prompt.as_deref()
                        && let Some(start) = raw.find("[image:data:image/")
                        && let Some(end_rel) = raw[start..].find(']')
                        && let Some(loader) = state.model.as_ref()
                        && oktin_core::vision::VisionProjector::is_vision_loader(loader.as_ref())
                    {
                        let uri = &raw[start + 7..start + end_rel];
                        let zeroize = state.zdr.mode != ZdrMode::Standard;
                        let vp = match oktin_core::vision::VisionProjector::from_loader(
                            loader.as_ref(),
                            ce.cfg.hidden,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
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
                    #[cfg(feature = "vision")]
                    let (cached_tokens, _new_prefill, output_tokens) =
                        if let Some((mut vis_embeds, mut clean_toks)) = vis_prefix {
                            let res = ce.generate_stream_with_prefix(
                                &vis_embeds,
                                &clean_toks,
                                max_new,
                                eos_id,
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
                            );
                            if state.zdr.mode != ZdrMode::Standard {
                                oktin_protocol::zeroize_f32(&mut vis_embeds);
                                oktin_protocol::zeroize_u32(&mut clean_toks);
                            }
                            res
                        } else {
                            ce.generate_stream(token_ids, max_new, eos_id, |tok_id| {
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
                            })
                        };
                    #[cfg(not(feature = "vision"))]
                    let (cached_tokens, _new_prefill, output_tokens) =
                        ce.generate_stream(token_ids, max_new, eos_id, |tok_id| {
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
                                stop_reason: "completed".to_string(),
                            },
                        );
                        if !state.zdr.allow_prefix_cache {
                            ce.clear_kv();
                        }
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

                let Ok(mut engine_guard) = state.engine.lock() else {
                    let _ = write_ndjson_line(
                        writer,
                        &format_error(&req.id, "engine_lock_error", "failed to acquire engine"),
                    );
                    state.unregister_request(&req.id);
                    return;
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
                    oktin_core::GenerateStreamParams {
                        tenant_id: None,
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
            #[cfg(feature = "cuda")]
            if let Ok(cg) = state.cuda.engine.lock()
                && let Some(ref ce) = *cg
            {
                weights_mb = ce.weights_bytes() as f64 / (1024.0 * 1024.0);
                kv_cache_mb = ce.kv_cache_bytes() as f64 / (1024.0 * 1024.0);
                scratch_mb = ce.scratch_bytes() as f64 / (1024.0 * 1024.0);
                vram_mb = (ce.total_vram_bytes() / (1024 * 1024)) as u64;
            }
            if weights_mb == 0.0
                && let Ok(bg) = state.backend_engine.lock()
                && let Some(ref be) = *bg
            {
                let st = be.stats();
                weights_mb = st.weights_bytes as f64 / (1024.0 * 1024.0);
                kv_cache_mb = st.active_kv_bytes as f64 / (1024.0 * 1024.0);
                vram_mb = (st.weights_bytes.saturating_add(st.active_kv_bytes)) / (1024 * 1024);
            }
            if weights_mb == 0.0
                && let Ok(cq) = state.cpu_q4_engine.lock()
                && let Some(ref ce) = *cq
            {
                weights_mb = ce.weights_bytes() as f64 / (1024.0 * 1024.0);
                kv_cache_mb = ce.kv_cache_bytes() as f64 / (1024.0 * 1024.0);
                scratch_mb = ce.scratch_bytes() as f64 / (1024.0 * 1024.0);
            }
            let _ = write_ndjson_line(
                writer,
                &oktin_ipc::format_memory_stats(
                    &req.id,
                    load_ms,
                    weights_mb,
                    kv_cache_mb,
                    scratch_mb,
                    peak_rss_mb,
                    vram_mb,
                ),
            );
        }
        Method::Embed => {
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
        cfg.max_tokens = m.clamp(1, 2048);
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
