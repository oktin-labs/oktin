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
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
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
            // Acquire a scheduler slot (blocks on Condvar until admitted; RAII release on exit/cancel/panic).
            let _slot_guard = match state.batch_scheduler.acquire_slot(BatchTicket {
                request_id: req.id.clone(),
                tenant_id: "local".to_string(),
                prompt_tokens: prompt.len().div_ceil(4),
                max_new_tokens: 512,
            }) {
                Ok(g) => g,
                Err(reason) => {
                    state.unregister_request(&req.id);
                    let _ = write_ndjson_line(writer, &format_error(&req.id, "busy", reason));
                    return;
                }
            };

            let token_ids = if let Some(tok) = &state.tokenizer {
                let rs = state.arch_desc.chat_role_start;
                let sys = req.system.as_deref().filter(|s| !s.is_empty());
                if (!rs.is_empty() && prompt.contains(rs)) || prompt.contains("<|im_start|>") {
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
                    } else if let Some(s) = sys {
                        format!("{s}\n\n{prompt}")
                    } else {
                        prompt.to_string()
                    };
                    tok.encode_with_special(&formatted)
                }
            } else if let Some(s) = req.system.as_deref().filter(|s| !s.is_empty()) {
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
                    match be.prefill(token_ids) {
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
                        max_new_tokens: 512,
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
            #[cfg(feature = "cuda")]
            let mut vram_mb = 0u64;
            #[cfg(not(feature = "cuda"))]
            let vram_mb = 0u64;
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
