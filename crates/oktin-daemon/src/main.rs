use oktin_cuda::{CudaDeviceInfo, DeviceMode, VramBudget};
use oktin_daemon::{
    DaemonState, discover_installed_models, load_optional_model_auto, resolve_model_file,
    serve_server,
};
use oktin_hw::HardwareProfile;
use oktin_ipc::{
    IpcClient, IpcServer, Method, Request, default_socket_path, extract_json_f64,
    extract_json_string,
};
use oktin_loader::open_model_auto;
use oktin_protocol::{LogLevel, SpeculativeMode, clean_debug_tags, oktin_log};
use std::env;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

mod cli;
#[cfg(oktin_blackwell)]
mod qwen4;
use cli::bench::cmd_bench;
use cli::cache::cmd_cache;
use cli::help::{print_command_help, print_usage};
use cli::launch::cmd_launch;
use cli::ops::{cmd_health, cmd_metrics, cmd_monitor, cmd_runs, cmd_schema};
use cli::parity::cmd_parity;
use cli::parse_flag_value;
use cli::speculative::Speculation;
use cli::zdr::cmd_zdr;

use cli::doctor::{cmd_doctor, cmd_profile, parse_zdr_policy};
use cli::models::{
    cmd_calibrate, cmd_eval_kl, cmd_inspect, cmd_list, cmd_ps, cmd_pull, cmd_rm, cmd_show,
    cmd_stop, cmd_trim, cmd_tune, is_safe_hf_repo, stop_daemon_at_socket,
};

fn detect_active_gpu_banner() -> (bool, String, u64) {
    #[cfg(feature = "cuda")]
    {
        let gpu = CudaDeviceInfo::detect();
        if gpu.available {
            return (true, gpu.name, gpu.free_vram_mb);
        }
    }
    #[cfg(feature = "rocm")]
    if let Ok(info) = oktin_rocm::device_info() {
        let free_mb = (info.free_vram_bytes / (1024 * 1024)) as u64;
        return (true, info.name, free_mb);
    }
    (false, "None".to_string(), 0)
}

fn invalid_batch_config<T>(message: String) -> T {
    oktin_log!(
        LogLevel::Error,
        "oktin-daemon",
        "invalid_batch_config",
        "{message}"
    );
    process::exit(1)
}

fn cmd_up(args: &[String]) {
    let zdr = parse_zdr_policy(args);
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    if args.iter().any(|a| a == "--verify-cache") {
        // SAFETY: called during single-threaded CLI startup before spawning daemon threads.
        unsafe { std::env::set_var("OKTIN_VERIFY_CACHE", "1") };
    }
    let model_path = parse_flag_value(args, "--model").map(PathBuf::from);
    #[cfg(oktin_blackwell)]
    if let Some(path) = model_path
        .as_deref()
        .filter(|p| oktin_loader::qwen4::matches(p))
    {
        if let Err(e) = qwen4::serve(args, path, &socket_path, zdr) {
            eprintln!("Qwen4: {e}");
            process::exit(1);
        }
        return;
    }
    #[cfg_attr(
        not(any(feature = "cuda", feature = "rocm")),
        allow(unused_assignments)
    )]
    #[cfg_attr(all(feature = "rocm", not(feature = "cuda")), allow(unused_mut))]
    let mut device_mode = match parse_flag_value(args, "--device") {
        Some(raw) => match oktin_daemon::normalize_device_label(&raw) {
            Some(_) => DeviceMode::parse(&raw),
            None => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "invalid_device",
                    "Unsupported --device value {raw:?}. Valid options: auto, cpu, gpu, cuda, hybrid."
                );
                process::exit(1);
            }
        },
        None => {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            {
                DeviceMode::parse("auto")
            }
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            {
                DeviceMode::Cpu
            }
        }
    };
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    {
        device_mode = DeviceMode::Cpu;
    }
    let quant_mode = parse_flag_value(args, "--quant").unwrap_or_else(|| "bf16".to_string());
    let Some(mut quant_policy) = oktin_core::cpu_engine::CpuQuantPolicy::parse(&quant_mode) else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "invalid_quant",
            "Unsupported --quant value '{quant_mode}'. Valid options: bf16, auto, q8, q6, q5, q4, q4_i64, q3, q2."
        );
        process::exit(1);
    };
    #[cfg(feature = "cuda")]
    let use_q4 = !matches!(quant_policy, oktin_core::cpu_engine::CpuQuantPolicy::Bf16);
    #[cfg(feature = "cuda")]
    if device_mode != DeviceMode::Cpu {
        match quant_policy {
            oktin_core::cpu_engine::CpuQuantPolicy::Fixed(t)
                if t != oktin_quant::quant_ladder::QuantTier::Q4G64 =>
            {
                oktin_log!(
                    LogLevel::Info,
                    "oktin-daemon",
                    "cuda_quant_note",
                    "CUDA backend executes Q4_G64/BF16 natively; requested {} will use Q4_G64 on GPU. Pass --device cpu for full Q2_I64–Q8_G64 ladder execution.",
                    t.as_str()
                );
            }
            oktin_core::cpu_engine::CpuQuantPolicy::Auto(_) => {
                oktin_log!(
                    LogLevel::Info,
                    "oktin-daemon",
                    "cuda_auto_quant_note",
                    "CUDA backend executes Q4_G64/BF16 natively; '--quant auto' mixed-precision protection applies on CPU only (--device cpu)."
                );
            }
            _ => {}
        }
    }
    let ssd = if cfg!(feature = "kv-ssd") {
        cli::ssd::Options::parse(args, zdr).unwrap_or_else(invalid_batch_config)
    } else {
        if args.iter().any(|arg| {
            matches!(
                arg.split('=').next(),
                Some(
                    "--kv-cache-ram-mib"
                        | "--kv-cache-ssd"
                        | "--kv-cache-ssd-mib"
                        | "--kv-cache-scope"
                )
            )
        }) {
            invalid_batch_config::<()>(
                "SSD snapshots require a build with --features kv-ssd".into(),
            );
        }
        None
    };
    let batch_options = oktin_daemon::batching::BatchOptions::parse(
        args,
        std::env::var("OKTIN_MAX_CONCURRENT").ok().as_deref(),
    )
    .unwrap_or_else(invalid_batch_config);
    let explicit_ctx = batch_options.context;
    let governor_mode = parse_flag_value(args, "--mode")
        .as_deref()
        .and_then(oktin_hw::governor::GovernorMode::parse)
        .unwrap_or(oktin_hw::governor::GovernorMode::Auto);
    #[cfg(feature = "cuda")]
    let use_q4_cache = !args.iter().any(|a| a == "--no-cache");
    let shed_noise = args.iter().any(|a| a == "--shed-noise")
        || env::var("OKTIN_SHED_NOISE").ok().as_deref() == Some("1");
    let serve_value_flags = [
        "--socket",
        "--model",
        "--device",
        "--quant",
        "--kv-quant",
        "--kv-mode",
        "--gpu-layers",
        "--parallel",
        "--mode",
        "--memory-guard",
        "--draft-model",
        "--ctx",
        "--speculative",
        "--speculative-k",
        "--zdr-mode",
        "--devices",
        "--gpu-split",
        "--kv-cache-ssd",
        "--kv-cache-ssd-mib",
        "--kv-cache-ram-mib",
        "--kv-cache-scope",
    ];
    let speculation = Speculation::from_args(args, &serve_value_flags);
    if speculation.mode == Some(SpeculativeMode::Draft) && device_mode == DeviceMode::Cpu {
        eprintln!("--speculative draft requires CUDA execution");
        process::exit(1);
    }
    let speculative_k = speculation.lookahead.unwrap_or(4).clamp(1, 8);
    let mut loaded_max_seq: Option<usize> = None;
    let explicit_kv_quant_str = parse_flag_value(args, "--kv-mode")
        .or_else(|| std::env::var("OKTIN_KV_MODE").ok())
        .or_else(|| parse_flag_value(args, "--kv-quant"))
        .or_else(|| std::env::var("OKTIN_KV_QUANT").ok());
    let turbo_mode = explicit_kv_quant_str
        .as_deref()
        .and_then(oktin_core::kv_turbo::TurboQuantMode::parse);
    let use_turbo_kv = turbo_mode.is_some();
    #[cfg(feature = "cuda")]
    let explicit_kv_quant = explicit_kv_quant_str.clone();
    #[cfg(feature = "cuda")]
    let mut kv_quant = explicit_kv_quant
        .as_deref()
        .and_then(oktin_protocol::KvMode::parse)
        .unwrap_or(oktin_protocol::KvMode::Bf16);
    #[cfg(feature = "cuda")]
    let mut gpu_layer_override =
        parse_flag_value(args, "--gpu-layers").and_then(|s| s.parse::<usize>().ok());

    if let Some(ref d) = parse_flag_value(args, "--device") {
        match d.to_ascii_lowercase().as_str() {
            "vulkan" => {
                println!(
                    "Backend Probe      : Vulkan (compiled={})",
                    oktin_vulkan::is_compiled()
                );
                #[cfg(feature = "vulkan")]
                match oktin_vulkan::VulkanComputeDevice::new() {
                    Ok(vdev) => println!(
                        "Vulkan Device      : {} (queue_family={})",
                        vdev.device_name,
                        vdev.queue_family_index()
                    ),
                    Err(e) => oktin_log!(
                        LogLevel::Warn,
                        "oktin-daemon",
                        "vulkan_probe_failed",
                        "Vulkan probe failed: {e}"
                    ),
                }
            }
            "rocm" => {
                println!(
                    "Backend Probe      : {}",
                    oktin_rocm::backend_status_report()
                );
            }
            "metal" => {
                println!(
                    "Backend Probe      : {}",
                    oktin_metal::backend_status_report()
                );
            }
            _ => {}
        }
    }
    let mut profile = HardwareProfile::detect();
    if let Some(ref mg_raw) = parse_flag_value(args, "--memory-guard") {
        if let Some((tier, cap_mb)) = oktin_hw::governor::parse_memory_guard(mg_raw) {
            let guarded_mb = oktin_hw::governor::apply_memory_guard(
                profile.memory.total_mb,
                profile.memory.available_mb,
                tier,
                cap_mb,
            );
            profile.budget.hot_ram_budget_mb = guarded_mb;
            println!(
                "Memory Guard       : {} (cap={:?} MB -> hot RAM budget {} MB)",
                tier.as_str(),
                cap_mb,
                guarded_mb
            );
        } else {
            oktin_log!(
                LogLevel::Warn,
                "oktin-daemon",
                "invalid_memory_guard",
                "Ignoring invalid --memory-guard '{mg_raw}'; expected safe|balanced|aggressive|<N>g."
            );
        }
    }
    #[cfg(feature = "cuda")]
    if explicit_kv_quant.is_none() {
        let is_gpu = device_mode != DeviceMode::Cpu;
        let (total_vram_mb, usable_vram_mb, pool_mb) = if is_gpu {
            let gpu = CudaDeviceInfo::detect();
            let usable = VramBudget::from_info(&gpu, 512).usable_vram_mb;
            let pool = if usable > 0 {
                usable
            } else {
                gpu.total_vram_mb
            };
            (gpu.total_vram_mb, usable, pool)
        } else {
            (0, 0, profile.budget.hot_ram_budget_mb)
        };
        match oktin_daemon::select_adaptive_kv_mode(is_gpu, total_vram_mb, pool_mb) {
            oktin_protocol::KvMode::K8V4 => {
                kv_quant = oktin_protocol::KvMode::K8V4;
                println!(
                    "Adaptive KV Guard  : {} MB total VRAM (<= {} MB, {} MB usable) -> auto-selecting --kv-quant k8v4",
                    total_vram_mb,
                    oktin_daemon::LOW_VRAM_K8V4_THRESHOLD_MB,
                    usable_vram_mb
                );
            }
            oktin_protocol::KvMode::Q8 => {
                kv_quant = oktin_protocol::KvMode::Q8;
                println!(
                    "Adaptive KV Guard  : {} MB usable AI pool < {} MB -> auto-selecting --kv-quant q8",
                    pool_mb,
                    oktin_daemon::MEDIUM_POOL_Q8_THRESHOLD_MB
                );
            }
            oktin_protocol::KvMode::Bf16 => {}
            _ => {}
        }
    }
    println!("{}", profile.format_report());
    if device_mode != DeviceMode::Cpu {
        let (gpu_avail, gpu_name, usable_vram_mb) = detect_active_gpu_banner();
        if gpu_avail {
            println!(
                "Execution Device   : {:?} (GPU: {}, usable VRAM: {} MB)",
                device_mode, gpu_name, usable_vram_mb
            );
        } else {
            println!(
                "Execution Device   : {:?} (no GPU detected — falling back to CPU)",
                device_mode
            );
        }
    } else {
        println!("Execution Device   : Cpu");
    }

    let (model, tokenizer, model_name) = match load_optional_model_auto(model_path.as_deref()) {
        Ok(res) => res,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-daemon",
                "model_load_failed",
                "{err}"
            );
            process::exit(1);
        }
    };

    if let Some(m) = &model {
        let meta = m.metadata();
        println!(
            "Loaded model '{}' (format={:?}, layers={}, hidden={}, tensors={}, tokenizer={})",
            model_name,
            meta.format,
            meta.layer_count,
            meta.hidden_size,
            meta.tensor_count,
            if tokenizer.is_some() {
                "loaded"
            } else {
                "none"
            }
        );
    } else {
        println!(
            "No --model specified and no installed models found; pass --model <path> or run 'oktin pull <hf-repo>'."
        );
    }

    // CPU and CUDA attach snapshots to the paged executor, including for
    // a single sequence. ROCm uses the contiguous ComputeBackend path.
    let use_paging = batch_options.enabled
        || (ssd.is_some() && (device_mode == DeviceMode::Cpu || cfg!(feature = "cuda")));
    let default_context = if cfg!(feature = "cuda")
        && device_mode != DeviceMode::Cpu
        && matches!(quant_policy, oktin_core::cpu_engine::CpuQuantPolicy::Bf16)
    {
        1024
    } else {
        2048
    };
    let batch = if use_paging {
        if speculation.ngram || speculation.draft.is_some() {
            invalid_batch_config::<()>(
                "speculative decoding is not supported with paged batching".into(),
            );
        }
        let model_limit = model
            .as_ref()
            .and_then(|m| m.metadata().max_position_embeddings)
            .map(|n| n as usize)
            .filter(|n| *n > 0);
        let cfg = batch_options
            .resolve(default_context.min(model_limit.unwrap_or(default_context)))
            .unwrap_or_else(invalid_batch_config);
        if device_mode != DeviceMode::Cpu && cfg.scheduler.max_num_batched_tokens > 65535 {
            invalid_batch_config::<()>(
                "CUDA supports at most 65535 packed rows per step; reduce --max-num-batched-tokens"
                    .into(),
            );
        }
        if let Some(max) = model_limit
            && cfg.max_model_len > max
        {
            invalid_batch_config::<()>(format!(
                "context {} exceeds model maximum {}",
                cfg.max_model_len, max
            ));
        }
        Some(cfg)
    } else {
        None
    };
    let mut raw_state = DaemonState::with_loader(profile, model, tokenizer, model_name);
    raw_state.set_zdr_policy(zdr);
    raw_state.shed_noise = shed_noise;
    raw_state
        .speculative_ngram
        .store(speculation.ngram, std::sync::atomic::Ordering::SeqCst);
    raw_state
        .speculative_auto
        .store(speculation.auto, std::sync::atomic::Ordering::SeqCst);
    raw_state
        .speculative_adaptive
        .store(speculation.adaptive, std::sync::atomic::Ordering::SeqCst);
    raw_state
        .speculative_k
        .store(speculative_k, std::sync::atomic::Ordering::SeqCst);
    let state = Arc::new(raw_state);
    state.set_governor_mode(governor_mode);
    state.start_governor_monitor();
    println!(
        "ZDR Policy         : {} (kv_spill={}, runs_log={}, prefix_cache={})",
        zdr.mode.as_str(),
        zdr.allow_kv_spill,
        zdr.allow_runs_log,
        zdr.allow_prefix_cache
    );
    println!("Elastic Governor   : {governor_mode} (background monitor active)");

    if device_mode == DeviceMode::Cpu
        && let Some(ref loader) = state.model
    {
        if matches!(
            quant_policy,
            oktin_core::cpu_engine::CpuQuantPolicy::Auto(_)
        ) {
            let total_params: u64 = loader
                .tensor_entries()
                .iter()
                .map(|e| {
                    e.shape
                        .iter()
                        .copied()
                        .fold(1u64, |a, b| a.saturating_mul(b as u64))
                })
                .sum();
            let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(governor_mode, None);
            let hot_ram_mb = state.profile.budget.hot_ram_budget_mb;
            let fit = oktin_quant::quant_ladder::plan_exact_fit_bpw(total_params, hot_ram_mb, 256);
            let chosen = fit
                .bulk_tier
                .max(oktin_quant::quant_ladder::QuantTier::Q4G64);
            quant_policy = oktin_core::cpu_engine::CpuQuantPolicy::Auto(chosen);
            println!(
                "Exact-Fit Profile  : {} ({:.2} bpw eff, ~{} MB est / {} MB hot RAM, page={}B, storage={:?})",
                chosen.as_str(),
                fit.effective_bpw,
                fit.estimated_weight_mb,
                hot_ram_mb,
                dev_profile.page_size,
                dev_profile.storage_class
            );
        }
        let label = quant_policy.label();
        let cpu_max_seq = batch.map_or_else(
            || oktin_daemon::resolve_max_seq(explicit_ctx, 2048),
            |b| b.capacity(),
        );
        if let Some(req) = explicit_ctx
            && let Some(model_max) = loader.metadata().max_position_embeddings
            && req > model_max as usize
        {
            oktin_log!(
                LogLevel::Warn,
                "oktin-daemon",
                "ctx_exceeds_model_max",
                "--ctx {req} exceeds model max_position_embeddings={model_max}; generation may degrade beyond {model_max} tokens."
            );
        }
        println!("Quantizing model weights to CPU {label} (max_seq={cpu_max_seq})...");
        let t_cpu_load = std::time::Instant::now();
        let mut cpu_progress =
            oktin_daemon::LoadProgress::new("CPU", loader.metadata().layer_count as usize);
        match oktin_core::CpuResidentEngine::load_with_policy_budget_progress(
            loader.as_ref(),
            cpu_max_seq,
            quant_policy,
            Some(state.profile.budget.hot_ram_budget_mb),
            !zdr.allow_kv_spill,
            Some(&mut |done, _total| cpu_progress.update(done)),
        ) {
            Ok(mut ce) => {
                loaded_max_seq = Some(cpu_max_seq);
                let cpu_load_ms = t_cpu_load.elapsed().as_secs_f64() * 1000.0;
                state
                    .load_ms
                    .store(cpu_load_ms.to_bits(), std::sync::atomic::Ordering::Relaxed);
                if use_turbo_kv {
                    let mode = turbo_mode.unwrap_or_default();
                    ce.set_turbo_mode(mode);
                    println!(
                        "KV Cache Quant     : {} (Fast-TurboQuant FWHT rotated KV)",
                        mode.as_str()
                    );
                }
                let allow_gdn_prefix =
                    zdr.mode == oktin_protocol::ZdrMode::Standard && zdr.allow_prefix_cache;
                ce.set_gdn_prefix_cache(allow_gdn_prefix);
                let _gdn_lease = oktin_scheduler::continuous::LinearStateLease::new(0, |_| {});
                if !zdr.allow_kv_spill {
                    ce.set_zdr_strict(true);
                }
                if let Ok(raw) = env::var("OKTIN_MOE_PREWARM_MB") {
                    match raw
                        .parse::<usize>()
                        .ok()
                        .and_then(|mb| mb.checked_mul(1024 * 1024))
                    {
                        Some(bytes)
                            if bytes > 0 && zdr.mode == oktin_protocol::ZdrMode::Standard =>
                        {
                            ce.configure_moe_prewarm(bytes, zdr.mode);
                            if !ce.moe_cache.is_bypassed() {
                                println!(
                                    "MoE prewarm        : {} MiB per step",
                                    bytes / (1024 * 1024)
                                );
                            }
                        }
                        Some(0) => (),
                        Some(_) => {
                            eprintln!("MoE prewarm is disabled in strict and ephemeral ZDR modes.")
                        }
                        None => eprintln!(
                            "Ignoring invalid OKTIN_MOE_PREWARM_MB; expected a nonnegative MiB count."
                        ),
                    }
                }
                let mb = ce.memory_bytes() / (1024 * 1024);
                println!(
                    "CPU {label} engine ready in {cpu_load_ms:.0} ms: {mb} MiB RAM ({} threads, {} layers)",
                    oktin_core::cpu_engine::cpu_threads(),
                    ce.layers.len()
                );
                state.set_cpu_q4_engine(ce);
            }
            Err(err) => {
                drop(cpu_progress);
                oktin_log!(
                    LogLevel::Warn,
                    "oktin-daemon",
                    "cpu_quant_fallback",
                    "CPU {label} load failed ({err}); falling back to BF16 mmap."
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    if (device_mode == DeviceMode::Gpu || device_mode == DeviceMode::Hybrid)
        && let Some(ref loader) = state.model
    {
        if explicit_kv_quant.is_none()
            && gpu_layer_override.is_none()
            && let Some(cal) = oktin_daemon::calibrate::load_calibration(&state.model_name)
        {
            if let Some(q) = oktin_protocol::KvMode::parse(&cal.kv_quant) {
                kv_quant = q;
            }
            if cal.gpu_layers > 0 && cal.gpu_layers <= loader.metadata().layer_count as usize {
                gpu_layer_override = Some(cal.gpu_layers);
            }
            println!(
                "Loaded calibration profile for '{}' (gpu_layers={}, kv_quant={})",
                cal.model, cal.gpu_layers, cal.kv_quant
            );
        }
        let label = if use_q4 { "Q4_G64 (in-situ)" } else { "BF16" };
        let total_layers = loader.metadata().layer_count as usize;
        let max_seq = batch.map_or_else(
            || oktin_daemon::resolve_max_seq(explicit_ctx, if use_q4 { 2048 } else { 1024 }),
            |b| b.capacity(),
        );
        if let Some(req) = explicit_ctx
            && let Some(model_max) = loader.metadata().max_position_embeddings
            && req > model_max as usize
        {
            oktin_log!(
                LogLevel::Warn,
                "oktin-daemon",
                "ctx_exceeds_model_max",
                "--ctx {req} exceeds model max_position_embeddings={model_max}; generation may degrade beyond {model_max} tokens."
            );
        }
        let gpu_limit = if device_mode == DeviceMode::Hybrid
            || (device_mode == DeviceMode::Gpu && gpu_layer_override.is_none())
        {
            let gpu_info = CudaDeviceInfo::detect();
            let meta = loader.metadata();
            let h = meta.hidden_size as u64;
            let vocab = meta.vocab_size as u64;
            let inter = if meta.intermediate_size > 0 {
                meta.intermediate_size as u64
            } else {
                h * 3
            };
            let n_heads = meta.num_attention_heads.max(1) as u64;
            let n_kv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as u64
            } else {
                n_heads
            };
            let head_dim = (h / n_heads).max(1);
            let kv_dim = n_kv * head_dim;
            let b_per_w_scaled = if use_q4 { 53125u64 } else { 200000u64 }; // /100_000 bytes/weight
            let weights_per_layer =
                (h * h + 2 * h * kv_dim + h * h + 3 * h * inter) * b_per_w_scaled / 100_000;
            let kv_per_layer = match kv_quant {
                oktin_protocol::KvMode::K8V4
                | oktin_protocol::KvMode::Turbo
                | oktin_protocol::KvMode::Affine4 => (3 * (max_seq as u64) * kv_dim) / 2,
                oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                    2 * (max_seq as u64) * kv_dim
                }
                oktin_protocol::KvMode::Bf16 => 4 * (max_seq as u64) * kv_dim,
            };
            let has_untied_lm_head = loader
                .tensor_entries()
                .iter()
                .any(|e| e.name == "lm_head.weight");
            let embed_mult = if has_untied_lm_head { 2u64 } else { 1u64 };
            let base_embed_mb =
                ((embed_mult * vocab * h * b_per_w_scaled / 100_000) / (1024 * 1024)) + 128;
            let vram = VramBudget::from_info_with_rounding(&gpu_info, base_embed_mb);
            let mb_per_layer = ((weights_per_layer + kv_per_layer) / (1024 * 1024)).max(1);
            let (auto_gpu, _) = vram.plan_layer_offload_guarded(total_layers, mb_per_layer);
            let layer_bytes = weights_per_layer.saturating_add(kv_per_layer);
            let layer_costs = vec![
                oktin_scheduler::hybrid_dp::LayerCost {
                    cpu_ms: 1.0,
                    gpu_ms: 0.25,
                    transfer_ms: 0.25,
                    overlap_window_ms: 0.0,
                    weight_bytes: layer_bytes,
                };
                total_layers
            ];
            let usable_vram_bytes = vram.usable_vram_mb.saturating_mul(1024 * 1024);
            let decode_placement = oktin_scheduler::hybrid_dp::plan_stage_placement(
                &layer_costs,
                oktin_scheduler::hybrid_dp::ExecStage::Decode,
                usable_vram_bytes,
                false,
            );
            let dp_gpu = decode_placement
                .iter()
                .filter(|p| matches!(p, oktin_scheduler::hybrid_dp::LayerPlacement::Gpu { .. }))
                .count();
            // Keep VramBudget rounding guard as a hard upper bound on GPU layers.
            let planned_gpu = auto_gpu.min(dp_gpu);
            if device_mode == DeviceMode::Gpu && planned_gpu >= total_layers {
                None
            } else {
                if device_mode == DeviceMode::Gpu {
                    device_mode = DeviceMode::Hybrid;
                    println!(
                        "Auto-hybrid: full model exceeds usable VRAM ({} MiB); offloading {planned_gpu}/{total_layers} layers to GPU (dp={dp_gpu}, guarded={auto_gpu}) and {} to CPU.",
                        vram.usable_vram_mb,
                        total_layers.saturating_sub(planned_gpu)
                    );
                }
                Some(gpu_layer_override.unwrap_or(planned_gpu.min(total_layers)))
            }
        } else {
            gpu_layer_override
        };
        println!(
            "Uploading model weights to {} ({label}, max_seq={max_seq}, gpu_layers={})...",
            device_mode.as_str().to_uppercase(),
            gpu_limit.unwrap_or(total_layers)
        );
        let cache_tag = if use_q4 && use_q4_cache {
            Some(state.model_name.as_str())
        } else {
            None
        };
        let t_load = std::time::Instant::now();
        match oktin_daemon::cuda_loader::load_resident_cuda_with_options(
            loader.as_ref(),
            max_seq,
            use_q4,
            gpu_limit,
            kv_quant,
            cache_tag,
        ) {
            Ok(ce) => {
                let load_ms_f = t_load.elapsed().as_secs_f64() * 1000.0;
                let load_ms = load_ms_f as u128;
                state
                    .load_ms
                    .store(load_ms_f.to_bits(), std::sync::atomic::Ordering::Relaxed);
                let vram_mb = ce.total_vram_bytes() / (1024 * 1024);
                let kv_mb = ce.kv_cache_bytes() as f64 / (1024.0 * 1024.0);
                println!(
                    "CUDA engine ready in {load_ms} ms: {vram_mb} MiB VRAM (KV: {kv_mb:.1} MiB {:?}, {} GPU / {} CPU layers, {label})",
                    ce.kv_quant,
                    ce.layers.len(),
                    ce.cpu_layer_count()
                );
                state.set_cuda_engine(ce);
                loaded_max_seq = Some(max_seq);
                if let Some(dpath) = speculation.draft.as_deref().map(Path::new) {
                    match load_optional_model_auto(Some(dpath)) {
                        Ok((Some(dloader), _, dname)) => {
                            let dtag = if use_q4 && use_q4_cache {
                                Some(dname.as_str())
                            } else {
                                None
                            };
                            match oktin_daemon::cuda_loader::load_resident_cuda_with_options_and_label(
                                dloader.as_ref(),
                                max_seq,
                                use_q4,
                                None,
                                kv_quant,
                                dtag,
                                "GPU draft",
                            ) {
                                Ok(de) => {
                                    let dvram = de.total_vram_bytes() / (1024 * 1024);
                                    println!(
                                        "Speculative draft ready: '{dname}' ({dvram} MiB VRAM, K={speculative_k})"
                                    );
                                    state.set_draft_cuda_engine(de, speculative_k);
                                }
                                Err(err) => {
                                    oktin_log!(
                                        LogLevel::Warn,
                                        "oktin-daemon",
                                        "draft_cuda_load_failed",
                                        "draft CUDA load failed ({err})."
                                    );
                                }
                            }
                        }
                        Ok((None, _, _)) => {
                            oktin_log!(
                                LogLevel::Warn,
                                "oktin-daemon",
                                "draft_model_not_found",
                                "draft model not found at '{}'.",
                                dpath.display()
                            );
                        }
                        Err(err) => {
                            oktin_log!(
                                LogLevel::Warn,
                                "oktin-daemon",
                                "draft_model_open_failed",
                                "failed to open draft model ({err})."
                            );
                        }
                    }
                }
            }
            Err(err) => {
                device_mode = DeviceMode::Cpu;
                oktin_log!(
                    LogLevel::Warn,
                    "oktin-daemon",
                    "cuda_upload_fallback",
                    "CUDA upload failed ({err}); falling back to CPU execution."
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    if speculation.mode == Some(SpeculativeMode::Draft)
        && !state
            .cuda
            .draft_engine
            .lock()
            .is_ok_and(|draft| draft.is_some())
    {
        eprintln!("--speculative draft was requested but no draft engine could be loaded");
        process::exit(1);
    }

    #[cfg(feature = "rocm")]
    if device_mode != DeviceMode::Cpu
        && let Some(ref loader) = state.model
        && state
            .backend_engine
            .lock()
            .ok()
            .is_some_and(|g| g.is_none())
        && oktin_rocm::device_count() > 0
    {
        #[cfg(feature = "cuda")]
        let cuda_active = state.cuda.engine.lock().ok().is_some_and(|g| g.is_some());
        #[cfg(not(feature = "cuda"))]
        let cuda_active = false;
        if !cuda_active {
            let t_rocm = std::time::Instant::now();
            match oktin_daemon::rocm_loader::load_rocm_model(loader.as_ref()) {
                Ok(model_gpu) => {
                    let load_ms_f = t_rocm.elapsed().as_secs_f64() * 1000.0;
                    state
                        .load_ms
                        .store(load_ms_f.to_bits(), std::sync::atomic::Ordering::Relaxed);
                    println!(
                        "ROCm engine ready in {:.0} ms ({} GPU layers)",
                        load_ms_f,
                        model_gpu.layers.len()
                    );
                    if let Ok(mut bg) = state.backend_engine.lock() {
                        *bg = Some(Box::new(model_gpu));
                    }
                }
                Err(err) => {
                    oktin_log!(
                        LogLevel::Warn,
                        "oktin-daemon",
                        "rocm_upload_fallback",
                        "ROCm load failed ({err}); falling back to CPU execution."
                    );
                }
            }
        }
    }

    if device_mode == DeviceMode::Gpu {
        #[cfg(feature = "cuda")]
        let cuda_ready = state.cuda.engine.lock().ok().is_some_and(|g| g.is_some());
        #[cfg(not(feature = "cuda"))]
        let cuda_ready = false;
        let backend_ready = state
            .backend_engine
            .lock()
            .ok()
            .is_some_and(|g| g.is_some());
        if !cuda_ready && !backend_ready {
            oktin_log!(
                LogLevel::Warn,
                "oktin-daemon",
                "gpu_fallback_to_cpu",
                "Requested GPU execution, but no compiled GPU runtime loaded the model; running on CPU fallback."
            );
        }
    }

    let snapshots = ssd
        .map(|options| {
            let model = state
                .model
                .as_deref()
                .ok_or("SSD cache requires a loaded model")?;
            let profile = format!("{}:{:?}", quant_policy.label(), explicit_kv_quant_str);
            let shared = device_mode == DeviceMode::Cpu
                || oktin_hw::backend::is_unified_memory_host()
                || oktin_hw::profile::known_shared_adapter(&detect_active_gpu_banner().1);
            options.config(model, &profile, shared, state.profile.budget.reserved_os_mb)
        })
        .transpose()
        .unwrap_or_else(invalid_batch_config);
    if let Some(cfg) = batch {
        state
            .start_batching_with_snapshots(cfg, snapshots.as_ref())
            .unwrap_or_else(invalid_batch_config);
        loaded_max_seq = Some(cfg.max_model_len);
        let sc = cfg.scheduler;
        println!(
            "PagedAttention     : {} sequences, context {}, {} tokens/step, queue {}",
            sc.max_num_seqs, cfg.max_model_len, sc.max_num_batched_tokens, sc.max_queue_depth
        );
        println!(
            "Shared KV cache    : {} tokens ({} blocks of {}), {} simultaneous full contexts",
            cfg.capacity(),
            sc.total_kv_blocks,
            sc.block_size,
            (sc.total_kv_blocks / cfg.max_model_len.div_ceil(sc.block_size)).min(sc.max_num_seqs)
        );
    } else if cfg!(feature = "kv-ssd")
        && let Some(config) = snapshots
    {
        let mut locked = state
            .backend_engine
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let transfer = locked
            .as_mut()
            .and_then(|b| b.kv_transfer())
            .unwrap_or_else(|| invalid_batch_config("no snapshot-capable resident backend".into()));
        let bound = config
            .bind(zdr, transfer, 16)
            .unwrap_or_else(invalid_batch_config);
        let _ = state.snapshots.set(bound);
    }
    if let Some(limit) = loaded_max_seq {
        state
            .model_context
            .store(limit, std::sync::atomic::Ordering::Release);
    }

    let server = match IpcServer::bind_at(&socket_path) {
        Ok(s) => s,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-daemon",
                "ipc_bind_failed",
                "Failed to bind IPC socket {}: {err}",
                socket_path.display()
            );
            process::exit(1);
        }
    };

    let pid_path = oktin_daemon::daemon_pid_path(server.path());
    let device_path = oktin_daemon::daemon_device_path(server.path());
    let ctx_path = oktin_daemon::daemon_ctx_path(server.path());
    let shed_noise_path = oktin_daemon::daemon_shed_noise_path(server.path());
    let device_label = match device_mode {
        DeviceMode::Cpu => "cpu",
        DeviceMode::Gpu => "gpu",
        DeviceMode::Hybrid => "hybrid",
    };
    let _ = oktin_daemon::write_sidecar_private(&pid_path, &process::id().to_string());
    let _ = oktin_daemon::write_sidecar_private(&device_path, device_label);
    let _ =
        oktin_daemon::write_sidecar_private(&shed_noise_path, if shed_noise { "1" } else { "0" });
    if let Some(active_ctx) = loaded_max_seq {
        let _ = oktin_daemon::write_sidecar_private(&ctx_path, &active_ctx.to_string());
    } else {
        let _ = fs::remove_file(&ctx_path);
    }

    println!(
        "Oktin daemon listening on UDS {} (mode 0600, no TCP ports)",
        server.path().display()
    );

    if let Err(err) = serve_server(server, state) {
        let _ = fs::remove_file(&pid_path);
        let _ = fs::remove_file(&device_path);
        let _ = fs::remove_file(&ctx_path);
        let _ = fs::remove_file(&shed_noise_path);
        oktin_log!(
            LogLevel::Error,
            "oktin-daemon",
            "daemon_stopped",
            "Daemon stopped with error: {err}"
        );
        process::exit(1);
    }
    let _ = fs::remove_file(&pid_path);
    let _ = fs::remove_file(&device_path);
    let _ = fs::remove_file(&ctx_path);
    let _ = fs::remove_file(&shed_noise_path);
}

fn cmd_status(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let mut client = match IpcClient::connect_at(&socket_path) {
        Ok(c) => c,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "daemon_offline",
                "Daemon offline at {} ({err})",
                socket_path.display()
            );
            process::exit(1);
        }
    };

    let _ = client.send_request(&Request {
        id: "status-ping".to_string(),
        method: Method::Ping,
        model: None,
        prompt: None,
        system: None,
        target_id: None,
    });
    if let Ok(Some(line)) = client.read_line() {
        println!("Ping   : {line}");
    }

    let _ = client.send_request(&Request {
        id: "status-models".to_string(),
        method: Method::ModelsList,
        model: None,
        prompt: None,
        system: None,
        target_id: None,
    });
    if let Ok(Some(line)) = client.read_line() {
        println!("Models : {line}");
    }

    let _ = client.send_request(&Request {
        id: "status-gov".to_string(),
        method: Method::GovernorStatus,
        model: None,
        prompt: None,
        system: None,
        target_id: None,
    });
    if let Ok(Some(line)) = client.read_line() {
        println!("Gov    : {line}");
    }
}

fn cmd_mode(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let mut mode_arg: Option<&str> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--socket" {
            skip_next = true;
            continue;
        }
        if !a.starts_with('-') {
            mode_arg = Some(a.as_str());
            break;
        }
    }

    let mut client = match IpcClient::connect_at(&socket_path) {
        Ok(c) => c,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "daemon_offline",
                "Daemon offline at {} ({err})",
                socket_path.display()
            );
            process::exit(1);
        }
    };

    let req = if let Some(m) = mode_arg {
        Request {
            id: "mode-set".to_string(),
            method: Method::ModeSet,
            model: None,
            prompt: Some(m.to_string()),
            system: None,
            target_id: None,
        }
    } else {
        Request {
            id: "mode-get".to_string(),
            method: Method::GovernorStatus,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        }
    };

    if let Err(err) = client.send_request(&req) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "mode_send_failed",
            "Failed to send mode request: {err}"
        );
        process::exit(1);
    }
    if let Ok(Some(line)) = client.read_line() {
        println!("{line}");
        if line.contains("\"ok\":false") {
            process::exit(1);
        }
    }
}

fn resolve_task_device(flag_args: &[String], model_arg: &str) -> &'static str {
    let dev_raw = parse_flag_value(flag_args, "--device").unwrap_or_else(|| "auto".to_string());
    match oktin_daemon::normalize_device_label(&dev_raw) {
        Some("auto") => {
            let is_encoder = resolve_model_file(model_arg)
                .and_then(|p| oktin_loader::open_model_auto(&p).ok())
                .is_some_and(|m| {
                    oktin_loader::arch::ModelArch::from_model_type(&m.metadata().model_type)
                        .is_encoder_only()
                });
            if !is_encoder && CudaDeviceInfo::detect().available && cfg!(feature = "cuda") {
                "gpu"
            } else {
                "cpu"
            }
        }
        Some(norm) => norm,
        None => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "invalid_device",
                "Unsupported --device value {dev_raw:?}. Valid options: auto, cpu, gpu, cuda, hybrid."
            );
            process::exit(1);
        }
    }
}

/// Connects to an existing daemon only when both the loaded model and required device match;
/// otherwise stops the mismatched daemon and starts one with `(model_arg, device_opt, quant_opt)`.
fn ensure_daemon_for_task(
    socket_path: &Path,
    model_arg: &str,
    device_opt: &str,
    quant_opt: &str,
) -> Result<IpcClient, String> {
    if let Ok(mut c) = IpcClient::connect_at(socket_path) {
        let mut matches_model = false;
        if c.send_request(&Request {
            id: "task-check-model".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        })
        .is_ok()
            && let Ok(Some(line)) = c.read_line()
        {
            let models_slice = line
                .find("\"models\":")
                .map(|i| &line[i..])
                .unwrap_or(&line);
            if let Some(loaded) = extract_json_string(models_slice, "id")
                && loaded.eq_ignore_ascii_case(model_arg)
            {
                matches_model = true;
            }
        }
        let req_dev = oktin_daemon::normalize_device_label(device_opt).unwrap_or("cpu");
        let device_path = oktin_daemon::daemon_device_path(socket_path);
        let matches_device = oktin_daemon::read_sidecar_bounded(&device_path, 64)
            .and_then(|s| oktin_daemon::normalize_device_label(&s))
            .map(|active| active == req_dev || (req_dev == "gpu" && active == "hybrid"))
            .unwrap_or(false);
        if matches_model && matches_device {
            return Ok(c);
        }
        drop(c);
        let _ = stop_daemon_at_socket(socket_path);
        #[cfg(windows)]
        thread::sleep(Duration::from_millis(250));
    }
    ensure_daemon_running(
        socket_path,
        model_arg,
        device_opt,
        quant_opt,
        None,
        &Speculation::default(),
    )
}

fn ensure_daemon_running(
    socket_path: &Path,
    model_arg: &str,
    device_opt: &str,
    quant_opt: &str,
    ctx_opt: Option<usize>,
    speculation: &Speculation,
) -> Result<IpcClient, String> {
    if let Ok(client) = IpcClient::connect_at(socket_path) {
        speculation.reused();
        return Ok(client);
    }

    let exe = env::current_exe().map_err(|e| format!("failed to locate oktin binary: {e}"))?;
    let mut cmd = Command::new(exe);
    cmd.arg("up")
        .arg("--socket")
        .arg(socket_path)
        .arg("--device")
        .arg(device_opt)
        .arg("--quant")
        .arg(quant_opt)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(resolved) = resolve_model_file(model_arg) {
        cmd.arg("--model").arg(resolved);
    } else if Path::new(model_arg).is_file() {
        cmd.arg("--model").arg(model_arg);
    }

    if let Some(ctx_len) = ctx_opt {
        cmd.arg("--ctx").arg(ctx_len.to_string());
    }
    if let Ok(kvq) = env::var("OKTIN_KV_QUANT")
        && !kvq.trim().is_empty()
    {
        cmd.arg("--kv-quant").arg(kvq.trim());
    }

    if env::var("OKTIN_VERIFY_CACHE").ok().as_deref() == Some("1") {
        cmd.arg("--verify-cache");
    }
    speculation.configure(&mut cmd);
    if env::var("OKTIN_SHED_NOISE").ok().as_deref() == Some("1") {
        cmd.arg("--shed-noise");
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to auto-spawn oktin daemon: {e}"))?;

    // Retain the daemon's last stderr lines so an early exit (e.g. an unsupported
    // model architecture) surfaces its actual error instead of only an exit status.
    let stderr_tail = Arc::new(Mutex::new(Vec::<u8>::new()));
    if let Some(mut stderr) = child.stderr.take() {
        let tail = Arc::clone(&stderr_tail);
        thread::spawn(move || {
            let mut chunk = [0u8; 1024];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Ok(mut buf) = tail.lock() {
                            buf.extend_from_slice(&chunk[..n]);
                            if buf.len() > 4096 {
                                let excess = buf.len() - 4096;
                                buf.drain(..excess);
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    let timeout_secs = ensure_daemon_running_timeout_secs();
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while Instant::now() < deadline {
        if let Ok(client) = IpcClient::connect_at(socket_path) {
            return Ok(client);
        }
        if let Ok(Some(status)) = child.try_wait() {
            // Give the stderr reader a moment to drain the pipe after process exit.
            thread::sleep(Duration::from_millis(20));
            let details = stderr_tail
                .lock()
                .ok()
                .map(|buf| String::from_utf8_lossy(&buf).trim().to_string())
                .filter(|s| !s.is_empty());
            return Err(match details {
                Some(details) => format!(
                    "oktin daemon exited early with status {status} while loading '{model_arg}': {details}"
                ),
                None => format!(
                    "oktin daemon exited early with status {status} while loading '{model_arg}'"
                ),
            });
        }
        thread::sleep(Duration::from_millis(10));
    }

    Err(format!(
        "timed out after {timeout_secs}s waiting for oktin daemon socket at {} (set OKTIN_DAEMON_START_TIMEOUT_SECS to override)",
        socket_path.display()
    ))
}

fn daemon_start_timeout_secs(
    storage: oktin_hw::profile::StorageClass,
    env_override: Option<&str>,
) -> u64 {
    if let Some(secs) = env_override.and_then(|s| s.trim().parse::<u64>().ok()) {
        return secs;
    }
    match storage {
        oktin_hw::profile::StorageClass::EmmcSd => 300,
        oktin_hw::profile::StorageClass::Ufs | oktin_hw::profile::StorageClass::Unknown => 180,
        oktin_hw::profile::StorageClass::Nvme | oktin_hw::profile::StorageClass::SataSsd => 120,
    }
}

fn ensure_daemon_running_timeout_secs() -> u64 {
    let storage = oktin_hw::profile::detect_storage_class().0;
    let override_val = env::var("OKTIN_DAEMON_START_TIMEOUT_SECS").ok();
    daemon_start_timeout_secs(storage, override_val.as_deref())
}

#[derive(Clone, Copy, Default)]
struct RunOutputOpts<'a> {
    quiet: bool,
    json_stream: bool,
    system: Option<&'a str>,
}

fn write_stdout_or_broken_pipe(data: &str) -> bool {
    let mut out = io::stdout().lock();
    if let Err(err) = out.write_all(data.as_bytes()).and_then(|()| out.flush()) {
        if err.kind() == io::ErrorKind::BrokenPipe {
            return false;
        }
        return false;
    }
    true
}

fn emit_parsed_event(ev: oktin_protocol::structured::ParsedEvent, json_stream: bool) -> bool {
    use oktin_protocol::structured::ParsedEvent;
    if json_stream {
        let line = match ev {
            ParsedEvent::Content(text) => format!(
                "{{\"event\":\"delta\",\"text\":\"{}\"}}\n",
                oktin_ipc::escape_json(&text)
            ),
            ParsedEvent::Reasoning(text) => format!(
                "{{\"event\":\"reasoning\",\"text\":\"{}\"}}\n",
                oktin_ipc::escape_json(&text)
            ),
            ParsedEvent::ToolCall {
                id,
                name,
                arguments,
            } => format!(
                "{{\"event\":\"tool_call\",\"id\":\"{}\",\"name\":\"{}\",\"arguments\":{}}}\n",
                oktin_ipc::escape_json(&id),
                oktin_ipc::escape_json(&name),
                if arguments.starts_with('{') || arguments.starts_with('[') {
                    arguments
                } else {
                    format!("\"{}\"", oktin_ipc::escape_json(&arguments))
                }
            ),
        };
        write_stdout_or_broken_pipe(&line)
    } else {
        match ev {
            ParsedEvent::Content(text) => write_stdout_or_broken_pipe(&text),
            ParsedEvent::Reasoning(text) => write_stdout_or_broken_pipe(&text),
            ParsedEvent::ToolCall {
                name, arguments, ..
            } => write_stdout_or_broken_pipe(&format!(
                "<tool_call>{{\"name\":\"{name}\",\"arguments\":{arguments}}}</tool_call>"
            )),
        }
    }
}

fn format_duration_ms(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else {
        format!("{ms:.0} ms")
    }
}

fn format_run_speed_summary(
    done_line: &str,
    total_ms: f64,
    client_ttft_ms: Option<f64>,
    client_decode_ms: Option<f64>,
    delta_chunks: usize,
) -> Option<String> {
    let usage_slice = done_line
        .find("\"usage\":")
        .map(|idx| &done_line[idx..])
        .unwrap_or(done_line);

    let parse_u64 = |key: &str| -> Option<u64> {
        extract_json_f64(usage_slice, key)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v.round() as u64)
    };

    let output_tokens = parse_u64("output_tokens").unwrap_or(delta_chunks as u64);
    if output_tokens == 0 {
        return None;
    }

    let cached_tokens = parse_u64("cached_tokens").unwrap_or(0);
    let total_ms = if total_ms.is_finite() && total_ms >= 0.0 {
        total_ms
    } else {
        0.0
    };
    let ttft_ms = extract_json_f64(usage_slice, "ttft_ms")
        .filter(|v| v.is_finite() && *v >= 0.0)
        .or_else(|| client_ttft_ms.filter(|v| v.is_finite() && *v >= 0.0))
        .unwrap_or(total_ms);

    let decode_ms = if delta_chunks > 1 {
        client_decode_ms
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| (total_ms - ttft_ms).max(0.0))
    } else {
        (total_ms - ttft_ms).max(0.0)
    };

    let decode_s = decode_ms / 1000.0;
    let total_s = total_ms / 1000.0;
    let ttft_fmt = format_duration_ms(ttft_ms);

    let mut details = format!("started in {ttft_fmt}, took {total_s:.2}s total");
    if cached_tokens > 0 {
        let noun = if cached_tokens == 1 {
            "token"
        } else {
            "tokens"
        };
        details.push_str(&format!(", reused {cached_tokens} cached prompt {noun}"));
    }

    let summary = if output_tokens > 1 && decode_s >= 1e-4 {
        let decode_tps = (output_tokens - 1) as f64 / decode_s;
        format!("Generated {output_tokens} tokens at {decode_tps:.2} tokens/s ({details})")
    } else if output_tokens == 1 {
        format!("Generated 1 token ({details})")
    } else {
        format!("Generated {output_tokens} tokens ({details})")
    };
    Some(summary)
}

fn should_dim_stderr() -> bool {
    io::stderr().is_terminal() && env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

fn stream_prompt(
    client: &mut IpcClient,
    req_id: &str,
    model: &str,
    prompt: &str,
    opts: RunOutputOpts<'_>,
) -> bool {
    // Cancellation targets must be unambiguous across concurrent CLI processes.
    let req_id = format!("{}-{req_id}", process::id());
    let t_start = Instant::now();
    if let Err(err) = client.send_request(&Request {
        id: req_id.to_string(),
        method: Method::InferStream,
        model: Some(model.to_string()),
        prompt: Some(prompt.to_string()),
        system: opts.system.map(str::to_string),
        target_id: None,
    }) {
        if opts.json_stream {
            let _ = write_stdout_or_broken_pipe(&format!(
                "{{\"event\":\"error\",\"code\":\"infer_send_failed\",\"message\":\"{}\"}}\n",
                oktin_ipc::escape_json(&err.to_string())
            ));
        } else {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "infer_send_failed",
                "Failed to send request: {err}"
            );
        }
        return false;
    }

    let mut parser = oktin_protocol::structured::StructuredStreamParser::new();
    let mut tag_buf = String::new();
    const JSON_STOP_TAGS: &[&str] = &[
        "<|im_end|>",
        "<|endoftext|>",
        "<|end|>",
        "<end_of_turn>",
        "<|eot_id|>",
    ];
    const PLAIN_STRIP_TAGS: &[&str] = &[
        "<think>",
        "</think>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|end|>",
        "<end_of_turn>",
        "<|eot_id|>",
    ];
    let strip_streaming =
        |buf: &mut String, incoming: &str, tags: &[&str], flush: bool| -> String {
            buf.push_str(incoming);
            loop {
                let mut changed = false;
                for tag in tags {
                    if buf.contains(tag) {
                        *buf = buf.replace(tag, "");
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            if flush {
                return std::mem::take(buf);
            }
            // Hold back the longest trailing suffix that is a proper prefix of any strip tag.
            let mut hold = 0usize;
            for tag in tags {
                let max_check = buf.len().min(tag.len().saturating_sub(1));
                for len in (1..=max_check).rev() {
                    if buf.is_char_boundary(buf.len() - len)
                        && tag.starts_with(&buf[buf.len() - len..])
                    {
                        hold = hold.max(len);
                        break;
                    }
                }
            }
            let emit_len = buf.len().saturating_sub(hold);
            let emit = buf[..emit_len].to_string();
            buf.drain(..emit_len);
            emit
        };
    let mut first_delta_at: Option<Instant> = None;
    let mut delta_chunks: usize = 0;
    while let Ok(Some(line)) = client.read_line() {
        match extract_json_string(&line, "event").as_deref() {
            Some("progress") => continue,
            Some("delta") => {
                if first_delta_at.is_none() {
                    first_delta_at = Some(Instant::now());
                }
                delta_chunks += 1;
                if let Some(text) = extract_json_string(&line, "text") {
                    if opts.json_stream {
                        // Preserve <think>, </think>, <tool_call>, and [TOOL_CALLS] tags so
                        // StructuredStreamParser separates reasoning and tool calls accurately,
                        // while stripping model stop tags across delta boundaries.
                        let cleaned = strip_streaming(&mut tag_buf, &text, JSON_STOP_TAGS, false);
                        if !cleaned.is_empty() {
                            for ev in parser.push(&cleaned) {
                                if !emit_parsed_event(ev, true) {
                                    return true;
                                }
                            }
                        }
                    } else {
                        let cleaned = strip_streaming(&mut tag_buf, &text, PLAIN_STRIP_TAGS, false);
                        if !cleaned.is_empty() && !write_stdout_or_broken_pipe(&cleaned) {
                            return true;
                        }
                    }
                }
            }
            Some("done") => {
                if opts.json_stream {
                    let tail = strip_streaming(&mut tag_buf, "", JSON_STOP_TAGS, true);
                    if !tail.is_empty() {
                        for ev in parser.push(&tail) {
                            if !emit_parsed_event(ev, true) {
                                return true;
                            }
                        }
                    }
                    for ev in parser.finish() {
                        if !emit_parsed_event(ev, true) {
                            return true;
                        }
                    }
                    let _ = write_stdout_or_broken_pipe(&format!("{line}\n"));
                } else {
                    let tail = clean_debug_tags(&strip_streaming(
                        &mut tag_buf,
                        "",
                        PLAIN_STRIP_TAGS,
                        true,
                    ));
                    if !tail.is_empty() {
                        let _ = write_stdout_or_broken_pipe(&tail);
                    }
                    let wrote_nl = write_stdout_or_broken_pipe("\n");
                    if wrote_nl && !opts.quiet {
                        let t_end = Instant::now();
                        let total_ms = t_end.duration_since(t_start).as_secs_f64() * 1000.0;
                        let client_ttft_ms = first_delta_at
                            .map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0);
                        let client_decode_ms =
                            first_delta_at.map(|t| t_end.duration_since(t).as_secs_f64() * 1000.0);
                        if let Some(summary) = format_run_speed_summary(
                            &line,
                            total_ms,
                            client_ttft_ms,
                            client_decode_ms,
                            delta_chunks,
                        ) {
                            let rule = "─".repeat(summary.chars().count());
                            if should_dim_stderr() {
                                eprintln!("\n\x1b[2m{rule}\n{summary}\n{rule}\x1b[0m");
                            } else {
                                eprintln!("\n{rule}\n{summary}\n{rule}");
                            }
                        }
                    }
                }
                return true;
            }
            Some("cancelled") => {
                if opts.json_stream {
                    let _ = write_stdout_or_broken_pipe("{\"event\":\"cancelled\"}\n");
                } else if !opts.quiet {
                    let _ = write_stdout_or_broken_pipe("\n[cancelled]\n");
                }
                return true;
            }
            _ => {
                let code = extract_json_string(&line, "code")
                    .unwrap_or_else(|| "stream_error".to_string());
                let msg = extract_json_string(&line, "message")
                    .unwrap_or_else(|| "daemon returned non-delta event".to_string());
                if opts.json_stream {
                    let _ = write_stdout_or_broken_pipe(&format!(
                        "{{\"event\":\"error\",\"code\":\"{}\",\"message\":\"{}\"}}\n",
                        oktin_ipc::escape_json(&code),
                        oktin_ipc::escape_json(&msg)
                    ));
                } else {
                    oktin_log!(LogLevel::Error, "oktin-cli", &code, "{msg}");
                }
                return false;
            }
        }
    }
    false
}

fn cmd_run(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let quiet = args.iter().any(|a| a == "--quiet" || a == "-q");
    let json_stream = args.iter().any(|a| a == "--json-stream");
    let system_prompt = parse_flag_value(args, "--system");
    let out_opts = RunOutputOpts {
        quiet,
        json_stream,
        system: system_prompt.as_deref(),
    };

    let mut device_override: Option<&str> = None;
    let mut quant_override: Option<&str> = None;
    let run_value_flags = [
        "--speculative",
        "--speculative-k",
        "--draft-model",
        "--ctx",
        "--socket",
        "--device",
        "--quant",
        "--zdr-mode",
        "--system",
        "--devices",
        "--gpu-split",
    ];
    let mut positional = Vec::new();
    let mut remaining = args.iter().map(String::as_str);
    while let Some(arg) = remaining.next() {
        match arg {
            "--" => {
                positional.extend(remaining);
                break;
            }
            flag if run_value_flags.contains(&flag) => {
                remaining.next();
                continue;
            }
            "--allow-kv-spill"
            | "--allow-runs-log"
            | "--allow-prefix-cache"
            | "--no-telemetry"
            | "--quiet"
            | "-q"
            | "--json-stream" => {
                continue;
            }
            "--cpu" => {
                device_override = Some("cpu");
                continue;
            }
            "--gpu" => {
                device_override = Some("gpu");
                continue;
            }
            "--hybrid" => {
                device_override = Some("hybrid");
                continue;
            }
            "--auto" => {
                device_override = Some("auto");
                continue;
            }
            "--q4" => {
                quant_override = Some("q4");
                continue;
            }
            "--bf16" => {
                quant_override = Some("bf16");
                continue;
            }
            "--verify-cache" => {
                // SAFETY: called during single-threaded CLI startup before spawning daemon threads.
                unsafe { std::env::set_var("OKTIN_VERIFY_CACHE", "1") };
                continue;
            }
            "--speculative-ngram" | "--speculative-adaptive" => continue,
            "--shed-noise" => {
                // SAFETY: called during single-threaded CLI startup before spawning daemon threads.
                unsafe { std::env::set_var("OKTIN_SHED_NOISE", "1") };
                continue;
            }
            _ if arg.starts_with("--ctx=") || arg.starts_with("--speculative=") => {
                continue;
            }
            _ => positional.push(arg),
        }
    }

    let speculation = Speculation::from_args(args, &run_value_flags);
    let explicit_ctx = match oktin_daemon::parse_ctx_flag(args, &run_value_flags) {
        Ok(c) => c,
        Err(msg) => {
            oktin_log!(LogLevel::Error, "oktin-cli", "invalid_ctx", "{msg}");
            process::exit(1);
        }
    };
    if positional.is_empty() {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_model_arg",
            "model is required. Usage: oktin run <model> [prompt] [--cpu|--gpu|--hybrid|--auto] [--q4|--bf16] [--ctx N]"
        );
        process::exit(1);
    }

    // Validate --device before any auto-pull download or daemon reconnect.
    let dev_flag_early = parse_flag_value(args, "--device");
    let raw_requested_device = device_override.or(dev_flag_early.as_deref());
    let normalized_requested_device = match raw_requested_device {
        Some(raw) => match oktin_daemon::normalize_device_label(raw) {
            Some(norm) => Some(norm),
            None => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "invalid_device",
                    "Unsupported --device value {raw:?}. Valid options: auto, cpu, gpu, cuda, hybrid."
                );
                process::exit(1);
            }
        },
        None => None,
    };
    let explicit_device = normalized_requested_device.filter(|&d| d != "auto");

    let raw_model = positional[0];
    let pulled_slug: String;
    let model = if raw_model.contains('/')
        && !Path::new(raw_model).exists()
        && resolve_model_file(raw_model).is_none()
    {
        let slug = raw_model
            .split('/')
            .next_back()
            .unwrap_or(raw_model)
            .to_lowercase();
        if resolve_model_file(&slug).is_none() {
            if !is_safe_hf_repo(raw_model) {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "invalid_hf_repo",
                    "repository '{raw_model}' is invalid. Use 'owner/model' without '..' or unsafe characters."
                );
                process::exit(1);
            }
            oktin_log!(
                LogLevel::Info,
                "oktin-cli",
                "model_auto_pull",
                "Model '{raw_model}' not found locally; pulling from Hugging Face..."
            );
            cmd_pull(&[raw_model.to_string()]);
        }
        pulled_slug = slug;
        pulled_slug.as_str()
    } else {
        raw_model
    };

    // Fast path: if the daemon is already listening on the UDS socket AND has the requested
    // model and explicit device loaded, connect immediately without spawning `nvidia-smi` (~120 ms saved).
    // If a different model or explicitly requested device is active, restart the daemon cleanly.
    let mut existing_client: Option<IpcClient> = None;
    if let Ok(mut c) = IpcClient::connect_at(&socket_path) {
        let mut matches_model = false;
        if c.send_request(&Request {
            id: "run-check-model".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        })
        .is_ok()
            && let Ok(Some(line)) = c.read_line()
        {
            let models_slice = line
                .find("\"models\":")
                .map(|i| &line[i..])
                .unwrap_or(&line);
            if let Some(loaded) = extract_json_string(models_slice, "id")
                && loaded.eq_ignore_ascii_case(model)
            {
                matches_model = true;
            }
        }
        let matches_device = match explicit_device {
            None => true,
            Some(req_dev) => {
                let device_path = oktin_daemon::daemon_device_path(&socket_path);
                oktin_daemon::read_sidecar_bounded(&device_path, 64)
                    .and_then(|s| oktin_daemon::normalize_device_label(&s))
                    .map(|active| active == req_dev || (req_dev == "gpu" && active == "hybrid"))
                    .unwrap_or(false)
            }
        };
        let matches_ctx = oktin_daemon::daemon_matches_ctx(&socket_path, explicit_ctx);
        let requested_shed_noise = std::env::var("OKTIN_SHED_NOISE").ok().as_deref() == Some("1");
        let matches_shed_noise =
            oktin_daemon::daemon_matches_shed_noise(&socket_path, requested_shed_noise);
        if matches_model && matches_device && matches_ctx && matches_shed_noise {
            existing_client = Some(c);
        } else {
            drop(c);
            let _ = stop_daemon_at_socket(&socket_path);
            #[cfg(windows)]
            thread::sleep(Duration::from_millis(250));
        }
    }

    let mut client = if let Some(c) = existing_client {
        speculation.reused();
        c
    } else {
        let (gpu_avail, gpu_name, gpu_free_mb) = detect_active_gpu_banner();
        let chosen_device =
            normalized_requested_device.unwrap_or(if gpu_avail { "gpu" } else { "cpu" });
        let effective_device = if chosen_device == "auto" {
            if gpu_avail { "gpu" } else { "cpu" }
        } else {
            chosen_device
        };
        // Default to native Q4_G64 on all devices (CPU, Hybrid, GPU) unless --bf16 is requested.
        let quant_flag = parse_flag_value(args, "--quant");
        let chosen_quant = quant_override.or(quant_flag.as_deref()).unwrap_or("q4");
        let default_ctx =
            oktin_daemon::default_max_seq(effective_device, chosen_quant, cfg!(feature = "cuda"));
        let ctx_len = oktin_daemon::resolve_max_seq(explicit_ctx, default_ctx);

        // Explicit single-line startup receipt (no silent context/device defaults).
        let profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            None,
        );
        if !quiet && !json_stream {
            if effective_device == "gpu" || effective_device == "hybrid" {
                oktin_log!(
                    LogLevel::Info,
                    "oktin-cli",
                    "run_banner",
                    "v{} {model} | {} ({}) | {} | ctx={ctx_len} | {} MB free VRAM | mode={:?}",
                    oktin_daemon::DISPLAY_VERSION,
                    gpu_name,
                    effective_device.to_uppercase(),
                    chosen_quant.to_uppercase(),
                    gpu_free_mb,
                    profile.governor_mode
                );
            } else {
                oktin_log!(
                    LogLevel::Info,
                    "oktin-cli",
                    "run_banner",
                    "v{} {model} | CPU | {} | ctx={ctx_len} | mode={:?}",
                    oktin_daemon::DISPLAY_VERSION,
                    chosen_quant.to_uppercase(),
                    profile.governor_mode
                );
            }
            if explicit_ctx.is_none() && default_ctx == 1024 {
                oktin_log!(
                    LogLevel::Info,
                    "oktin-cli",
                    "bf16_ctx_cap",
                    "context capped to ctx={ctx_len} for BF16 headroom. Pass --q4 for ctx=2048 or --ctx <n> to override."
                );
            }
        }

        match ensure_daemon_running(
            &socket_path,
            model,
            effective_device,
            chosen_quant,
            explicit_ctx,
            &speculation,
        ) {
            Ok(c) => c,
            Err(err) => {
                oktin_log!(LogLevel::Error, "oktin-cli", "daemon_start_failed", "{err}");
                process::exit(1);
            }
        }
    };

    if positional.len() > 1 {
        let prompt = positional[1..].join(" ");
        if !stream_prompt(&mut client, "run-1", model, &prompt, out_opts) {
            process::exit(1);
        }
        return;
    }

    if !io::stdin().is_terminal() {
        let mut buf = String::new();
        if io::stdin().lock().read_to_string(&mut buf).is_ok() && !buf.trim().is_empty() {
            if !stream_prompt(&mut client, "run-piped", model, buf.trim(), out_opts) {
                process::exit(1);
            }
            return;
        }
    }

    if !quiet && !json_stream {
        println!(
            "Oktin standalone ({model}) ready on {} — daemon stays warm. Type '/exit' to quit.",
            socket_path.display()
        );
    }
    let stdin = io::stdin();
    let mut turn: u64 = 0;
    loop {
        if !quiet && !json_stream {
            print!("> ");
            let _ = io::stdout().flush();
        }
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break, // EOF (Ctrl+D)
            Ok(_) => {
                let prompt = line.trim();
                if prompt.is_empty() {
                    continue;
                }
                if prompt == "/exit" || prompt == "quit" {
                    break;
                }
                turn += 1;
                let req_id = format!("run-{turn}");
                if !stream_prompt(&mut client, &req_id, model, prompt, out_opts) {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

fn cmd_default(args: &[String]) {
    let speculation = Speculation::from_args(
        args,
        &["--socket", "--system", "--draft-model", "--speculative-k"],
    );
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let quiet = args.iter().any(|a| a == "--quiet" || a == "-q");
    let json_stream = args.iter().any(|a| a == "--json-stream");
    let system_prompt = parse_flag_value(args, "--system");
    let out_opts = RunOutputOpts {
        quiet,
        json_stream,
        system: system_prompt.as_deref(),
    };

    // If stdin is piped (e.g. echo "halo" | oktin -q), run inference directly.
    if !io::stdin().is_terminal() {
        let mut buf = String::new();
        if io::stdin().lock().read_to_string(&mut buf).is_ok() && !buf.trim().is_empty() {
            let mut installed = discover_installed_models();
            installed.sort_by_key(|a| std::cmp::Reverse(a.2));
            let Some((model, _, _)) = installed.into_iter().next() else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "no_models_installed",
                    "no models installed in ~/.local/share/oktin/models/. Run: oktin pull <hf-repo>"
                );
                process::exit(1);
            };
            let (dev, quant) = if CudaDeviceInfo::detect().available && cfg!(feature = "cuda") {
                ("gpu", "q4")
            } else {
                ("cpu", "q4")
            };
            let mut client =
                match ensure_daemon_running(&socket_path, &model, dev, quant, None, &speculation) {
                    Ok(c) => c,
                    Err(err) => {
                        oktin_log!(LogLevel::Error, "oktin-cli", "daemon_start_failed", "{err}");
                        process::exit(1);
                    }
                };
            if !stream_prompt(&mut client, "piped-1", &model, buf.trim(), out_opts) {
                process::exit(1);
            }
            return;
        }
        print_usage();
        return;
    }

    let _ = socket_path;
    print_usage();
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        cmd_default(&args);
        return;
    };

    if args[1..].iter().any(|a| a == "--help" || a == "-h") {
        if print_command_help(cmd) {
            return;
        }
        print_usage();
        return;
    }

    match cmd {
        "help" | "--help" | "-h" => {
            if let Some(sub) = args.get(1) {
                if !print_command_help(sub) {
                    oktin_log!(
                        LogLevel::Error,
                        "oktin-cli",
                        "unknown_command",
                        "Unknown command '{sub}'"
                    );
                    print_usage();
                    process::exit(1);
                }
            } else {
                print_usage();
            }
        }
        "profile" => cmd_profile(),
        "doctor" => {
            if args[1..].iter().any(|a| a == "--reprobe") {
                let caps = oktin_hw::microprobe::run_bounded_microprobe(
                    oktin_hw::profile::MicroArchCaps::default(),
                );
                let cache_path = oktin_hw::microprobe::default_hw_profile_cache_path();
                let _ = oktin_hw::microprobe::save_microprobe_cache(&cache_path, "local", &caps);
                if let Some(bw) = caps.measured_bw_cpu_gbs
                    && !args[1..].iter().any(|a| a == "--json")
                {
                    println!(
                        "[probe] CPU stream bandwidth: {bw:.2} GB/s (cached at {})",
                        cache_path.display()
                    );
                }
            }
            cmd_doctor();
        }
        "up" | "serve" => cmd_up(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "embed" => {
            let Some(model) = args.get(1) else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "usage",
                    "Usage: oktin embed <model> <text> [--pooling mean|cls|last|weighted_mean] [--no-normalize] [--device auto|cpu|gpu|hybrid] [--socket <path>]"
                );
                process::exit(1);
            };
            let Some(text) = args.get(2).filter(|t| !t.starts_with("--")) else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "usage",
                    "Usage: oktin embed <model> <text> [--pooling mean|cls|last|weighted_mean] [--no-normalize] [--device auto|cpu|gpu|hybrid] [--socket <path>]"
                );
                process::exit(1);
            };
            let socket_path = parse_flag_value(&args[3..], "--socket")
                .map(PathBuf::from)
                .unwrap_or_else(default_socket_path);
            let pooling =
                parse_flag_value(&args[3..], "--pooling").unwrap_or_else(|| "mean".to_string());
            let normalize = !args[3..].iter().any(|a| a == "--no-normalize");
            let dev_opt = resolve_task_device(&args[3..], model);
            let mut client = match ensure_daemon_for_task(&socket_path, model, dev_opt, "q4") {
                Ok(c) => c,
                Err(e) => {
                    oktin_log!(LogLevel::Error, "oktin-cli", "daemon_start_failed", "{e}");
                    process::exit(1);
                }
            };
            if client
                .send_request(&Request {
                    id: "cli-embed".to_string(),
                    method: Method::Embed,
                    model: Some(model.clone()),
                    prompt: Some(text.clone()),
                    system: Some(format!("pooling={pooling};normalize={normalize}")),
                    target_id: None,
                })
                .is_ok()
                && let Ok(Some(line)) = client.read_line()
            {
                println!("{line}");
                if line.contains("\"ok\":false") {
                    process::exit(1);
                }
            } else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "embed_failed",
                    "no reply from daemon for embed request"
                );
                process::exit(1);
            }
        }
        "rerank" => {
            let Some(model) = args.get(1) else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "usage",
                    "Usage: oktin rerank <model> --query <q> --doc <d1> [--doc <d2> ...] [--device auto|cpu|gpu|hybrid] [--socket <path>]"
                );
                process::exit(1);
            };
            let query = parse_flag_value(&args[2..], "--query").unwrap_or_default();
            let mut docs = Vec::new();
            let mut i = 2usize;
            while i < args.len() {
                if args[i] == "--doc" && i + 1 < args.len() {
                    docs.push(args[i + 1].clone());
                    i += 2;
                    continue;
                }
                i += 1;
            }
            if query.is_empty() || docs.is_empty() {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "usage",
                    "Usage: oktin rerank <model> --query <q> --doc <d1> [--doc <d2> ...] [--device auto|cpu|gpu|hybrid] [--socket <path>]"
                );
                process::exit(1);
            }
            let socket_path = parse_flag_value(&args[2..], "--socket")
                .map(PathBuf::from)
                .unwrap_or_else(default_socket_path);
            let docs_json = format!(
                "{{\"documents\":[{}]}}",
                docs.iter()
                    .map(|d| format!("\"{}\"", oktin_ipc::escape_json(d)))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let dev_opt = resolve_task_device(&args[2..], model);
            let mut client = match ensure_daemon_for_task(&socket_path, model, dev_opt, "q4") {
                Ok(c) => c,
                Err(e) => {
                    oktin_log!(LogLevel::Error, "oktin-cli", "daemon_start_failed", "{e}");
                    process::exit(1);
                }
            };
            if client
                .send_request(&Request {
                    id: "cli-rerank".to_string(),
                    method: Method::Rerank,
                    model: Some(model.clone()),
                    prompt: Some(docs_json),
                    system: Some(query),
                    target_id: None,
                })
                .is_ok()
                && let Ok(Some(line)) = client.read_line()
            {
                println!("{line}");
                if line.contains("\"ok\":false") {
                    process::exit(1);
                }
            } else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "rerank_failed",
                    "no reply from daemon for rerank request"
                );
                process::exit(1);
            }
        }
        "classify" => {
            let Some(model) = args.get(1) else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "usage",
                    "Usage: oktin classify <model> <text> [--device auto|cpu|gpu|hybrid] [--socket <path>]"
                );
                process::exit(1);
            };
            let Some(text) = args.get(2).filter(|t| !t.starts_with("--")) else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "usage",
                    "Usage: oktin classify <model> <text> [--device auto|cpu|gpu|hybrid] [--socket <path>]"
                );
                process::exit(1);
            };
            let socket_path = parse_flag_value(&args[3..], "--socket")
                .map(PathBuf::from)
                .unwrap_or_else(default_socket_path);
            let dev_opt = resolve_task_device(&args[3..], model);
            let mut client = match ensure_daemon_for_task(&socket_path, model, dev_opt, "q4") {
                Ok(c) => c,
                Err(e) => {
                    oktin_log!(LogLevel::Error, "oktin-cli", "daemon_start_failed", "{e}");
                    process::exit(1);
                }
            };
            if client
                .send_request(&Request {
                    id: "cli-classify".to_string(),
                    method: Method::Classify,
                    model: Some(model.clone()),
                    prompt: Some(text.clone()),
                    system: None,
                    target_id: None,
                })
                .is_ok()
                && let Ok(Some(line)) = client.read_line()
            {
                println!("{line}");
                if line.contains("\"ok\":false") {
                    process::exit(1);
                }
            } else {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "classify_failed",
                    "no reply from daemon for classify request"
                );
                process::exit(1);
            }
        }
        "list" | "ls" | "models" => cmd_list(),
        "ps" => cmd_ps(&args[1..]),
        "stop" | "unload" => cmd_stop(&args[1..]),
        "show" => cmd_show(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "rm" => cmd_rm(&args[1..]),
        "trim" => cmd_trim(&args[1..]),
        "mode" => cmd_mode(&args[1..]),
        "tune" => cmd_tune(&args[1..]),
        "eval-kl" => cmd_eval_kl(&args[1..]),
        "launch" => cmd_launch(&args[1..]),
        "calibrate" => cmd_calibrate(&args[1..]),
        "pull" | "download" => cmd_pull(&args[1..]),
        "update" | "upgrade" => cli::update::cmd_update(&args[1..]),
        "config" => cli::update::cmd_config(&args[1..]),
        "status" => cmd_status(&args[1..]),
        "runs" => cmd_runs(&args[1..]),
        "parity" => cmd_parity(&args[1..]),
        "bench" => cmd_bench(&args[1..], ensure_daemon_running),
        "zdr" => cmd_zdr(&args[1..]),
        "health" => cmd_health(&args[1..]),
        "monitor" | "top" => cmd_monitor(&args[1..]),
        "metrics" => cmd_metrics(&args[1..]),
        "cache" => cmd_cache(&args[1..]),
        "ssd" => cli::ssd::cmd_ssd(&args[1..]),
        "schema" => cmd_schema(),
        "version" | "--version" | "-v" => {
            println!("oktin version is {}", oktin_daemon::DISPLAY_VERSION);
        }
        other => {
            if !io::stdin().is_terminal()
                && other.starts_with('-')
                && !matches!(other, "--help" | "-h" | "--version" | "-v")
            {
                cmd_default(&args);
                return;
            }
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "unknown_command",
                "Unknown command '{other}'"
            );
            print_usage();
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod daemon_timeout_tests {
    use super::daemon_start_timeout_secs;
    use oktin_hw::profile::StorageClass;

    #[test]
    fn test_daemon_start_timeout_secs() {
        assert_eq!(daemon_start_timeout_secs(StorageClass::Nvme, None), 120);
        assert_eq!(daemon_start_timeout_secs(StorageClass::SataSsd, None), 120);
        assert_eq!(daemon_start_timeout_secs(StorageClass::Ufs, None), 180);
        assert_eq!(daemon_start_timeout_secs(StorageClass::Unknown, None), 180);
        assert_eq!(daemon_start_timeout_secs(StorageClass::EmmcSd, None), 300);
        assert_eq!(
            daemon_start_timeout_secs(StorageClass::Nvme, Some("450")),
            450
        );
        assert_eq!(
            daemon_start_timeout_secs(StorageClass::EmmcSd, Some("bad")),
            300
        );
    }

    #[test]
    fn test_format_run_speed_summary_with_daemon_usage() {
        let done = r#"{"id":"1-run-1","ok":true,"event":"done","usage":{"prompt_tokens":32,"cached_tokens":0,"output_tokens":51,"ttft_ms":250}}"#;
        let out = super::format_run_speed_summary(done, 2750.0, Some(255.0), Some(2500.0), 51)
            .expect("summary should be emitted");
        assert_eq!(
            out,
            "Generated 51 tokens at 20.00 tokens/s (started in 250 ms, took 2.75s total)"
        );
    }

    #[test]
    fn test_format_run_speed_summary_with_cache_and_long_ttft() {
        let done = r#"{"id":"1-run-2","ok":true,"event":"done","usage":{"prompt_tokens":1024,"cached_tokens":512,"output_tokens":21,"ttft_ms":1450}}"#;
        let out = super::format_run_speed_summary(done, 3450.0, Some(1460.0), Some(2000.0), 21)
            .expect("summary should be emitted");
        assert_eq!(
            out,
            "Generated 21 tokens at 10.00 tokens/s (started in 1.45s, took 3.45s total, reused 512 cached prompt tokens)"
        );
    }

    #[test]
    fn test_format_run_speed_summary_single_token_and_zero_tokens() {
        let single = r#"{"id":"1-run-3","ok":true,"event":"done","usage":{"prompt_tokens":8,"cached_tokens":0,"output_tokens":1,"ttft_ms":95}}"#;
        let out = super::format_run_speed_summary(single, 98.0, Some(96.0), Some(0.0), 1)
            .expect("single-token summary should be emitted");
        assert_eq!(
            out,
            "Generated 1 token (started in 95 ms, took 0.10s total)"
        );

        let empty = r#"{"id":"1-run-4","ok":true,"event":"done","usage":{"prompt_tokens":8,"cached_tokens":0,"output_tokens":0,"ttft_ms":40}}"#;
        assert_eq!(
            super::format_run_speed_summary(empty, 40.0, None, None, 0),
            None
        );
    }

    #[test]
    fn test_format_run_speed_summary_fallback_without_usage_fields() {
        let done = r#"{"id":"1-run-5","ok":true,"event":"done"}"#;
        let out = super::format_run_speed_summary(done, 1200.0, Some(200.0), Some(1000.0), 11)
            .expect("fallback summary should use delta count and client timers");
        assert_eq!(
            out,
            "Generated 11 tokens at 10.00 tokens/s (started in 200 ms, took 1.20s total)"
        );
    }
}
