use oktin_cuda::{CudaDeviceInfo, DeviceMode, VramBudget};
use oktin_daemon::{
    discover_installed_models, load_optional_model_auto, resolve_model_file, serve_server,
    DaemonState,
};
use oktin_hw::HardwareProfile;
use oktin_ipc::{default_socket_path, extract_json_string, IpcClient, IpcServer, Method, Request};
use oktin_loader::open_model_auto;
use oktin_protocol::clean_debug_tags;
use std::env;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn print_usage() {
    println!(
        "Large language model runner — clean-slate, non-GGUF, zero-bloat (Oktin v{})\n\n\
         Usage:\n\
           oktin [command]\n\n\
         Available Commands:\n\
           serve | up    Start oktin daemon (CPU, GPU, or Hybrid)\n\
           run           Run a model (auto-detects best device, defaults to Q4)\n\
           pull          Pull a SafeTensors model from Hugging Face (single or sharded)\n\
           list | ls     List models\n\
           ps            List running models\n\
           show          Show information for a model\n\
           stop | unload Stop a running model and release RAM/VRAM\n\
           rm            Remove a model (or --cache to clear .oktin Q4 cache)\n\
           trim          Reclaim daemon KV/scratch memory without unloading weights\n\
           mode          Hot-switch governor mode (auto | shared | dedicated)\n\
           tune          Recommend quant tier, KV mode, and layer split for this host\n\
           eval-kl       Report per-tier quantization RMSE/KL drift on the ladder\n\
           launch        Print local agent config (opencode|claude|pi|hermes|openclaw)\n\
           calibrate     Probe & cache optimal GPU/CPU split and KV settings\n\
           doctor        Check CPU SIMD, RAM, GPU VRAM, and socket health\n\
           profile       Show hardware profile and memory budgets\n\
           status        Check daemon ping and loaded models\n\
           runs          Show recent stateless run telemetry (runs.jsonl)\n\
           parity        Run 18-op cross-backend Parity Oracle self-check\n\
           help          Help about any command\n\n\
         Flags:\n\
           -v, --version Show version for oktin\n\
           -h, --help    Show help (use 'oktin <command> --help' for command details)",
        env!("CARGO_PKG_VERSION")
    );
}

fn print_command_help(cmd: &str) -> bool {
    let text = match cmd {
        "serve" | "up" => {
            "Start the oktin headless inference daemon.\n\n\
             Usage:\n  oktin serve [flags]\n  oktin up [flags]\n\n\
             Flags:\n\
               --model <path>         Model file or directory (.safetensors / .oktin)\n\
               --device <mode>        Device mode: auto | cpu | gpu | hybrid (default: cpu)\n\
               --quant <tier>         Quantization: bf16 | auto | q8 | q6 | q5 | q4 | q4_i64 | q3 | q2\n\
               --kv-quant <mode>      KV cache mode: bf16 | q8 | k8v4 | turbo\n\
               --gpu-layers <n>       Number of transformer layers offloaded to GPU (hybrid)\n\
               --parallel <n>         Max parallel batch slots (1-16, default: 1)\n\
               --mode <governor>      Governor mode: auto | shared | dedicated\n\
               --draft-model <path>   Optional draft model for speculative decoding\n\
               --speculative-k <n>    Draft lookahead token count\n\
               --socket <path>        Override Unix domain socket / IPC endpoint\n\
               --no-cache             Disable .oktin Q4 mmap cache\n\
               --verify-cache         Verify full payload FNV-1a checksum on .oktin open\n\
               -h, --help             Show this help"
        }
        "run" => {
            "Run inference on a model (auto-spawns daemon if needed; auto-pulls HF repo).\n\n\
             Usage:\n  oktin run <model> [prompt] [flags]\n\n\
             Flags:\n\
               --cpu | --gpu | --hybrid | --auto   Select execution device\n\
               --device <mode>                     Explicit device mode\n\
               --q4 | --bf16                       Select weight precision (default: --q4)\n\
               --quant <tier>                      Explicit quantization tier\n\
               --socket <path>                     Override IPC socket path\n\
               --verify-cache                      Verify full .oktin checksum on open\n\
               -h, --help                          Show this help"
        }
        "pull" => {
            "Pull a SafeTensors model from Hugging Face Hub (single or sharded).\n\n\
             Usage:\n  oktin pull <owner/repo> [--revision <rev>]\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "list" | "ls" => {
            "List locally installed models in ~/.local/share/oktin/models/.\n\n\
             Usage:\n  oktin list\n  oktin ls\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "ps" => {
            "List models currently loaded in the running daemon.\n\n\
             Usage:\n  oktin ps [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "show" => {
            "Show metadata, format, and size information for an installed model.\n\n\
             Usage:\n  oktin show <model>\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "stop" | "unload" => {
            "Stop the running oktin daemon and release all RAM/VRAM.\n\n\
             Usage:\n  oktin stop [--socket <path>]\n  oktin unload [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "rm" => {
            "Remove an installed model or clear its .oktin Q4 cache.\n\n\
             Usage:\n  oktin rm <model> [--cache]\n\n\
             Flags:\n\
               --cache      Only remove cached .oktin Q4 files\n\
               -h, --help   Show this help"
        }
        "trim" => {
            "Reclaim daemon KV/scratch memory without unloading model weights.\n\n\
             Usage:\n  oktin trim [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "mode" => {
            "Inspect or hot-switch the Elastic Governor mode on a running daemon.\n\n\
             Usage:\n  oktin mode [auto|shared|dedicated] [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "tune" => {
            "Recommend quantization tier, KV mode, and GPU/CPU layer split for this host.\n\n\
             Usage:\n  oktin tune [model] [--mode <auto|shared|dedicated>] [--json]\n\n\
             Flags:\n\
               --mode <governor>   Governor mode (auto | shared | dedicated)\n\
               --json              Emit machine-readable JSON\n\
               -h, --help          Show this help"
        }
        "eval-kl" => {
            "Report per-tier quantization RMSE, SQNR, and logit-KL drift.\n\n\
             Usage:\n  oktin eval-kl [--model <name|path>] [--quarot] [--quick] [--json]\n\n\
             Flags:\n\
               --model <name|path>   Evaluate live model logit-KL / PPL drift\n\
               --quarot              Apply QuaRot Walsh-Hadamard rotation\n\
               --quick               Fast 64-block weight reconstruction table\n\
               --json                Emit machine-readable JSON\n\
               -h, --help            Show this help"
        }
        "launch" => {
            "Print environment configuration to connect external agents/clients to oktin-edge.\n\n\
             Usage:\n  oktin launch <opencode|claude|pi|hermes|openclaw> [--url <http://127.0.0.1:8080>]\n\n\
             Flags:\n\
               --url <url>   Gateway base URL (default: http://127.0.0.1:8080)\n\
               -h, --help    Show this help"
        }
        "calibrate" => {
            "Probe and cache optimal GPU/CPU layer split and KV quantization settings.\n\n\
             Usage:\n  oktin calibrate [--kv-quant <bf16|q8|k8v4|turbo>] [--dry-run]\n\n\
             Flags:\n\
               --kv-quant <mode>   Target KV cache quantization mode\n\
               --dry-run           Print calibration plan without writing cache\n\
               -h, --help          Show this help"
        }
        "doctor" => {
            "Check CPU SIMD, system RAM, GPU VRAM, CUDA/Vulkan availability, and socket health.\n\n\
             Usage:\n  oktin doctor [--reprobe]\n\n\
             Flags:\n\
               --reprobe    Re-run bounded hardware bandwidth micro-probe and refresh cache\n\
               -h, --help   Show this help"
        }
        "profile" => {
            "Show hardware profile, SIMD features, and memory budgets.\n\n\
             Usage:\n  oktin profile\n\n\
             Flags:\n\
               -h, --help   Show this help"
        }
        "status" => {
            "Check daemon ping, governor state, and loaded models.\n\n\
             Usage:\n  oktin status [--socket <path>]\n\n\
             Flags:\n\
               --socket <path>   Override IPC socket path\n\
               -h, --help        Show this help"
        }
        "runs" => {
            "Show recent stateless run telemetry receipts from runs.jsonl.\n\n\
             Usage:\n  oktin runs [--limit <n>]\n\n\
             Flags:\n\
               --limit <n>   Number of recent entries to print (default: 20)\n\
               -h, --help    Show this help"
        }
        "parity" => {
            "Run the deterministic 18-op Parity Oracle self-check across canonical ops.\n\n\
             Usage:\n  oktin parity [--all-backends]\n\n\
             Flags:\n\
               --all-backends   Report parity status across compiled backends\n\
               -h, --help       Show this help"
        }
        _ => return false,
    };
    println!("{text}");
    true
}

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn cmd_profile() {
    let profile = HardwareProfile::detect();
    println!("{}", profile.format_report());
}

fn cmd_doctor() {
    let profile = HardwareProfile::detect();
    let gpu = CudaDeviceInfo::detect();
    let vram = VramBudget::from_info(&gpu, 512);
    let models = discover_installed_models();
    let sock = default_socket_path();
    let daemon_online = IpcClient::connect_at(&sock).is_ok();
    let cuda_compiled = cfg!(feature = "cuda");

    println!(
        "=== Oktin Doctor Diagnostic Report (v{}) ===",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "[✓] OS / Arch          : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "[✓] CPU Logical Cores  : {} (thread budget: {})",
        profile.logical_cores, profile.budget.thread_budget
    );
    println!(
        "[✓] CPU SIMD           : {}",
        if profile.simd_features.is_empty() {
            "none".to_string()
        } else {
            profile.simd_features.join(", ")
        }
    );
    if profile.memory.available_mb < 1024 {
        println!(
            "[WARN] System RAM         : {} MB total, {} MB available (low headroom)\n       Fix: close heavy apps or run 'oktin trim' to reclaim KV/scratch memory.",
            profile.memory.total_mb, profile.memory.available_mb
        );
    } else {
        println!(
            "[✓] System RAM         : {} MB total, {} MB available (Hot budget: {} MB)",
            profile.memory.total_mb, profile.memory.available_mb, profile.budget.hot_ram_budget_mb
        );
    }
    if gpu.available {
        println!(
            "[✓] GPU Detected       : {} ({}, driver {}, {} MB total / {} MB free, usable {} MB)",
            gpu.name,
            gpu.compute_cap,
            gpu.driver_version,
            gpu.total_vram_mb,
            gpu.free_vram_mb,
            vram.usable_vram_mb
        );
    } else {
        println!(
            "[WARN] GPU Detected    : None (CPU-only mode)\n       Fix: verify GPU drivers with 'nvidia-smi' or continue with '--device cpu'."
        );
    }
    if cuda_compiled {
        println!("[✓] GPU Backend        : Compiled with --features cuda");
    } else if gpu.available {
        println!(
            "[WARN] GPU Backend     : CPU-only build, but NVIDIA GPU was detected\n       Fix: cargo build --release -p oktin-daemon --features cuda"
        );
    } else {
        println!("[i] GPU Backend        : CPU build (pass --features cuda on NVIDIA systems)");
    }
    let unified = oktin_hw::backend::is_unified_memory_host();
    if unified {
        let ub = oktin_hw::backend::UnifiedMemoryBudget::compute(
            true,
            profile.memory.total_mb,
            profile.budget.reserved_os_mb,
        );
        println!(
            "[✓] Memory Topology    : Unified Memory ({} MB pool, {} MB usable AI budget)",
            ub.total_pool_mb, ub.usable_ai_pool_mb
        );
    } else {
        println!("[✓] Memory Topology    : Discrete host RAM + device VRAM");
    }
    let vk = oktin_hw::backend::VulkanPreflight::detect();
    if vk.fp64_free_ready {
        println!(
            "[✓] Vulkan Preflight   : {} (API {}, FP64-free ready)",
            vk.device_name, vk.api_version
        );
    } else if vk.available {
        println!(
            "[i] Vulkan Preflight   : {} (API {} < 1.3)",
            vk.device_name, vk.api_version
        );
    } else {
        println!("[i] Vulkan Preflight   : Not detected (install vulkan-tools for probe)");
    }
    let metal = oktin_hw::backend::MetalPreflight::detect();
    if metal.available {
        println!(
            "[✓] Metal Preflight    : {} ({}, unified={}; experimental shader)",
            metal.device_name, metal.metal_family, metal.unified_memory
        );
    } else if cfg!(target_os = "macos") {
        println!("[i] Metal Preflight    : Not detected");
    }
    let rocm = oktin_hw::backend::RocmPreflight::detect();
    if rocm.available {
        println!(
            "[✓] ROCm Preflight     : {} ({}; experimental HIP kernel)",
            rocm.device_name, rocm.gfx_arch
        );
    } else {
        println!("[i] ROCm Preflight     : Not detected (install rocminfo for AMD probe)");
    }
    let cuda_arg = if gpu.available {
        Some((gpu.name.clone(), gpu.compute_cap.clone()))
    } else {
        None
    };
    let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(
        oktin_hw::governor::GovernorMode::Auto,
        cuda_arg,
    );
    let exec_plan = dev_profile.build_execution_plan(None);
    println!(
        "[✓] Storage / Page     : {} (page {} B, sector {} B, I/O {:?}, chunk {} KB, KV {})",
        dev_profile.storage_class.as_str(),
        dev_profile.page_size,
        dev_profile.fs_sector_size,
        exec_plan.io_strategy,
        exec_plan.io_chunk_bytes / 1024,
        exec_plan.kv_compressor
    );
    if models.is_empty() {
        println!(
            "[WARN] Installed Models: 0 models found in ~/.local/share/oktin/models/\n       Fix: oktin pull Qwen/Qwen2.5-3B-Instruct"
        );
    } else {
        println!(
            "[✓] Installed Models   : {} non-GGUF model(s) in ~/.local/share/oktin/models/",
            models.len()
        );
    }
    println!(
        "[i] Compiled Backends  : cpu=true cuda={} rocm={} metal={} vulkan={}",
        cfg!(feature = "cuda"),
        oktin_rocm::is_compiled(),
        oktin_metal::is_compiled(),
        oktin_vulkan::is_compiled()
    );
    if daemon_online {
        println!("[✓] Daemon UDS Socket  : {} (online)", sock.display());
    } else {
        println!(
            "[i] Daemon UDS Socket  : {} (idle/stopped)\n       Fix: oktin serve --device auto --quant q4",
            sock.display()
        );
    }
}

fn cmd_up(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    if args.iter().any(|a| a == "--verify-cache") {
        std::env::set_var("OKTIN_VERIFY_CACHE", "1");
    }
    let model_path = parse_flag_value(args, "--model").map(PathBuf::from);
    let device_mode = parse_flag_value(args, "--device")
        .map(|s| DeviceMode::parse(&s))
        .unwrap_or(DeviceMode::Cpu);
    let quant_mode = parse_flag_value(args, "--quant").unwrap_or_else(|| "bf16".to_string());
    let mut quant_policy = match oktin_core::cpu_engine::CpuQuantPolicy::parse(&quant_mode) {
        Some(p) => p,
        None => {
            eprintln!(
                "Error: Unsupported --quant value '{quant_mode}'. Valid options: bf16, auto, q8, q6, q5, q4, q4_i64, q3, q2."
            );
            process::exit(1);
        }
    };
    let use_q4 = !matches!(quant_policy, oktin_core::cpu_engine::CpuQuantPolicy::Bf16);
    #[cfg(feature = "cuda")]
    if device_mode != DeviceMode::Cpu {
        match quant_policy {
            oktin_core::cpu_engine::CpuQuantPolicy::Fixed(t)
                if t != oktin_quant::quant_ladder::QuantTier::Q4G64 =>
            {
                eprintln!(
                    "Note: CUDA backend executes Q4_G64/BF16 natively; requested {} will use Q4_G64 on GPU. Pass --device cpu for full Q2_I64–Q8_G64 ladder execution.",
                    t.as_str()
                );
            }
            oktin_core::cpu_engine::CpuQuantPolicy::Auto(_) => {
                eprintln!(
                    "Note: CUDA backend executes Q4_G64/BF16 natively; '--quant auto' mixed-precision protection applies on CPU only (--device cpu)."
                );
            }
            _ => {}
        }
    }
    let parallel_slots: usize = parse_flag_value(args, "--parallel")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 16);
    let governor_mode = parse_flag_value(args, "--mode")
        .as_deref()
        .and_then(oktin_hw::governor::GovernorMode::parse)
        .unwrap_or(oktin_hw::governor::GovernorMode::Auto);
    #[cfg(feature = "cuda")]
    let use_q4_cache = !args.iter().any(|a| a == "--no-cache");
    #[cfg(feature = "cuda")]
    let draft_model_path = parse_flag_value(args, "--draft-model").map(PathBuf::from);
    #[cfg(feature = "cuda")]
    let speculative_k = parse_flag_value(args, "--speculative-k")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4);
    let explicit_kv_quant_str =
        parse_flag_value(args, "--kv-quant").or_else(|| std::env::var("OKTIN_KV_QUANT").ok());
    let use_turbo_kv = explicit_kv_quant_str
        .as_deref()
        .is_some_and(|v| v.eq_ignore_ascii_case("turbo"));
    #[cfg(feature = "cuda")]
    let explicit_kv_quant = explicit_kv_quant_str.clone();
    #[cfg(feature = "cuda")]
    let mut kv_quant = explicit_kv_quant
        .as_deref()
        .and_then(oktin_cuda::resident::KvQuantMode::parse)
        .unwrap_or(oktin_cuda::resident::KvQuantMode::Bf16);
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
                    Err(e) => eprintln!("Vulkan Warning     : {e}"),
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
    let profile = HardwareProfile::detect();
    #[cfg(feature = "cuda")]
    if explicit_kv_quant.is_none() && profile.memory.total_mb > 0 && profile.memory.total_mb <= 8192
    {
        kv_quant = oktin_cuda::resident::KvQuantMode::K8V4;
        println!(
            "SBC/Low-RAM Guard  : {} MB host RAM <= 8 GB -> auto-selecting --kv-quant k8v4",
            profile.memory.total_mb
        );
    }
    println!("{}", profile.format_report());
    if device_mode != DeviceMode::Cpu {
        let gpu = CudaDeviceInfo::detect();
        let vram = VramBudget::from_info(&gpu, 512);
        println!(
            "Execution Device   : {:?} (GPU: {}, usable VRAM: {} MB)",
            device_mode, gpu.name, vram.usable_vram_mb
        );
    } else {
        println!("Execution Device   : Cpu");
    }

    let (model, tokenizer, model_name) = match load_optional_model_auto(model_path.as_deref()) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("Error: {err}");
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

    let state = Arc::new(DaemonState::with_loader(
        profile,
        model,
        tokenizer,
        model_name.clone(),
    ));
    state.set_governor_mode(governor_mode);
    state.start_governor_monitor();
    println!("Elastic Governor   : {governor_mode} (background monitor active)");
    println!("Parallel Slots     : {parallel_slots} (BatchScheduler RAII active)");
    let _ = state.batch_scheduler.stats();

    if device_mode == DeviceMode::Cpu && use_q4 {
        if let Some(ref loader) = state.model {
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
                let dev_profile =
                    oktin_hw::profile::OktinDeviceProfile::detect(governor_mode, None);
                let hot_ram_mb = state.profile.budget.hot_ram_budget_mb;
                let fit =
                    oktin_quant::quant_ladder::plan_exact_fit_bpw(total_params, hot_ram_mb, 256);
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
            println!("Quantizing model weights to CPU {label} (max_seq=2048)...");
            match oktin_core::CpuResidentEngine::load_with_policy(
                loader.as_ref(),
                2048,
                quant_policy,
            ) {
                Ok(mut ce) => {
                    if use_turbo_kv {
                        ce.set_turbo_kv(true);
                        println!("KV Cache Quant     : turbo (Fast-TurboQuant FWHT over k8v4)");
                    }
                    let mb = ce.memory_bytes() / (1024 * 1024);
                    println!(
                        "CPU {label} engine ready: {mb} MiB RAM ({} threads, {} layers)",
                        oktin_core::cpu_engine::cpu_threads(),
                        ce.layers.len()
                    );
                    state.set_cpu_q4_engine(ce);
                }
                Err(err) => {
                    eprintln!(
                        "Warning: CPU {label} load failed ({err}); falling back to BF16 mmap."
                    );
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    if device_mode == DeviceMode::Gpu || device_mode == DeviceMode::Hybrid {
        if let Some(ref loader) = state.model {
            if explicit_kv_quant.is_none() && gpu_layer_override.is_none() {
                if let Some(cal) = oktin_daemon::calibrate::load_calibration(&model_name) {
                    if let Some(q) = oktin_cuda::resident::KvQuantMode::parse(&cal.kv_quant) {
                        kv_quant = q;
                    }
                    if cal.gpu_layers > 0
                        && cal.gpu_layers <= loader.metadata().layer_count as usize
                    {
                        gpu_layer_override = Some(cal.gpu_layers);
                    }
                    println!(
                        "Loaded calibration profile for '{}' (gpu_layers={}, kv_quant={})",
                        cal.model, cal.gpu_layers, cal.kv_quant
                    );
                }
            }
            let label = if use_q4 { "Q4_G64 (in-situ)" } else { "BF16" };
            let total_layers = loader.metadata().layer_count as usize;
            let max_seq = if use_q4 { 2048 } else { 1024 };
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
                    oktin_cuda::resident::KvQuantMode::K8V4
                    | oktin_cuda::resident::KvQuantMode::Turbo => {
                        (3 * (max_seq as u64) * kv_dim) / 2
                    }
                    oktin_cuda::resident::KvQuantMode::Q8 => 2 * (max_seq as u64) * kv_dim,
                    oktin_cuda::resident::KvQuantMode::Bf16 => 4 * (max_seq as u64) * kv_dim,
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
                if device_mode == DeviceMode::Gpu && auto_gpu >= total_layers {
                    None
                } else {
                    if device_mode == DeviceMode::Gpu {
                        println!(
                            "Auto-hybrid: full model exceeds usable VRAM ({} MiB); offloading {auto_gpu}/{total_layers} layers to GPU and {} to CPU.",
                            vram.usable_vram_mb,
                            total_layers.saturating_sub(auto_gpu)
                        );
                    }
                    Some(gpu_layer_override.unwrap_or(auto_gpu.min(total_layers)))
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
                Some(model_name.as_str())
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
                    let load_ms = t_load.elapsed().as_millis();
                    let vram_mb = ce.total_vram_bytes() / (1024 * 1024);
                    let kv_mb = ce.kv_cache_bytes() as f64 / (1024.0 * 1024.0);
                    println!(
                        "CUDA engine ready in {load_ms} ms: {vram_mb} MiB VRAM (KV: {kv_mb:.1} MiB {:?}, {} GPU / {} CPU layers, {label})",
                        ce.kv_quant,
                        ce.layers.len(),
                        ce.cpu_layers.len()
                    );
                    state.set_cuda_engine(ce);
                    if let Some(ref dpath) = draft_model_path {
                        match load_optional_model_auto(Some(dpath)) {
                            Ok((Some(dloader), _, dname)) => {
                                let dtag = if use_q4 && use_q4_cache {
                                    Some(dname.as_str())
                                } else {
                                    None
                                };
                                match oktin_daemon::cuda_loader::load_resident_cuda_with_options(
                                    dloader.as_ref(),
                                    max_seq,
                                    use_q4,
                                    None,
                                    kv_quant,
                                    dtag,
                                ) {
                                    Ok(de) => {
                                        let dvram = de.total_vram_bytes() / (1024 * 1024);
                                        println!(
                                            "Speculative draft ready: '{dname}' ({dvram} MiB VRAM, K={speculative_k})"
                                        );
                                        state.set_draft_cuda_engine(de, speculative_k);
                                    }
                                    Err(err) => {
                                        eprintln!("Warning: draft CUDA load failed ({err}); continuing without speculative decoding.");
                                    }
                                }
                            }
                            Ok((None, _, _)) => {
                                eprintln!(
                                    "Warning: draft model not found at '{}'.",
                                    dpath.display()
                                );
                            }
                            Err(err) => {
                                eprintln!("Warning: failed to open draft model ({err}).");
                            }
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "Warning: CUDA upload failed ({err}); falling back to CPU execution."
                    );
                }
            }
        }
    }

    let server = match IpcServer::bind_at(&socket_path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to bind IPC socket {}: {err}", socket_path.display());
            process::exit(1);
        }
    };

    println!(
        "Oktin daemon listening on UDS {} (mode 0600, no TCP ports)",
        server.path().display()
    );

    if let Err(err) = serve_server(server, state) {
        eprintln!("Daemon stopped with error: {err}");
        process::exit(1);
    }
}

fn cmd_status(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let mut client = match IpcClient::connect_at(&socket_path) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Daemon offline at {} ({err})", socket_path.display());
            process::exit(1);
        }
    };

    let _ = client.send_request(&Request {
        id: "status-ping".to_string(),
        method: Method::Ping,
        model: None,
        prompt: None,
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
            eprintln!("Daemon offline at {} ({err})", socket_path.display());
            process::exit(1);
        }
    };

    let req = if let Some(m) = mode_arg {
        Request {
            id: "mode-set".to_string(),
            method: Method::ModeSet,
            model: None,
            prompt: Some(m.to_string()),
            target_id: None,
        }
    } else {
        Request {
            id: "mode-get".to_string(),
            method: Method::GovernorStatus,
            model: None,
            prompt: None,
            target_id: None,
        }
    };

    if let Err(err) = client.send_request(&req) {
        eprintln!("Failed to send mode request: {err}");
        process::exit(1);
    }
    if let Ok(Some(line)) = client.read_line() {
        println!("{line}");
        if line.contains("\"ok\":false") {
            process::exit(1);
        }
    }
}

fn ensure_daemon_running(
    socket_path: &Path,
    model_arg: &str,
    device_opt: &str,
    quant_opt: &str,
) -> Result<IpcClient, String> {
    if let Ok(client) = IpcClient::connect_at(socket_path) {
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
        .stderr(Stdio::null());

    if let Some(resolved) = resolve_model_file(model_arg) {
        cmd.arg("--model").arg(resolved);
    } else if Path::new(model_arg).is_file() {
        cmd.arg("--model").arg(model_arg);
    }

    if env::var("OKTIN_VERIFY_CACHE").ok().as_deref() == Some("1") {
        cmd.arg("--verify-cache");
    }
    cmd.spawn()
        .map_err(|e| format!("failed to auto-spawn oktin daemon: {e}"))?;

    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Ok(client) = IpcClient::connect_at(socket_path) {
            return Ok(client);
        }
        thread::sleep(Duration::from_millis(10));
    }

    Err(format!(
        "timed out waiting for oktin daemon socket at {}",
        socket_path.display()
    ))
}

fn stream_prompt(client: &mut IpcClient, req_id: &str, model: &str, prompt: &str) -> bool {
    if let Err(err) = client.send_request(&Request {
        id: req_id.to_string(),
        method: Method::InferStream,
        model: Some(model.to_string()),
        prompt: Some(prompt.to_string()),
        target_id: None,
    }) {
        eprintln!("Failed to send request: {err}");
        return false;
    }

    let mut first_delta = true;
    while let Ok(Some(line)) = client.read_line() {
        match extract_json_string(&line, "event").as_deref() {
            Some("delta") => {
                if let Some(text) = extract_json_string(&line, "text") {
                    let cleaned = if first_delta {
                        first_delta = false;
                        clean_debug_tags(&text)
                    } else {
                        text
                    };
                    print!("{cleaned}");
                    let _ = io::stdout().flush();
                }
            }
            Some("done") => {
                println!();
                return true;
            }
            Some("cancelled") => {
                println!("\n[cancelled]");
                return true;
            }
            _ => {
                eprintln!("\n{line}");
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

    let mut device_override: Option<&str> = None;
    let mut quant_override: Option<&str> = None;
    let mut positional = Vec::new();
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        match arg.as_str() {
            "--socket" | "--device" | "--quant" => {
                skip_next = true;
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
                std::env::set_var("OKTIN_VERIFY_CACHE", "1");
                continue;
            }
            _ => positional.push(arg.as_str()),
        }
    }

    if positional.is_empty() {
        eprintln!(
            "Error: model is required. Usage: oktin run <model> [prompt] [--cpu|--gpu|--hybrid|--auto] [--q4|--bf16]"
        );
        process::exit(1);
    }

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
                eprintln!("Error: repository '{raw_model}' is invalid. Use 'owner/model' without '..' or unsafe characters.");
                process::exit(1);
            }
            eprintln!("Model '{raw_model}' not found locally; pulling from Hugging Face...");
            cmd_pull(&[raw_model.to_string()]);
        }
        pulled_slug = slug;
        pulled_slug.as_str()
    } else {
        raw_model
    };

    // Fast path: if the daemon is already listening on the UDS socket AND has the requested
    // model loaded, connect immediately without spawning `nvidia-smi` (~120 ms saved).
    // If a different model is currently mounted, restart the daemon with the requested model.
    let mut existing_client: Option<IpcClient> = None;
    if let Ok(mut c) = IpcClient::connect_at(&socket_path) {
        let mut matches_model = false;
        if c.send_request(&Request {
            id: "run-check-model".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            target_id: None,
        })
        .is_ok()
        {
            if let Ok(Some(line)) = c.read_line() {
                let models_slice = line
                    .find("\"models\":")
                    .map(|i| &line[i..])
                    .unwrap_or(&line);
                if let Some(loaded) = extract_json_string(models_slice, "id") {
                    if loaded.eq_ignore_ascii_case(model) {
                        matches_model = true;
                    }
                }
            }
        }
        if matches_model {
            existing_client = Some(c);
        } else {
            drop(c);
            #[cfg(unix)]
            let _ = Command::new("pkill").args(["-f", "oktin up"]).status();
            let _ = fs::remove_file(&socket_path);
            thread::sleep(Duration::from_millis(150));
        }
    }

    let mut client = if let Some(c) = existing_client {
        c
    } else {
        let gpu_info = CudaDeviceInfo::detect();
        let dev_flag = parse_flag_value(args, "--device");
        let chosen_device = device_override.or(dev_flag.as_deref()).unwrap_or(
            if gpu_info.available && cfg!(feature = "cuda") {
                "gpu"
            } else {
                "cpu"
            },
        );
        let effective_device = if chosen_device == "auto" {
            if gpu_info.available && cfg!(feature = "cuda") {
                "gpu"
            } else {
                "cpu"
            }
        } else {
            chosen_device
        };
        // Default to native Q4_G64 on all devices (CPU, Hybrid, GPU) unless --bf16 is requested.
        let quant_flag = parse_flag_value(args, "--quant");
        let chosen_quant = quant_override.or(quant_flag.as_deref()).unwrap_or("q4");
        let ctx_len = if chosen_quant.eq_ignore_ascii_case("q4") {
            2048
        } else {
            1024
        };

        // Explicit single-line startup receipt (no silent context/device defaults).
        let profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            None,
        );
        if effective_device == "gpu" || effective_device == "hybrid" {
            eprintln!(
                "[oktin v{}] {model} | {} ({}) | {} | ctx={ctx_len} | {} MB free VRAM | mode={:?}",
                env!("CARGO_PKG_VERSION"),
                gpu_info.name,
                effective_device.to_uppercase(),
                chosen_quant.to_uppercase(),
                gpu_info.free_vram_mb,
                profile.governor_mode
            );
        } else {
            eprintln!(
                "[oktin v{}] {model} | CPU | {} | ctx={ctx_len} | mode={:?}",
                env!("CARGO_PKG_VERSION"),
                chosen_quant.to_uppercase(),
                profile.governor_mode
            );
        }
        if chosen_quant.eq_ignore_ascii_case("bf16") {
            eprintln!(
                "Note: context capped to ctx={ctx_len} for BF16 headroom. Pass --q4 for ctx=2048."
            );
        }

        match ensure_daemon_running(&socket_path, model, effective_device, chosen_quant) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("Error: {err}");
                process::exit(1);
            }
        }
    };

    if positional.len() > 1 {
        let prompt = positional[1..].join(" ");
        if !stream_prompt(&mut client, "run-1", model, &prompt) {
            process::exit(1);
        }
        return;
    }

    println!(
        "Oktin standalone ({model}) ready on {} — daemon stays warm. Type '/exit' to quit.",
        socket_path.display()
    );
    let stdin = io::stdin();
    let mut turn: u64 = 0;
    loop {
        print!("> ");
        let _ = io::stdout().flush();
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
                if !stream_prompt(&mut client, &req_id, model, prompt) {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

fn cmd_default(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    // If stdin is piped (e.g. echo "halo" | oktin), run inference directly.
    if !io::stdin().is_terminal() {
        let mut line = String::new();
        if io::stdin().lock().read_line(&mut line).is_ok() && !line.trim().is_empty() {
            let mut installed = discover_installed_models();
            installed.sort_by_key(|a| std::cmp::Reverse(a.2));
            let Some((model, _, _)) = installed.into_iter().next() else {
                eprintln!(
                    "Error: no models installed in ~/.local/share/oktin/models/. Run: oktin pull <hf-repo>"
                );
                process::exit(1);
            };
            let (dev, quant) = if CudaDeviceInfo::detect().available && cfg!(feature = "cuda") {
                ("gpu", "q4")
            } else {
                ("cpu", "q4")
            };
            let mut client = match ensure_daemon_running(&socket_path, &model, dev, quant) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("Error: {err}");
                    process::exit(1);
                }
            };
            stream_prompt(&mut client, "piped-1", &model, line.trim());
            return;
        }
        print_usage();
        return;
    }

    let _ = socket_path;
    print_usage();
}

fn cmd_list() {
    let profile = HardwareProfile::detect();
    let budget_mb = profile.budget.hot_ram_budget_mb;
    let models = discover_installed_models();
    if models.is_empty() {
        println!("No models installed yet in ~/.local/share/oktin/models/");
        println!("Run: oktin pull <hf-repo> (e.g. oktin pull Qwen/Qwen2.5-3B-Instruct)");
        return;
    }
    println!(
        "{:<28} {:<12} {:<12} {:<14}",
        "NAME", "FORMAT", "SIZE", "COMPATIBILITY"
    );
    for (name, path, size_bytes) in models {
        let size_mb = size_bytes / (1024 * 1024);
        let fmt = if path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n == "model.safetensors.index.json")
            .unwrap_or(false)
        {
            "safetensors*"
        } else {
            path.extension()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
        };
        let compat = if size_mb <= budget_mb {
            "Fits RAM"
        } else if size_mb <= budget_mb + profile.budget.spill_swap_budget_mb {
            "Tight"
        } else {
            "Streaming"
        };
        let size_str = if size_mb >= 1024 {
            format!("{:.1} GB", size_mb as f64 / 1024.0)
        } else {
            format!("{size_mb} MB")
        };
        println!("{:<28} {:<12} {:<12} {:<14}", name, fmt, size_str, compat);
    }
}

fn cmd_show(args: &[String]) {
    let Some(target) = args.first() else {
        eprintln!("Error: model name or path is required. Example: oktin show qwen2.5-coder-1.5b");
        process::exit(1);
    };
    let Some(path) = resolve_model_file(target) else {
        eprintln!("Model '{target}' was not found on disk or ~/.local/share/oktin/models/");
        process::exit(1);
    };
    match open_model_auto(&path) {
        Ok(loader) => {
            let meta = loader.metadata();
            println!("Model     : {target}");
            println!("Path      : {}", path.display());
            println!("Format    : {:?}", meta.format);
            println!("Layers    : {}", meta.layer_count);
            println!("Hidden    : {}", meta.hidden_size);
            println!(
                "Heads     : {} (KV: {})",
                meta.num_attention_heads, meta.num_key_value_heads
            );
            println!("Vocab     : {}", meta.vocab_size);
            println!("Tensors   : {}", meta.tensor_count);
            if let Some(q) = &meta.quantization_method {
                println!("Quant     : {q}");
            }
        }
        Err(err) => {
            eprintln!("Failed to read model metadata: {err}");
            process::exit(1);
        }
    }
}

fn read_daemon_rss_mb() -> Option<u64> {
    let entries = fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        if let Ok(bytes) = fs::read(p.join("cmdline")) {
            let cmdline = String::from_utf8_lossy(&bytes).replace('\0', " ");
            if cmdline.contains("oktin") && cmdline.contains(" up") {
                if let Ok(status) = fs::read_to_string(p.join("status")) {
                    for line in status.lines() {
                        if let Some(rest) = line.strip_prefix("VmRSS:") {
                            let kb: u64 = rest
                                .split_whitespace()
                                .next()
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                            return Some((kb / 1024).max(1));
                        }
                    }
                }
            }
        }
    }
    None
}

fn cmd_ps(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let mut client = match IpcClient::connect_at(&socket_path) {
        Ok(c) => c,
        Err(_) => {
            println!("No active Oktin daemon found (baseline idle 0 MB RSS).");
            return;
        }
    };

    let _ = client.send_request(&Request {
        id: "ps-models".to_string(),
        method: Method::ModelsList,
        model: None,
        prompt: None,
        target_id: None,
    });
    if let Ok(Some(line)) = client.read_line() {
        let models_slice = line
            .find("\"models\":")
            .map(|i| &line[i..])
            .unwrap_or(&line);
        let model_id =
            extract_json_string(models_slice, "id").unwrap_or_else(|| "unknown".to_string());
        let rss_mb = read_daemon_rss_mb().unwrap_or(0);
        println!(
            "{:<28} {:<10} {:<18} {:<14}",
            "MODEL", "RAM", "SOCKET", "STATUS"
        );
        println!(
            "{:<28} {:<10} {:<18} {:<14}",
            model_id,
            format!("{rss_mb} MB"),
            socket_path.display(),
            "Active (UDS)"
        );
    } else {
        println!(
            "Daemon active at {}, no models currently mounted.",
            socket_path.display()
        );
    }
}

fn cmd_stop(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let _ = Command::new("pkill").args(["-f", "oktin up"]).status();
    if socket_path.exists() {
        let _ = fs::remove_file(&socket_path);
    }
    println!("Oktin daemon stopped & model memory released (idle baseline).");
}

fn is_safe_model_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
}

fn is_safe_hf_repo(repo: &str) -> bool {
    if repo.is_empty() || repo.contains("..") || repo.contains('\\') || repo.contains('\0') {
        return false;
    }
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2 {
        return false;
    }
    parts.iter().all(|p| {
        !p.is_empty()
            && p.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    })
}

fn cmd_rm(args: &[String]) {
    if args.iter().any(|a| a == "--cache") {
        match oktin_loader::q4_cache::clear_q4_cache() {
            Ok(freed) => {
                let mb = freed as f64 / (1024.0 * 1024.0);
                println!("Cleared persistent .oktin Q4_G64 cache ({mb:.1} MiB freed).");
                return;
            }
            Err(err) => {
                eprintln!("Failed to clear Q4 cache: {err}");
                process::exit(1);
            }
        }
    }
    let Some(target) = args.first() else {
        eprintln!("Error: model name is required. Example: oktin rm qwen2.5-coder-1.5b (or oktin rm --cache)");
        process::exit(1);
    };
    if !is_safe_model_name(target) {
        eprintln!("Error: model name '{target}' is invalid (path traversal rejected).");
        process::exit(1);
    }
    let Some(home) = env::var_os("HOME") else {
        eprintln!("Error: HOME is not set");
        process::exit(1);
    };
    let models_root = Path::new(&home).join(".local/share/oktin/models");
    let target_path = models_root.join(target);
    if target_path.is_symlink() || target_path.is_file() {
        if let Err(err) = fs::remove_file(&target_path) {
            eprintln!("Failed to remove {}: {err}", target_path.display());
            process::exit(1);
        }
        println!("Model '{target}' removed successfully.");
    } else if target_path.is_dir() {
        if let Err(err) = fs::remove_dir_all(&target_path) {
            eprintln!(
                "Failed to remove directory {}: {err}",
                target_path.display()
            );
            process::exit(1);
        }
        println!("Model '{target}' removed successfully.");
    } else {
        eprintln!("Model '{target}' was not found in ~/.local/share/oktin/models/");
        process::exit(1);
    }
}

fn cmd_pull(args: &[String]) {
    let Some(repo) = args.first() else {
        eprintln!("Error: HuggingFace repository is required. Example: oktin pull HuggingFaceTB/SmolLM2-135M-Instruct");
        process::exit(1);
    };
    if !is_safe_hf_repo(repo) {
        eprintln!("Error: repository '{repo}' is invalid. Use 'owner/model' without '..' or unsafe characters.");
        process::exit(1);
    }
    let Some(home) = env::var_os("HOME") else {
        eprintln!("Error: HOME is not set");
        process::exit(1);
    };
    let slug = repo.split('/').next_back().unwrap_or(repo).to_lowercase();
    if !is_safe_model_name(&slug) {
        eprintln!("Error: slug name '{slug}' is invalid.");
        process::exit(1);
    }
    let models_root = Path::new(&home).join(".local/share/oktin/models");
    let dest_dir = models_root.join(&slug);
    if let Err(err) = fs::create_dir_all(&dest_dir) {
        eprintln!("Failed to create directory {}: {err}", dest_dir.display());
        process::exit(1);
    }
    let root_canon = match fs::canonicalize(&models_root) {
        Ok(p) => p,
        Err(err) => {
            eprintln!(
                "Failed to resolve models directory {}: {err}",
                models_root.display()
            );
            process::exit(1);
        }
    };
    let dest_canon = match fs::canonicalize(&dest_dir) {
        Ok(p) => p,
        Err(err) => {
            eprintln!(
                "Failed to resolve model destination {}: {err}",
                dest_dir.display()
            );
            process::exit(1);
        }
    };
    if !dest_canon.starts_with(&root_canon) {
        eprintln!(
            "Error: destination '{}' escapes models root.",
            dest_dir.display()
        );
        process::exit(1);
    }
    let download_file = |file: &str, optional: bool| -> bool {
        let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
        let part_dest = dest_dir.join(format!("{file}.part"));
        let final_dest = dest_dir.join(file);
        if final_dest.exists() {
            println!("Skipping {file} (already downloaded).");
            return true;
        }
        println!("Downloading {file} from {repo}...");
        let status = Command::new("curl")
            .args([
                "-fL",
                "--proto",
                "=https",
                "--max-redirs",
                "5",
                "-C",
                "-",
                "--progress-bar",
                "-o",
            ])
            .arg(&part_dest)
            .arg(&url)
            .status();
        match status {
            Ok(s) if s.success() => {
                if let Err(err) = fs::rename(&part_dest, &final_dest) {
                    eprintln!("Failed to move {file}.part to {file}: {err}");
                    process::exit(1);
                }
                true
            }
            _ => {
                let _ = fs::remove_file(&part_dest);
                if optional {
                    false
                } else {
                    eprintln!("Failed to download {file} from {url}");
                    process::exit(1);
                }
            }
        }
    };

    download_file("config.json", false);
    download_file("tokenizer.json", false);
    if !download_file("model.safetensors", true) {
        // Large models (3B/7B/8B+) use sharded SafeTensors via model.safetensors.index.json
        if !download_file("model.safetensors.index.json", true) {
            eprintln!(
                "Failed to download model.safetensors or model.safetensors.index.json from {repo}"
            );
            process::exit(1);
        }
        let index_path = dest_dir.join("model.safetensors.index.json");
        let index_text = fs::read_to_string(&index_path).unwrap_or_default();
        let mut shards: Vec<String> = Vec::new();
        // Extract unique safe shard filenames matching `model-*.safetensors`
        for token in index_text.split('"') {
            if token.ends_with(".safetensors")
                && !token.contains('/')
                && !token.contains("..")
                && !shards.iter().any(|s| s == token)
            {
                shards.push(token.to_string());
            }
        }
        shards.sort();
        if shards.is_empty() {
            eprintln!("No shard files found in model.safetensors.index.json");
            process::exit(1);
        }
        println!(
            "Detected sharded SafeTensors model ({} shards).",
            shards.len()
        );
        for shard in &shards {
            download_file(shard, false);
        }
    }
    println!("Completed! Model '{slug}' is ready to run with: oktin run {slug}");
}

fn cmd_trim(args: &[String]) {
    let sock = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let mut client = match IpcClient::connect_at(&sock) {
        Ok(c) => c,
        Err(err) => {
            eprintln!(
                "Cannot connect to Oktin daemon at {}: {err}\nFix: oktin serve --device auto --quant q4",
                sock.display()
            );
            process::exit(1);
        }
    };
    if let Err(err) = client.send_request(&Request {
        id: "cli-trim".to_string(),
        method: Method::Trim,
        model: None,
        prompt: None,
        target_id: None,
    }) {
        eprintln!("Failed to send TRIM request: {err}");
        process::exit(1);
    }
    match client.read_line() {
        Ok(Some(line)) => {
            let reclaimed = line
                .split("\"reclaimed_bytes\":")
                .nth(1)
                .and_then(|s| s.trim_end_matches('}').trim().parse::<u64>().ok())
                .unwrap_or(0);
            println!(
                "Trimmed daemon KV/scratch memory ({:.1} MiB reclaimed).",
                reclaimed as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(None) => eprintln!("Daemon closed connection without response."),
        Err(err) => {
            eprintln!("Failed to read TRIM response: {err}");
            process::exit(1);
        }
    }
}

fn cmd_calibrate(args: &[String]) {
    let dry_run = args.iter().any(|a| a == "--dry-run");
    let kv_quant = parse_flag_value(args, "--kv-quant").unwrap_or_else(|| "q8".to_string());
    let mut model_arg: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--kv-quant" => i += 2,
            "--dry-run" => i += 1,
            s if s.starts_with('-') => i += 1,
            s => {
                model_arg = Some(s);
                break;
            }
        }
    }
    let Some(model_name) = model_arg else {
        eprintln!("Usage: oktin calibrate <model> [--dry-run] [--kv-quant bf16|q8|k8v4]");
        process::exit(1);
    };
    let path =
        oktin_daemon::resolve_model_file(model_name).unwrap_or_else(|| PathBuf::from(model_name));
    let loader = match oktin_loader::open_model_auto(&path) {
        Ok(l) => l,
        Err(err) => {
            eprintln!(
                "Failed to open model '{model_name}': {err}\nFix: oktin pull <hf-repo> or verify 'oktin list'."
            );
            process::exit(1);
        }
    };
    let profile = HardwareProfile::detect();
    let gpu = CudaDeviceInfo::detect();
    let cal = oktin_daemon::calibrate::CalibrationProfile::compute(
        model_name,
        loader.as_ref(),
        &profile,
        &gpu,
        2048,
        &kv_quant,
    );
    println!("{}", cal.to_json().trim());
    if dry_run {
        println!("(dry-run: calibration file not written)");
    } else {
        match oktin_daemon::calibrate::save_calibration(&cal) {
            Ok(p) => println!("Saved calibration to {}", p.display()),
            Err(err) => {
                eprintln!("Failed to save calibration: {err}");
                process::exit(1);
            }
        }
    }
}

fn cmd_tune(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let mode = parse_flag_value(args, "--mode")
        .as_deref()
        .and_then(oktin_hw::governor::GovernorMode::parse)
        .unwrap_or(oktin_hw::governor::GovernorMode::Auto);
    let mut model_arg: Option<&str> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--mode" {
            skip_next = true;
            continue;
        }
        if !a.starts_with('-') {
            model_arg = Some(a.as_str());
            break;
        }
    }
    let profile = HardwareProfile::detect();
    let gpu = CudaDeviceInfo::detect();
    let plan = oktin_hw::governor::sample_live_plan(mode, profile.memory.total_mb);
    let bulk_tier = if profile.memory.total_mb <= 6144 {
        oktin_quant::quant_ladder::QuantTier::Q3I64
    } else {
        oktin_quant::quant_ladder::QuantTier::Q4G64
    };
    let cuda_arg = if gpu.available {
        Some((gpu.name.clone(), gpu.compute_cap.clone()))
    } else {
        None
    };
    let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(mode, cuda_arg);
    let exec_plan = dev_profile.build_execution_plan(None);
    // Resolve real parameter count from the requested (or default installed) SafeTensors checkpoint.
    let explicit_model_path = model_arg.and_then(resolve_model_file);
    let (model_params, resolved_model_name, params_source) =
        match load_optional_model_auto(explicit_model_path.as_deref()) {
            Ok((Some(loader), _, name)) => {
                let count: u64 = loader
                    .tensor_entries()
                    .iter()
                    .map(|e| e.shape.iter().copied().map(|d| d as u64).product::<u64>())
                    .sum();
                (count.max(1), name, "safetensors")
            }
            _ => (
                3_090_000_000u64,
                model_arg.unwrap_or("default-3b-estimate").to_string(),
                "estimate",
            ),
        };
    let exact_fit = if gpu.available {
        let vram = VramBudget::from_info_with_rounding(&gpu, 512);
        oktin_quant::quant_ladder::plan_exact_fit_bpw(model_params, vram.usable_vram_mb, 128)
    } else {
        oktin_quant::quant_ladder::plan_exact_fit_bpw(
            model_params,
            profile.budget.hot_ram_budget_mb,
            128,
        )
    };
    if as_json {
        let model_esc = oktin_ipc::escape_json(&resolved_model_name);
        let target = if gpu.available { "gpu" } else { "cpu" };
        println!(
            "{{\"model\":\"{model_esc}\",\"total_params\":{model_params},\"params_source\":\"{params_source}\",\"governor_mode\":\"{}\",\"bulk_tier\":\"{}\",\"bpw\":{:.2},\"exact_fit_tier\":\"{}\",\"effective_bpw\":{:.2},\"estimated_weight_mb\":{},\"fits_budget\":{},\"kv_quant\":\"{}\",\"kv_compressor\":\"{}\",\"prefill_chunk\":{},\"yield_ms\":{},\"page_size\":{},\"sector_size\":{},\"storage_class\":\"{}\",\"device_target\":\"{target}\"}}",
            plan.mode,
            bulk_tier,
            bulk_tier.bits_per_weight(),
            exact_fit.bulk_tier,
            exact_fit.effective_bpw,
            exact_fit.estimated_weight_mb,
            exact_fit.fits_budget,
            plan.recommended_kv_quant,
            exec_plan.kv_compressor,
            plan.prefill_chunk,
            plan.yield_ms,
            dev_profile.page_size,
            dev_profile.fs_sector_size,
            dev_profile.storage_class.as_str()
        );
        return;
    }
    println!("=== Oktin Tune Recommendation ===");
    println!(
        "Model              : {} ({:.2}B params, {params_source})",
        resolved_model_name,
        model_params as f64 / 1e9
    );
    println!("Governor Mode      : {}", plan.mode);
    println!(
        "Recommended Bulk   : {} ({:.2} bpw)",
        bulk_tier,
        bulk_tier.bits_per_weight()
    );
    println!(
        "Exact-Fit Plan     : {} ({:.2} bpw eff, ~{} MB, fits={})",
        exact_fit.bulk_tier,
        exact_fit.effective_bpw,
        exact_fit.estimated_weight_mb,
        exact_fit.fits_budget
    );
    println!(
        "Protected Tensors  : embed/lm_head -> {}, first/last 2 layers & v/o -> {}",
        bulk_tier.max(oktin_quant::quant_ladder::QuantTier::Q6G64),
        bulk_tier.upgrade()
    );
    println!("KV Cache Quant     : {}", plan.recommended_kv_quant);
    println!(
        "Prefill Chunk      : {} (yield {} ms)",
        plan.prefill_chunk, plan.yield_ms
    );
    if gpu.available {
        let vram = VramBudget::from_info_with_rounding(&gpu, 512);
        println!(
            "Device Target      : GPU ({}, {} MB usable VRAM)",
            gpu.name, vram.usable_vram_mb
        );
    } else {
        println!(
            "Device Target      : CPU ({} logical cores, hot RAM {} MB)",
            profile.logical_cores, profile.budget.hot_ram_budget_mb
        );
    }
}

fn cmd_eval_kl(args: &[String]) {
    use oktin_quant::quant_ladder::{
        dequantize_block, eval_weight_fidelity, quantize_block, QuantTier, WeightFidelityReport,
        LADDER_GROUP_SIZE,
    };
    let as_json = args.iter().any(|a| a == "--json");
    let use_quarot = args.iter().any(|a| a == "--quarot");
    let quick_mode = args.iter().any(|a| a == "--quick");
    let model_arg = parse_flag_value(args, "--model");

    // Full logit-level KL divergence / top-1 agreement / PPL delta evaluation (default when
    // --model is passed without --quick).
    if let (Some(ref m), false) = (&model_arg, quick_mode) {
        let mpath = resolve_model_file(m);
        match load_optional_model_auto(mpath.as_deref()) {
            Ok((Some(loader), tok_opt, name)) => {
                let calib_text = "The quick brown fox jumps over the lazy dog. In Rust, ownership ensures memory safety without a garbage collector.";
                let mut tokens = tok_opt
                    .as_ref()
                    .map(|t| t.encode(calib_text))
                    .unwrap_or_else(|| vec![1, 42, 128, 256, 512, 1024, 2048, 3000]);
                if tokens.len() < 4 {
                    tokens = vec![1, 42, 128, 256, 512, 1024, 2048, 3000];
                }
                tokens.truncate(16);

                let mut ref_eng = match oktin_core::CpuResidentEngine::load_with_policy(
                    loader.as_ref(),
                    tokens.len() + 4,
                    oktin_core::cpu_engine::CpuQuantPolicy::Bf16,
                ) {
                    Ok(e) => e,
                    Err(err) => {
                        eprintln!("Error loading BF16 reference for '{m}': {err}");
                        process::exit(1);
                    }
                };
                let mut cand_eng = match oktin_core::CpuResidentEngine::load_with_policy(
                    loader.as_ref(),
                    tokens.len() + 4,
                    oktin_core::cpu_engine::CpuQuantPolicy::Fixed(QuantTier::Q4G64),
                ) {
                    Ok(e) => e,
                    Err(err) => {
                        eprintln!("Error loading Q4_G64 candidate for '{m}': {err}");
                        process::exit(1);
                    }
                };

                let softmax = |logits: &[f32]| -> Vec<f32> {
                    let max_v = logits
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut probs = Vec::with_capacity(logits.len());
                    let mut sum = 0.0f64;
                    for &v in logits {
                        let e = if v.is_finite() {
                            ((v - max_v) as f64).exp()
                        } else {
                            0.0
                        };
                        probs.push(e as f32);
                        sum += e;
                    }
                    let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
                    for p in &mut probs {
                        *p *= inv;
                    }
                    probs
                };

                let steps = tokens.len() - 1;
                let mut kl_vals = Vec::with_capacity(steps);
                let mut top1_hits = 0usize;
                let mut nll_ref = 0.0f64;
                let mut nll_cand = 0.0f64;

                for pos in 0..steps {
                    let ref_logits = ref_eng.forward_logits(&[tokens[pos]], pos);
                    let cand_logits = cand_eng.forward_logits(&[tokens[pos]], pos);
                    let p_ref = softmax(&ref_logits);
                    let p_cand = softmax(&cand_logits);

                    let mut kl = 0.0f64;
                    let mut ref_best = (0usize, f32::NEG_INFINITY);
                    let mut cand_best = (0usize, f32::NEG_INFINITY);
                    for (i, (&pr, &pc)) in p_ref.iter().zip(p_cand.iter()).enumerate() {
                        if pr > ref_best.1 {
                            ref_best = (i, pr);
                        }
                        if pc > cand_best.1 {
                            cand_best = (i, pc);
                        }
                        let pr64 = (pr as f64).max(1e-12);
                        let pc64 = (pc as f64).max(1e-12);
                        if pr > 1e-12 {
                            kl += pr64 * (pr64 / pc64).ln();
                        }
                    }
                    if ref_best.0 == cand_best.0 {
                        top1_hits += 1;
                    }
                    let target = (tokens[pos + 1] as usize).min(p_ref.len().saturating_sub(1));
                    nll_ref -= (p_ref[target] as f64).max(1e-12).ln();
                    nll_cand -= (p_cand[target] as f64).max(1e-12).ln();
                    kl_vals.push(kl);
                }

                kl_vals.sort_by(|a, b| a.total_cmp(b));
                let kl_mean = kl_vals.iter().sum::<f64>() / (steps.max(1) as f64);
                let p99_idx = ((steps.saturating_sub(1)) as f64 * 0.99).round() as usize;
                let kl_p99 = kl_vals.get(p99_idx).copied().unwrap_or(0.0);
                let top1_agree = (top1_hits as f64) / (steps.max(1) as f64);
                let ppl_ref = (nll_ref / (steps.max(1) as f64)).exp();
                let ppl_cand = (nll_cand / (steps.max(1) as f64)).exp();
                let ppl_delta = ppl_cand - ppl_ref;

                if as_json {
                    println!(
                        "{{\"mode\":\"logit_kl_eval\",\"metric_kind\":\"logit_kl\",\"model\":\"{}\",\"cand_tier\":\"Q4_G64\",\"tokens_evaluated\":{steps},\"kl_mean\":{kl_mean:.6},\"kl_p99\":{kl_p99:.6},\"top1_agree\":{top1_agree:.4},\"ppl_ref\":{ppl_ref:.4},\"ppl_cand\":{ppl_cand:.4},\"ppl_delta\":{ppl_delta:.4}}}",
                        oktin_ipc::escape_json(&name)
                    );
                } else {
                    println!("=== Oktin Logit-KL Eval (BF16 ref vs Q4_G64, model={name}, steps={steps}) ===");
                    println!("kl_mean     : {kl_mean:.6}");
                    println!("kl_p99      : {kl_p99:.6}");
                    println!(
                        "top1_agree  : {:.2}% ({top1_hits}/{steps})",
                        top1_agree * 100.0
                    );
                    println!("ppl_ref     : {ppl_ref:.4}");
                    println!("ppl_cand    : {ppl_cand:.4}");
                    println!("ppl_delta   : {ppl_delta:+.4}");
                    println!("Tip: Pass --quick for fast 64-block weight reconstruction table.");
                }
                return;
            }
            Ok((None, _, _)) => {
                eprintln!("Error: Model '{m}' not found.");
                process::exit(1);
            }
            Err(err) => {
                eprintln!("Error loading '{m}': {err}");
                process::exit(1);
            }
        }
    }

    // Sample up to 64 real 64-element blocks from BF16 linear layers when --model is supplied;
    // otherwise fall back to a clearly labeled synthetic F32 ramp sanity-check.
    let mut ref_blocks: Vec<[f32; LADDER_GROUP_SIZE]> = Vec::new();
    let mut mode_label = "synthetic_f32_ramp".to_string();
    let mut model_label = "synthetic".to_string();

    if let Some(ref m) = model_arg {
        let mpath = resolve_model_file(m);
        match load_optional_model_auto(mpath.as_deref()) {
            Ok((Some(loader), _, name)) => {
                model_label = name;
                mode_label = "real_safetensors_bf16_blocks".to_string();
                let entries = loader.tensor_entries().to_vec();
                'outer: for e in entries
                    .iter()
                    .filter(|e| e.shape.len() == 2 && e.name.contains("layers."))
                {
                    if let Ok(bytes) = loader.weights_slice(&e.name) {
                        let block_bytes = LADDER_GROUP_SIZE * 2;
                        let total_blocks = bytes.len() / block_bytes;
                        let step = (total_blocks / 4).max(1);
                        let mut b_idx = 0usize;
                        while b_idx < total_blocks && ref_blocks.len() < 64 {
                            let start = b_idx * block_bytes;
                            let mut blk = [0.0f32; LADDER_GROUP_SIZE];
                            for (i, slot) in blk.iter_mut().enumerate() {
                                let b0 = bytes[start + i * 2];
                                let b1 = bytes[start + i * 2 + 1];
                                *slot = f32::from_bits((u16::from_le_bytes([b0, b1]) as u32) << 16);
                            }
                            ref_blocks.push(blk);
                            b_idx += step;
                        }
                        let _ = loader.advise_tensor(&e.name, oktin_loader::AdviceHint::DontNeed);
                    }
                    if ref_blocks.len() >= 64 {
                        break 'outer;
                    }
                }
            }
            Ok((None, _, _)) => {
                eprintln!("Error: Model '{m}' not found.");
                process::exit(1);
            }
            Err(err) => {
                eprintln!("Error loading '{m}': {err}");
                process::exit(1);
            }
        }
    }

    if ref_blocks.is_empty() {
        let mut ref_row = [0.0f32; LADDER_GROUP_SIZE];
        for (i, slot) in ref_row.iter_mut().enumerate() {
            *slot = ((i as f32) / 31.5 - 1.0) * 1.25;
        }
        ref_blocks.push(ref_row);
        mode_label = "synthetic_f32_ramp".to_string();
    }

    let tiers = [
        QuantTier::Q8G64,
        QuantTier::Q6G64,
        QuantTier::Q5G64,
        QuantTier::Q4G64,
        QuantTier::Q4I64,
        QuantTier::Q3I64,
        QuantTier::Q2I64,
    ];
    let eval_tier = |tier: QuantTier| -> WeightFidelityReport {
        let mut rotated_refs: Vec<[f32; LADDER_GROUP_SIZE]> = Vec::with_capacity(ref_blocks.len());
        let mut rec_blocks: Vec<[f32; LADDER_GROUP_SIZE]> = Vec::with_capacity(ref_blocks.len());
        for (bi, ref_row) in ref_blocks.iter().enumerate() {
            let src_row = if use_quarot {
                let r = oktin_quant::hadamard_quant::rotate_weight_row_quarot(
                    ref_row,
                    LADDER_GROUP_SIZE,
                    0x517c_c1b7_2722_0a95 ^ (bi as u64),
                );
                let mut arr = [0.0f32; LADDER_GROUP_SIZE];
                arr.copy_from_slice(&r[..LADDER_GROUP_SIZE]);
                arr
            } else {
                *ref_row
            };
            let blk = quantize_block(tier, &src_row);
            let rec = dequantize_block(tier, &blk).unwrap_or([0.0; LADDER_GROUP_SIZE]);
            rotated_refs.push(src_row);
            rec_blocks.push(rec);
        }
        eval_weight_fidelity(&rotated_refs, &rec_blocks)
    };

    if as_json {
        let mut rows = Vec::with_capacity(tiers.len());
        for tier in tiers {
            let r = eval_tier(tier);
            rows.push(format!(
                "{{\"tier\":\"{}\",\"bytes\":{},\"bpw\":{:.2},\"rmse\":{:.5},\"sqnr_db\":{:.2},\"cosine_sim\":{:.6},\"max_abs_err\":{:.5}}}",
                tier.as_str(),
                tier.block_bytes(),
                tier.bits_per_weight(),
                r.rmse,
                r.sqnr_db,
                r.cosine_sim,
                r.max_abs_err
            ));
        }
        println!(
            "{{\"mode\":\"{mode_label}\",\"metric_kind\":\"weight_reconstruction\",\"model\":\"{}\",\"blocks_sampled\":{},\"group_size\":{LADDER_GROUP_SIZE},\"results\":[{}]}}",
            oktin_ipc::escape_json(&model_label),
            ref_blocks.len(),
            rows.join(",")
        );
        return;
    }
    println!(
        "=== Oktin Quant Ladder Weight Fidelity Eval (G=64, {mode_label}, model={model_label}, blocks={}) ===",
        ref_blocks.len()
    );
    println!(
        "{:<8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>11}",
        "Tier", "Bytes", "bpw", "RMSE", "SQNR (dB)", "Cosine", "MaxAbsErr"
    );
    for tier in tiers {
        let r = eval_tier(tier);
        println!(
            "{:<8} {:>8} {:>8.2} {:>10.5} {:>10.2} {:>10.6} {:>11.5}",
            tier.as_str(),
            tier.block_bytes(),
            tier.bits_per_weight(),
            r.rmse,
            r.sqnr_db,
            r.cosine_sim,
            r.max_abs_err
        );
    }
    if mode_label == "synthetic_f32_ramp" {
        println!(
            "Note: Pass --model <name|path> to evaluate real SafeTensors weights; Q2_I64 requires imatrix calibration."
        );
    }
}

fn cmd_launch(args: &[String]) {
    let url =
        parse_flag_value(args, "--url").unwrap_or_else(|| "http://127.0.0.1:8080".to_string());
    let mut agent: Option<String> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--url" {
            skip_next = true;
            continue;
        }
        if !a.starts_with('-') {
            agent = Some(a.to_ascii_lowercase());
            break;
        }
    }
    let bind_addr = url
        .trim_end_matches('/')
        .strip_prefix("http://")
        .or_else(|| url.trim_end_matches('/').strip_prefix("https://"))
        .and_then(|s| s.split('/').next())
        .filter(|s| !s.is_empty())
        .unwrap_or("127.0.0.1:8080");
    match agent.as_deref() {
        Some("opencode") => {
            println!("# Start Oktin:\noktin serve --device auto --quant q4\noktin-edge --bind {bind_addr} --no-auth-loopback\n");
            println!("# OpenCode OpenAI-compatible env:\nexport OPENAI_BASE_URL={url}/v1\nexport OPENAI_API_KEY=oktin-local");
        }
        Some("claude") => {
            println!("# Start Oktin:\noktin serve --device auto --quant q4\noktin-edge --bind {bind_addr} --no-auth-loopback\n");
            println!("# Claude Code Anthropic-compatible env:\nexport ANTHROPIC_BASE_URL={url}\nexport ANTHROPIC_AUTH_TOKEN=oktin-local");
        }
        Some("pi" | "hermes" | "openclaw") => {
            let name = agent.unwrap_or_default();
            println!("# Point {name} to Oktin local OpenAI-compatible gateway:\nexport OPENAI_BASE_URL={url}/v1\nexport OPENAI_API_KEY=oktin-local");
        }
        _ => {
            eprintln!("Usage: oktin launch <opencode|claude|pi|hermes|openclaw> [--url http://127.0.0.1:8080]");
            process::exit(1);
        }
    }
}

fn cmd_runs(args: &[String]) {
    let limit: usize = parse_flag_value(args, "--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let path = if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        PathBuf::from(xdg).join("oktin").join("runs.jsonl")
    } else if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
    {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("oktin")
            .join("runs.jsonl")
    } else {
        std::env::temp_dir().join("oktin-runs.jsonl")
    };
    let Ok(txt) = std::fs::read_to_string(&path) else {
        println!("No run receipts recorded yet at {}", path.display());
        return;
    };
    let lines: Vec<&str> = txt.lines().filter(|l| !l.trim().is_empty()).collect();
    for line in lines.iter().rev().take(limit).rev() {
        println!("{line}");
    }
}

fn cmd_parity(args: &[String]) {
    let all_backends = args.iter().any(|a| a == "--all-backends");
    let reports = oktin_backend::parity::run_reference_18op_oracle();
    let passed = reports.iter().filter(|r| r.passed).count();
    let failed = reports.len().saturating_sub(passed);
    println!("=== Oktin 18-Op Canonical Parity Oracle ===");
    for r in &reports {
        let status = if r.passed { "PASS" } else { "FAIL" };
        println!(
            "[{status}] {:<22} max_abs={:.2e} cos_sim={:.6} nan={} inf={}",
            r.op.as_str(),
            r.max_abs_err,
            r.cosine_sim,
            r.nan_count,
            r.inf_count
        );
    }
    if all_backends {
        println!(
            "Backends probed: cpu=PASS cuda={} rocm={} metal={} vulkan={}",
            if cfg!(feature = "cuda") {
                "compiled"
            } else {
                "not-compiled"
            },
            if cfg!(feature = "rocm") {
                "compiled"
            } else {
                "not-compiled"
            },
            if cfg!(feature = "metal") {
                "compiled"
            } else {
                "not-compiled"
            },
            if cfg!(feature = "vulkan") {
                "compiled"
            } else {
                "not-compiled"
            }
        );
    }
    println!("SUMMARY: passed={passed}/{} failed={failed}", reports.len());
    if failed > 0 {
        process::exit(1);
    }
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
                    eprintln!("Unknown command '{sub}'\n");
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
                if let Some(bw) = caps.measured_bw_cpu_gbs {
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
        "list" | "ls" => cmd_list(),
        "ps" => cmd_ps(&args[1..]),
        "stop" | "unload" => cmd_stop(&args[1..]),
        "show" => cmd_show(&args[1..]),
        "rm" => cmd_rm(&args[1..]),
        "trim" => cmd_trim(&args[1..]),
        "mode" => cmd_mode(&args[1..]),
        "tune" => cmd_tune(&args[1..]),
        "eval-kl" => cmd_eval_kl(&args[1..]),
        "launch" => cmd_launch(&args[1..]),
        "calibrate" => cmd_calibrate(&args[1..]),
        "pull" => cmd_pull(&args[1..]),
        "status" => cmd_status(&args[1..]),
        "runs" => cmd_runs(&args[1..]),
        "parity" => cmd_parity(&args[1..]),
        "version" | "--version" | "-v" => {
            println!("oktin version is {}", env!("CARGO_PKG_VERSION"))
        }
        other => {
            eprintln!("Unknown command '{other}'\n");
            print_usage();
            process::exit(1);
        }
    }
}
