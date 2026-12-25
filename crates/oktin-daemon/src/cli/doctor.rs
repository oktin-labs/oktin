use crate::*;

pub(crate) fn cmd_profile() {
    let profile = HardwareProfile::detect();
    println!("{}", profile.format_report());
}

pub(crate) fn cmd_doctor() {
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
        Some((gpu.name, gpu.compute_cap))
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

pub(crate) fn parse_zdr_policy(args: &[String]) -> oktin_protocol::ZdrPolicy {
    let mode_str = parse_flag_value(args, "--zdr-mode")
        .or_else(|| std::env::var("OKTIN_ZDR_MODE").ok())
        .unwrap_or_else(|| "strict".to_string());
    let Some(mode) = oktin_protocol::ZdrMode::parse(&mode_str) else {
        eprintln!(
            "Error: Unsupported --zdr-mode '{mode_str}'. Valid options: strict, ephemeral, standard."
        );
        process::exit(1);
    };
    let allow_kv_spill = args.iter().any(|a| a == "--allow-kv-spill");
    let no_telemetry = args.iter().any(|a| a == "--no-telemetry");
    let allow_runs_log = !no_telemetry && args.iter().any(|a| a == "--allow-runs-log");
    let allow_prefix_cache = args.iter().any(|a| a == "--allow-prefix-cache");
    oktin_protocol::ZdrPolicy::from_flags(
        mode,
        allow_kv_spill,
        allow_runs_log,
        allow_prefix_cache,
        false,
        false,
    )
}
