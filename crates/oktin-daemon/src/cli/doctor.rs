use crate::*;

pub(crate) fn cmd_profile() {
    let profile = HardwareProfile::detect();
    println!("{}", profile.format_report());
}

pub(crate) fn cmd_doctor() {
    let as_json = std::env::args().any(|a| a == "--json");
    let profile = HardwareProfile::detect();
    let gpu = gpu_info_with_rocm_fallback();
    let vram = VramBudget::from_info(&gpu, 512);
    let models = discover_installed_models();
    let sock = default_socket_path();
    let daemon_online = IpcClient::connect_at(&sock).is_ok();
    let cuda_compiled = cfg!(feature = "cuda");

    if as_json {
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
            "{}",
            format_doctor_json(&DoctorJsonContext {
                profile: &profile,
                gpu: &gpu,
                vram: &vram,
                dev_profile: &dev_profile,
                exec_plan: &exec_plan,
                models_installed: models.len(),
                daemon_online,
                sock: &sock,
            })
        );
        return;
    }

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
    println!(
        "{}",
        gpu_backend_status(
            cuda_compiled,
            oktin_rocm::is_compiled(),
            gpu.available,
            &gpu.compute_cap
        )
    );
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
    } else if is_amd_gpu(gpu.available, &gpu.compute_cap) {
        println!(
            "[✓] ROCm Preflight     : {} ({}; detected via HIP runtime)",
            gpu.name, gpu.compute_cap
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
    println!(
        "[Tip] Recommended      : {}",
        recommended_run_tip(gpu.available, vram.usable_vram_mb)
    );
}

fn gpu_info_with_rocm_fallback() -> CudaDeviceInfo {
    let cuda = CudaDeviceInfo::detect();
    if cuda.available {
        return cuda;
    }
    match oktin_rocm::device_info() {
        Ok(rocm) => CudaDeviceInfo {
            device_id: 0,
            available: true,
            name: rocm.name,
            total_vram_mb: (rocm.total_vram_bytes / (1024 * 1024)) as u64,
            free_vram_mb: (rocm.free_vram_bytes / (1024 * 1024)) as u64,
            driver_version: rocm.driver_version,
            compute_cap: rocm.gfx_arch,
            // Tensor cores and dp4a are NVIDIA kernel capabilities, so they are never
            // present on AMD hardware; classify_gpu_caps yields false for non-sm_ archs (AMD gfx*).
            has_tensor_cores: false,
            has_dp4a: false,
        },
        Err(_) => cuda,
    }
}

fn is_amd_gpu(gpu_available: bool, compute_cap: &str) -> bool {
    gpu_available && compute_cap.starts_with("gfx")
}

fn gpu_backend_status(
    cuda_compiled: bool,
    rocm_compiled: bool,
    gpu_available: bool,
    compute_cap: &str,
) -> &'static str {
    if cuda_compiled {
        "[✓] GPU Backend        : Compiled with --features cuda"
    } else if is_amd_gpu(gpu_available, compute_cap) {
        if rocm_compiled {
            "[✓] GPU Backend        : Compiled with --features rocm"
        } else {
            "[WARN] GPU Backend     : CPU-only build, but AMD GPU was detected\n       Fix: cargo build --release -p oktin-daemon --features rocm"
        }
    } else if gpu_available {
        "[WARN] GPU Backend     : CPU-only build, but NVIDIA GPU was detected\n       Fix: cargo build --release -p oktin-daemon --features cuda"
    } else {
        "[i] GPU Backend        : CPU build (pass --features cuda on NVIDIA or --features rocm on AMD systems)"
    }
}

pub(crate) fn recommended_run_tip(gpu_available: bool, usable_vram_mb: u64) -> &'static str {
    if gpu_available && usable_vram_mb >= 3000 {
        "oktin run <model> --device gpu --quant q4 (add --mode shared for zero-freeze laptop/desktop coexistence)"
    } else if gpu_available {
        "oktin run <model> --device auto --quant q4 --mode shared"
    } else {
        "oktin run <model> --device cpu --quant q4 --mode shared"
    }
}

struct DoctorJsonContext<'a> {
    profile: &'a HardwareProfile,
    gpu: &'a CudaDeviceInfo,
    vram: &'a VramBudget,
    dev_profile: &'a oktin_hw::profile::OktinDeviceProfile,
    exec_plan: &'a oktin_hw::profile::ExecutionPlan,
    models_installed: usize,
    daemon_online: bool,
    sock: &'a std::path::Path,
}

fn format_doctor_json(ctx: &DoctorJsonContext<'_>) -> String {
    let DoctorJsonContext {
        profile,
        gpu,
        vram,
        dev_profile,
        exec_plan,
        models_installed,
        daemon_online,
        sock,
    } = *ctx;
    let simd_json: Vec<String> = profile
        .simd_features
        .iter()
        .map(|s| format!("\"{}\"", oktin_ipc::escape_json(s)))
        .collect();
    let all_gpus = CudaDeviceInfo::detect_all();
    let gpus_json: Vec<String> = all_gpus
        .iter()
        .map(|g| {
            format!(
                "{{\"id\":{},\"name\":\"{}\",\"sm\":\"{}\",\"driver_version\":\"{}\",\"vram_total_mb\":{},\"vram_free_mb\":{},\"has_tensor_cores\":{},\"has_dp4a\":{}}}",
                g.device_id,
                oktin_ipc::escape_json(&g.name),
                oktin_ipc::escape_json(&g.compute_cap),
                oktin_ipc::escape_json(&g.driver_version),
                g.total_vram_mb,
                g.free_vram_mb,
                g.has_tensor_cores,
                g.has_dp4a,
            )
        })
        .collect();
    format!(
        "{{\"schema\":\"oktin.doctor.v1\",\"version\":\"{}\",\"os\":\"{}\",\"arch\":\"{}\",\"cpu\":{{\"logical_cores\":{},\"thread_budget\":{},\"simd_features\":[{}]}},\"memory\":{{\"total_mb\":{},\"available_mb\":{},\"hot_ram_budget_mb\":{}}},\"gpu\":{{\"available\":{},\"name\":\"{}\",\"sm\":\"{}\",\"driver_version\":\"{}\",\"vram_total_mb\":{},\"vram_free_mb\":{},\"vram_usable_mb\":{},\"has_tensor_cores\":{},\"has_dp4a\":{}}},\"gpus\":[{}],\"storage\":{{\"class\":\"{}\",\"page_size\":{},\"sector_size\":{},\"io_strategy\":\"{:?}\",\"io_chunk_kb\":{},\"kv_compressor\":\"{}\"}},\"models_installed\":{},\"backends\":{{\"cpu\":true,\"cuda\":{},\"rocm\":{},\"metal\":{},\"vulkan\":{}}},\"daemon\":{{\"online\":{},\"socket\":\"{}\"}}}}",
        oktin_ipc::escape_json(env!("CARGO_PKG_VERSION")),
        oktin_ipc::escape_json(std::env::consts::OS),
        oktin_ipc::escape_json(std::env::consts::ARCH),
        profile.logical_cores,
        profile.budget.thread_budget,
        simd_json.join(","),
        profile.memory.total_mb,
        profile.memory.available_mb,
        profile.budget.hot_ram_budget_mb,
        gpu.available,
        oktin_ipc::escape_json(&gpu.name),
        oktin_ipc::escape_json(&gpu.compute_cap),
        oktin_ipc::escape_json(&gpu.driver_version),
        gpu.total_vram_mb,
        gpu.free_vram_mb,
        vram.usable_vram_mb,
        gpu.has_tensor_cores,
        gpu.has_dp4a,
        gpus_json.join(","),
        oktin_ipc::escape_json(dev_profile.storage_class.as_str()),
        dev_profile.page_size,
        dev_profile.fs_sector_size,
        exec_plan.io_strategy,
        exec_plan.io_chunk_bytes / 1024,
        oktin_ipc::escape_json(exec_plan.kv_compressor),
        models_installed,
        cfg!(feature = "cuda"),
        oktin_rocm::is_compiled(),
        oktin_metal::is_compiled(),
        oktin_vulkan::is_compiled(),
        daemon_online,
        oktin_ipc::escape_json(&sock.display().to_string()),
    )
}

pub(crate) fn parse_zdr_policy(args: &[String]) -> oktin_protocol::ZdrPolicy {
    let mode_str = parse_flag_value(args, "--zdr-mode")
        .or_else(|| std::env::var("OKTIN_ZDR_MODE").ok())
        .unwrap_or_else(|| "strict".to_string());
    let Some(mode) = oktin_protocol::ZdrMode::parse(&mode_str) else {
        oktin_protocol::oktin_log!(
            oktin_protocol::LogLevel::Error,
            "oktin-cli",
            "invalid_zdr_mode",
            "Unsupported --zdr-mode '{mode_str}'. Valid options: strict, ephemeral, standard."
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_json_contains_schema_and_sections() {
        let profile = HardwareProfile::detect();
        let gpu = CudaDeviceInfo::detect();
        let vram = VramBudget::from_info(&gpu, 512);
        let dev_profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            None,
        );
        let exec_plan = dev_profile.build_execution_plan(None);
        let json = format_doctor_json(&DoctorJsonContext {
            profile: &profile,
            gpu: &gpu,
            vram: &vram,
            dev_profile: &dev_profile,
            exec_plan: &exec_plan,
            models_installed: 0,
            daemon_online: false,
            sock: std::path::Path::new("/run/user/1000/oktin/oktin.sock"),
        });
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"schema\":\"oktin.doctor.v1\""));
        assert!(json.contains("\"cpu\":{"));
        assert!(json.contains("\"memory\":{"));
        assert!(json.contains("\"gpu\":{"));
        assert!(json.contains("\"storage\":{"));
        assert!(json.contains("\"backends\":{\"cpu\":true,"));
        assert!(json.contains(
            "\"daemon\":{\"online\":false,\"socket\":\"/run/user/1000/oktin/oktin.sock\"}"
        ));
    }

    #[test]
    fn rocm_fallback_is_noop_without_rocm_feature() {
        if oktin_rocm::is_compiled() {
            return;
        }
        let cuda = CudaDeviceInfo::detect();
        let fallback = gpu_info_with_rocm_fallback();
        assert_eq!(fallback.device_id, cuda.device_id);
        assert_eq!(fallback.available, cuda.available);
        assert_eq!(fallback.name, cuda.name);
        assert_eq!(fallback.total_vram_mb, cuda.total_vram_mb);
        assert_eq!(fallback.free_vram_mb, cuda.free_vram_mb);
        assert_eq!(fallback.driver_version, cuda.driver_version);
        assert_eq!(fallback.compute_cap, cuda.compute_cap);
        assert_eq!(fallback.has_tensor_cores, cuda.has_tensor_cores);
        assert_eq!(fallback.has_dp4a, cuda.has_dp4a);
    }

    #[test]
    fn recommended_run_tip_matches_hardware_tier() {
        let gpu_high = recommended_run_tip(true, 3000);
        assert!(gpu_high.contains("--device gpu --quant q4"));
        assert!(gpu_high.contains("--mode shared"));

        let gpu_low = recommended_run_tip(true, 2999);
        assert_eq!(
            gpu_low,
            "oktin run <model> --device auto --quant q4 --mode shared"
        );

        let cpu_only = recommended_run_tip(false, 8192);
        assert_eq!(
            cpu_only,
            "oktin run <model> --device cpu --quant q4 --mode shared"
        );
    }

    #[test]
    fn gpu_backend_status_distinguishes_amd_from_nvidia() {
        let amd_rocm = gpu_backend_status(false, true, true, "gfx1201");
        assert!(amd_rocm.contains("--features rocm") && amd_rocm.starts_with("[✓]"));

        let amd_cpu_build = gpu_backend_status(false, false, true, "gfx1100");
        assert!(amd_cpu_build.contains("AMD GPU") && amd_cpu_build.contains("--features rocm"));
        assert!(!amd_cpu_build.contains("NVIDIA"));

        let nvidia_cpu_build = gpu_backend_status(false, false, true, "8.6");
        assert!(
            nvidia_cpu_build.contains("NVIDIA GPU") && nvidia_cpu_build.contains("--features cuda")
        );

        assert!(gpu_backend_status(true, false, true, "8.6").contains("--features cuda"));
        assert!(gpu_backend_status(false, false, false, "").starts_with("[i]"));
    }

    #[test]
    fn is_amd_gpu_requires_gfx_arch_and_availability() {
        assert!(is_amd_gpu(true, "gfx1201"));
        assert!(!is_amd_gpu(false, "gfx1201"));
        assert!(!is_amd_gpu(true, "8.6"));
    }
}
