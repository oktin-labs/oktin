use crate::*;

pub(crate) fn cmd_list() {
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
        println!("{name:<28} {fmt:<12} {size_str:<12} {compat:<14}");
    }
}

pub(crate) fn cmd_inspect(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let ctx_len: usize = parse_flag_value(args, "--ctx")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2048);
    let mut target: Option<&str> = None;
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        match arg.as_str() {
            "--ctx" => {
                skip_next = true;
            }
            "--json" => {}
            other if !other.starts_with('-') && target.is_none() => target = Some(other),
            _ => {}
        }
    }
    let Some(target) = target else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_model_arg",
            "model name or path is required. Example: oktin inspect qwen2.5-coder-1.5b [--json] [--ctx 2048]"
        );
        process::exit(1);
    };
    let Some(path) = resolve_model_file(target) else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "model_not_found",
            "Model '{target}' was not found on disk or ~/.local/share/oktin/models/"
        );
        process::exit(1);
    };
    let info = match oktin_loader::inspect_model_headers(&path, ctx_len) {
        Ok(i) => i,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "inspect_failed",
                "Failed to inspect model headers: {err}"
            );
            process::exit(1);
        }
    };
    let hw = oktin_hw::HardwareProfile::detect();
    let hot_ram_mb = hw.budget.hot_ram_budget_mb as f64;
    let gpu = oktin_cuda::CudaDeviceInfo::detect();
    let usable_vram_mb = if gpu.available {
        oktin_cuda::VramBudget::from_info(&gpu, 256).usable_vram_mb as f64
    } else {
        0.0
    };
    let q4_total = info
        .estimates
        .iter()
        .find(|e| e.tier == "q4")
        .map(|e| e.total_mb)
        .unwrap_or(0.0);
    let fit = if usable_vram_mb > 0.0 && q4_total <= usable_vram_mb {
        "gpu"
    } else if q4_total <= hot_ram_mb {
        if usable_vram_mb > 0.0 {
            "hybrid"
        } else {
            "cpu"
        }
    } else {
        "tight"
    };

    if as_json {
        let caps_j: Vec<String> = open_model_auto(Path::new(&info.path))
            .map(|l| {
                l.metadata()
                    .capabilities
                    .iter()
                    .map(|c| format!("\"{}\"", oktin_ipc::escape_json(c)))
                    .collect()
            })
            .unwrap_or_default();
        let dtypes_j: Vec<String> = info
            .dtypes
            .iter()
            .map(|d| format!("\"{}\"", oktin_ipc::escape_json(d)))
            .collect();
        let reasons_j: Vec<String> = info
            .reasons
            .iter()
            .map(|r| format!("\"{}\"", oktin_ipc::escape_json(r)))
            .collect();
        let warns_j: Vec<String> = info
            .warnings
            .iter()
            .map(|w| format!("\"{}\"", oktin_ipc::escape_json(w)))
            .collect();
        let est_j: Vec<String> = info
            .estimates
            .iter()
            .map(|e| {
                format!(
                    "{{\"tier\":\"{}\",\"bpw\":{:.2},\"weights_mb\":{:.1},\"kv_k8v4_mb\":{:.1},\"total_mb\":{:.1}}}",
                    e.tier, e.bpw, e.weights_mb, e.kv_k8v4_mb, e.total_mb
                )
            })
            .collect();
        println!(
            "{{\"schema\":\"oktin.inspect.v1\",\"model\":\"{}\",\"path\":\"{}\",\"format\":\"{:?}\",\"model_type\":\"{}\",\"arch\":\"{}\",\"capabilities\":[{}],\"supported\":{},\"reasons\":[{}],\"warnings\":[{}],\"tensor_count\":{},\"dtypes\":[{}],\"params_2d\":{},\"params_1d\":{},\"layers\":{},\"hidden\":{},\"heads\":{},\"kv_heads\":{},\"head_dim\":{},\"num_experts\":{},\"experts_per_tok\":{},\"has_tokenizer_json\":{},\"has_fused_qkv\":{},\"has_fused_gate_up\":{},\"has_moe_tensors\":{},\"ctx_len\":{},\"recommended_device\":\"{}\",\"estimates\":[{}]}}",
            oktin_ipc::escape_json(target),
            oktin_ipc::escape_json(&info.path),
            info.format,
            oktin_ipc::escape_json(&info.model_type),
            info.arch.as_str(),
            caps_j.join(","),
            info.supported,
            reasons_j.join(","),
            warns_j.join(","),
            info.tensor_count,
            dtypes_j.join(","),
            info.param_count_2d,
            info.param_count_1d,
            info.layer_count,
            info.hidden_size,
            info.num_heads,
            info.num_kv_heads,
            info.head_dim,
            info.num_experts,
            info.num_experts_per_tok,
            info.has_tokenizer_json,
            info.has_fused_qkv,
            info.has_fused_gate_up,
            info.has_moe_tensors,
            ctx_len,
            fit,
            est_j.join(","),
        );
        return;
    }

    println!("=== Oktin Model Inspect (header-only) ===");
    println!("Model       : {target}");
    println!("Path        : {}", info.path);
    println!("Arch        : {} ({})", info.arch.as_str(), info.model_type);
    if let Ok(loader) = open_model_auto(Path::new(&info.path))
        && !loader.metadata().capabilities.is_empty()
    {
        println!(
            "Capabilities: {} (default pooling: {})",
            loader.metadata().capabilities.join(", "),
            info.arch.descriptor().default_pooling
        );
    }
    println!(
        "Status      : {}",
        if info.supported {
            "SUPPORTED"
        } else {
            "UNSUPPORTED"
        }
    );
    println!(
        "Params      : {:.2} B (2D: {}, 1D: {}) | Tensors: {} | Dtypes: {}",
        (info.param_count_2d + info.param_count_1d) as f64 / 1e9,
        info.param_count_2d,
        info.param_count_1d,
        info.tensor_count,
        info.dtypes.join(", ")
    );
    println!(
        "Shape       : {} layers, hidden={}, heads={}/{} (head_dim={})",
        info.layer_count, info.hidden_size, info.num_heads, info.num_kv_heads, info.head_dim
    );
    if info.has_fused_qkv || info.has_fused_gate_up || info.has_moe_tensors {
        println!(
            "Layout      : fused_qkv={} fused_gate_up={} moe={} ({} experts, top-{})",
            info.has_fused_qkv,
            info.has_fused_gate_up,
            info.has_moe_tensors,
            info.num_experts,
            info.num_experts_per_tok
        );
    }
    for r in &info.reasons {
        println!("[BLOCK] {r}");
    }
    for w in &info.warnings {
        println!("[WARN]  {w}");
    }
    println!("\nEstimated Memory (ctx={ctx_len}, k8v4 KV):");
    for e in &info.estimates {
        println!(
            "  {:<4} ({:>5.2} bpw): {:>7.1} MiB weights + {:>5.1} MiB KV = {:>7.1} MiB",
            e.tier.to_uppercase(),
            e.bpw,
            e.weights_mb,
            e.kv_k8v4_mb,
            e.total_mb
        );
    }
    if info.supported {
        println!("\nRecommended: oktin run {target} --device {fit} --quant q4");
    }
}

pub(crate) fn cmd_show(args: &[String]) {
    let Some(target) = args.first() else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_model_arg",
            "model name or path is required. Example: oktin show qwen2.5-coder-1.5b"
        );
        process::exit(1);
    };
    let Some(path) = resolve_model_file(target) else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "model_not_found",
            "Model '{target}' was not found on disk or ~/.local/share/oktin/models/"
        );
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
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "metadata_read_failed",
                "Failed to read model metadata: {err}"
            );
            process::exit(1);
        }
    }
}

fn read_daemon_rss_mb(socket_path: &Path) -> Option<u64> {
    let pid_path = oktin_daemon::daemon_pid_path(socket_path);
    if let Some(pid) = fs::read_to_string(&pid_path)
        .ok()
        .and_then(|s| oktin_daemon::parse_pid(&s))
        && let Some(rss_mb) = oktin_hw::process_rss_mb_for_pid(pid, Some("oktin"))
    {
        return Some(rss_mb);
    }

    #[cfg(target_os = "linux")]
    {
        let entries = fs::read_dir("/proc").ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            let Some(pid) = p
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            if let Ok(bytes) = fs::read(p.join("cmdline")) {
                let cmdline = String::from_utf8_lossy(&bytes).replace('\0', " ");
                if cmdline.contains("oktin")
                    && (cmdline.contains(" up") || cmdline.contains(" serve"))
                    && let Some(rss_mb) = oktin_hw::process_rss_mb_for_pid(pid, None)
                {
                    return Some(rss_mb);
                }
            }
        }
    }
    None
}

pub(crate) fn cmd_ps(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let Ok(mut client) = IpcClient::connect_at(&socket_path) else {
        println!("No active Oktin daemon found (baseline idle 0 MB RSS).");
        return;
    };

    let _ = client.send_request(&Request {
        id: "ps-models".to_string(),
        method: Method::ModelsList,
        model: None,
        prompt: None,
        system: None,
        target_id: None,
    });
    if let Ok(Some(line)) = client.read_line() {
        let models_slice = line
            .find("\"models\":")
            .map(|i| &line[i..])
            .unwrap_or(&line);
        let model_id =
            extract_json_string(models_slice, "id").unwrap_or_else(|| "unknown".to_string());
        let rss_mb = read_daemon_rss_mb(&socket_path).unwrap_or(0);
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

fn verify_pid_is_oktin(pid: u32) -> bool {
    if !oktin_hw::process_matches_name(pid, "oktin") {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let Ok(bytes) = fs::read(format!("/proc/{pid}/cmdline")) else {
            return false;
        };
        let cmdline = String::from_utf8_lossy(&bytes)
            .replace('\0', " ")
            .to_ascii_lowercase();
        cmdline.contains("oktin") && (cmdline.contains(" up") || cmdline.contains(" serve"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

#[cfg(windows)]
fn system32_exe(name: &str) -> PathBuf {
    if let Some(root) = env::var_os("SystemRoot") {
        let candidate = PathBuf::from(root).join("System32").join(name);
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from(name)
}

fn terminate_daemon_by_pid(pid: u32) -> bool {
    if !verify_pid_is_oktin(pid) {
        return false;
    }
    #[cfg(windows)]
    {
        Command::new(system32_exe("taskkill.exe"))
            .args(["/PID", &pid.to_string(), "/F"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        let term_ok = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !term_ok {
            return false;
        }
        // Wait until the daemon exits so CUDA VRAM and mmap pages are fully released
        // before the next command probes free VRAM (prevents false low-VRAM fallback).
        for _ in 0..50 {
            let still_alive = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !still_alive {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status();
        for _ in 0..20 {
            let still_alive = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !still_alive {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        true
    }
}

fn cmdline_matches_socket(cmdline: &str, sock: &str) -> bool {
    let mut rest = cmdline;
    while let Some(idx) = rest.find(sock) {
        let before_ok = idx == 0
            || rest[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace() || c == '=' || c == '"' || c == '\'');
        let after = &rest[idx + sock.len()..];
        let after_ok = after.is_empty()
            || after
                .chars()
                .next()
                .is_some_and(|c| c.is_whitespace() || c == '"' || c == '\'');
        if before_ok && after_ok {
            return true;
        }
        rest = &rest[idx + sock.len()..];
    }
    false
}

fn terminate_daemon_fallback(socket_path: &Path) -> bool {
    #[cfg(windows)]
    {
        let self_pid = std::process::id();
        let sock_escaped = socket_path.to_string_lossy().replace('\'', "''");
        let ps_exe = env::var_os("SystemRoot")
            .map(|r| PathBuf::from(r).join("System32\\WindowsPowerShell\\v1.0\\powershell.exe"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| PathBuf::from("powershell.exe"));
        let script = format!(
            "$sock = [regex]::Escape('{sock_escaped}'); \
             Get-CimInstance Win32_Process -Filter \"Name = 'oktin.exe'\" | \
             Where-Object {{ $_.ProcessId -ne {self_pid} -and $_.CommandLine -match '\\s(up|serve)(\\s|$)' -and $_.CommandLine -match ('(^|[\\s=\"''])' + $sock + '([\\s\"'']|$)') }} | \
             ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop; 'stopped' }}"
        );
        Command::new(ps_exe)
            .args(["-NoProfile", "-Command", &script])
            .output()
            .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("stopped"))
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        let my_pid = std::process::id();
        let sock_str = socket_path.to_string_lossy();
        let matching_pids = || -> Vec<u32> {
            let mut pids = Vec::new();
            #[cfg(target_os = "linux")]
            if let Ok(entries) = fs::read_dir("/proc") {
                for entry in entries.flatten() {
                    let Some(pid) = entry
                        .file_name()
                        .to_str()
                        .and_then(|s| s.parse::<u32>().ok())
                    else {
                        continue;
                    };
                    if pid == my_pid || !verify_pid_is_oktin(pid) {
                        continue;
                    }
                    if let Ok(bytes) = fs::read(format!("/proc/{pid}/cmdline")) {
                        let cmdline = String::from_utf8_lossy(&bytes).replace('\0', " ");
                        if cmdline_matches_socket(&cmdline, sock_str.as_ref()) {
                            pids.push(pid);
                        }
                    }
                }
            }
            #[cfg(all(unix, not(target_os = "linux")))]
            if let Ok(out) = Command::new("ps")
                .args(["-ax", "-o", "pid=,command="])
                .output()
                && out.status.success()
            {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let trimmed = line.trim_start();
                    let Some((pid_str, cmdline)) = trimmed.split_once(char::is_whitespace) else {
                        continue;
                    };
                    let Ok(pid) = pid_str.parse::<u32>() else {
                        continue;
                    };
                    let lower = cmdline.to_ascii_lowercase();
                    if pid != my_pid
                        && lower.contains("oktin")
                        && (lower.contains(" up") || lower.contains(" serve"))
                        && cmdline_matches_socket(cmdline, sock_str.as_ref())
                    {
                        pids.push(pid);
                    }
                }
            }
            pids
        };
        let pids = matching_pids();
        if pids.is_empty() {
            return false;
        }
        let mut any_sent = false;
        for pid in &pids {
            any_sent |= Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        }
        for _ in 0..50 {
            if matching_pids().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        for pid in matching_pids() {
            let _ = Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .status();
        }
        for _ in 0..20 {
            if matching_pids().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        any_sent
    }
}

pub(crate) fn stop_daemon_at_socket(socket_path: &Path) -> (bool, bool) {
    let pid_path = oktin_daemon::daemon_pid_path(socket_path);
    let device_path = oktin_daemon::daemon_device_path(socket_path);
    let had_socket = socket_path.exists();

    let pid_opt =
        oktin_daemon::read_sidecar_bounded(&pid_path, 64).and_then(|s| oktin_daemon::parse_pid(&s));
    let stopped = pid_opt.map(terminate_daemon_by_pid).unwrap_or(false)
        || terminate_daemon_fallback(socket_path);
    let pid_still_alive_oktin = pid_opt.is_some_and(verify_pid_is_oktin);

    if stopped || !pid_still_alive_oktin {
        if pid_path.exists() {
            let _ = fs::remove_file(&pid_path);
        }
        if device_path.exists() {
            let _ = fs::remove_file(&device_path);
        }
        if socket_path.exists() {
            let _ = fs::remove_file(socket_path);
        }
    }
    (stopped, had_socket)
}

pub(crate) fn cmd_stop(args: &[String]) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let (stopped, had_socket) = stop_daemon_at_socket(&socket_path);

    if stopped {
        println!("Oktin daemon stopped & model memory released (idle baseline).");
    } else if had_socket {
        println!("Cleaned up stale Oktin socket (no running daemon process found).");
    } else {
        println!("No active Oktin daemon found.");
    }
}

fn is_safe_model_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && !name.starts_with('.')
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
}

fn is_safe_shard_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && name.ends_with(".safetensors")
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('?')
        && !name.contains('#')
        && !name.contains('@')
        && !name.chars().any(|c| c.is_whitespace() || c.is_control())
}

pub(crate) fn is_safe_hf_repo(repo: &str) -> bool {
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

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

/// Resolve the user-private home directory, falling back to `USERPROFILE` on Windows
/// where `HOME` is often unset. Matches the convention used elsewhere in Oktin.
fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// Validate and normalize an `HF_ENDPOINT` base URL (trailing slashes removed).
fn normalize_hf_endpoint(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let (scheme, rest) = trimmed.split_once("://")?;
    if scheme != "https" && scheme != "http" {
        return None;
    }
    if rest.is_empty()
        || rest.contains(|c: char| c.is_whitespace() || c.is_control())
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains("..")
        || rest.contains('\\')
        || rest.contains('@')
    {
        return None;
    }
    if rest.split('/').next().unwrap_or("").is_empty() {
        return None;
    }
    Some(trimmed.to_string())
}

/// Resolve the Hub base URL, honoring the standard `HF_ENDPOINT` variable
/// (e.g. `https://hf-mirror.com`) for mirrors and offline-friendly networks.
fn hf_endpoint() -> String {
    match env::var_os("HF_ENDPOINT") {
        Some(raw) if !raw.to_string_lossy().trim().is_empty() => {
            match raw.to_str().and_then(normalize_hf_endpoint) {
                Some(endpoint) => endpoint,
                None => {
                    oktin_log!(
                        LogLevel::Error,
                        "oktin-cli",
                        "invalid_hf_endpoint",
                        "HF_ENDPOINT must be an http(s) URL without query, fragment or '..'."
                    );
                    process::exit(1);
                }
            }
        }
        _ => DEFAULT_HF_ENDPOINT.to_string(),
    }
}

fn hf_resolve_url(endpoint: &str, repo: &str, file: &str) -> String {
    format!(
        "{}/{repo}/resolve/main/{file}",
        endpoint.trim_end_matches('/')
    )
}

/// Keep curl's protocol restriction aligned with the configured endpoint scheme.
fn curl_proto_for_endpoint(endpoint: &str) -> &'static str {
    if endpoint.starts_with("http://") {
        "=http,https"
    } else {
        "=https"
    }
}

pub(crate) fn cmd_rm(args: &[String]) {
    if args.iter().any(|a| a == "--cache") {
        match oktin_loader::q4_cache::clear_q4_cache() {
            Ok(freed) => {
                let mb = freed as f64 / (1024.0 * 1024.0);
                println!("Cleared persistent .oktin Q4_G64 cache ({mb:.1} MiB freed).");
                return;
            }
            Err(err) => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "cache_clear_failed",
                    "Failed to clear Q4 cache: {err}"
                );
                process::exit(1);
            }
        }
    }
    let Some(target) = args.first() else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_model_arg",
            "model name is required. Example: oktin rm qwen2.5-coder-1.5b (or oktin rm --cache)"
        );
        process::exit(1);
    };
    if !is_safe_model_name(target) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "invalid_model_name",
            "model name '{target}' is invalid (path traversal rejected)."
        );
        process::exit(1);
    }
    let Some(home) = home_dir() else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_home",
            "Neither HOME nor USERPROFILE is set"
        );
        process::exit(1);
    };
    let models_root = home.join(".local/share/oktin/models");
    let target_path = models_root.join(target);
    if target_path.is_symlink() || target_path.is_file() {
        if let Err(err) = fs::remove_file(&target_path) {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "model_rm_failed",
                "Failed to remove {}: {err}",
                target_path.display()
            );
            process::exit(1);
        }
        println!("Model '{target}' removed successfully.");
    } else if target_path.is_dir() {
        if let Err(err) = fs::remove_dir_all(&target_path) {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "model_rm_failed",
                "Failed to remove directory {}: {err}",
                target_path.display()
            );
            process::exit(1);
        }
        println!("Model '{target}' removed successfully.");
    } else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "model_not_found",
            "Model '{target}' was not found in ~/.local/share/oktin/models/"
        );
        process::exit(1);
    }
}

pub(crate) fn cmd_pull(args: &[String]) {
    if env::var("OKTIN_OFFLINE").ok().as_deref() == Some("1") {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "zdr_policy_block",
            "ZDR_POLICY_BLOCK: OKTIN_OFFLINE=1 disables all outbound network calls ('oktin pull' blocked)."
        );
        process::exit(1);
    }
    let Some(repo) = args.first() else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_repo_arg",
            "HuggingFace repository is required. Example: oktin pull HuggingFaceTB/SmolLM2-135M-Instruct"
        );
        process::exit(1);
    };
    if !is_safe_hf_repo(repo) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "invalid_hf_repo",
            "repository '{repo}' is invalid. Use 'owner/model' without '..' or unsafe characters."
        );
        process::exit(1);
    }
    let Some(home) = home_dir() else {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_home",
            "Neither HOME nor USERPROFILE is set"
        );
        process::exit(1);
    };
    let endpoint = hf_endpoint();
    let proto = curl_proto_for_endpoint(&endpoint);
    let slug = repo.split('/').next_back().unwrap_or(repo).to_lowercase();
    if !is_safe_model_name(&slug) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "invalid_slug",
            "slug name '{slug}' is invalid."
        );
        process::exit(1);
    }
    let models_root = home.join(".local/share/oktin/models");
    let dest_dir = models_root.join(&slug);
    if let Err(err) = fs::create_dir_all(&dest_dir) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "dir_create_failed",
            "Failed to create directory {}: {err}",
            dest_dir.display()
        );
        process::exit(1);
    }
    let root_canon = match fs::canonicalize(&models_root) {
        Ok(p) => p,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "path_resolve_failed",
                "Failed to resolve models directory {}: {err}",
                models_root.display()
            );
            process::exit(1);
        }
    };
    let dest_canon = match fs::canonicalize(&dest_dir) {
        Ok(p) => p,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "path_resolve_failed",
                "Failed to resolve model destination {}: {err}",
                dest_dir.display()
            );
            process::exit(1);
        }
    };
    if !dest_canon.starts_with(&root_canon) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "path_escape_rejected",
            "destination '{}' escapes models root.",
            dest_dir.display()
        );
        process::exit(1);
    }
    let download_file = |file: &str, optional: bool| -> bool {
        let url = hf_resolve_url(&endpoint, repo, file);
        let part_dest = dest_dir.join(format!("{file}.part"));
        let final_dest = dest_dir.join(file);
        if final_dest.exists() {
            println!("Skipping {file} (already downloaded).");
            return true;
        }
        println!("Downloading {file} from {endpoint} ({repo})...");
        let status = Command::new("curl")
            .args([
                "-fL",
                "--connect-timeout",
                "30",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--speed-time",
                "30",
                "--speed-limit",
                "10240",
                "--proto",
                proto,
                "--max-redirs",
                "5",
                "-C",
                "-",
                "--progress-bar",
                "-o",
            ])
            .arg(&part_dest)
            .arg("--")
            .arg(&url)
            .status();
        match status {
            Ok(s) if s.success() => {
                if let Err(err) = fs::rename(&part_dest, &final_dest) {
                    oktin_log!(
                        LogLevel::Error,
                        "oktin-cli",
                        "download_rename_failed",
                        "Failed to move {file}.part to {file}: {err}"
                    );
                    process::exit(1);
                }
                true
            }
            _ => {
                if optional {
                    let _ = fs::remove_file(&part_dest);
                    false
                } else {
                    // Keep `.part` for non-optional files so re-running `oktin pull` resumes via `-C -`.
                    oktin_log!(
                        LogLevel::Error,
                        "oktin-cli",
                        "download_failed",
                        "Failed to download {file} from {url} (partial file kept for resume)"
                    );
                    process::exit(1);
                }
            }
        }
    };

    download_file("config.json", false);
    download_file("tokenizer.json", false);
    let has_index = dest_dir.join("model.safetensors.index.json").exists();
    if has_index || !download_file("model.safetensors", true) {
        // Large models (3B/7B/8B+) use sharded SafeTensors via model.safetensors.index.json
        if !download_file("model.safetensors.index.json", true) {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "download_failed",
                "Failed to download model.safetensors or model.safetensors.index.json from {repo}"
            );
            process::exit(1);
        }
        let index_path = dest_dir.join("model.safetensors.index.json");
        let index_text = fs::read_to_string(&index_path).unwrap_or_default();
        let weight_map_slice = index_text
            .find("\"weight_map\"")
            .and_then(|i| index_text[i..].find('{').map(|b| &index_text[i + b..]))
            .and_then(|s| s.find('}').map(|e| &s[..e]))
            .unwrap_or("");
        let mut shards: Vec<String> = Vec::new();
        // Extract unique safe shard filenames strictly from `"weight_map"`
        for token in weight_map_slice.split('"') {
            if is_safe_shard_filename(token) && !shards.iter().any(|s| s == token) {
                shards.push(token.to_string());
            }
        }
        shards.sort();
        if shards.is_empty() {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "invalid_shard_index",
                "No shard files found in model.safetensors.index.json"
            );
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

pub(crate) fn cmd_trim(args: &[String]) {
    let sock = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let mut client = match IpcClient::connect_at(&sock) {
        Ok(c) => c,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "daemon_offline",
                "Cannot connect to Oktin daemon at {}: {err} (fix: oktin serve --device auto --quant q4)",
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
        system: None,
        target_id: None,
    }) {
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "trim_send_failed",
            "Failed to send TRIM request: {err}"
        );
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
        Ok(None) => oktin_log!(
            LogLevel::Warn,
            "oktin-cli",
            "trim_eof",
            "Daemon closed connection without response."
        ),
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "trim_read_failed",
                "Failed to read TRIM response: {err}"
            );
            process::exit(1);
        }
    }
}

pub(crate) fn cmd_calibrate(args: &[String]) {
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
        oktin_log!(
            LogLevel::Error,
            "oktin-cli",
            "missing_model_arg",
            "Usage: oktin calibrate <model> [--dry-run] [--kv-quant bf16|q8|k8v4]"
        );
        process::exit(1);
    };
    let path =
        oktin_daemon::resolve_model_file(model_name).unwrap_or_else(|| PathBuf::from(model_name));
    let loader = match oktin_loader::open_model_auto(&path) {
        Ok(l) => l,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-cli",
                "model_open_failed",
                "Failed to open model '{model_name}': {err} (fix: oktin pull <hf-repo> or verify 'oktin list')"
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
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "calibration_save_failed",
                    "Failed to save calibration: {err}"
                );
                process::exit(1);
            }
        }
    }
}

pub(crate) fn cmd_tune(args: &[String]) {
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

pub(crate) fn cmd_eval_kl(args: &[String]) {
    use oktin_quant::quant_ladder::{
        LADDER_GROUP_SIZE, QuantTier, WeightFidelityReport, dequantize_block, eval_weight_fidelity,
        quantize_block,
    };
    let as_json = args.iter().any(|a| a == "--json");
    let use_quarot = args.iter().any(|a| a == "--quarot");
    let quick_mode = args.iter().any(|a| a == "--quick");
    let model_arg = parse_flag_value(args, "--model");

    // Full logit-level KL divergence / top-1 agreement / PPL delta evaluation (default when
    // --model is passed without --quick).
    if let (Some(m), false) = (&model_arg, quick_mode) {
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
                        oktin_log!(
                            LogLevel::Error,
                            "oktin-cli",
                            "eval_model_load_failed",
                            "Error loading BF16 reference for '{m}': {err}"
                        );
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
                        oktin_log!(
                            LogLevel::Error,
                            "oktin-cli",
                            "eval_model_load_failed",
                            "Error loading Q4_G64 candidate for '{m}': {err}"
                        );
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
                    println!(
                        "=== Oktin Logit-KL Eval (BF16 ref vs Q4_G64, model={name}, steps={steps}) ==="
                    );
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
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "model_not_found",
                    "Model '{m}' not found."
                );
                process::exit(1);
            }
            Err(err) => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "eval_model_load_failed",
                    "Error loading '{m}': {err}"
                );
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
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "model_not_found",
                    "Model '{m}' not found."
                );
                process::exit(1);
            }
            Err(err) => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-cli",
                    "eval_model_load_failed",
                    "Error loading '{m}': {err}"
                );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_hf_endpoint_accepts_mirrors() {
        assert_eq!(
            normalize_hf_endpoint("https://hf-mirror.com"),
            Some("https://hf-mirror.com".to_string())
        );
        assert_eq!(
            normalize_hf_endpoint("  https://hf-mirror.com///  "),
            Some("https://hf-mirror.com".to_string())
        );
        assert_eq!(
            normalize_hf_endpoint("http://127.0.0.1:8080/hf/"),
            Some("http://127.0.0.1:8080/hf".to_string())
        );
    }

    #[test]
    fn test_normalize_hf_endpoint_rejects_invalid_urls() {
        for bad in [
            "",
            "hf-mirror.com",
            "ftp://hf-mirror.com",
            "https://",
            "https://hf-mirror.com?token=x",
            "https://hf-mirror.com/#frag",
            "https://hf-mirror.com/../evil",
            "https://user@hf-mirror.com",
            "https://hf-mirror.com/a b",
            "https://hf-mirror.com\\evil",
            "https://hf-mirror.com/\x00evil",
            "https://hf-mirror.com/\x7fevil",
        ] {
            assert_eq!(normalize_hf_endpoint(bad), None, "should reject: {bad}");
        }
    }

    #[test]
    fn test_hf_resolve_url_and_proto() {
        assert_eq!(
            hf_resolve_url(
                DEFAULT_HF_ENDPOINT,
                "Qwen/Qwen2.5-3B-Instruct",
                "config.json"
            ),
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/main/config.json"
        );
        assert_eq!(
            hf_resolve_url(
                "https://hf-mirror.com/",
                "Qwen/Qwen2.5-3B-Instruct",
                "tokenizer.json"
            ),
            "https://hf-mirror.com/Qwen/Qwen2.5-3B-Instruct/resolve/main/tokenizer.json"
        );
        assert_eq!(curl_proto_for_endpoint("https://hf-mirror.com"), "=https");
        assert_eq!(
            curl_proto_for_endpoint("http://127.0.0.1:8080"),
            "=http,https"
        );
    }

    #[test]
    fn test_is_safe_shard_filename() {
        assert!(is_safe_shard_filename("model-00001-of-00002.safetensors"));
        for bad in [
            "",
            "-evil.safetensors",
            "../model.safetensors",
            "sub/model.safetensors",
            "sub\\model.safetensors",
            "model.safetensors?x=1",
            "model.safetensors#frag",
            "user@model.safetensors",
            "model 1.safetensors",
            "model\x00.safetensors",
            "model.bin",
        ] {
            assert!(!is_safe_shard_filename(bad), "should reject: {bad}");
        }
    }
}
