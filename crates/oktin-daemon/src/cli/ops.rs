use super::parse_flag_value;
use oktin_hw::HardwareProfile;
use oktin_hw::governor::{GovernorMode, read_psi_memory, sample_live_plan};
use oktin_ipc::{IpcClient, default_socket_path};
use std::path::PathBuf;
use std::process;
use std::thread;
use std::time::{Duration, Instant};

pub fn cmd_health(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let wait = args.iter().any(|a| a == "--wait");
    let timeout_s: u64 = parse_flag_value(args, "--timeout")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let socket = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let deadline = Instant::now() + Duration::from_secs(timeout_s);
    let ready = loop {
        if IpcClient::connect_at(&socket).is_ok() {
            break true;
        }
        if !wait || Instant::now() >= deadline {
            break false;
        }
        thread::sleep(Duration::from_millis(50));
    };

    if as_json {
        println!(
            "{{\"ready\":{},\"socket\":\"{}\"}}",
            ready,
            socket.display()
        );
    } else if ready {
        println!("ready ({})", socket.display());
    } else {
        println!("not ready ({})", socket.display());
    }

    if !ready {
        process::exit(1);
    }
}

pub fn cmd_metrics(args: &[String]) {
    let format = parse_flag_value(args, "--format").unwrap_or_else(|| "prometheus".to_string());
    let profile = HardwareProfile::detect();
    let psi = read_psi_memory();
    let plan = sample_live_plan(GovernorMode::Auto, profile.memory.total_mb);
    let daemon_up = if IpcClient::connect_at(default_socket_path()).is_ok() {
        1
    } else {
        0
    };

    if format.eq_ignore_ascii_case("json") {
        println!(
            "{{\"oktin_daemon_up\":{},\"oktin_ram_total_mb\":{},\"oktin_ram_available_mb\":{},\"oktin_psi_memory_some\":{:.2},\"oktin_trim_level\":{}}}",
            daemon_up,
            profile.memory.total_mb,
            profile.memory.available_mb,
            psi.some_avg10,
            plan.trim_level.as_u8()
        );
        return;
    }

    println!("# HELP oktin_daemon_up Whether the local Oktin daemon socket is reachable.");
    println!("# TYPE oktin_daemon_up gauge");
    println!("oktin_daemon_up {daemon_up}");
    println!("# HELP oktin_ram_available_mb Available host RAM in MiB.");
    println!("# TYPE oktin_ram_available_mb gauge");
    println!("oktin_ram_available_mb {}", profile.memory.available_mb);
    println!("# HELP oktin_psi_memory_some Linux PSI memory some_avg10 percentage.");
    println!("# TYPE oktin_psi_memory_some gauge");
    println!("oktin_psi_memory_some {:.2}", psi.some_avg10);
    println!("# HELP oktin_trim_level Current Adaptive Governor trim level (0-4).");
    println!("# TYPE oktin_trim_level gauge");
    println!("oktin_trim_level {}", plan.trim_level.as_u8());
}

pub fn cmd_monitor(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let once = args.iter().any(|a| a == "--once") || !args.iter().any(|a| a == "--interval");
    let interval_ms: u64 = parse_flag_value(args, "--interval")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000)
        .max(100);

    loop {
        let profile = HardwareProfile::detect();
        let psi = read_psi_memory();
        let plan = sample_live_plan(GovernorMode::Auto, profile.memory.total_mb);
        let daemon_online = IpcClient::connect_at(default_socket_path()).is_ok();
        let temp_str = match plan.thermal_c {
            Some(t) => format!("{t:.1}"),
            None => "null".to_string(),
        };

        if as_json {
            println!(
                "{{\"daemon_online\":{},\"ram_total_mb\":{},\"ram_avail_mb\":{},\"hot_budget_mb\":{},\"psi_mem_some\":{:.2},\"thermal_c\":{},\"trim_level\":{},\"kv_recommended\":\"{}\"}}",
                daemon_online,
                profile.memory.total_mb,
                profile.memory.available_mb,
                profile.budget.hot_ram_budget_mb,
                psi.some_avg10,
                temp_str,
                plan.trim_level.as_u8(),
                plan.recommended_kv_quant
            );
        } else {
            println!(
                "daemon={} ram={}/{}MB budget={}MB psi={:.2} temp={}C trim=L{} kv={}",
                if daemon_online { "up" } else { "down" },
                profile.memory.available_mb,
                profile.memory.total_mb,
                profile.budget.hot_ram_budget_mb,
                psi.some_avg10,
                temp_str,
                plan.trim_level.as_u8(),
                plan.recommended_kv_quant
            );
        }

        if once {
            break;
        }
        thread::sleep(Duration::from_millis(interval_ms));
    }
}

pub fn cmd_runs(args: &[String]) {
    let limit: usize = parse_flag_value(args, "--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let path = if let Ok(xdg) = std::env::var("XDG_STATE_HOME")
        && !xdg.trim().is_empty()
    {
        PathBuf::from(xdg).join("oktin").join("runs.jsonl")
    } else if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
    {
        PathBuf::from(home)
            .join(".local")
            .join("state")
            .join("oktin")
            .join("runs.jsonl")
    } else {
        eprintln!("No XDG_STATE_HOME or HOME set; cannot locate runs.jsonl.");
        return;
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

pub fn cmd_schema() {
    println!(
        r#"{{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Oktin Protocol Schemas (v0.1.2)",
  "type": "object",
  "properties": {{
    "kv_mode": {{ "type": "string", "enum": ["bf16", "q8", "k8v4", "turbo"] }},
    "zdr_mode": {{ "type": "string", "enum": ["strict", "ephemeral", "standard"] }},
    "trim_level": {{ "type": "integer", "minimum": 0, "maximum": 4 }},
    "default_max_tokens": {{ "const": {} }},
    "error_code": {{
      "type": "string",
      "enum": [
        "MODEL_NOT_FOUND",
        "CACHE_CORRUPT",
        "OUT_OF_MEMORY",
        "VRAM_EXHAUSTED",
        "BACKEND_FALLBACK",
        "UNSUPPORTED_ARCH",
        "INVALID_REQUEST",
        "CANCELLED",
        "ZDR_POLICY_BLOCK",
        "THERMAL_THROTTLE",
        "INTERNAL_ERROR"
      ]
    }}
  }}
}}"#,
        oktin_protocol::DEFAULT_MAX_TOKENS
    );
}
