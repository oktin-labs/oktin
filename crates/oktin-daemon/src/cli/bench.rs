use std::path::PathBuf;
use std::time::Instant;

use oktin_hw::power::{compute_efficiency, sample_power};
use oktin_ipc::{IpcClient, Method, Request, default_socket_path, extract_json_f64};

use super::parse_flag_value;

const DEFAULT_BENCH_PROMPT: &str =
    "Explain why memory bandwidth limits LLM token decoding in two sentences.";

fn extract_json_string(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

#[derive(Debug, Clone)]
struct BenchRun {
    ttft_ms: f64,
    decode_ms: f64,
    total_ms: f64,
    tokens: usize,
    decode_tps: f64,
}

fn run_once(
    client: &mut IpcClient,
    req_id: &str,
    model: &str,
    prompt: &str,
) -> Result<BenchRun, String> {
    let t_start = Instant::now();
    client
        .send_request(&Request {
            id: req_id.to_string(),
            method: Method::InferStream,
            model: Some(model.to_string()),
            prompt: Some(prompt.to_string()),
            system: None,
            target_id: None,
        })
        .map_err(|e| format!("send_request failed: {e}"))?;

    let mut first_token_at: Option<Instant> = None;
    let mut tokens: usize = 0;
    loop {
        match client.read_line() {
            Ok(Some(line)) => match extract_json_string(&line, "event").as_deref() {
                Some("delta") => {
                    if first_token_at.is_none() {
                        first_token_at = Some(Instant::now());
                    }
                    tokens += 1;
                }
                Some("done") => break,
                Some("error") => {
                    let msg = extract_json_string(&line, "message")
                        .unwrap_or_else(|| "unknown daemon error".to_string());
                    return Err(msg);
                }
                _ => {}
            },
            Ok(None) => break,
            Err(e) => return Err(format!("read_line failed: {e}")),
        }
    }

    let t_end = Instant::now();
    let total_ms = t_end.duration_since(t_start).as_secs_f64() * 1000.0;
    let ttft_ms = first_token_at
        .map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0)
        .unwrap_or(total_ms);
    let decode_ms = first_token_at
        .map(|t| t_end.duration_since(t).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let decode_tps = if tokens > 1 && decode_ms > 0.0 {
        ((tokens - 1) as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };

    Ok(BenchRun {
        ttft_ms,
        decode_ms,
        total_ms,
        tokens,
        decode_tps,
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn cmd_bench(
    args: &[String],
    ensure_daemon: impl FnOnce(&std::path::Path, &str, &str, &str) -> Result<IpcClient, String>,
) {
    let socket_path = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let Some(model) = parse_flag_value(args, "--model") else {
        oktin_protocol::oktin_log!(
            oktin_protocol::LogLevel::Error,
            "oktin-cli",
            "missing_model_arg",
            "--model <name> is required. Usage: oktin bench --model <name> [--device gpu|cpu|hybrid|auto] [--quant q4|bf16] [--runs N] [--soak N] [--prompt \"...\"] [--json]"
        );
        std::process::exit(1);
    };
    let device = parse_flag_value(args, "--device").unwrap_or_else(|| "auto".to_string());
    let quant = parse_flag_value(args, "--quant").unwrap_or_else(|| "q4".to_string());
    let soak = parse_flag_value(args, "--soak").and_then(|s| s.parse::<usize>().ok());
    let runs: usize = soak
        .or_else(|| parse_flag_value(args, "--runs").and_then(|s| s.parse::<usize>().ok()))
        .unwrap_or(1)
        .max(1);
    let prompt =
        parse_flag_value(args, "--prompt").unwrap_or_else(|| DEFAULT_BENCH_PROMPT.to_string());
    let as_json = args.iter().any(|a| a == "--json");

    let mut client = match IpcClient::connect_at(&socket_path) {
        Ok(c) => c,
        Err(_) => match ensure_daemon(&socket_path, &model, &device, &quant) {
            Ok(c) => c,
            Err(err) => {
                oktin_protocol::oktin_log!(
                    oktin_protocol::LogLevel::Error,
                    "oktin-cli",
                    "bench_daemon_error",
                    "{err}"
                );
                std::process::exit(1);
            }
        },
    };

    let p_before = sample_power();
    let mut results = Vec::with_capacity(runs);
    for i in 0..runs {
        let req_id = format!("bench-{}", i + 1);
        match run_once(&mut client, &req_id, &model, &prompt) {
            Ok(r) => results.push(r),
            Err(err) => {
                oktin_protocol::oktin_log!(
                    oktin_protocol::LogLevel::Error,
                    "oktin-cli",
                    "bench_run_failed",
                    "bench run {} failed: {err}",
                    i + 1
                );
                std::process::exit(1);
            }
        }
    }
    let p_after = sample_power();

    // Query live memory breakdown while KV cache and scratch buffers are warm.
    let (
        mut load_ms,
        mut weights_mb,
        mut kv_cache_mb,
        mut scratch_mb,
        mut peak_rss_mb,
        mut vram_mb,
    ) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    if client
        .send_request(&Request {
            id: "bench-mem".to_string(),
            method: Method::MemoryStats,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        })
        .is_ok()
        && let Ok(Some(line)) = client.read_line()
    {
        load_ms = extract_json_f64(&line, "load_ms").unwrap_or(0.0);
        weights_mb = extract_json_f64(&line, "weights_mb").unwrap_or(0.0);
        kv_cache_mb = extract_json_f64(&line, "kv_cache_mb").unwrap_or(0.0);
        scratch_mb = extract_json_f64(&line, "scratch_mb").unwrap_or(0.0);
        peak_rss_mb = extract_json_f64(&line, "peak_rss_mb").unwrap_or(0.0);
        vram_mb = extract_json_f64(&line, "vram_mb").unwrap_or(0.0);
    }

    let n = results.len() as f64;
    let avg_ttft_ms = results.iter().map(|r| r.ttft_ms).sum::<f64>() / n;
    let avg_decode_ms = results.iter().map(|r| r.decode_ms).sum::<f64>() / n;
    let avg_total_ms = results.iter().map(|r| r.total_ms).sum::<f64>() / n;
    let avg_tokens = results.iter().map(|r| r.tokens as f64).sum::<f64>() / n;
    let avg_decode_tps = results.iter().map(|r| r.decode_tps).sum::<f64>() / n;

    let mut ttfts: Vec<f64> = results.iter().map(|r| r.ttft_ms).collect();
    ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut tps_vals: Vec<f64> = results.iter().map(|r| r.decode_tps).collect();
    tps_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let p50_ttft = percentile(&ttfts, 0.50);
    let p99_ttft = percentile(&ttfts, 0.99);
    let median_tps = percentile(&tps_vals, 0.50);

    let power_w = p_after.gpu_power_w.or(p_before.gpu_power_w).unwrap_or(0.0);
    let gpu_temp_c = p_after.gpu_temp_c.or(p_before.gpu_temp_c).unwrap_or(0.0);
    let cpu_temp_c = p_after.cpu_temp_c.or(p_before.cpu_temp_c).unwrap_or(0.0);
    let (tps_per_w, mj_per_mtok) = compute_efficiency(median_tps, power_w);

    if as_json {
        println!(
            "{{\"schema\":\"oktin.bench.v1\",\"model\":\"{model}\",\"device\":\"{device}\",\"quant\":\"{quant}\",\"runs\":{runs},\"avg_ttft_ms\":{avg_ttft_ms:.2},\"p50_ttft_ms\":{p50_ttft:.2},\"p99_ttft_ms\":{p99_ttft:.2},\"avg_decode_ms\":{avg_decode_ms:.2},\"avg_total_ms\":{avg_total_ms:.2},\"avg_tokens\":{avg_tokens:.1},\"avg_decode_tps\":{avg_decode_tps:.2},\"median_decode_tps\":{median_tps:.2},\"power_w\":{power_w:.2},\"tok_per_s_per_w\":{tps_per_w:.2},\"mj_per_mtok\":{mj_per_mtok:.0},\"gpu_temp_c\":{gpu_temp_c:.1},\"cpu_temp_c\":{cpu_temp_c:.1},\"load_ms\":{load_ms:.2},\"weights_mb\":{weights_mb:.2},\"kv_cache_mb\":{kv_cache_mb:.2},\"scratch_mb\":{scratch_mb:.2},\"peak_rss_mb\":{peak_rss_mb:.2},\"vram_mb\":{vram_mb:.2}}}"
        );
        return;
    }

    println!("=== Oktin Bench Receipt ===");
    println!("Model        : {model} ({device}, {quant})");
    println!("Runs         : {runs}");
    println!("TTFT avg/p50/p99 : {avg_ttft_ms:.1} / {p50_ttft:.1} / {p99_ttft:.1} ms");
    println!("Avg Decode   : {avg_decode_ms:.1} ms ({avg_tokens:.1} tokens)");
    println!("Avg Total    : {avg_total_ms:.1} ms");
    println!(
        "Decode TPS   : {median_tps:.2} tok/s median ({avg_decode_tps:.2} avg, TTFT excluded)"
    );
    if weights_mb > 0.0 || peak_rss_mb > 0.0 {
        println!(
            "Memory       : weights {weights_mb:.1} MiB | kv {kv_cache_mb:.1} MiB | scratch {scratch_mb:.1} MiB | peak RSS {peak_rss_mb:.0} MiB | VRAM {vram_mb:.0} MiB"
        );
    }
    if power_w > 0.0 {
        println!(
            "Power / Eff  : {power_w:.1} W | {tps_per_w:.2} tok/s/W | {mj_per_mtok:.0} mJ/Mtok"
        );
    }
    if gpu_temp_c > 0.0 || cpu_temp_c > 0.0 {
        println!("Thermals     : GPU {gpu_temp_c:.1}°C | CPU {cpu_temp_c:.1}°C");
    }
}
