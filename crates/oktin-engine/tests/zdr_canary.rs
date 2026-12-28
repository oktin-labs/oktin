//! ZDR Canary & Default-Strict Policy verification tests.

use oktin_protocol::{ErrorCode, ZdrMode, ZdrPolicy, zeroize_bytes, zeroize_f32, zeroize_u32};
use std::fs;
use std::path::PathBuf;

#[test]
fn test_zdr_strict_default_blocks_all_persistence() {
    let policy = ZdrPolicy::default();
    assert_eq!(policy.mode, ZdrMode::Strict);
    assert!(!policy.allow_kv_spill);
    assert!(!policy.allow_runs_log);
    assert!(!policy.allow_prefix_cache);

    // Explicit opt-in flags must stay forced off in Strict and Ephemeral modes.
    let strict_forced = ZdrPolicy::from_flags(ZdrMode::Strict, true, true, true, false, false);
    assert!(!strict_forced.allow_kv_spill);
    assert!(!strict_forced.allow_runs_log);
    assert!(!strict_forced.allow_prefix_cache);

    let ephemeral = ZdrPolicy::from_flags(ZdrMode::Ephemeral, true, true, true, false, false);
    assert!(!ephemeral.allow_kv_spill);
    assert!(!ephemeral.allow_runs_log);
    assert!(!ephemeral.allow_prefix_cache);
    assert!(ephemeral.active_gpu_zeroize);
    assert!(ephemeral.mlock_request_bufs);
}

#[test]
fn test_zdr_canary_zeroize_and_no_disk_leak() {
    let canary = b"OKTIN_ZDR_CANARY_9F3C_SECRET";
    let mut prompt_buf = canary.to_vec();
    let mut tokens = vec![101u32, 202, 303, 404];
    let mut logits = vec![0.5f32, 1.5, -2.5, 4.0];

    zeroize_bytes(&mut prompt_buf);
    zeroize_u32(&mut tokens);
    zeroize_f32(&mut logits);

    assert!(prompt_buf.iter().all(|&b| b == 0));
    assert!(tokens.iter().all(|&t| t == 0));
    assert!(logits.iter().all(|&v| v == 0.0));

    // Confirm runs receipt schema rejects prompt text fields and stays strictly numeric.
    let dir: PathBuf =
        std::env::temp_dir().join(format!("oktin_zdr_canary_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let receipt_path = dir.join("runs.jsonl");
    let receipt = oktin_protocol::RunReceipt {
        ts_unix_ms: 1700000000000,
        model: "test-model".to_string(),
        quant: "Q4_G64".to_string(),
        kv_mode: "k8v4".to_string(),
        backend: "cpu".to_string(),
        prompt_tokens: 4,
        cached_tokens: 0,
        output_tokens: 2,
        load_ms: 1.0,
        ttft_ms: 2.0,
        decode_ms: 3.0,
        decode_tps: 333.3,
        kv_hit_pct: 0.0,
        rss_mb: 16,
        peak_rss_mb: 18,
        vram_mb: 0,
        weights_mb: 12.0,
        kv_cache_mb: 2.0,
        scratch_mb: 2.0,
        stop_reason: "completed".to_string(),
    };
    oktin_engine::append_run_receipt(&receipt_path, &receipt).expect("append");
    let raw = fs::read_to_string(&receipt_path).expect("read");
    assert!(!raw.contains("OKTIN_ZDR_CANARY_9F3C_SECRET"));
    assert_eq!(ErrorCode::ZdrPolicyBlock.as_str(), "ZDR_POLICY_BLOCK");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_zdr_structured_log_format_and_sanitization() {
    let json_line = oktin_protocol::format_log_event(
        oktin_protocol::LogLevel::Warn,
        "oktin-daemon\ninjected",
        "kv_trim\r\x1b[31m",
        "auto-trimmed 12.5 MiB\n\"quoted\"\x00",
        true,
    );
    assert!(!json_line.contains('\n'));
    assert!(!json_line.contains('\r'));
    assert!(!json_line.contains('\x1b'));
    assert!(!json_line.contains('\x00'));
    assert_eq!(
        json_line,
        r#"{"level":"warn","target":"oktin-daemoninjected","code":"kv_trim[31m","msg":"auto-trimmed 12.5 MiB\"quoted\""}"#
    );

    let kv_line = oktin_protocol::format_log_event(
        oktin_protocol::LogLevel::Error,
        "oktin-edge",
        "bind_failed",
        "port=8080\r\nerror=\"in use\"",
        false,
    );
    assert!(!kv_line.contains('\n'));
    assert!(!kv_line.contains('\r'));
    assert_eq!(
        kv_line,
        r#"level=error target=oktin-edge code=bind_failed msg="port=8080error=\"in use\"""#
    );
    // Ensure exactly the 4 documented fields exist and no extra prompt/token fields are injected.
    assert!(!kv_line.contains("prompt="));
    assert!(!kv_line.contains("token_id="));
    assert!(!kv_line.contains("api_key="));
}
