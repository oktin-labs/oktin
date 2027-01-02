//! Regression tests for three gateway bugs:
//! 1. `done` usage counters live under a nested `"usage"` object, but were parsed
//!    as top-level keys → every API response reported 0 tokens and metering billed $0.
//! 2. `stream` was matched by first raw substring anywhere in the body, so a
//!    `"stream":true` inside a message object overrode top-level `"stream":false`.
//! 3. IPC read errors / mid-stream EOF were treated as clean completion, returning
//!    HTTP 200 with partial text instead of a 502.

use oktin_edge::{CommercialGateway, EdgeServer, TenantProfile};
use oktin_ipc::{IpcServer, Request, TokenUsage, format_delta, format_done};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const KEY: &str = "sk-test-regression-key";

fn temp_sock(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    std::env::temp_dir().join(format!("oktin_edge_regr_{name}_{nanos}.sock"))
}

/// Mock daemon: answers InferStream according to `mode`, pongs everything else.
fn spawn_daemon(server: IpcServer, mode: &'static str) {
    thread::spawn(move || {
        loop {
            let Ok(mut stream) = server.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                if let Ok(req) = Request::parse_ndjson_line(&line) {
                    if req.method == oktin_ipc::Method::InferStream {
                        let usage = TokenUsage {
                            prompt_tokens: 8,
                            cached_tokens: 3,
                            output_tokens: 2,
                            ttft_ms: 5,
                        };
                        match mode {
                            "normal" => {
                                let _ = writeln!(stream, "{}", format_delta(&req.id, "hello"));
                                let _ = writeln!(stream, "{}", format_done(&req.id, usage));
                            }
                            "loop" => {
                                let _ = writeln!(stream, "{}", format_delta(&req.id, "partial"));
                                let mut done = format_done(&req.id, usage);
                                done.pop();
                                done.push_str(",\"stop_reason\":\"loop_guard\"}");
                                let _ = writeln!(stream, "{done}");
                            }
                            "truncate" => {
                                // One delta, then EOF: daemon died mid-generation.
                                let _ = writeln!(stream, "{}", format_delta(&req.id, "partial"));
                                let _ = stream.flush();
                                line.clear();
                                break;
                            }
                            _ => {}
                        }
                    } else if mode == "loop"
                        && req.method == oktin_ipc::Method::SessionConfig
                        && !req
                            .prompt
                            .as_deref()
                            .unwrap_or_default()
                            .split(';')
                            .any(|p| p == "loop_guard=1")
                    {
                        let _ = writeln!(
                            stream,
                            "{}",
                            oktin_ipc::format_error(
                                &req.id,
                                "missing_guard",
                                "loop guard not forwarded"
                            )
                        );
                    } else {
                        let _ = writeln!(stream, "{}", oktin_ipc::format_pong(&req.id));
                    }
                    let _ = stream.flush();
                }
                line.clear();
            }
        }
    });
}

fn spawn_edge(sock: &PathBuf, mode: &'static str) -> std::net::SocketAddr {
    let server = IpcServer::bind_at(sock).expect("bind UDS");
    spawn_daemon(server, mode);
    let mut gw = CommercialGateway::new(sock);
    gw.register_key(
        KEY,
        TenantProfile {
            tenant_id: "regr-corp".to_string(),
            rps_limit: 1000.0,
            price_per_1m_tokens: 2.0,
        },
    );
    let edge = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).expect("bind edge");
    let addr = edge.local_addr().expect("addr");
    thread::spawn(move || {
        let _ = edge.serve();
    });
    thread::sleep(Duration::from_millis(30));
    addr
}

fn http_post(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read");
    resp
}

/// Bug 1: buffered chat completion must report the daemon's real usage counts.
#[test]
fn test_buffered_usage_counters_not_zero() {
    let sock = temp_sock("usage");
    let addr = spawn_edge(&sock, "normal");
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let resp = http_post(addr, "/v1/chat/completions", body);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(
        resp.contains("\"prompt_tokens\":8"),
        "usage not parsed: {resp}"
    );
    assert!(resp.contains("\"completion_tokens\":2"), "{resp}");
    assert!(resp.contains("\"total_tokens\":10"), "{resp}");
    let _ = std::fs::remove_file(&sock);
}

/// Bug 1: metering must record real tokens and a non-zero bill.
#[test]
fn test_metering_bills_real_tokens() {
    let sock = temp_sock("meter");
    let addr = spawn_edge(&sock, "normal");
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let resp = http_post(addr, "/v1/chat/completions", body);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");

    let mut stream = TcpStream::connect(addr).expect("connect");
    let req = format!(
        "GET /v1/metering HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read");
    assert!(
        resp.contains("\"prompt_tokens\":8"),
        "metering zero: {resp}"
    );
    assert!(resp.contains("\"output_tokens\":2"), "{resp}");
    // 8 prompt (3 cached) + 2 output at $2/1M: bill must be > 0.
    assert!(
        !resp.contains("\"billed_usd\":0.000000"),
        "billed $0: {resp}"
    );
    let _ = std::fs::remove_file(&sock);
}

/// Bug 2: a nested "stream":true inside a message must not override top-level false.
#[test]
fn test_nested_stream_flag_does_not_override_top_level() {
    let sock = temp_sock("stream");
    let addr = spawn_edge(&sock, "normal");
    let body =
        r#"{"model":"m","messages":[{"role":"user","content":"hi","stream":true}],"stream":false}"#;
    let resp = http_post(addr, "/v1/chat/completions", body);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(
        resp.contains("application/json"),
        "nested stream:true forced SSE: {resp}"
    );
    assert!(resp.contains("chat.completion\""), "{resp}");
    let _ = std::fs::remove_file(&sock);
}

/// Bug 2 (Anthropic route): same nested-key spoof via raw substring match.
#[test]
fn test_messages_nested_stream_flag_does_not_override() {
    let sock = temp_sock("astream");
    let addr = spawn_edge(&sock, "normal");
    let body = r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi","stream":true}],"stream":false}"#;
    let resp = http_post(addr, "/v1/messages", body);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(
        resp.contains("application/json"),
        "nested stream:true forced SSE: {resp}"
    );
    let _ = std::fs::remove_file(&sock);
}

/// Bug 3: daemon dying mid-stream must produce a 502, not a fake-complete 200.
#[test]
fn test_truncated_ipc_stream_returns_502() {
    let sock = temp_sock("trunc");
    let addr = spawn_edge(&sock, "truncate");
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let resp = http_post(addr, "/v1/chat/completions", body);
    assert!(
        resp.starts_with("HTTP/1.1 502"),
        "partial text returned as success: {resp}"
    );
    let _ = std::fs::remove_file(&sock);
}

/// Bug 3 (completions route): same truncation must not yield finish_reason "stop".
#[test]
fn test_truncated_completions_returns_502() {
    let sock = temp_sock("ctrunc");
    let addr = spawn_edge(&sock, "truncate");
    let body = r#"{"model":"m","prompt":"hi"}"#;
    let resp = http_post(addr, "/v1/completions", body);
    assert!(
        resp.starts_with("HTTP/1.1 502"),
        "partial text returned as success: {resp}"
    );
    let _ = std::fs::remove_file(&sock);
}

#[test]
fn loop_guard_reason_reaches_each_http_api() {
    let sock = temp_sock("loop-reason");
    let addr = spawn_edge(&sock, "loop");
    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"loop_guard":true}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"loop_guard":true,"stream":true}"#,
        ),
        (
            "/v1/messages",
            r#"{"messages":[{"role":"user","content":"hi"}],"loop_guard":true}"#,
        ),
        (
            "/v1/messages",
            r#"{"messages":[{"role":"user","content":"hi"}],"loop_guard":true,"stream":true}"#,
        ),
        ("/v1/completions", r#"{"prompt":"hi","loop_guard":true}"#),
        ("/v1/responses", r#"{"input":"hi","loop_guard":true}"#),
    ] {
        let response = http_post(addr, path, body);
        assert!(
            response.starts_with("HTTP/1.1 200 OK"),
            "{path}: {response}"
        );
        assert!(response.contains("loop_guard"), "{path}: {response}");
    }
    let _ = std::fs::remove_file(&sock);
}

#[test]
fn tool_loop_rejected_only_with_explicit_opt_in() {
    let sock = temp_sock("loop-tools");
    let addr = spawn_edge(&sock, "normal");
    let pair = |i| {
        format!(
            r#"{{"role":"assistant","tool_calls":[{{"id":"call{i}","type":"function","function":{{"name":"read","arguments":"{{}}"}}}}]}},{{"role":"tool","tool_call_id":"call{i}","content":"unchanged"}}"#
        )
    };
    let messages = (0..3).map(pair).collect::<Vec<_>>().join(",");
    let enabled = format!(r#"{{"loop_guard":true,"messages":[{messages}]}}"#);
    let disabled = format!(r#"{{"messages":[{messages}]}}"#);
    let rejected = http_post(addr, "/v1/chat/completions", &enabled);
    assert!(rejected.starts_with("HTTP/1.1 409"), "{rejected}");
    assert!(rejected.contains("loop_guard"));
    let accepted = http_post(addr, "/v1/chat/completions", &disabled);
    assert!(accepted.starts_with("HTTP/1.1 200"), "{accepted}");
    let _ = std::fs::remove_file(&sock);
}
