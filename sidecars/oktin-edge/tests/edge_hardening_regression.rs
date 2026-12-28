//! Regression tests for gateway hardening:
//! 1. DNS-rebinding: in no-auth loopback mode the only cross-origin guard was
//!    the presence of an `Origin` header. A rebound hostname (evil.com → 127.0.0.1)
//!    sends no Origin (same-origin), so attacker JS reached every route. The
//!    gateway must also validate the `Host` header in no-auth mode.
//! 2. `/v1/embeddings` accepted an unbounded input array; ~4M empty strings fit
//!    in a 16 MiB body, each costing a synchronous daemon IPC round-trip.

use oktin_edge::{CommercialGateway, EdgeServer, TenantProfile};
use oktin_ipc::{
    IpcServer, Request, TokenUsage, format_delta, format_done, format_embedding, format_pong,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn temp_sock(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    std::env::temp_dir().join(format!("oktin_edge_hard_{name}_{nanos}.sock"))
}

fn spawn_embed_daemon(server: IpcServer) {
    thread::spawn(move || {
        loop {
            let Ok(mut stream) = server.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                if let Ok(req) = Request::parse_ndjson_line(&line) {
                    if req.method == oktin_ipc::Method::Embed {
                        let _ = writeln!(stream, "{}", format_embedding(&req.id, &[0.5, -0.5], 1));
                    } else if req.method == oktin_ipc::Method::InferStream {
                        let usage = TokenUsage {
                            prompt_tokens: 4,
                            cached_tokens: 0,
                            output_tokens: 1,
                            ttft_ms: 1,
                        };
                        let _ = writeln!(stream, "{}", format_delta(&req.id, "ok"));
                        let _ = writeln!(stream, "{}", format_done(&req.id, usage));
                    } else {
                        let _ = writeln!(stream, "{}", format_pong(&req.id));
                    }
                    let _ = stream.flush();
                }
                line.clear();
            }
        }
    });
}

fn spawn_noauth_edge(sock: &PathBuf) -> SocketAddr {
    let server = IpcServer::bind_at(sock).expect("bind UDS");
    spawn_embed_daemon(server);
    let mut gw = CommercialGateway::new(sock);
    gw.set_loopback_no_auth(true);
    let edge = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).expect("bind edge");
    let addr = edge.local_addr().expect("addr");
    thread::spawn(move || {
        let _ = edge.serve();
    });
    thread::sleep(Duration::from_millis(30));
    addr
}

fn spawn_keyed_edge(sock: &PathBuf) -> SocketAddr {
    let server = IpcServer::bind_at(sock).expect("bind UDS");
    spawn_embed_daemon(server);
    let mut gw = CommercialGateway::new(sock);
    gw.register_key(
        "sk-hard-key",
        TenantProfile {
            tenant_id: "hard-corp".to_string(),
            rps_limit: 1000.0,
            price_per_1m_tokens: 0.0,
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

fn raw_request(addr: SocketAddr, req: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.write_all(req.as_bytes()).expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read");
    resp
}

fn post(addr: SocketAddr, path: &str, host: &str, body: &str) -> String {
    raw_request(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

const CHAT_BODY: &str = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;

/// DNS-rebind: a foreign Host with no Origin header must be rejected in no-auth mode.
#[test]
fn test_noauth_rejects_foreign_host() {
    let sock = temp_sock("rebind");
    let addr = spawn_noauth_edge(&sock);
    let resp = post(addr, "/v1/chat/completions", "evil.example.com", CHAT_BODY);
    assert!(
        resp.starts_with("HTTP/1.1 403"),
        "rebound Host accepted: {resp}"
    );
    let _ = std::fs::remove_file(&sock);
}

/// Missing Host (HTTP/1.1 requires it) must also be rejected in no-auth mode.
#[test]
fn test_noauth_rejects_missing_host() {
    let sock = temp_sock("nohost");
    let addr = spawn_noauth_edge(&sock);
    let resp = raw_request(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{CHAT_BODY}",
            CHAT_BODY.len()
        ),
    );
    assert!(
        resp.starts_with("HTTP/1.1 403"),
        "missing Host accepted: {resp}"
    );
    let _ = std::fs::remove_file(&sock);
}

/// Legitimate loopback Host values (with and without port) must keep working.
#[test]
fn test_noauth_accepts_loopback_hosts() {
    let sock = temp_sock("lohost");
    let addr = spawn_noauth_edge(&sock);
    for host in [
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        "[::1]".to_string(),
        format!("localhost:{}", addr.port()),
        format!("127.0.0.1:{}", addr.port()),
        format!("[::1]:{}", addr.port()),
    ] {
        let resp = post(addr, "/v1/chat/completions", &host, CHAT_BODY);
        assert!(
            resp.starts_with("HTTP/1.1 200"),
            "loopback Host {host:?} rejected: {resp}"
        );
    }
    let _ = std::fs::remove_file(&sock);
}

/// Keyed mode is unaffected: auth (not Host) is the boundary there.
#[test]
fn test_keyed_mode_foreign_host_still_authenticates() {
    let sock = temp_sock("keyedhost");
    let addr = spawn_keyed_edge(&sock);
    let resp = raw_request(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: api.example.com\r\nAuthorization: Bearer sk-hard-key\r\nContent-Length: {}\r\n\r\n{CHAT_BODY}",
            CHAT_BODY.len()
        ),
    );
    assert!(resp.starts_with("HTTP/1.1 200"), "keyed mode broke: {resp}");
    let _ = std::fs::remove_file(&sock);
}

/// Embeddings: an oversized input array must be rejected before any IPC work.
#[test]
fn test_embeddings_input_count_capped() {
    let sock = temp_sock("embcap");
    let addr = spawn_noauth_edge(&sock);
    let items = vec!["\"x\""; 3000].join(",");
    let body = format!("{{\"model\":\"m\",\"input\":[{items}]}}");
    let resp = post(addr, "/v1/embeddings", "localhost", &body);
    assert!(
        resp.starts_with("HTTP/1.1 400"),
        "3000-item array accepted: {}",
        &resp[..resp.len().min(200)]
    );
    let _ = std::fs::remove_file(&sock);
}

/// A normal small embeddings array must still work end-to-end.
#[test]
fn test_embeddings_small_array_works() {
    let sock = temp_sock("embok");
    let addr = spawn_noauth_edge(&sock);
    let body = r#"{"model":"m","input":["a","b"]}"#;
    let resp = post(addr, "/v1/embeddings", "localhost", body);
    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    assert!(resp.contains("\"object\":\"list\""), "{resp}");
    assert!(resp.contains("\"index\":1"), "{resp}");
    let _ = std::fs::remove_file(&sock);
}
