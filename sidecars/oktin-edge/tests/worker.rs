use oktin_edge::{CommercialGateway, EdgeServer};
use oktin_ipc::{
    IpcServer, Method, Request,
    worker::{self, Reply},
};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    sync::Arc,
    thread,
    time::Duration,
};

#[test]
fn point_and_vision_use_the_worker_after_gateway_admission() {
    let path = std::env::temp_dir().join(format!("oktin-edge-{}-worker.sock", std::process::id()));
    let ipc = IpcServer::bind_at(&path).unwrap();
    let (addr, gw) = gateway(&path);
    let json = r#"{"png":"ab==","target":"Файл \"✓\""}"#;
    let vision =
        r#"{"messages":[{"content":[{"image_url":{"url":"data:image/png;base64,ab=="}}]}]}"#;
    let handler = thread::spawn(move || {
        for (method, body) in [(Method::Point, json), (Method::InferStream, vision)] {
            worker::respond(ipc.accept().unwrap(), |req| {
                assert_eq!(req.method, method);
                assert_eq!(req.prompt.as_deref(), Some(body));
                assert_eq!(req.system.as_deref(), Some("local-loopback"));
                Reply::json(200, r#"{"point_2d":[20,30]}"#).usage(9, 3, 2)
            })
            .unwrap();
        }
    });
    let send = |path: &str, body: &str, mime: &str, extra: &str| {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(s,"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {mime}\r\n{extra}Content-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut r = String::new();
        s.read_to_string(&mut r).unwrap();
        r
    };
    for (mime, extra, status) in [
        ("text/plain", "", "415"),
        (
            "application/json",
            "Origin: http://example.invalid\r\n",
            "403",
        ),
        (
            "application/json",
            "Authorization: Bearer invalid\r\n",
            "401",
        ),
    ] {
        assert!(send("/v1/point", "", mime, extra).starts_with(&format!("HTTP/1.1 {status}")));
    }
    for (path, body) in [("/v1/point", json), ("/v1/chat/completions", vision)] {
        let r = send(path, body, "application/json; charset=utf-8", "");
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        assert!(r.ends_with(r#"{"point_2d":[20,30]}"#));
        assert!(r.contains("Cache-Control: no-store"));
    }
    handler.join().unwrap();
    assert_eq!(
        gw.get_tenant_metering("local-loopback")
            .unwrap()
            .prompt_tokens,
        18
    );
    assert!(send("/v1/point", json, "application/json", "").starts_with("HTTP/1.1 502"));
}

fn gateway(path: &std::path::Path) -> (SocketAddr, Arc<CommercialGateway>) {
    let mut gw = CommercialGateway::new(path);
    gw.set_loopback_no_auth(true);
    gw.set_worker(true);
    let gw = Arc::new(gw);
    let server = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), gw.clone()).unwrap();
    let addr = server.local_addr().unwrap();
    thread::spawn(move || server.serve().unwrap());
    (addr, gw)
}

fn request(addr: SocketAddr, verb: &str, path: &str, data: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write!(
        s,
        "{verb} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{data}",
        data.len()
    )
    .unwrap();
    s
}

#[test]
fn readiness_follows_the_socket_and_embedding_usage_reaches_the_gateway() {
    let path = std::env::temp_dir().join(format!("oktin-edge-{}-ready.sock", std::process::id()));
    let (addr, _) = gateway(&path);
    let send = |verb: &str, path: &str, data: &str| {
        let mut s = request(addr, verb, path, data);
        let mut response = String::new();
        s.read_to_string(&mut response).unwrap();
        response
    };
    assert!(send("GET", "/health", "").starts_with("HTTP/1.1 503"));
    let ipc = IpcServer::bind_at(&path).unwrap();
    let handler = thread::spawn(move || {
        for expected in [Method::Ping, Method::Embed, Method::Rerank] {
            worker::respond(ipc.accept().unwrap(), |req| {
                assert_eq!(req.method, expected);
                if req.method == Method::Ping {
                    return Reply::json(200, r#"{"status":"ok"}"#);
                }
                assert_eq!(req.prompt.as_deref(), Some("{}"));
                Reply::json(200, "[]").usage(17, 0, 0)
            })
            .unwrap();
        }
    });
    assert!(send("GET", "/health", "").starts_with("HTTP/1.1 200"));
    for path in ["/v1/embeddings", "/rerank"] {
        let r = send("POST", path, "{}");
        assert!(r.contains("x-compute-tokens: 17"));
        assert!(r.ends_with("[]"));
    }
    handler.join().unwrap();
    assert!(send("GET", "/v1/metering", "").contains(r#""prompt_tokens":34"#));
}

#[test]
fn worker_models_receive_the_full_id_and_can_report_not_found() {
    let path = std::env::temp_dir().join(format!("oktin-edge-{}-models.sock", std::process::id()));
    let ipc = IpcServer::bind_at(&path).unwrap();
    let (addr, gw) = gateway(&path);
    let handler = thread::spawn(move || {
        for model in [None, Some("org/model"), Some("org/model"), Some("unknown")] {
            worker::respond(ipc.accept().unwrap(), |req| {
                assert_eq!(req.method, Method::ModelsList);
                assert_eq!(req.model.as_deref(), model);
                assert!(req.prompt.is_none());
                match model {
                    None => Reply::json(200, "[]"),
                    Some("unknown") => Reply::json(404, r#"{"error":"missing"}"#),
                    _ => Reply::json(200, r#"{"id":"org/model"}"#),
                }
            })
            .unwrap();
        }
    });
    for (suffix, status, body) in [
        ("", 200, "[]"),
        ("/org/model", 200, r#"{"id":"org/model"}"#),
        ("/org%2Fmodel", 200, r#"{"id":"org/model"}"#),
        ("/unknown", 404, r#"{"error":"missing"}"#),
    ] {
        let mut response = String::new();
        request(addr, "GET", &format!("/v1/models{suffix}"), "")
            .read_to_string(&mut response)
            .unwrap();
        assert!(
            response.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        assert!(response.ends_with(body));
    }
    handler.join().unwrap();
    assert_eq!(
        gw.get_tenant_metering("local-loopback")
            .map_or(0, |u| u.total_requests),
        0
    );
}

#[test]
fn worker_chat_flushes_before_done_and_meters_only_complete_streams() {
    let path = std::env::temp_dir().join(format!("oktin-edge-{}-sse.sock", std::process::id()));
    let ipc = IpcServer::bind_at(&path).unwrap();
    let (addr, gw) = gateway(&path);
    let chat = || request(addr, "POST", "/v1/chat/completions", r#"{"stream":true}"#);
    let mut client = chat();
    worker::respond(ipc.accept().unwrap(), |_| {
        Reply::json(429, r#"{"error":"busy"}"#).usage(9, 2, 3)
    })
    .unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 429 "));
    assert!(response.ends_with(r#"{"error":"busy"}"#));
    for complete in [false, true] {
        let mut client = BufReader::new(chat());
        let mut upstream = ipc.accept().unwrap();
        let mut line = String::new();
        BufReader::new(&upstream).read_line(&mut line).unwrap();
        let req = Request::parse_ndjson_line(&line).unwrap();
        assert_eq!(req.method, Method::InferStream);
        assert_eq!(req.prompt.as_deref(), Some(r#"{"stream":true}"#));
        let id = req.id;
        writeln!(
            upstream,
            r#"{{"id":"{id}","event":"worker.sse","text":"data: first\n\n"}}"#
        )
        .unwrap();
        // The worker deliberately withholds all subsequent frames until the client sees this one.
        let mut first = String::new();
        while !first.ends_with("data: first\n\n") {
            assert_ne!(client.read_line(&mut first).unwrap(), 0, "{first}");
        }
        assert!(first.starts_with("HTTP/1.1 200 "));
        assert!(first.contains("Content-Type: text/event-stream"));
        if complete {
            writeln!(
                upstream,
                r#"{{"id":"{id}","event":"worker.sse","text":"data: [DONE]\n\n"}}"#
            )
            .unwrap();
            writeln!(upstream, r#"{{"id":"{id}","event":"worker.done","status":200,"prompt_tokens":12,"cached_tokens":3,"output_tokens":5}}"#).unwrap();
        }
        drop(upstream);
        let mut tail = String::new();
        client.read_to_string(&mut tail).unwrap();
        assert_eq!(tail, if complete { "data: [DONE]\n\n" } else { "" });
    }
    let usage = gw.get_tenant_metering("local-loopback").unwrap();
    assert_eq!(
        (
            usage.total_requests,
            usage.prompt_tokens,
            usage.cached_tokens,
            usage.output_tokens
        ),
        (1, 12, 3, 5)
    );
}

// A second screenshot should never wait behind an old one.
#[test]
fn rejects_stale_points_and_accounts_only_successful_calls() {
    let path = std::env::temp_dir().join(format!("oktin-edge-{}-busy.sock", std::process::id()));
    let ipc = IpcServer::bind_at(&path).unwrap();
    let mut gw = CommercialGateway::new(&path);
    gw.set_loopback_no_auth(true);
    gw.set_worker(true);
    let gw = Arc::new(gw);
    let server = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), gw.clone()).unwrap();
    let addr = server.local_addr().unwrap();
    thread::spawn(move || server.serve().unwrap());
    let send = move || {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(b"POST /v1/point HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };
    let first = thread::spawn(send);
    let stream = ipc.accept().unwrap();
    assert!(send().starts_with("HTTP/1.1 429"));
    worker::respond(stream, |_| Reply::json(400, r#"{"error":"missing image"}"#)).unwrap();
    assert!(first.join().unwrap().starts_with("HTTP/1.1 400"));
    assert!(gw.get_tenant_metering("local-loopback").is_none());
}

#[test]
fn honors_text_limit_and_reassembles_multibyte_worker_replies() {
    let path = std::env::temp_dir().join(format!("oktin-edge-{}-large.sock", std::process::id()));
    let ipc = IpcServer::bind_at(&path).unwrap();
    let mut gw = CommercialGateway::new(&path);
    gw.set_loopback_no_auth(true);
    gw.set_worker(true);
    let server = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).unwrap();
    let addr = server.local_addr().unwrap();
    thread::spawn(move || server.serve().unwrap());
    let worker = thread::spawn(move || {
        worker::respond(ipc.accept().unwrap(), |req| {
            assert_eq!(req.method.as_str(), "embed.all");
            assert_eq!(req.prompt.unwrap().len(), 2 * 1024 * 1024);
            Reply::json(200, format!("\"{}東京\"", "a".repeat(1024 * 1024 - 2)))
        })
        .unwrap();
    });
    let send = |n: usize, send_body: bool| {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(6))).unwrap();
        write!(
            s,
            "POST /embed_all HTTP/1.1\r\nHost: localhost\r\nContent-Length: {n}\r\n\r\n"
        )
        .unwrap();
        if send_body {
            write!(s, "\"{}\"", "a".repeat(n - 2)).unwrap();
        }
        let mut response = String::new();
        s.read_to_string(&mut response).unwrap();
        response
    };
    assert!(send(2 * 1024 * 1024 + 1, false).starts_with("HTTP/1.1 413"));
    let r = send(2 * 1024 * 1024, true);
    assert!(r.starts_with("HTTP/1.1 200"));
    assert!(r.contains("x-compute-tokens: 0"));
    assert!(r.ends_with("東京\""));
    assert_eq!(r.split_once("\r\n\r\n").unwrap().1.len(), 1024 * 1024 + 6);
    worker.join().unwrap();
}
