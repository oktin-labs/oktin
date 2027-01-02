use oktin_daemon::{DaemonState, serve_server};
use oktin_hw::HardwareProfile;
use oktin_ipc::{IpcClient, IpcServer, Method, Request, extract_json_string};
use oktin_loader::open_model_auto;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn ipc_pair() -> (oktin_ipc::IpcStream, oktin_ipc::IpcStream) {
    #[cfg(unix)]
    {
        oktin_ipc::IpcStream::pair().unwrap()
    }
    #[cfg(not(unix))]
    {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        (client, server)
    }
}

fn temp_path(name: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    std::env::temp_dir().join(format!("oktin_integ_{name}_{nanos}.{ext}"))
}

/// Builds a tiny valid 1-layer BF16 SafeTensors model on disk for real end-to-end inference tests.
fn write_tiny_safetensors(name: &str) -> PathBuf {
    let dir = temp_path(name, "dir");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cfg = r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":128,"vocab_size":256,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;
    std::fs::write(dir.join("config.json"), cfg).expect("write config.json");

    let specs: &[(&str, &[usize])] = &[
        ("model.embed_tokens.weight", &[256, 64]),
        ("model.layers.0.input_layernorm.weight", &[64]),
        ("model.layers.0.self_attn.q_proj.weight", &[64, 64]),
        ("model.layers.0.self_attn.k_proj.weight", &[64, 64]),
        ("model.layers.0.self_attn.v_proj.weight", &[64, 64]),
        ("model.layers.0.self_attn.o_proj.weight", &[64, 64]),
        ("model.layers.0.post_attention_layernorm.weight", &[64]),
        ("model.layers.0.mlp.gate_proj.weight", &[128, 64]),
        ("model.layers.0.mlp.up_proj.weight", &[128, 64]),
        ("model.layers.0.mlp.down_proj.weight", &[64, 128]),
        ("model.norm.weight", &[64]),
    ];
    let mut header_entries = Vec::new();
    let mut data = Vec::new();
    for &(tname, shape) in specs {
        let count: usize = shape.iter().product();
        let start = data.len();
        let val_bits: u16 = if tname.contains("norm") {
            0x3F80
        } else {
            0x3C00
        };
        for _ in 0..count {
            data.extend_from_slice(&val_bits.to_le_bytes());
        }
        let end = data.len();
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{tname}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header = format!("{{{}}}", header_entries.join(","));
    let hbytes = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hbytes.len() + data.len());
    file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hbytes);
    file_bytes.extend_from_slice(&data);
    let model_path = dir.join("model.safetensors");
    std::fs::write(&model_path, &file_bytes).expect("write model.safetensors");
    model_path
}

#[test]
fn test_parallel_clients_streaming_and_cancel() {
    let sock = temp_path("parallel", "sock");
    let model_path = write_tiny_safetensors("parallel");
    let loader = open_model_auto(&model_path).expect("open tiny safetensors");
    let server = IpcServer::bind_at(&sock).expect("bind");
    let state = Arc::new(DaemonState::with_loader(
        HardwareProfile::detect(),
        Some(loader),
        None,
        "tiny-test-bf16".to_string(),
    ));

    thread::spawn(move || {
        let _ = serve_server(server, state);
    });
    thread::sleep(Duration::from_millis(30));

    // Client 1: ping + models.list + real streaming forward pass
    let sock1 = sock.clone();
    let h1 = thread::spawn(move || {
        let mut c1 = IpcClient::connect_at(&sock1).expect("connect 1");
        c1.send_request(&Request {
            id: "p1".to_string(),
            method: Method::Ping,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        })
        .expect("ping");
        let pong = c1.read_line().expect("read").expect("pong");
        assert_eq!(extract_json_string(&pong, "event").as_deref(), Some("pong"));

        c1.send_request(&Request {
            id: "m1".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        })
        .expect("models");
        let models = c1.read_line().expect("read").expect("models");
        assert_eq!(
            extract_json_string(&models, "event").as_deref(),
            Some("models")
        );

        c1.send_request(&Request {
            id: "s1".to_string(),
            method: Method::InferStream,
            model: None,
            prompt: Some("satu dua tiga".to_string()),
            system: None,
            target_id: None,
        })
        .expect("stream");

        let mut collected = String::new();
        let mut saw_done = false;
        while let Ok(Some(line)) = c1.read_line() {
            match extract_json_string(&line, "event").as_deref() {
                Some("delta") => {
                    if let Some(t) = extract_json_string(&line, "text") {
                        collected.push_str(&t);
                    }
                }
                Some("done") => {
                    saw_done = true;
                    break;
                }
                _ => break,
            }
        }
        assert!(saw_done);
        assert!(!collected.is_empty());
    });

    // Client 2: start stream and verify cancel endpoint responds cleanly
    let sock2 = sock.clone();
    let h2 = thread::spawn(move || {
        let mut c2 = IpcClient::connect_at(&sock2).expect("connect 2");
        let long_prompt = (0..12)
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ");

        c2.send_request(&Request {
            id: "s2".to_string(),
            method: Method::InferStream,
            model: None,
            prompt: Some(long_prompt),
            system: None,
            target_id: None,
        })
        .expect("stream 2");

        let first = c2.read_line().expect("read").expect("delta");
        assert_eq!(
            extract_json_string(&first, "event").as_deref(),
            Some("delta")
        );

        let mut c_cancel = IpcClient::connect_at(&sock2).expect("connect cancel");
        c_cancel
            .send_request(&Request {
                id: "c2".to_string(),
                method: Method::InferCancel,
                model: None,
                prompt: None,
                system: None,
                target_id: Some("s2".to_string()),
            })
            .expect("cancel");

        let mut finished = false;
        while let Ok(Some(line)) = c2.read_line() {
            let ev = extract_json_string(&line, "event");
            if ev.as_deref() == Some("cancelled") || ev.as_deref() == Some("done") {
                finished = true;
                break;
            }
        }
        assert!(finished);
    });

    h1.join().expect("h1");
    h2.join().expect("h2");
    let _ = std::fs::remove_file(&sock);
    if let Some(dir) = model_path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn test_abrupt_client_disconnect_keeps_daemon_healthy() {
    let sock = temp_path("disconnect", "sock");
    let model_path = write_tiny_safetensors("disconnect");
    let loader = open_model_auto(&model_path).expect("open tiny safetensors");
    let server = IpcServer::bind_at(&sock).expect("bind");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&sock).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    let state = Arc::new(DaemonState::with_loader(
        HardwareProfile::detect(),
        Some(loader),
        None,
        "tiny-test-bf16".to_string(),
    ));

    thread::spawn(move || {
        let _ = serve_server(server, state);
    });
    thread::sleep(Duration::from_millis(30));

    // Client A starts a stream and drops immediately without reading
    {
        let mut c_abrupt = IpcClient::connect_at(&sock).expect("connect abrupt");
        let long_prompt = (0..12)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        c_abrupt
            .send_request(&Request {
                id: "abrupt-1".to_string(),
                method: Method::InferStream,
                model: None,
                prompt: Some(long_prompt),
                system: None,
                target_id: None,
            })
            .expect("send abrupt");
        let _ = c_abrupt.read_line();
    }

    thread::sleep(Duration::from_millis(40));

    // Client B connects afterwards and verifies daemon is completely healthy
    let mut c_healthy = IpcClient::connect_at(&sock).expect("connect healthy");
    c_healthy
        .send_request(&Request {
            id: "ping-after".to_string(),
            method: Method::Ping,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        })
        .expect("ping");
    let pong = c_healthy.read_line().expect("read").expect("pong");
    assert_eq!(extract_json_string(&pong, "event").as_deref(), Some("pong"));

    let _ = std::fs::remove_file(&sock);
    if let Some(dir) = model_path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(unix)]
#[test]
fn loader_prefix_reuse_follows_the_ipc_connection() {
    use oktin_ipc::extract_json_f64;
    use oktin_protocol::{ZdrMode, ZdrPolicy};
    use std::io::{BufRead, BufReader, Write};

    const REQUEST: &[u8] =
        br#"{"id":"cfg","method":"session.config","target_id":"q","prompt":"max_tokens=1"}
{"id":"q","method":"infer.stream","prompt":"one two three"}
"#;
    let path = write_tiny_safetensors("prefix");
    let mut state = DaemonState::with_loader(
        HardwareProfile::detect(),
        Some(open_model_auto(&path).unwrap()),
        None,
        "tiny-test-bf16".to_string(),
    );
    state.set_zdr_policy(ZdrPolicy::from_flags(
        ZdrMode::Standard,
        false,
        false,
        true,
        false,
        false,
    ));
    let state = Arc::new(state);
    for _ in 0..2 {
        let (client, server) = ipc_pair();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let shared = Arc::clone(&state);
        let handler = thread::spawn(move || oktin_daemon::handle_connection(server, shared));
        let mut reader = BufReader::new(client);
        for expected in [0.0, 2.0] {
            reader.get_mut().write_all(REQUEST).unwrap();
            let mut line = String::new();
            loop {
                line.clear();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                match extract_json_string(&line, "event").as_deref() {
                    Some("pong" | "delta") => continue,
                    Some("done") => break,
                    _ => panic!("unexpected response {line}"),
                }
            }
            assert_eq!(extract_json_f64(&line, "cached_tokens"), Some(expected));
        }
        drop(reader);
        handler.join().unwrap();
    }
    #[cfg(feature = "inference-metrics")]
    {
        let (client, server) = ipc_pair();
        let shared = Arc::clone(&state);
        let handler = thread::spawn(move || oktin_daemon::handle_connection(server, shared));
        let mut reader = BufReader::new(client);
        reader
            .get_mut()
            .write_all(
                br#"{"id":"stats","method":"memory.stats"}
"#,
            )
            .unwrap();
        let mut stats = String::new();
        assert_ne!(reader.read_line(&mut stats).unwrap(), 0);
        assert_eq!(
            extract_json_f64(&stats, "inference_completed_requests"),
            Some(4.0)
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_prompt_tokens"),
            Some(12.0)
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_cached_tokens"),
            Some(4.0)
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_output_tokens"),
            Some(4.0)
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_ttft_samples"),
            Some(4.0)
        );
        assert!(!stats.contains("one two three"));
        drop(reader);
        handler.join().unwrap();
    }
    drop(state);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn memory_stats_remains_responsive_while_the_inference_engine_is_locked() {
    use oktin_ipc::extract_json_bool;
    use std::io::{BufRead, BufReader, Write};

    let state = Arc::new(DaemonState::new(
        HardwareProfile::detect(),
        None,
        "test".into(),
    ));
    let guard = state.cpu_q4_engine.lock().unwrap();
    let (client, server) = ipc_pair();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let shared = Arc::clone(&state);
    let handler = thread::spawn(move || oktin_daemon::handle_connection(server, shared));
    let mut reader = BufReader::new(client);
    reader
        .get_mut()
        .write_all(
            br#"{"id":"stats","method":"memory.stats"}
"#,
        )
        .unwrap();
    let mut line = String::new();
    assert!(
        reader.read_line(&mut line).is_ok(),
        "stats blocked on the inference engine"
    );
    assert_eq!(
        extract_json_bool(&line, "memory_snapshot_available"),
        Some(false)
    );
    drop(guard);
    drop(reader);
    handler.join().unwrap();
}

#[cfg(feature = "inference-metrics")]
#[test]
fn cpu_speculation_updates_aggregate_acceptance_counters() {
    use oktin_ipc::extract_json_f64;
    use std::io::{BufRead, BufReader, Write};
    use std::sync::atomic::Ordering;

    let path = write_tiny_safetensors("specmetrics");
    let loader = open_model_auto(&path).unwrap();
    let engine = oktin_core::CpuResidentEngine::load(loader.as_ref(), 64, true).unwrap();
    let state = Arc::new(DaemonState::with_loader(
        HardwareProfile::detect(),
        Some(loader),
        None,
        "tiny".into(),
    ));
    *state.cpu_q4_engine.lock().unwrap() = Some(engine);
    state.speculative_ngram.store(true, Ordering::SeqCst);
    let (client, server) = ipc_pair();
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let shared = Arc::clone(&state);
    let handler = thread::spawn(move || oktin_daemon::handle_connection(server, shared));
    let mut reader = BufReader::new(client);
    reader.get_mut().write_all(br#"{"id":"cfg","method":"session.config","target_id":"q","prompt":"max_tokens=16;repeat_penalty=1;temperature=0"}
{"id":"q","method":"infer.stream","prompt":"one two one two one two"}
"#).unwrap();
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        match extract_json_string(&line, "event").as_deref() {
            Some("pong" | "delta") => {}
            Some("done") => break,
            _ => panic!("unexpected response {line}"),
        }
    }
    reader
        .get_mut()
        .write_all(
            br#"{"id":"stats","method":"memory.stats"}
"#,
        )
        .unwrap();
    let mut stats = String::new();
    assert_ne!(reader.read_line(&mut stats).unwrap(), 0);
    let proposed = extract_json_f64(&stats, "inference_speculative_proposed").unwrap();
    let accepted = extract_json_f64(&stats, "inference_speculative_accepted").unwrap();
    assert!(proposed > 0.0, "{stats}");
    assert!((0.0..=proposed).contains(&accepted), "{stats}");
    assert!(extract_json_f64(&stats, "inference_speculative_acceptance_ratio").is_some());
    drop(reader);
    handler.join().unwrap();
    drop(state);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[cfg(unix)]
fn optional_loop_guard_stops_generic_backend_with_explicit_reason() {
    use oktin_backend::{BackendStats, ComputeBackend};
    use oktin_protocol::EngineError;
    use std::io::{BufRead, BufReader, Write};

    struct Repeater;
    impl ComputeBackend for Repeater {
        fn backend_name(&self) -> &'static str {
            "repeater"
        }
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, EngineError> {
            Ok(vec![0., 1.])
        }
        fn decode_step(&mut self, _: u32, _: usize) -> Result<Vec<f32>, EngineError> {
            Ok(vec![0., 1.])
        }
        fn kv_alloc(&mut self, _: usize) -> Result<usize, EngineError> {
            Ok(0)
        }
        fn trim(&mut self) -> usize {
            0
        }
        fn stats(&self) -> BackendStats {
            BackendStats::default()
        }
    }

    let path = write_tiny_safetensors("loop-guard");
    let state = Arc::new(DaemonState::with_loader(
        HardwareProfile::detect(),
        Some(open_model_auto(&path).unwrap()),
        None,
        "tiny".into(),
    ));
    *state.backend_engine.lock().unwrap() = Some(Box::new(Repeater));
    let (client, server) = ipc_pair();
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let handler = thread::spawn(move || oktin_daemon::handle_connection(server, state));
    let mut reader = BufReader::new(client);
    for (enabled, expected_count) in [(true, 32), (false, 40)] {
        let spec = if enabled {
            "max_tokens=40;loop_guard=1"
        } else {
            "max_tokens=40"
        };
        let config = Request {
            id: "cfg".into(),
            method: Method::SessionConfig,
            model: None,
            prompt: Some(spec.into()),
            system: None,
            target_id: Some("run".into()),
        };
        let infer = Request {
            id: "run".into(),
            method: Method::InferStream,
            model: None,
            prompt: Some("hello".into()),
            system: None,
            target_id: None,
        };
        writeln!(reader.get_mut(), "{}", config.to_ndjson_line()).unwrap();
        writeln!(reader.get_mut(), "{}", infer.to_ndjson_line()).unwrap();
        let mut count = 0;
        loop {
            let mut line = String::new();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            match extract_json_string(&line, "event").as_deref() {
                Some("pong" | "progress") => {}
                Some("delta") => count += 1,
                Some("done") => {
                    assert_eq!(
                        extract_json_string(&line, "stop_reason").as_deref(),
                        enabled.then_some("loop_guard")
                    );
                    assert!(
                        line.contains(&format!("\"output_tokens\":{expected_count}")),
                        "{line}"
                    );
                    break;
                }
                _ => panic!("unexpected response {line}"),
            }
        }
        assert_eq!(count, expected_count);
    }
    drop(reader);
    handler.join().unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
