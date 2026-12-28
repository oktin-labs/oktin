use oktin_daemon::{DaemonState, serve_server};
use oktin_hw::HardwareProfile;
use oktin_ipc::{IpcClient, IpcServer, Method, Request, extract_json_string};
use oktin_loader::open_model_auto;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
