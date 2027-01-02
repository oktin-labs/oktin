//! Process-level continuous-batching regression using a generated dense model.
//! Set OKTIN_PAGED_TEST_DEVICE=cuda to reuse the fixture with a CUDA build.
//! Set OKTIN_PAGED_TEST_STRICT=1 to exercise strict zero-data-retention mode.

use oktin_ipc::{IpcClient, Method, Request, extract_json_f64, extract_json_string};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TIMEOUT: Duration = Duration::from_secs(30);

fn daemon_test_dir(root: &Path, pid: u32, nonce: u128) -> PathBuf {
    let name = format!("op-{pid:x}-{nonce:x}");
    let dir = root.join(&name);
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        // Most Unix platforms cap socket paths at 104 or 108 bytes. macOS
        // temp paths can be long, so use a short conventional root if needed.
        if dir.join("d.sock").as_os_str().as_bytes().len() >= 104 {
            for short_root in [Path::new("/tmp"), Path::new("/var/tmp")] {
                if short_root.is_dir() {
                    return short_root.join(name);
                }
            }
        }
    }
    dir
}

#[test]
fn temporary_daemon_paths_use_the_platform_temp_root_and_fit_unix_sockets() {
    let root = std::env::temp_dir();
    let first = daemon_test_dir(&root, 123, 456);
    let second = daemon_test_dir(&root, 123, 457);
    assert_ne!(first, second);

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(first.join("d.sock").as_os_str().as_bytes().len() < 104);
        if root.as_os_str().as_bytes().len() < 70 {
            assert!(first.starts_with(&root));
        }
        let long_root = root.join("x".repeat(140));
        let short = daemon_test_dir(&long_root, 123, 456);
        assert!(short.join("d.sock").as_os_str().as_bytes().len() < 104);
        assert!(short.parent().unwrap().is_dir());

        // A 104-byte path has no room for the terminating NUL on macOS.
        let name = first.file_name().unwrap();
        let suffix_len = 1 + name.as_bytes().len() + 1 + "d.sock".len();
        let boundary_root = Path::new("/").join("x".repeat(104 - suffix_len - 1));
        assert_eq!(
            boundary_root
                .join(name)
                .join("d.sock")
                .as_os_str()
                .as_bytes()
                .len(),
            104
        );
        let boundary = daemon_test_dir(&boundary_root, 123, 456);
        assert!(boundary.join("d.sock").as_os_str().as_bytes().len() < 104);
    }
    #[cfg(not(unix))]
    assert!(first.starts_with(&root));
}

struct TestDaemon {
    child: Child,
    dir: PathBuf,
    socket: PathBuf,
}

impl Drop for TestDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn fixture(dir: &Path) -> PathBuf {
    // All vocabulary entries are regular tokens. The tied LM head has equal
    // rows, so greedy decoding never hits EOS and emits exactly max_tokens.
    let vocab = (b'a'..=b'p')
        .enumerate()
        .map(|(i, ch)| format!("\"{}\":{i}", ch as char))
        .collect::<Vec<_>>()
        .join(",");
    fs::write(
        dir.join("tokenizer.json"),
        format!(r#"{{"model":{{"type":"BPE","vocab":{{{vocab}}},"merges":[]}}}}"#),
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":128,"vocab_size":16,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#,
    )
    .unwrap();
    let mut specs = vec![("model.embed_tokens.weight".to_string(), vec![16, 64])];
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        for (name, shape) in [
            ("input_layernorm.weight", vec![64]),
            ("self_attn.q_proj.weight", vec![64, 64]),
            ("self_attn.k_proj.weight", vec![64, 64]),
            ("self_attn.v_proj.weight", vec![64, 64]),
            ("self_attn.o_proj.weight", vec![64, 64]),
            ("post_attention_layernorm.weight", vec![64]),
            ("mlp.gate_proj.weight", vec![128, 64]),
            ("mlp.up_proj.weight", vec![128, 64]),
            ("mlp.down_proj.weight", vec![64, 128]),
        ] {
            specs.push((format!("{prefix}.{name}"), shape));
        }
    }
    specs.push(("model.norm.weight".to_string(), vec![64]));
    let mut header = Vec::new();
    let mut data = Vec::new();
    for (name, shape) in specs {
        let start = data.len();
        let bits: u16 = if name.contains("norm") {
            0x3f80
        } else {
            0x3c00
        };
        for _ in 0..shape.iter().product::<usize>() {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push(format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{dims}],\"data_offsets\":[{start},{}]}}",
            data.len()
        ));
    }
    let header = format!("{{{}}}", header.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    let model = dir.join("model.safetensors");
    fs::write(&model, bytes).unwrap();
    model
}

impl TestDaemon {
    fn start() -> (Self, IpcClient) {
        Self::start_with(&[])
    }

    fn start_with(extra: &[&str]) -> (Self, IpcClient) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = daemon_test_dir(&std::env::temp_dir(), std::process::id(), nonce);
        fs::create_dir(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let model = fixture(&dir);
        let socket = dir.join("d.sock");
        let log = File::create(dir.join("daemon.log")).unwrap();
        let device = std::env::var("OKTIN_PAGED_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
        let mut command = Command::new(env!("CARGO_BIN_EXE_oktin"));
        command
            .args(["serve", "--model"])
            .arg(model)
            .args(["--socket"])
            .arg(&socket)
            .args([
                "--device",
                &device,
                "--quant",
                "bf16",
                "--max-num-seqs",
                "2",
                "--max-model-len",
                "256",
                "--kv-cache-tokens",
                "512",
                "--max-num-batched-tokens",
                "8",
                "--block-size",
                "16",
            ])
            .env("OKTIN_THREADS", "2")
            .env("OKTIN_PROGRESS_OFF", "1")
            .env("XDG_STATE_HOME", dir.join("state"))
            .stdout(Stdio::from(log.try_clone().unwrap()))
            .stderr(Stdio::from(log));
        if extra.is_empty() && std::env::var("OKTIN_PAGED_TEST_STRICT").as_deref() == Ok("1") {
            command.args(["--zdr-mode", "strict"]);
        }
        let child = command.args(extra).spawn().expect("start daemon process");
        let mut daemon = Self { child, dir, socket };
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Ok(mut client) = IpcClient::connect_at(&daemon.socket) {
                client.set_read_timeout(Some(TIMEOUT)).unwrap();
                return (daemon, client);
            }
            if let Some(status) = daemon.child.try_wait().unwrap() {
                let log = fs::read_to_string(daemon.dir.join("daemon.log")).unwrap_or_default();
                panic!("daemon exited {status}: {log}");
            }
            assert!(
                Instant::now() < deadline,
                "daemon did not start in {TIMEOUT:?}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn connect(&self) -> IpcClient {
        let mut client = IpcClient::connect_at(&self.socket).unwrap();
        client.set_read_timeout(Some(TIMEOUT)).unwrap();
        client
    }
}

fn request(id: &str, method: Method, prompt: Option<&str>, target: Option<&str>) -> Request {
    Request {
        id: id.into(),
        method,
        model: None,
        prompt: prompt.map(str::to_string),
        system: None,
        target_id: target.map(str::to_string),
    }
}

fn send(client: &mut IpcClient, req: Request) {
    client.send_request(&req).expect("send IPC request");
}

fn read(client: &mut IpcClient) -> String {
    client
        .read_line()
        .expect("IPC read timed out")
        .expect("daemon closed IPC")
}

fn configure(client: &mut IpcClient, id: &str, max_tokens: usize) {
    send(
        client,
        request(
            "config",
            Method::SessionConfig,
            Some(&format!(
                "max_tokens={max_tokens};temperature=0;repeat_penalty=1"
            )),
            Some(id),
        ),
    );
    let line = read(client);
    assert_eq!(
        extract_json_string(&line, "event").as_deref(),
        Some("pong"),
        "{line}"
    );
}

fn count_until_done(client: &mut IpcClient) -> usize {
    let mut count = 0;
    loop {
        let line = read(client);
        match extract_json_string(&line, "event").as_deref() {
            Some("progress") => {}
            Some("delta") => count += 1,
            Some("done") => {
                assert_eq!(
                    extract_json_f64(&line, "output_tokens"),
                    Some(count as f64),
                    "{line}"
                );
                return count;
            }
            other => panic!("unexpected stream event {other:?}: {line}"),
        }
    }
}

fn spawn_reader(mut client: IpcClient) -> Receiver<String> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        while let Ok(Some(line)) = client.read_line() {
            let terminal = matches!(
                extract_json_string(&line, "event").as_deref(),
                Some("done" | "cancelled")
            ) || line.contains("\"ok\":false");
            if sender.send(line).is_err() || terminal {
                break;
            }
        }
    });
    receiver
}

#[test]
fn real_daemon_mixed_streams_cancel_and_context_limits() {
    let (daemon, mut control) = TestDaemon::start();
    send(
        &mut control,
        request("models", Method::ModelsList, None, None),
    );
    let models = read(&mut control);
    assert_eq!(
        extract_json_f64(&models, "context_len"),
        Some(256.0),
        "{models}"
    );

    let mut first = daemon.connect();
    configure(&mut first, "long", 240);
    send(
        &mut first,
        request("long", Method::InferStream, Some("a b c d"), None),
    );
    let events = spawn_reader(first);
    let mut saw_admission = false;
    loop {
        let line = events
            .recv_timeout(TIMEOUT)
            .expect("long stream made no progress");
        match extract_json_string(&line, "event").as_deref() {
            Some("progress")
                if extract_json_string(&line, "stage").as_deref() == Some("admitted") =>
            {
                saw_admission = true
            }
            Some("delta") => break,
            other => panic!("long stream ended before late admission: {other:?}: {line}"),
        }
    }
    assert!(saw_admission, "long request never reported admission");

    // Start the second request after the first has begun decoding: its prompt
    // is chunked into the same packed steps as the ongoing decode.
    let mut second = daemon.connect();
    configure(&mut second, "short", 6);
    let prompt = std::iter::repeat_n("b", 48).collect::<Vec<_>>().join(" ");
    send(
        &mut second,
        request("short", Method::InferStream, Some(&prompt), None),
    );
    assert_eq!(count_until_done(&mut second), 6);

    send(
        &mut control,
        request("cancel", Method::InferCancel, None, Some("long")),
    );
    let cancelled = read(&mut control);
    assert_eq!(
        extract_json_string(&cancelled, "event").as_deref(),
        Some("cancelled"),
        "{cancelled}"
    );
    loop {
        let line = events
            .recv_timeout(TIMEOUT)
            .expect("cancelled stream did not finish");
        match extract_json_string(&line, "event").as_deref() {
            Some("delta" | "progress") => {}
            Some("cancelled") => break,
            other => panic!("unexpected terminal event {other:?}: {line}"),
        }
    }

    // A replacement proves cancelled pages are reusable and per-target settings
    // do not bleed between sessions.
    let mut replacement = daemon.connect();
    configure(&mut replacement, "replacement", 3);
    send(
        &mut replacement,
        request("replacement", Method::InferStream, Some("c d"), None),
    );
    assert_eq!(count_until_done(&mut replacement), 3);

    let mut edge = daemon.connect();
    configure(&mut edge, "edge", 1);
    let edge_prompt = std::iter::repeat_n("a", 255).collect::<Vec<_>>().join(" ");
    send(
        &mut edge,
        request("edge", Method::InferStream, Some(&edge_prompt), None),
    );
    assert_eq!(count_until_done(&mut edge), 1);

    let mut over = daemon.connect();
    configure(&mut over, "over", 8);
    let over_prompt = std::iter::repeat_n("a", 249).collect::<Vec<_>>().join(" ");
    send(
        &mut over,
        request("over", Method::InferStream, Some(&over_prompt), None),
    );
    let rejected = read(&mut over);
    assert_eq!(
        extract_json_string(&rejected, "code").as_deref(),
        Some("context_length_exceeded"),
        "{rejected}"
    );

    send(
        &mut control,
        request("stats", Method::MemoryStats, None, None),
    );
    let stats = read(&mut control);
    assert_eq!(
        extract_json_f64(&stats, "max_num_seqs"),
        Some(2.0),
        "{stats}"
    );
    assert_eq!(
        extract_json_f64(&stats, "max_model_len"),
        Some(256.0),
        "{stats}"
    );
    assert_eq!(
        extract_json_f64(&stats, "total_kv_blocks"),
        Some(32.0),
        "{stats}"
    );
    assert_eq!(
        extract_json_f64(&stats, "free_kv_blocks"),
        Some(32.0),
        "{stats}"
    );
    assert_eq!(
        extract_json_f64(&stats, "peak_batch_sequences"),
        Some(2.0),
        "{stats}"
    );
    #[cfg(not(feature = "inference-metrics"))]
    assert!(!stats.contains("\"inference\":"));
    #[cfg(feature = "inference-metrics")]
    {
        assert_eq!(
            extract_json_f64(&stats, "inference_completed_requests"),
            Some(3.0),
            "{stats}"
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_cached_tokens"),
            Some(0.0),
            "{stats}"
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_output_tokens"),
            Some(10.0),
            "{stats}"
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_ttft_samples"),
            Some(3.0),
            "{stats}"
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_active_requests"),
            Some(0.0),
            "{stats}"
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_queued_requests"),
            Some(0.0),
            "{stats}"
        );
        assert_eq!(
            extract_json_f64(&stats, "inference_kv_blocks_occupied"),
            Some(0.0),
            "{stats}"
        );
        assert!(!stats.contains("a b c d"));

        for format in ["json", "prometheus"] {
            let output = Command::new(env!("CARGO_BIN_EXE_oktin"))
                .args(["metrics", "--format", format, "--socket"])
                .arg(&daemon.socket)
                .output()
                .unwrap();
            assert!(output.status.success());
            let text = String::from_utf8(output.stdout).unwrap();
            if format == "json" {
                assert_eq!(
                    extract_json_f64(&text, "oktin_inference_available"),
                    Some(1.0),
                    "{text}"
                );
                assert_eq!(
                    extract_json_f64(&text, "oktin_inference_completed_requests"),
                    Some(3.0),
                    "{text}"
                );
            } else {
                assert!(text.contains("oktin_inference_available 1\n"), "{text}");
                assert!(
                    text.contains("oktin_inference_completed_requests 3\n"),
                    "{text}"
                );
            }
            assert!(!text.contains("a b c d"));
        }
    }
}

#[cfg(feature = "kv-ssd")]
fn cached_turn(client: &mut IpcClient, id: &str, ch: &str) -> (usize, Vec<String>) {
    configure(client, id, 4);
    let prompt = std::iter::repeat_n(ch, 50).collect::<Vec<_>>().join(" ");
    send(
        client,
        request(id, Method::InferStream, Some(&prompt), None),
    );
    let mut deltas = Vec::new();
    loop {
        let line = read(client);
        match extract_json_string(&line, "event").as_deref() {
            Some("progress") => (),
            Some("delta") => deltas.push(extract_json_string(&line, "text").unwrap()),
            Some("done") => {
                return (
                    extract_json_f64(&line, "cached_tokens").unwrap() as usize,
                    deltas,
                );
            }
            _ => panic!("unexpected frame {line}"),
        }
    }
}

#[cfg(feature = "kv-ssd")]
#[test]
fn ssd_restore_survives_process_restart_and_respects_scope() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    // Use a distinct name even when two clock reads return the same timestamp.
    let dir = std::env::temp_dir().join(format!("oktin-ssd-{}-{nonce}", std::process::id()));
    let run = |scope: &str, ch: &str| {
        let (_server, mut client) = TestDaemon::start_with(&[
            "--zdr-mode",
            "standard",
            "--allow-kv-spill",
            "--allow-prefix-cache",
            "--kv-cache-ssd",
            dir.to_str().unwrap(),
            "--kv-cache-scope",
            scope,
        ]);
        let result = cached_turn(&mut client, "test", ch);
        send(
            &mut client,
            request("metrics", Method::MemoryStats, None, None),
        );
        let metrics = read(&mut client);
        assert_eq!(
            extract_json_f64(&metrics, "inference_cached_tokens"),
            Some(result.0 as f64),
            "{metrics}"
        );
        result
    };
    let cold = run("a", "a");
    assert_eq!(cold.0, 0);
    assert_eq!(cold.1.len(), 4);
    assert_eq!(run("b", "a").0, 0);
    assert_eq!(run("a", "b").0, 0);
    let warm = run("a", "a");
    assert!(warm.0 >= 48);
    assert_eq!(cold.1, warm.1);
    fs::remove_dir_all(dir).unwrap();
}
