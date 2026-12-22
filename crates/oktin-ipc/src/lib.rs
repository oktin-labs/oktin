use std::fmt;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Method {
    Ping,
    ModelsList,
    InferStream,
    InferCancel,
    SessionClear,
    SessionConfig,
    Trim,
    Unknown(String),
}

impl Method {
    pub fn parse(s: &str) -> Self {
        match s {
            "ping" => Method::Ping,
            "models.list" => Method::ModelsList,
            "infer.stream" => Method::InferStream,
            "infer.cancel" => Method::InferCancel,
            "session.clear" => Method::SessionClear,
            "session.config" => Method::SessionConfig,
            "trim" => Method::Trim,
            other => Method::Unknown(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Method::Ping => "ping",
            Method::ModelsList => "models.list",
            Method::InferStream => "infer.stream",
            Method::InferCancel => "infer.cancel",
            Method::SessionClear => "session.clear",
            Method::SessionConfig => "session.config",
            Method::Trim => "trim",
            Method::Unknown(s) => s.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub id: String,
    pub method: Method,
    pub model: Option<String>,
    pub prompt: Option<String>,
    pub target_id: Option<String>,
}

impl Request {
    pub fn parse_ndjson_line(line: &str) -> Result<Self, IpcError> {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return Err(IpcError::InvalidJson("expected JSON object".to_string()));
        }

        let id = extract_json_string(trimmed, "id")
            .ok_or_else(|| IpcError::InvalidJson("missing string field 'id'".to_string()))?;
        let method_str = extract_json_string(trimmed, "method")
            .ok_or_else(|| IpcError::InvalidJson("missing string field 'method'".to_string()))?;

        let model = extract_json_string(trimmed, "model");
        let prompt = extract_json_string(trimmed, "prompt")
            .or_else(|| extract_json_string(trimmed, "content"));
        let target_id = extract_json_string(trimmed, "target_id");

        Ok(Self {
            id,
            method: Method::parse(&method_str),
            model,
            prompt,
            target_id,
        })
    }

    pub fn to_ndjson_line(&self) -> String {
        let mut params = Vec::new();
        if let Some(m) = &self.model {
            params.push(format!("\"model\":\"{}\"", escape_json(m)));
        }
        if let Some(p) = &self.prompt {
            params.push(format!("\"prompt\":\"{}\"", escape_json(p)));
        }
        if let Some(t) = &self.target_id {
            params.push(format!("\"target_id\":\"{}\"", escape_json(t)));
        }
        format!(
            "{{\"id\":\"{}\",\"method\":\"{}\",\"params\":{{{}}}}}",
            escape_json(&self.id),
            escape_json(self.method.as_str()),
            params.join(",")
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub ttft_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub context_len: u32,
    pub quantization: String,
}

pub fn format_pong(id: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"pong\"}}",
        escape_json(id)
    )
}

pub fn format_trimmed(id: &str, reclaimed_bytes: usize) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"trimmed\",\"reclaimed_bytes\":{}}}",
        escape_json(id),
        reclaimed_bytes
    )
}

pub fn format_models_list(id: &str, models: &[ModelDescriptor]) -> String {
    let items: Vec<String> = models
        .iter()
        .map(|m| {
            format!(
                "{{\"id\":\"{}\",\"context_len\":{},\"quantization\":\"{}\"}}",
                escape_json(&m.id),
                m.context_len,
                escape_json(&m.quantization)
            )
        })
        .collect();
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"models\",\"models\":[{}]}}",
        escape_json(id),
        items.join(",")
    )
}

pub fn format_delta(id: &str, text: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"delta\",\"text\":\"{}\"}}",
        escape_json(id),
        escape_json(text)
    )
}

pub fn format_done(id: &str, usage: TokenUsage) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"done\",\"usage\":{{\"prompt_tokens\":{},\"cached_tokens\":{},\"output_tokens\":{},\"ttft_ms\":{}}}}}",
        escape_json(id),
        usage.prompt_tokens,
        usage.cached_tokens,
        usage.output_tokens,
        usage.ttft_ms
    )
}

pub fn format_cancelled(id: &str, target_id: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"cancelled\",\"target_id\":\"{}\"}}",
        escape_json(id),
        escape_json(target_id)
    )
}

pub fn format_progress(id: &str, stage: &str, pct: u8, message: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"progress\",\"stage\":\"{}\",\"pct\":{},\"message\":\"{}\"}}",
        escape_json(id),
        escape_json(stage),
        pct.min(100),
        escape_json(message)
    )
}

pub fn format_preflight_rejected(id: &str, reason: &str, suggestion: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":false,\"event\":\"preflight_rejected\",\"reason\":\"{}\",\"suggestion\":\"{}\"}}",
        escape_json(id),
        escape_json(reason),
        escape_json(suggestion)
    )
}

pub fn format_error(id: &str, code: &str, message: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":false,\"error\":{{\"code\":\"{}\",\"message\":\"{}\"}}}}",
        escape_json(id),
        escape_json(code),
        escape_json(message)
    )
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime_dir.trim().is_empty() {
            return PathBuf::from(runtime_dir).join("oktin.sock");
        }
    }
    PathBuf::from("/tmp/oktin.sock")
}

#[derive(Debug)]
pub enum IpcError {
    Io(io::Error),
    InvalidJson(String),
}

impl fmt::Display for IpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IpcError::Io(e) => write!(f, "IPC I/O error: {e}"),
            IpcError::InvalidJson(msg) => write!(f, "invalid NDJSON message: {msg}"),
        }
    }
}

impl std::error::Error for IpcError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            IpcError::Io(e) => Some(e),
            IpcError::InvalidJson(_) => None,
        }
    }
}

impl From<io::Error> for IpcError {
    fn from(err: io::Error) -> Self {
        IpcError::Io(err)
    }
}

pub struct IpcServer {
    listener: UnixListener,
    path: PathBuf,
}

impl IpcServer {
    pub fn bind_default() -> Result<Self, IpcError> {
        Self::bind_at(default_socket_path())
    }

    pub fn bind_at<P: AsRef<Path>>(path: P) -> Result<Self, IpcError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        if path.exists() {
            fs::remove_file(&path)?;
        }

        let listener = UnixListener::bind(&path)?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;

        Ok(Self { listener, path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn accept(&self) -> Result<UnixStream, IpcError> {
        let (stream, _) = self.listener.accept()?;
        Ok(stream)
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub struct IpcClient {
    writer: UnixStream,
    reader: BufReader<UnixStream>,
}

impl IpcClient {
    pub fn connect_default() -> Result<Self, IpcError> {
        Self::connect_at(default_socket_path())
    }

    pub fn connect_at<P: AsRef<Path>>(path: P) -> Result<Self, IpcError> {
        let stream = UnixStream::connect(path)?;
        let timeout_secs: u64 = std::env::var("OKTIN_IPC_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(120);
        if timeout_secs > 0 {
            let dur = std::time::Duration::from_secs(timeout_secs);
            let _ = stream.set_read_timeout(Some(dur));
            let _ = stream.set_write_timeout(Some(dur));
        }
        let reader_stream = stream.try_clone()?;
        Ok(Self {
            writer: stream,
            reader: BufReader::new(reader_stream),
        })
    }

    pub fn send_request(&mut self, req: &Request) -> Result<(), IpcError> {
        let line = req.to_ndjson_line();
        self.writer.write_all(line.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn read_line(&mut self) -> Result<Option<String>, IpcError> {
        let mut buf = String::new();
        let bytes = self.reader.read_line(&mut buf)?;
        if bytes == 0 {
            return Ok(None);
        }
        Ok(Some(buf.trim_end_matches(['\r', '\n']).to_string()))
    }
}

pub fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

pub fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0;

    while let Some(rel_idx) = json[search_from..].find(&pattern) {
        let key_start = search_from + rel_idx;
        let after_key = &json[key_start + pattern.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val_trimmed = after_colon.trim_start();
            if let Some(rest) = val_trimmed.strip_prefix('"') {
                return parse_json_string_body(rest);
            }
        }
        search_from = key_start + pattern.len();
    }
    None
}

fn parse_json_string_body(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => {
                let esc = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000c}'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if hex.len() != 4 {
                            return None;
                        }
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        out.push(char::from_u32(code)?);
                    }
                    other => out.push(other),
                }
            }
            c => out.push(c),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_sock_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!("oktin_test_{name}_{nanos}.sock"))
    }

    #[test]
    fn test_ndjson_request_roundtrip() {
        let req = Request {
            id: "req-1".to_string(),
            method: Method::InferStream,
            model: Some("oktin-demo-0.1".to_string()),
            prompt: Some("Halo \"Oktin\"\nBaris 2".to_string()),
            target_id: None,
        };
        let line = req.to_ndjson_line();
        let parsed = Request::parse_ndjson_line(&line).expect("parse");
        assert_eq!(parsed, req);

        let trim_req = Request {
            id: "trim-1".to_string(),
            method: Method::Trim,
            model: None,
            prompt: None,
            target_id: None,
        };
        let trim_line = trim_req.to_ndjson_line();
        let trim_parsed = Request::parse_ndjson_line(&trim_line).expect("parse trim");
        assert_eq!(trim_parsed.method, Method::Trim);
        let resp = format_trimmed("trim-1", 4096);
        assert!(resp.contains("\"event\":\"trimmed\""));
        assert!(resp.contains("\"reclaimed_bytes\":4096"));
    }

    #[test]
    fn test_uds_server_permissions_and_ping_pong() {
        let sock = temp_sock_path("ping");
        let server = IpcServer::bind_at(&sock).expect("bind");

        let mode = fs::metadata(&sock).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let handle = thread::spawn(move || {
            let mut stream = server.accept().expect("accept");
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut line = String::new();
            reader.read_line(&mut line).expect("read");
            let req = Request::parse_ndjson_line(&line).expect("parse");
            assert_eq!(req.method, Method::Ping);
            let resp = format!("{}\n", format_pong(&req.id));
            stream.write_all(resp.as_bytes()).expect("write");
            stream.flush().expect("flush");
        });

        let mut client = IpcClient::connect_at(&sock).expect("connect");
        client
            .send_request(&Request {
                id: "1".to_string(),
                method: Method::Ping,
                model: None,
                prompt: None,
                target_id: None,
            })
            .expect("send");

        let reply = client.read_line().expect("read").expect("line");
        assert_eq!(reply, r#"{"id":"1","ok":true,"event":"pong"}"#);

        handle.join().expect("join");
    }
}
