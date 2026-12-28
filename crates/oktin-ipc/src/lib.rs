use std::fmt;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
#[cfg(not(unix))]
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

#[cfg(unix)]
pub type IpcStream = UnixStream;
#[cfg(not(unix))]
pub type IpcStream = TcpStream;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Method {
    Ping,
    ModelsList,
    InferStream,
    InferCancel,
    SessionClear,
    SessionConfig,
    Trim,
    ModeSet,
    GovernorStatus,
    MemoryStats,
    Embed,
    Rerank,
    Score,
    Classify,
    Transcribe,
    Tokenize,
    Detokenize,
    ProfileSet,
    ProfileList,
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
            "mode.set" => Method::ModeSet,
            "governor.status" => Method::GovernorStatus,
            "memory.stats" => Method::MemoryStats,
            "embed" => Method::Embed,
            "rerank" => Method::Rerank,
            "score" => Method::Score,
            "classify" => Method::Classify,
            "transcribe" => Method::Transcribe,
            "tokenize" => Method::Tokenize,
            "detokenize" => Method::Detokenize,
            "profile.set" => Method::ProfileSet,
            "profile.list" => Method::ProfileList,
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
            Method::ModeSet => "mode.set",
            Method::GovernorStatus => "governor.status",
            Method::MemoryStats => "memory.stats",
            Method::Embed => "embed",
            Method::Rerank => "rerank",
            Method::Score => "score",
            Method::Classify => "classify",
            Method::Transcribe => "transcribe",
            Method::Tokenize => "tokenize",
            Method::Detokenize => "detokenize",
            Method::ProfileSet => "profile.set",
            Method::ProfileList => "profile.list",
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
    pub system: Option<String>,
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
        let system = extract_json_string(trimmed, "system");
        let target_id = extract_json_string(trimmed, "target_id");

        Ok(Self {
            id,
            method: Method::parse(&method_str),
            model,
            prompt,
            system,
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
        if let Some(s) = &self.system {
            params.push(format!("\"system\":\"{}\"", escape_json(s)));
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

pub fn format_governor_status(
    id: &str,
    mode: &str,
    trim_level: &str,
    prefill_chunk: usize,
    yield_ms: u64,
    psi_mem_some: f32,
    thermal_c: Option<f32>,
) -> String {
    let thermal = thermal_c
        .map(|t| format!("{t:.1}"))
        .unwrap_or_else(|| "null".to_string());
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"governor\",\"mode\":\"{}\",\"trim_level\":\"{}\",\"prefill_chunk\":{},\"yield_ms\":{},\"psi_mem_some\":{:.2},\"thermal_c\":{}}}",
        escape_json(id),
        escape_json(mode),
        escape_json(trim_level),
        prefill_chunk,
        yield_ms,
        psi_mem_some,
        thermal
    )
}

pub fn format_memory_stats(
    id: &str,
    load_ms: f64,
    weights_mb: f64,
    kv_cache_mb: f64,
    scratch_mb: f64,
    peak_rss_mb: u64,
    vram_mb: u64,
) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"memory\",\"load_ms\":{:.2},\"weights_mb\":{:.2},\"kv_cache_mb\":{:.2},\"scratch_mb\":{:.2},\"peak_rss_mb\":{},\"vram_mb\":{}}}",
        escape_json(id),
        load_ms,
        weights_mb,
        kv_cache_mb,
        scratch_mb,
        peak_rss_mb,
        vram_mb
    )
}

pub fn format_embedding(id: &str, embedding: &[f32], prompt_tokens: usize) -> String {
    let mut vec_str = String::with_capacity(embedding.len().saturating_mul(10) + 2);
    vec_str.push('[');
    for (i, &v) in embedding.iter().enumerate() {
        if i > 0 {
            vec_str.push(',');
        }
        let clean = if v.is_finite() { v } else { 0.0 };
        vec_str.push_str(&format!("{clean:.6}"));
    }
    vec_str.push(']');
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"embedding\",\"embedding\":{},\"prompt_tokens\":{}}}",
        escape_json(id),
        vec_str,
        prompt_tokens
    )
}

pub fn format_rerank_scores(id: &str, scores: &[(usize, f32)], prompt_tokens: usize) -> String {
    let items: Vec<String> = scores
        .iter()
        .map(|&(idx, s)| {
            let clean = if s.is_finite() { s } else { 0.0 };
            format!("{{\"index\":{idx},\"score\":{clean:.6}}}")
        })
        .collect();
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"rerank\",\"results\":[{}],\"prompt_tokens\":{}}}",
        escape_json(id),
        items.join(","),
        prompt_tokens
    )
}

pub fn format_classification(
    id: &str,
    scores: &[(String, usize, f32)],
    prompt_tokens: usize,
) -> String {
    let items: Vec<String> = scores
        .iter()
        .map(|(label, idx, s)| {
            let clean = if s.is_finite() { *s } else { 0.0 };
            format!(
                "{{\"label\":\"{}\",\"index\":{idx},\"score\":{clean:.6}}}",
                escape_json(label)
            )
        })
        .collect();
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"classify\",\"scores\":[{}],\"prompt_tokens\":{}}}",
        escape_json(id),
        items.join(","),
        prompt_tokens
    )
}

pub fn format_transcription(id: &str, text: &str, language: Option<&str>) -> String {
    let lang = language
        .map(|l| format!("\"{}\"", escape_json(l)))
        .unwrap_or_else(|| "null".to_string());
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"transcription\",\"text\":\"{}\",\"language\":{}}}",
        escape_json(id),
        escape_json(text),
        lang
    )
}

pub fn format_tokens(id: &str, tokens: &[u32]) -> String {
    let body = tokens
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"tokens\",\"tokens\":[{body}],\"count\":{}}}",
        escape_json(id),
        tokens.len()
    )
}

pub fn format_detokenize(id: &str, text: &str) -> String {
    format!(
        "{{\"id\":\"{}\",\"ok\":true,\"event\":\"detokenize\",\"prompt\":\"{}\"}}",
        escape_json(id),
        escape_json(text)
    )
}

/// Extracts a boolean field from a compact JSON object string.
pub fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0;
    while let Some(rel_idx) = json[search_from..].find(&pattern) {
        let key_start = search_from + rel_idx;
        let after_key = &json[key_start + pattern.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with("true") {
                return Some(true);
            }
            if val.starts_with("false") {
                return Some(false);
            }
        }
        search_from = key_start + pattern.len();
    }
    None
}

/// Extracts a JSON array of strings for `key` (supports escaped quotes, `\b`, `\f`, and `\uXXXX`).
pub fn extract_json_string_array(json: &str, key: &str) -> Vec<String> {
    let pattern = format!("\"{key}\"");
    let mut out = Vec::new();
    let mut search_from = 0;
    while let Some(rel_idx) = json[search_from..].find(&pattern) {
        let key_start = search_from + rel_idx;
        let after_key = &json[key_start + pattern.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':')
            && let Some(mut rest) = after_colon.trim_start().strip_prefix('[')
        {
            loop {
                rest = rest.trim_start();
                if rest.starts_with(']') || rest.is_empty() {
                    return out;
                }
                if let Some(body) = rest.strip_prefix('"') {
                    let Some((s, consumed)) = parse_json_string_body_with_len(body) else {
                        return out;
                    };
                    out.push(s);
                    rest = body[consumed..].trim_start();
                    if let Some(after_comma) = rest.strip_prefix(',') {
                        rest = after_comma;
                    } else {
                        return out;
                    }
                } else {
                    return out;
                }
            }
        }
        search_from = key_start + pattern.len();
    }
    out
}

/// Extracts a numeric JSON field (integer or floating point) from a compact JSON object string.
pub fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle)? + needle.len();
    let rest = json[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && !matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

#[cfg(unix)]
fn current_euid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX `geteuid()` takes no arguments, has no side effects, and cannot fail.
    unsafe { geteuid() }
}

/// Ensures `dir` exists as a real directory (not a symlink), owned by `expected_uid`,
/// with no group/other permission bits (`mode & 0o077 == 0`).
/// If absent, creates it with mode `0o700`.
#[cfg(unix)]
fn ensure_private_unix_dir(dir: &Path, expected_uid: u32) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};

    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("refusing symlink IPC directory: {}", dir.display()),
                ));
            }
            if !meta.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("IPC directory path is not a directory: {}", dir.display()),
                ));
            }
            if meta.uid() != expected_uid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "IPC directory {} owned by uid {} (expected {})",
                        dir.display(),
                        meta.uid(),
                        expected_uid
                    ),
                ));
            }
            let mode = meta.permissions().mode() & 0o777;
            if mode & 0o077 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "IPC directory {} has insecure permissions {:o} (expected 0o700)",
                        dir.display(),
                        mode
                    ),
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(dir)?;
            Ok(())
        }
        Err(e) => Err(e),
    }
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("OKTIN_SOCKET") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    #[cfg(unix)]
    {
        let uid = current_euid();
        if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR")
            && !runtime_dir.trim().is_empty()
        {
            let dir = PathBuf::from(runtime_dir.trim()).join("oktin");
            if ensure_private_unix_dir(&dir, uid).is_ok() {
                return dir.join("oktin.sock");
            }
        }
        let dir = std::env::temp_dir().join(format!("oktin-{uid}"));
        let _ = ensure_private_unix_dir(&dir, uid);
        dir.join("oktin.sock")
    }
    #[cfg(not(unix))]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA")
            && !local_app_data.trim().is_empty()
        {
            return PathBuf::from(local_app_data.trim())
                .join("oktin")
                .join("oktin.sock");
        }
        std::env::temp_dir().join("oktin").join("oktin.sock")
    }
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

#[cfg(any(not(unix), test))]
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(any(not(unix), test))]
fn read_bounded_line(reader: &mut impl io::Read, max_bytes: usize) -> io::Result<String> {
    let mut buf = Vec::with_capacity(64);
    let mut byte = [0u8; 1];
    loop {
        match reader.read(&mut byte)? {
            0 => break,
            _ if byte[0] == b'\n' => break,
            _ => {
                if buf.len() >= max_bytes {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "IPC auth line exceeds limit",
                    ));
                }
                buf.push(byte[0]);
            }
        }
    }
    Ok(String::from_utf8_lossy(&buf)
        .trim_end_matches(['\r', '\n'])
        .to_string())
}

#[cfg(not(unix))]
fn generate_session_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
    );
    h1.write_u32(std::process::id());
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u64(h1.finish());
    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

pub struct IpcServer {
    #[cfg(unix)]
    listener: UnixListener,
    #[cfg(not(unix))]
    listener: TcpListener,
    #[cfg(not(unix))]
    auth_token: String,
    path: PathBuf,
}

impl IpcServer {
    pub fn bind_default() -> Result<Self, IpcError> {
        Self::bind_at(default_socket_path())
    }

    pub fn bind_at<P: AsRef<Path>>(path: P) -> Result<Self, IpcError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            #[cfg(unix)]
            {
                let is_oktin_dir = parent
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n == "oktin" || n.starts_with("oktin-"));
                if is_oktin_dir || !parent.exists() {
                    ensure_private_unix_dir(parent, current_euid())?;
                }
            }
            #[cfg(not(unix))]
            fs::create_dir_all(parent)?;
        }
        if path.exists() {
            fs::remove_file(&path)?;
        }

        #[cfg(unix)]
        {
            let listener = UnixListener::bind(&path)?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
            Ok(Self { listener, path })
        }
        #[cfg(not(unix))]
        {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            let auth_token = generate_session_token();
            fs::write(&path, format!("{port}:{auth_token}"))?;
            Ok(Self {
                listener,
                auth_token,
                path,
            })
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn accept(&self) -> Result<IpcStream, IpcError> {
        #[cfg(unix)]
        {
            let (stream, _) = self.listener.accept()?;
            Ok(stream)
        }
        #[cfg(not(unix))]
        {
            let expected = format!("AUTH {}", self.auth_token);
            loop {
                let (mut stream, _) = self.listener.accept()?;
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                if let Ok(line) = read_bounded_line(&mut stream, 256) {
                    if constant_time_eq(line.as_bytes(), expected.as_bytes()) {
                        let _ = stream.set_read_timeout(None);
                        return Ok(stream);
                    }
                }
            }
        }
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub struct IpcClient {
    writer: IpcStream,
    reader: BufReader<IpcStream>,
}

impl IpcClient {
    pub fn connect_default() -> Result<Self, IpcError> {
        Self::connect_at(default_socket_path())
    }

    pub fn connect_at<P: AsRef<Path>>(path: P) -> Result<Self, IpcError> {
        #[cfg(unix)]
        let stream = UnixStream::connect(path)?;
        #[cfg(not(unix))]
        let stream = {
            let auth_str = fs::read_to_string(path)?;
            let trimmed = auth_str.trim();
            let (port_str, token) = trimmed.split_once(':').ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid IPC auth file")
            })?;
            if token.trim().is_empty() {
                return Err(
                    io::Error::new(io::ErrorKind::InvalidData, "empty IPC auth token").into(),
                );
            }
            let port: u16 = port_str.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid IPC port number")
            })?;
            let mut s = TcpStream::connect(("127.0.0.1", port))?;
            s.write_all(format!("AUTH {token}\n").as_bytes())?;
            s.flush()?;
            s
        };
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
        read_bounded_ipc_line(&mut self.reader, MAX_IPC_FRAME_BYTES)
    }
}

/// Maximum allowed NDJSON IPC frame size (32 MiB) to prevent unbounded memory allocation.
pub const MAX_IPC_FRAME_BYTES: usize = 32 * 1024 * 1024;

pub fn read_bounded_ipc_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, IpcError> {
    let mut raw = Vec::new();
    let limit = (max_bytes as u64).saturating_add(2);
    let bytes = io::Read::take(reader, limit).read_until(b'\n', &mut raw)?;
    if bytes == 0 {
        return Ok(None);
    }
    while matches!(raw.last(), Some(b'\n' | b'\r')) {
        raw.pop();
    }
    if raw.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "IPC frame exceeds maximum allowed size",
        )
        .into());
    }
    let line = String::from_utf8(raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(line))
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
    parse_json_string_body_with_len(s).map(|(out, _)| out)
}

fn parse_json_string_body_with_len(s: &str) -> Option<(String, usize)> {
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, idx + 1)),
            '\\' => {
                let (_, esc) = chars.next()?;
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
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            hex.push(chars.next()?.1);
                        }
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if chars.next()?.1 != '\\' || chars.next()?.1 != 'u' {
                                return None;
                            }
                            let mut low_hex = String::with_capacity(4);
                            for _ in 0..4 {
                                low_hex.push(chars.next()?.1);
                            }
                            let low = u32::from_str_radix(&low_hex, 16).ok()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            let combined = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                            out.push(char::from_u32(combined)?);
                        } else {
                            out.push(char::from_u32(code)?);
                        }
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
            system: Some("Be concise.".to_string()),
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
            system: None,
            target_id: None,
        };
        let trim_line = trim_req.to_ndjson_line();
        let trim_parsed = Request::parse_ndjson_line(&trim_line).expect("parse trim");
        assert_eq!(trim_parsed.method, Method::Trim);
        let resp = format_trimmed("trim-1", 4096);
        assert!(resp.contains("\"event\":\"trimmed\""));
        assert!(resp.contains("\"reclaimed_bytes\":4096"));

        assert_eq!(Method::parse("embed"), Method::Embed);
        assert_eq!(Method::parse("rerank"), Method::Rerank);
        assert_eq!(Method::parse("score"), Method::Score);
        assert_eq!(Method::parse("classify"), Method::Classify);
        assert_eq!(Method::parse("transcribe"), Method::Transcribe);
        assert_eq!(Method::parse("profile.set"), Method::ProfileSet);
        assert_eq!(Method::parse("profile.list"), Method::ProfileList);
        assert_eq!(Method::ProfileSet.as_str(), "profile.set");
        assert_eq!(Method::ProfileList.as_str(), "profile.list");

        let profile_set_req = Request {
            id: "ps-1".to_string(),
            method: Method::ProfileSet,
            model: Some("fast".to_string()),
            prompt: Some("qwen3-8b|max_tokens=128|temperature=0.2".to_string()),
            system: None,
            target_id: None,
        };
        let profile_set_parsed = Request::parse_ndjson_line(&profile_set_req.to_ndjson_line())
            .expect("parse profile.set");
        assert_eq!(profile_set_parsed, profile_set_req);

        let profile_list_req = Request {
            id: "pl-1".to_string(),
            method: Method::ProfileList,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        };
        let profile_list_parsed = Request::parse_ndjson_line(&profile_list_req.to_ndjson_line())
            .expect("parse profile.list");
        assert_eq!(profile_list_parsed, profile_list_req);

        let emb = format_embedding("e1", &[0.5, -0.25, f32::NAN], 4);
        assert!(emb.contains("\"event\":\"embedding\""));
        assert!(emb.contains("[0.500000,-0.250000,0.000000]"));

        let rk = format_rerank_scores("r1", &[(1, 0.91), (0, 0.12)], 12);
        assert!(rk.contains("\"event\":\"rerank\""));
        assert!(rk.contains("\"index\":1,\"score\":0.910000"));

        let cls = format_classification("c1", &[("positive".to_string(), 1, 0.88)], 6);
        assert!(cls.contains("\"event\":\"classify\""));
        assert!(cls.contains("\"label\":\"positive\""));

        let tr = format_transcription("t1", "halo dunia", Some("id"));
        assert!(tr.contains("\"event\":\"transcription\""));
        assert!(tr.contains("\"language\":\"id\""));

        let arr = extract_json_string_array(
            r#"{"query":"hi","documents":["doc \"1\"","doc 2"],"normalize":true}"#,
            "documents",
        );
        assert_eq!(arr, vec!["doc \"1\"", "doc 2"]);
        assert_eq!(
            extract_json_bool(r#"{"normalize":true}"#, "normalize"),
            Some(true)
        );
        assert_eq!(
            extract_json_bool(r#"{"normalize": false}"#, "normalize"),
            Some(false)
        );
    }

    #[test]
    fn test_uds_server_permissions_and_ping_pong() {
        let sock = temp_sock_path("ping");
        let server = IpcServer::bind_at(&sock).expect("bind");

        #[cfg(unix)]
        {
            let mode = fs::metadata(&sock).expect("meta").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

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
                system: None,
                target_id: None,
            })
            .expect("send");

        let reply = client.read_line().expect("read").expect("line");
        assert_eq!(reply, r#"{"id":"1","ok":true,"event":"pong"}"#);

        handle.join().expect("join");
    }

    #[test]
    fn test_auth_helpers_constant_time_and_bounded_line() {
        assert!(constant_time_eq(b"AUTH secret", b"AUTH secret"));
        assert!(!constant_time_eq(b"AUTH secret", b"AUTH secreX"));
        assert!(!constant_time_eq(b"AUTH short", b"AUTH longer"));

        let mut ok_reader = &b"AUTH abc123\r\n{\"id\":\"1\"}\n"[..];
        assert_eq!(
            read_bounded_line(&mut ok_reader, 64).expect("ok"),
            "AUTH abc123"
        );
        // Must not over-read past '\n' into the next NDJSON request.
        assert_eq!(ok_reader, b"{\"id\":\"1\"}\n");

        let mut huge_reader = &b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"[..];
        assert!(read_bounded_line(&mut huge_reader, 16).is_err());

        let mut frame_ok = BufReader::new(&b"{\"ok\":true}\n"[..]);
        assert_eq!(
            read_bounded_ipc_line(&mut frame_ok, 64)
                .expect("ok")
                .as_deref(),
            Some("{\"ok\":true}")
        );
        let mut frame_big = BufReader::new(&b"0123456789abcdef\n"[..]);
        assert!(read_bounded_ipc_line(&mut frame_big, 8).is_err());
    }

    #[test]
    fn test_default_socket_path_never_uses_shared_tmp() {
        let path = default_socket_path();
        assert_ne!(path, Path::new("/tmp/oktin.sock"));
    }

    #[cfg(unix)]
    #[test]
    fn test_ensure_private_unix_dir_creates_0700_and_rejects_bad_mode_or_symlink() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let base = std::env::temp_dir().join(format!("oktin_privdir_test_{nanos}"));
        let uid = current_euid();

        // Creates missing directory with mode 0o700.
        let priv_dir = base.join("private");
        ensure_private_unix_dir(&priv_dir, uid).expect("create private dir");
        let mode = fs::symlink_metadata(&priv_dir)
            .expect("meta")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);
        // Re-validating the same private dir succeeds.
        ensure_private_unix_dir(&priv_dir, uid).expect("revalidate private dir");

        // Rejects wrong owner uid.
        assert!(ensure_private_unix_dir(&priv_dir, uid.wrapping_add(1)).is_err());

        // Rejects insecure mode (group/other bits set).
        fs::set_permissions(&priv_dir, fs::Permissions::from_mode(0o755)).expect("chmod");
        assert!(ensure_private_unix_dir(&priv_dir, uid).is_err());

        // Rejects symlink even if pointing to a 0o700 directory.
        let target = base.join("target");
        ensure_private_unix_dir(&target, uid).expect("create target");
        let link = base.join("link");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        assert!(ensure_private_unix_dir(&link, uid).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
