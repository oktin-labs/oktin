use oktin_ipc::{IpcClient, Method, Request, extract_json_string};
use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_MODEL_NAME: &str = "oktin-default";

#[derive(Debug, Clone)]
pub struct TenantProfile {
    pub tenant_id: String,
    pub rps_limit: f64,
    pub price_per_1m_tokens: f64,
}

#[derive(Debug, Clone, Default)]
pub struct TenantUsage {
    pub total_requests: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub billed_usd: f64,
}

struct TokenBucket {
    capacity: f64,
    tokens: f64,
    refill_rate: f64,
    last_update: Instant,
}

impl TokenBucket {
    fn new(rps: f64) -> Self {
        let cap = rps.max(1.0);
        Self {
            capacity: cap,
            tokens: cap,
            refill_rate: cap,
            last_update: Instant::now(),
        }
    }

    fn allow(&mut self) -> bool {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_update).as_secs_f64();
        self.last_update = now;
        self.tokens = (self.tokens + elapsed * self.refill_rate).min(self.capacity);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

pub struct CommercialGateway {
    keys: HashMap<String, TenantProfile>,
    aliases: std::collections::BTreeMap<String, String>,
    buckets: Mutex<HashMap<String, TokenBucket>>,
    metering: Mutex<HashMap<String, TenantUsage>>,
    oktin_sock: PathBuf,
    allow_loopback_no_auth: bool,
    worker: bool,
    point_slot: Mutex<()>,
}

impl CommercialGateway {
    pub fn new<P: AsRef<Path>>(oktin_sock: P) -> Self {
        Self {
            keys: HashMap::new(),
            aliases: Default::default(),
            buckets: Mutex::new(HashMap::new()),
            metering: Mutex::new(HashMap::new()),
            oktin_sock: oktin_sock.as_ref().to_path_buf(),
            allow_loopback_no_auth: false,
            worker: false,
            point_slot: Mutex::new(()),
        }
    }

    /// Serve a dedicated JSON worker over the configured IPC socket.
    pub fn set_worker(&mut self, enable: bool) {
        self.worker = enable;
    }

    pub fn set_loopback_no_auth(&mut self, allow: bool) {
        self.allow_loopback_no_auth = allow;
    }

    pub fn allow_loopback_no_auth(&self) -> bool {
        self.allow_loopback_no_auth
    }

    pub fn register_key(&mut self, api_key: &str, profile: TenantProfile) {
        self.keys.insert(api_key.to_string(), profile);
    }

    pub fn has_keys(&self) -> bool {
        !self.keys.is_empty()
    }

    pub fn authenticate(&self, header_val: Option<&str>) -> Result<TenantProfile, EdgeError> {
        let Some(val) = header_val else {
            return Err(EdgeError::Unauthorized("missing Authorization header"));
        };
        let token = val
            .strip_prefix("Bearer ")
            .map(str::trim)
            .ok_or(EdgeError::Unauthorized(
                "Authorization format must be 'Bearer <token>'",
            ))?;

        self.keys
            .get(token)
            .cloned()
            .ok_or(EdgeError::Unauthorized("invalid API key"))
    }

    pub fn check_rate_limit(&self, tenant_id: &str, rps: f64) -> bool {
        let mut buckets = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = buckets
            .entry(tenant_id.to_string())
            .or_insert_with(|| TokenBucket::new(rps));
        bucket.allow()
    }

    pub fn record_tokens(
        &self,
        tenant: &TenantProfile,
        prompt: u64,
        cached: u64,
        output: u64,
    ) -> TenantUsage {
        let mut map = self.metering.lock().unwrap_or_else(|e| e.into_inner());
        let usage = map.entry(tenant.tenant_id.clone()).or_default();
        usage.total_requests += 1;
        usage.prompt_tokens += prompt;
        usage.cached_tokens += cached;
        usage.output_tokens += output;

        // Bill only non-cached prompt tokens + output tokens
        let chargeable_tokens = prompt.saturating_sub(cached) + output;
        let cost = (chargeable_tokens as f64 / 1_000_000.0) * tenant.price_per_1m_tokens;
        usage.billed_usd += cost;
        usage.clone()
    }

    pub fn get_tenant_metering(&self, tenant_id: &str) -> Option<TenantUsage> {
        self.metering
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(tenant_id)
            .cloned()
    }

    pub fn oktin_socket(&self) -> &Path {
        &self.oktin_sock
    }
}

#[derive(Debug)]
pub enum EdgeError {
    Io(io::Error),
    Unauthorized(&'static str),
    RateLimited,
    BadGateway(String),
    BadRequest(String),
}

impl fmt::Display for EdgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EdgeError::Io(e) => write!(f, "I/O error: {e}"),
            EdgeError::Unauthorized(msg) => write!(f, "Unauthorized: {msg}"),
            EdgeError::RateLimited => write!(f, "Rate limit exceeded (429)"),
            EdgeError::BadGateway(msg) => write!(f, "Bad Gateway (502): {msg}"),
            EdgeError::BadRequest(msg) => write!(f, "Bad Request (400): {msg}"),
        }
    }
}

impl std::error::Error for EdgeError {}

pub const DEFAULT_MAX_ACTIVE_CONNECTIONS: usize = 256;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024; // 16 MiB DoS cap
const OVERLOADED_BODY: &str =
    r#"{"error":{"message":"server busy","type":"server_error","code":"server_overloaded"}}"#;

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct EdgeServer {
    listener: TcpListener,
    gateway: Arc<CommercialGateway>,
    max_connections: usize,
    active_connections: Arc<AtomicUsize>,
}

impl EdgeServer {
    pub fn bind(addr: SocketAddr, gateway: Arc<CommercialGateway>) -> Result<Self, io::Error> {
        if !addr.ip().is_loopback() && !gateway.has_keys() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "refusing non-loopback bind without API key",
            ));
        }
        let listener = TcpListener::bind(addr)?;
        Ok(Self {
            listener,
            gateway,
            max_connections: DEFAULT_MAX_ACTIVE_CONNECTIONS,
            active_connections: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn with_max_connections(mut self, max_connections: usize) -> Self {
        self.max_connections = max_connections.max(1);
        self
    }

    pub fn active_connections(&self) -> usize {
        self.active_connections.load(Ordering::Acquire)
    }

    fn try_acquire_conn(&self) -> Option<ConnGuard> {
        let mut cur = self.active_connections.load(Ordering::Acquire);
        loop {
            if cur >= self.max_connections {
                return None;
            }
            match self.active_connections.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(ConnGuard(Arc::clone(&self.active_connections))),
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn local_addr(&self) -> Result<SocketAddr, io::Error> {
        self.listener.local_addr()
    }

    pub fn serve(&self) -> Result<(), io::Error> {
        for incoming in self.listener.incoming() {
            let Ok(mut stream) = incoming else {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            };
            let Some(conn_guard) = self.try_acquire_conn() else {
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    OVERLOADED_BODY.len(),
                    OVERLOADED_BODY
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                continue;
            };
            let gw = Arc::clone(&self.gateway);
            std::thread::spawn(move || {
                let _guard = conn_guard;
                let _ = handle_http_connection(stream, gw);
            });
        }
        Ok(())
    }
}

const MAX_HEADER_COUNT: usize = 128;
const MAX_HEADER_LINE_BYTES: usize = 16 * 1024;
/// Each embedding input costs a synchronous daemon IPC round-trip; cap the batch.
const MAX_EMBED_INPUTS: usize = 2048;

/// True if a Host header value names a loopback authority (optional port allowed).
fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    if host.eq_ignore_ascii_case("::1") {
        return true; // browsers send bare ::1 as the Host for IPv6 loopback
    }
    let name = if let Some(rest) = host.strip_prefix('[') {
        // Bracketed IPv6: [::1] or [::1]:port
        let Some(end) = rest.find(']') else {
            return false;
        };
        let tail = &rest[end + 1..];
        if !tail.is_empty() {
            let Some(port) = tail.strip_prefix(':') else {
                return false;
            };
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
        }
        &rest[..end]
    } else {
        // Bare name or host:port (a bare IPv6 without brackets has multiple
        // colons and is not a valid Host authority; reject it).
        match host.rsplit_once(':') {
            Some((h, port))
                if !h.contains(':')
                    && !port.is_empty()
                    && port.bytes().all(|b| b.is_ascii_digit()) =>
            {
                h
            }
            _ if host.contains(':') => return false,
            _ => host,
        }
    };
    name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "::1"
}

fn handle_http_connection(
    mut stream: TcpStream,
    gw: Arc<CommercialGateway>,
) -> Result<(), io::Error> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let req_bytes = (&mut reader)
        .take(MAX_HEADER_LINE_BYTES as u64 + 1)
        .read_line(&mut req_line)?;
    if req_bytes == 0 {
        return Ok(());
    }
    if req_bytes > MAX_HEADER_LINE_BYTES {
        write_http_response(
            &mut stream,
            431,
            "Request Header Fields Too Large",
            "text/plain",
            b"request line too large",
        )?;
        return Ok(());
    }

    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_response(
            &mut stream,
            400,
            "Bad Request",
            "text/plain",
            b"invalid request line",
        )?;
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1];

    let mut auth_header: Option<String> = None;
    let mut content_length: usize = 0;
    let mut seen_content_length = false;
    let mut has_transfer_encoding = false;
    let mut has_origin = false;
    let mut json = false;
    let mut host_header: Option<String> = None;

    let mut header_line = String::new();
    let mut header_count: usize = 0;
    loop {
        header_line.clear();
        let n = (&mut reader)
            .take(MAX_HEADER_LINE_BYTES as u64 + 1)
            .read_line(&mut header_line)?;
        if n == 0 {
            break;
        }
        if n > MAX_HEADER_LINE_BYTES {
            write_http_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                "text/plain",
                b"header line too large",
            )?;
            return Ok(());
        }
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            write_http_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                "text/plain",
                b"too many headers",
            )?;
            return Ok(());
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let name = name.trim();
            if name.eq_ignore_ascii_case("authorization") {
                auth_header = Some(val.trim().to_string());
            } else if name.eq_ignore_ascii_case("content-length") {
                if seen_content_length {
                    write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        b"{\"error\":{\"message\":\"duplicate Content-Length header\",\"type\":\"invalid_request_error\",\"code\":\"invalid_request\"}}",
                    )?;
                    return Ok(());
                }
                seen_content_length = true;
                match val.trim().parse::<usize>() {
                    Ok(v) => content_length = v,
                    Err(_) => {
                        write_http_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            "application/json",
                            b"{\"error\":{\"message\":\"invalid Content-Length header\",\"type\":\"invalid_request_error\",\"code\":\"invalid_request\"}}",
                        )?;
                        return Ok(());
                    }
                }
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                has_transfer_encoding = true;
            } else if name.eq_ignore_ascii_case("content-type") {
                json = val
                    .split(';')
                    .next()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("application/json"));
            } else if name.eq_ignore_ascii_case("origin") {
                has_origin = true;
            } else if name.eq_ignore_ascii_case("host") {
                host_header = Some(val.trim().to_string());
            }
        }
    }

    if has_transfer_encoding {
        write_http_response(
            &mut stream,
            501,
            "Not Implemented",
            "application/json",
            b"{\"error\":{\"message\":\"Transfer-Encoding is not supported\",\"type\":\"invalid_request_error\",\"code\":\"not_implemented\"}}",
        )?;
        return Ok(());
    }

    let is_empty_auth = match auth_header.as_deref().map(str::trim) {
        None | Some("" | "Bearer") => true,
        Some(v) => v
            .strip_prefix("Bearer ")
            .map(|t| t.trim().is_empty())
            .unwrap_or(false),
    };
    if gw.allow_loopback_no_auth() && has_origin && is_empty_auth {
        write_http_response(
            &mut stream,
            403,
            "Forbidden",
            "application/json",
            b"{\"error\":{\"message\":\"cross-origin browser requests blocked in no-auth loopback mode\",\"type\":\"invalid_request_error\",\"code\":\"forbidden\"}}",
        )?;
        return Ok(());
    }

    // DNS-rebind guard: a rebound hostname (evil.com -> 127.0.0.1) is same-origin
    // for the browser, so no Origin header is sent. In no-auth mode the Host
    // header must name a loopback authority or the request is rejected.
    if gw.allow_loopback_no_auth()
        && is_empty_auth
        && !host_header.as_deref().is_some_and(is_loopback_host)
    {
        write_http_response(
            &mut stream,
            403,
            "Forbidden",
            "application/json",
            b"{\"error\":{\"message\":\"Host header must be localhost or a loopback address in no-auth mode\",\"type\":\"invalid_request_error\",\"code\":\"forbidden\"}}",
        )?;
        return Ok(());
    }

    // CORS preflight (OPTIONS)
    if method == "OPTIONS" {
        let resp = if gw.allow_loopback_no_auth() {
            "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        } else {
            "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-API-Key\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        };
        stream.write_all(resp.as_bytes())?;
        stream.flush()?;
        return Ok(());
    }

    let worker_input = worker::Input {
        verb: method,
        path,
        length: content_length,
        json,
    };
    // Health check (/health, /healthz, /ping)
    if method == "GET" && (path == "/health" || path == "/healthz" || path == "/ping") {
        if gw.worker {
            return worker_input.dispatch(&mut stream, &mut reader, &gw, None);
        }
        let body = if path == "/health" {
            format!(
                "{{\"status\":\"ok\",\"service\":\"oktin-edge\",\"version\":\"{}\"}}",
                env!("CARGO_PKG_VERSION")
            )
        } else {
            "{\"status\":\"ok\"}".to_string()
        };
        write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        return Ok(());
    }

    // Localhost-only Prometheus metrics endpoint
    if method == "GET" && path == "/metrics" {
        let is_local = stream
            .peer_addr()
            .map(|a| a.ip().is_loopback())
            .unwrap_or(false);
        if !is_local {
            write_http_response(
                &mut stream,
                403,
                "Forbidden",
                "text/plain",
                b"metrics endpoint is localhost-only",
            )?;
            return Ok(());
        }
        let body = format_prometheus_metrics(&gw);
        write_http_response(
            &mut stream,
            200,
            "OK",
            "text/plain; version=0.0.4",
            body.as_bytes(),
        )?;
        return Ok(());
    }

    let is_loopback = stream
        .peer_addr()
        .map(|a| a.ip().is_loopback())
        .unwrap_or(false);
    let tenant = if is_empty_auth && gw.allow_loopback_no_auth() && is_loopback {
        TenantProfile {
            tenant_id: "local-loopback".to_string(),
            rps_limit: 100.0,
            price_per_1m_tokens: 0.0,
        }
    } else {
        match gw.authenticate(auth_header.as_deref()) {
            Ok(t) => t,
            Err(EdgeError::Unauthorized(msg)) => {
                let body = format!(
                    "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"code\":\"unauthorized\"}}}}"
                );
                write_http_response(
                    &mut stream,
                    401,
                    "Unauthorized",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
            Err(_) => {
                write_http_response(
                    &mut stream,
                    500,
                    "Internal Error",
                    "text/plain",
                    b"auth internal error",
                )?;
                return Ok(());
            }
        }
    };

    // Check tenant rate limit
    if !gw.check_rate_limit(&tenant.tenant_id, tenant.rps_limit) {
        let body = "{\"error\":{\"message\":\"Rate limit exceeded\",\"type\":\"requests\",\"code\":\"rate_limit_exceeded\"}}";
        write_http_response(
            &mut stream,
            429,
            "Too Many Requests",
            "application/json",
            body.as_bytes(),
        )?;
        return Ok(());
    }

    if gw.worker && !(method == "GET" && path == "/v1/metering") {
        return worker_input.dispatch(&mut stream, &mut reader, &gw, Some(&tenant));
    }

    // Route: POST /v1/mode (live Elastic Governor hot-switch: auto | shared | dedicated)
    if method == "POST" && path == "/v1/mode" {
        const MAX_MODE_BODY: usize = 4096;
        if content_length > MAX_MODE_BODY {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":\"body too large\"}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let mode_val = extract_json_string(&body_str, "mode").unwrap_or_default();
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        if let Err(e) = ipc.send_request(&Request {
            id: "edge-mode".to_string(),
            method: Method::ModeSet,
            model: None,
            prompt: Some(mode_val),
            system: None,
            target_id: None,
        }) {
            let body = format!("{{\"error\":{{\"message\":\"IPC mode request failed: {e}\"}}}}");
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let resp_line = ipc.read_line().ok().flatten().unwrap_or_else(|| {
            "{\"ok\":false,\"error\":{\"message\":\"no reply from daemon\"}}".to_string()
        });
        let status = if resp_line.contains("\"ok\":false") {
            400
        } else {
            200
        };
        let status_text = if status == 200 { "OK" } else { "Bad Request" };
        write_http_response(
            &mut stream,
            status,
            status_text,
            "application/json",
            resp_line.as_bytes(),
        )?;
        return Ok(());
    }

    // Route: POST /v1/messages/count_tokens (Anthropic token-count endpoint)
    if method == "POST" && path == "/v1/messages/count_tokens" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Request body exceeds 16 MiB\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let prompt = extract_prompt_from_messages(&body_str);
        // Conservative byte-heuristic token estimate (~4 chars/token) without invoking the LLM.
        let est_tokens = prompt.len().div_ceil(4).max(1);
        let body = format!("{{\"input_tokens\":{est_tokens}}}");
        write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        return Ok(());
    }

    // Route: POST /v1/messages (Anthropic Messages API compatible bridge)
    if method == "POST" && path == "/v1/messages" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Request body exceeds 16 MiB\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = top_level_string(&body_str, "model");
        let is_stream = parse_top_level_bool(&body_str, "stream").unwrap_or(false);
        if reject_tool_loop(&mut stream, &body_str)? {
            return Ok(());
        }
        let system = extract_json_string(&body_str, "system");
        let user_prompt = extract_prompt_from_messages(&body_str);
        if user_prompt.is_empty() {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages are required\"}}",
            )?;
            return Ok(());
        }
        let full_prompt = match system {
            Some(sys) if !sys.is_empty() => format!("{sys}\n\n{user_prompt}"),
            _ => user_prompt,
        };
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        let req_id = next_req_id("msg");
        let samp_parts = build_sampling_config(&body_str, false);
        if let Err(failure) = configure_inference(
            &mut ipc,
            &req_id,
            gw.ipc_model(model.as_deref()),
            samp_parts,
        ) {
            write_inference_failure(&mut stream, &failure)?;
            return Ok(());
        }
        if let Err(e) = ipc.send_request(&Request {
            id: req_id.clone(),
            method: Method::InferStream,
            model: gw.ipc_model(model.as_deref()),
            prompt: Some(full_prompt),
            system: None,
            target_id: None,
        }) {
            let body = format!("{{\"error\":{{\"message\":\"IPC request failed: {e}\"}}}}");
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let Some((mut first_frame, watcher)) =
            begin_inference(&mut ipc, &mut stream, gw.oktin_socket(), &req_id, is_stream)?
        else {
            return Ok(());
        };
        let model_esc = oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME));
        if is_stream {
            let watcher = watcher.expect("streaming inference has a disconnect watcher");
            let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n: keep-alive\n\n";
            let start_ev = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{req_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_esc}\",\"content\":[],\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\nevent: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
            );
            if let Err(e) = stream
                .write_all(sse_hdr.as_bytes())
                .and_then(|_| stream.write_all(start_ev.as_bytes()))
                .and_then(|_| stream.flush())
            {
                send_ipc_cancel(gw.oktin_socket(), &req_id);
                watcher.finish();
                return Err(e);
            }
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;
            let mut parser = oktin_protocol::structured::StructuredStreamParser::new();
            let mut terminated = false;
            loop {
                let line = match next_inference_frame(&mut ipc, &mut first_frame) {
                    Ok(Some(line)) => line,
                    Ok(None) => break,
                    Err(failure) => {
                        terminated = true;
                        let err_ev = format!(
                            "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"{}\"}}}}\n\n",
                            oktin_ipc::escape_json(&failure.message)
                        );
                        let _ = stream.write_all(err_ev.as_bytes());
                        let _ = stream.flush();
                        break;
                    }
                };
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        let text = extract_json_string(&line, "text").unwrap_or_default();
                        let mut failed = false;
                        for ev_item in parser.push(&text) {
                            let ev = match ev_item {
                                oktin_protocol::structured::ParsedEvent::Reasoning(r) => format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}\n\n",
                                    oktin_ipc::escape_json(&r)
                                ),
                                oktin_protocol::structured::ParsedEvent::Content(c) => format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
                                    oktin_ipc::escape_json(&c)
                                ),
                                oktin_protocol::structured::ParsedEvent::ToolCall {
                                    name,
                                    arguments,
                                    ..
                                } => format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
                                    oktin_ipc::escape_json(&format!(
                                        "<tool_call>{{\"name\":\"{name}\",\"arguments\":{arguments}}}</tool_call>"
                                    ))
                                ),
                            };
                            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                                failed = true;
                                break;
                            }
                        }
                        if failed {
                            send_ipc_cancel(gw.oktin_socket(), &req_id);
                            break;
                        }
                    }
                    Some("done") => {
                        for ev_item in parser.finish() {
                            let ev = match ev_item {
                                oktin_protocol::structured::ParsedEvent::Content(c) => {
                                    Some(format!(
                                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
                                        oktin_ipc::escape_json(&c)
                                    ))
                                }
                                oktin_protocol::structured::ParsedEvent::Reasoning(r) => {
                                    Some(format!(
                                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}\n\n",
                                        oktin_ipc::escape_json(&r)
                                    ))
                                }
                                oktin_protocol::structured::ParsedEvent::ToolCall {
                                    arguments,
                                    ..
                                } => Some(format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}}}\n\n",
                                    oktin_ipc::escape_json(&arguments)
                                )),
                            };
                            if let Some(ev) = ev {
                                let _ = stream.write_all(ev.as_bytes());
                            }
                        }
                        (prompt_tok, cached_tok, output_tok) = parse_done_usage(&line);
                        terminated = true;
                        let stop_reason = if loop_guard_stopped(&line) {
                            "loop_guard"
                        } else {
                            "end_turn"
                        };
                        let end_ev = format!(
                            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{stop_reason}\"}},\"usage\":{{\"output_tokens\":{output_tok}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
                        );
                        let _ = stream.write_all(end_ev.as_bytes());
                        let _ = stream.flush();
                        break;
                    }
                    Some("cancelled") => {
                        terminated = true;
                        let _ = stream.write_all(
                            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                        );
                        let _ = stream.flush();
                        break;
                    }
                    _ => break,
                }
            }
            if !terminated {
                let _ = stream.write_all(
                    b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"daemon stream ended before completion\"}}\n\n",
                );
                let _ = stream.flush();
            }
            watcher.finish();
            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            return Ok(());
        } else {
            let mut full_text = String::new();
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;
            let mut ipc_err: Option<InferenceFailure> = None;
            let mut done = false;
            let mut loop_stopped = false;
            loop {
                let line = match next_inference_frame(&mut ipc, &mut first_frame) {
                    Ok(Some(line)) => line,
                    Ok(None) => break,
                    Err(failure) => {
                        ipc_err = Some(failure);
                        break;
                    }
                };
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        if let Some(t) = extract_json_string(&line, "text") {
                            full_text.push_str(&t);
                        }
                    }
                    Some("done") => {
                        (prompt_tok, cached_tok, output_tok) = parse_done_usage(&line);
                        loop_stopped = loop_guard_stopped(&line);
                        done = true;
                        break;
                    }
                    Some("cancelled") => {
                        ipc_err = Some(InferenceFailure::new("request cancelled".to_string()));
                        break;
                    }
                    _ => break,
                }
            }
            if ipc_err.is_none() && !done {
                ipc_err = Some(InferenceFailure::new(
                    "daemon stream ended before completion".to_string(),
                ));
            }
            if let Some(failure) = ipc_err {
                write_inference_failure(&mut stream, &failure)?;
                return Ok(());
            }
            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            let mut msg_parser = oktin_protocol::structured::StructuredStreamParser::new();
            let mut visible_text = String::new();
            for ev_item in msg_parser
                .push(&full_text)
                .into_iter()
                .chain(msg_parser.finish())
            {
                if let oktin_protocol::structured::ParsedEvent::Content(c) = ev_item {
                    visible_text.push_str(&c);
                }
            }
            let stop_reason = if loop_stopped {
                "loop_guard"
            } else {
                "end_turn"
            };
            let resp_json = format!(
                "{{\"id\":\"{req_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_esc}\",\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"stop_reason\":\"{stop_reason}\",\"usage\":{{\"input_tokens\":{prompt_tok},\"output_tokens\":{output_tok}}}}}",
                oktin_ipc::escape_json(&visible_text)
            );
            write_http_response(
                &mut stream,
                200,
                "OK",
                "application/json",
                resp_json.as_bytes(),
            )?;
            return Ok(());
        }
    }

    // Route: POST /v1/trim
    if method == "POST" && path == "/v1/trim" {
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        if let Err(e) = ipc.send_request(&Request {
            id: "edge-trim".to_string(),
            method: Method::Trim,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        }) {
            let body = format!("{{\"error\":{{\"message\":\"IPC trim request failed: {e}\"}}}}");
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let resp_line = ipc.read_line().ok().flatten().unwrap_or_default();
        let reclaimed = resp_line
            .split("\"reclaimed_bytes\":")
            .nth(1)
            .and_then(|s| s.trim_end_matches('}').trim().parse::<u64>().ok())
            .unwrap_or(0);
        let body = format!("{{\"status\":\"trimmed\",\"reclaimed_bytes\":{reclaimed}}}");
        write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        return Ok(());
    }

    // Model IDs may include an organization prefix, including an escaped slash.
    let model_path = path.split('?').next().unwrap_or(path);
    if method == "GET" && (model_path == "/v1/models" || model_path.starts_with("/v1/models/")) {
        let requested = match model_path.strip_prefix("/v1/models/") {
            None => None,
            Some(suffix) => match models::decode_id(suffix) {
                Some(id) => Some(id),
                None => return model_not_found(&mut stream),
            },
        };
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body = format!(
                    "{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {}\",\"type\":\"api_error\"}}}}",
                    oktin_ipc::escape_json(&e.to_string())
                );
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        if let Err(e) = ipc.send_request(&Request {
            id: "edge-model-get".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            system: None,
            target_id: None,
        }) {
            let body = format!(
                "{{\"error\":{{\"message\":\"IPC models request failed: {}\",\"type\":\"api_error\"}}}}",
                oktin_ipc::escape_json(&e.to_string())
            );
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let Some(line) = ipc.read_line().ok().flatten() else {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"Empty daemon models response\",\"type\":\"api_error\"}}",
            )?;
            return Ok(());
        };
        let Some(models) = models::entries(&line) else {
            return write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                br#"{"error":{"message":"Malformed daemon models response","type":"api_error"}}"#,
            );
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let Some(body) = models::response(&gw, &models, requested.as_deref(), now) else {
            return model_not_found(&mut stream);
        };
        return write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
    }

    // Route: POST /tokenize (daemon-backed exact tokenization)
    if method == "POST" && path == "/tokenize" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = top_level_string(&body_str, "model");
        let text = extract_json_string(&body_str, "prompt")
            .unwrap_or_else(|| extract_prompt_from_messages(&body_str));
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body = format!(
                    "{{\"error\":{{\"message\":\"Daemon unavailable: {}\",\"type\":\"api_error\"}}}}",
                    oktin_ipc::escape_json(&e.to_string())
                );
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        if ipc
            .send_request(&Request {
                id: next_req_id("tok"),
                method: Method::Tokenize,
                model: gw.ipc_model(model.as_deref()),
                prompt: Some(text),
                system: None,
                target_id: None,
            })
            .is_err()
        {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"IPC tokenize request failed\",\"type\":\"api_error\"}}",
            )?;
            return Ok(());
        }
        let Some(resp_line) = ipc.read_line().ok().flatten() else {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"Empty daemon tokenize response\",\"type\":\"api_error\"}}",
            )?;
            return Ok(());
        };
        if resp_line.contains("\"ok\":false") {
            let msg = extract_json_string(&resp_line, "message")
                .unwrap_or_else(|| "tokenize failed".to_string());
            let body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"api_error\"}}}}",
                oktin_ipc::escape_json(&msg)
            );
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let tokens_slice = resp_line
            .find("\"tokens\":[")
            .and_then(|start| {
                let rest = &resp_line[start + 10..];
                let end = rest.find(']')?;
                Some(&rest[..end])
            })
            .unwrap_or("");
        let count = parse_u64_field(&resp_line, "count").unwrap_or_else(|| {
            if tokens_slice.trim().is_empty() {
                0
            } else {
                tokens_slice.split(',').count() as u64
            }
        });
        let mut max_model_len = 2048u64;
        if let Some(ref mid) = model
            && ipc
                .send_request(&Request {
                    id: next_req_id("tok-ctx"),
                    method: Method::ModelsList,
                    model: None,
                    prompt: None,
                    system: None,
                    target_id: None,
                })
                .is_ok()
            && let Ok(Some(list_line)) = ipc.read_line()
        {
            max_model_len = extract_model_context_window(&list_line, gw.canonical(mid));
        }
        let resp = format!(
            "{{\"tokens\":[{tokens_slice}],\"count\":{count},\"max_model_len\":{max_model_len}}}"
        );
        write_http_response(&mut stream, 200, "OK", "application/json", resp.as_bytes())?;
        return Ok(());
    }

    // Route: POST /detokenize (daemon-backed exact detokenization)
    if method == "POST" && path == "/detokenize" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = top_level_string(&body_str, "model");
        let tokens_raw = find_top_level_key(&body_str, "tokens").and_then(|rest| {
            let rest = rest.strip_prefix('[')?;
            let end = rest.find(']')?;
            Some(rest[..end].trim())
        });
        let Some(tokens_csv) = tokens_raw else {
            if let Some(prompt) = extract_json_string(&body_str, "prompt") {
                let resp = format!("{{\"prompt\":\"{}\"}}", oktin_ipc::escape_json(&prompt));
                write_http_response(&mut stream, 200, "OK", "application/json", resp.as_bytes())?;
                return Ok(());
            }
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"message\":\"missing tokens array\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        };
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body = format!(
                    "{{\"error\":{{\"message\":\"Daemon unavailable: {}\",\"type\":\"api_error\"}}}}",
                    oktin_ipc::escape_json(&e.to_string())
                );
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        if ipc
            .send_request(&Request {
                id: next_req_id("detok"),
                method: Method::Detokenize,
                model: gw.ipc_model(model.as_deref()),
                prompt: Some(tokens_csv.to_string()),
                system: None,
                target_id: None,
            })
            .is_err()
        {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"IPC detokenize request failed\",\"type\":\"api_error\"}}",
            )?;
            return Ok(());
        }
        let Some(resp_line) = ipc.read_line().ok().flatten() else {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"Empty daemon detokenize response\",\"type\":\"api_error\"}}",
            )?;
            return Ok(());
        };
        if resp_line.contains("\"ok\":false") {
            let msg = extract_json_string(&resp_line, "message")
                .unwrap_or_else(|| "detokenize failed".to_string());
            let body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"api_error\"}}}}",
                oktin_ipc::escape_json(&msg)
            );
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let prompt = extract_json_string(&resp_line, "prompt").unwrap_or_default();
        let resp = format!("{{\"prompt\":\"{}\"}}", oktin_ipc::escape_json(&prompt));
        write_http_response(&mut stream, 200, "OK", "application/json", resp.as_bytes())?;
        return Ok(());
    }

    // Route: POST /v1/completions & POST /v1/responses (OpenAI legacy & Responses API bridge)
    if method == "POST" && (path == "/v1/completions" || path == "/v1/responses") {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        if reject_tool_loop(&mut stream, &body_str)? {
            return Ok(());
        }
        let model = top_level_string(&body_str, "model").unwrap_or_else(|| "default".to_string());
        let prompt = extract_json_string(&body_str, "prompt")
            .or_else(|| extract_json_string(&body_str, "input"))
            .unwrap_or_else(|| extract_prompt_from_messages(&body_str));
        if prompt.is_empty() {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"message\":\"prompt/input is required\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        let req_id = next_req_id("cmp");
        let samp_parts = build_sampling_config(&body_str, true);
        if let Err(failure) =
            configure_inference(&mut ipc, &req_id, gw.ipc_model(Some(&model)), samp_parts)
        {
            oktin_protocol::zeroize_bytes(&mut body_bytes);
            write_inference_failure(&mut stream, &failure)?;
            return Ok(());
        }
        if ipc
            .send_request(&Request {
                id: req_id.clone(),
                method: Method::InferStream,
                model: gw.ipc_model(Some(&model)),
                prompt: Some(prompt),
                system: None,
                target_id: None,
            })
            .is_err()
        {
            oktin_protocol::zeroize_bytes(&mut body_bytes);
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"IPC inference request failed\",\"type\":\"api_error\"}}",
            )?;
            return Ok(());
        }
        let Some((mut first_frame, _)) =
            begin_inference(&mut ipc, &mut stream, gw.oktin_socket(), &req_id, false)?
        else {
            return Ok(());
        };
        let mut full_text = String::new();
        let (mut prompt_tok, mut cached_tok, mut output_tok) = (0u64, 0u64, 0u64);
        let mut daemon_err: Option<InferenceFailure> = None;
        let mut done = false;
        let mut loop_stopped = false;
        loop {
            let line = match next_inference_frame(&mut ipc, &mut first_frame) {
                Ok(Some(line)) => line,
                Ok(None) => break,
                Err(failure) => {
                    daemon_err = Some(failure);
                    break;
                }
            };
            match extract_json_string(&line, "event").as_deref() {
                Some("delta") => {
                    if let Some(t) = extract_json_string(&line, "text") {
                        full_text.push_str(&t);
                    }
                }
                Some("done") => {
                    (prompt_tok, cached_tok, output_tok) = parse_done_usage(&line);
                    loop_stopped = loop_guard_stopped(&line);
                    done = true;
                    break;
                }
                Some("cancelled") => {
                    daemon_err = Some(InferenceFailure::new("request cancelled".to_string()));
                    break;
                }
                _ => {}
            }
        }
        if daemon_err.is_none() && !done {
            daemon_err = Some(InferenceFailure::new(
                "daemon stream ended before completion".to_string(),
            ));
        }
        oktin_protocol::zeroize_bytes(&mut body_bytes);
        if let Some(failure) = daemon_err {
            write_inference_failure(&mut stream, &failure)?;
            return Ok(());
        }
        gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let txt_esc = oktin_ipc::escape_json(&full_text);
        let m_esc = oktin_ipc::escape_json(&model);
        let response_status = if loop_stopped {
            r#","status":"incomplete","incomplete_details":{"reason":"loop_guard"}"#
        } else {
            ""
        };
        let stop_reason = if loop_stopped { "loop_guard" } else { "stop" };
        let resp = if path == "/v1/responses" {
            format!(
                "{{\"id\":\"resp-{req_id}\",\"object\":\"response\",\"created_at\":{created},\"model\":\"{m_esc}\"{response_status},\"output\":[{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{txt_esc}\"}}]}}],\"usage\":{{\"input_tokens\":{prompt_tok},\"output_tokens\":{output_tok},\"total_tokens\":{}}}}}",
                prompt_tok + output_tok
            )
        } else {
            format!(
                "{{\"id\":\"cmpl-{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{m_esc}\",\"choices\":[{{\"text\":\"{txt_esc}\",\"index\":0,\"finish_reason\":\"{stop_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_tok},\"completion_tokens\":{output_tok},\"total_tokens\":{}}}}}",
                prompt_tok + output_tok
            )
        };
        write_http_response(&mut stream, 200, "OK", "application/json", resp.as_bytes())?;
        return Ok(());
    }

    // Route: GET /v1/metering
    if method == "GET" && path == "/v1/metering" {
        let usage = gw
            .get_tenant_metering(&tenant.tenant_id)
            .unwrap_or_default();
        let body = format!(
            "{{\"tenant_id\":\"{}\",\"total_requests\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"output_tokens\":{},\"billed_usd\":{:.6}}}",
            oktin_ipc::escape_json(&tenant.tenant_id),
            usage.total_requests,
            usage.prompt_tokens,
            usage.cached_tokens,
            usage.output_tokens,
            usage.billed_usd
        );
        write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        return Ok(());
    }

    // Route: POST /v1/chat/completions
    if method == "POST" && path == "/v1/chat/completions" {
        if content_length > MAX_BODY_BYTES {
            let body = "{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}";
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);

        let model = top_level_string(&body_str, "model");
        let is_stream = parse_top_level_bool(&body_str, "stream").unwrap_or(false);
        let return_progress = is_stream && wants_return_progress(&body_str);
        let include_stream_usage = is_stream && wants_stream_usage(&body_str);
        if reject_tool_loop(&mut stream, &body_str)? {
            return Ok(());
        }
        let parse_reasoning = extract_json_string(&body_str, "reasoning_format")
            .map(|v| !v.eq_ignore_ascii_case("none"))
            .unwrap_or(true);
        let parse_tool_calls =
            oktin_ipc::extract_json_bool(&body_str, "parse_tool_calls").unwrap_or(true);
        let prompt = extract_prompt_from_messages(&body_str);

        if prompt.is_empty() {
            let body = "{\"error\":{\"message\":\"prompt or messages are required\",\"type\":\"invalid_request_error\"}}";
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let prompt = if let Some(dir) = parse_tool_choice_directive(&body_str) {
            format!("[Tool directive: {dir}]\n\n{prompt}")
        } else {
            prompt
        };

        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };

        let req_id = next_req_id("chatcmpl");
        // Forward sampling parameters (temperature, top_p, top_k, repeat_penalty, seed, max_tokens) if present
        let samp_parts = build_sampling_config(&body_str, true);
        if let Err(failure) = configure_inference(
            &mut ipc,
            &req_id,
            gw.ipc_model(model.as_deref()),
            samp_parts,
        ) {
            write_inference_failure(&mut stream, &failure)?;
            return Ok(());
        }
        let ipc_req = Request {
            id: req_id.clone(),
            method: Method::InferStream,
            model: gw.ipc_model(model.as_deref()),
            prompt: Some(prompt),
            system: None,
            target_id: None,
        };
        if let Err(e) = ipc.send_request(&ipc_req) {
            let body = format!("{{\"error\":{{\"message\":\"IPC request failed: {e}\"}}}}");
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let Some((mut first_frame, watcher)) =
            begin_inference(&mut ipc, &mut stream, gw.oktin_socket(), &req_id, is_stream)?
        else {
            return Ok(());
        };

        if is_stream {
            let watcher = watcher.expect("streaming inference has a disconnect watcher");
            let sse_header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n: keep-alive\n\n";
            if let Err(e) = stream.write_all(sse_header.as_bytes()) {
                send_ipc_cancel(gw.oktin_socket(), &req_id);
                watcher.finish();
                return Err(e);
            }
            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let model_escaped =
                oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME));
            if return_progress {
                let progress_chunk = format!(
                    "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_escaped}\",\"choices\":[],\"progress\":{{\"phase\":\"prefill\"}}}}\n\n"
                );
                let _ = stream.write_all(progress_chunk.as_bytes());
            }
            if let Err(e) = stream.flush() {
                send_ipc_cancel(gw.oktin_socket(), &req_id);
                watcher.finish();
                return Err(e);
            }
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;

            let mut parser = oktin_protocol::structured::StructuredStreamParser::with_options(
                parse_reasoning,
                parse_tool_calls,
            );
            let mut tool_call_idx: usize = 0;
            let mut terminated = false;

            loop {
                let line = match next_inference_frame(&mut ipc, &mut first_frame) {
                    Ok(Some(line)) => line,
                    Ok(None) => break,
                    Err(failure) => {
                        terminated = true;
                        let err_chunk = format!(
                            "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"api_error\"}}}}\n\ndata: [DONE]\n\n",
                            oktin_ipc::escape_json(&failure.message)
                        );
                        let _ = stream.write_all(err_chunk.as_bytes());
                        let _ = stream.flush();
                        break;
                    }
                };
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        let text = extract_json_string(&line, "text").unwrap_or_default();
                        let mut failed = false;
                        for ev in parser.push(&text) {
                            let sse_chunk = match ev {
                                oktin_protocol::structured::ParsedEvent::Content(c) => format!(
                                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                    req_id,
                                    created,
                                    model_escaped,
                                    oktin_ipc::escape_json(&c)
                                ),
                                oktin_protocol::structured::ParsedEvent::Reasoning(r) => format!(
                                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                    req_id,
                                    created,
                                    model_escaped,
                                    oktin_ipc::escape_json(&r)
                                ),
                                oktin_protocol::structured::ParsedEvent::ToolCall {
                                    id,
                                    name,
                                    arguments,
                                } => {
                                    let idx = tool_call_idx;
                                    tool_call_idx += 1;
                                    format!(
                                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                                        req_id,
                                        created,
                                        model_escaped,
                                        idx,
                                        oktin_ipc::escape_json(&id),
                                        oktin_ipc::escape_json(&name),
                                        oktin_ipc::escape_json(&arguments)
                                    )
                                }
                            };
                            if stream.write_all(sse_chunk.as_bytes()).is_err()
                                || stream.flush().is_err()
                            {
                                failed = true;
                                break;
                            }
                        }
                        if failed {
                            // Client disconnected early; cancel the active generation immediately
                            // so the daemon releases its lock for the next request.
                            send_ipc_cancel(gw.oktin_socket(), &req_id);
                            break;
                        }
                    }
                    Some("done") => {
                        for ev in parser.finish() {
                            match ev {
                                oktin_protocol::structured::ParsedEvent::Content(c) => {
                                    let sse_chunk = format!(
                                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                        req_id,
                                        created,
                                        model_escaped,
                                        oktin_ipc::escape_json(&c)
                                    );
                                    let _ = stream.write_all(sse_chunk.as_bytes());
                                }
                                oktin_protocol::structured::ParsedEvent::Reasoning(r) => {
                                    let sse_chunk = format!(
                                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                        req_id,
                                        created,
                                        model_escaped,
                                        oktin_ipc::escape_json(&r)
                                    );
                                    let _ = stream.write_all(sse_chunk.as_bytes());
                                }
                                oktin_protocol::structured::ParsedEvent::ToolCall {
                                    id,
                                    name,
                                    arguments,
                                } => {
                                    let idx = tool_call_idx;
                                    tool_call_idx += 1;
                                    let sse_chunk = format!(
                                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                                        req_id,
                                        created,
                                        model_escaped,
                                        idx,
                                        oktin_ipc::escape_json(&id),
                                        oktin_ipc::escape_json(&name),
                                        oktin_ipc::escape_json(&arguments)
                                    );
                                    let _ = stream.write_all(sse_chunk.as_bytes());
                                }
                            }
                        }
                        let finish_reason = if loop_guard_stopped(&line) {
                            "loop_guard"
                        } else if tool_call_idx > 0 {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        (prompt_tok, cached_tok, output_tok) = parse_done_usage(&line);
                        terminated = true;
                        let stop_chunk = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                            req_id,
                            created,
                            model_escaped,
                            finish_reason,
                            prompt_tok,
                            output_tok,
                            prompt_tok + output_tok
                        );
                        let _ = stream.write_all(stop_chunk.as_bytes());
                        if include_stream_usage {
                            let usage_chunk = format!(
                                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                                req_id,
                                created,
                                model_escaped,
                                prompt_tok,
                                output_tok,
                                prompt_tok + output_tok
                            );
                            let _ = stream.write_all(usage_chunk.as_bytes());
                        }
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                        break;
                    }
                    Some("cancelled") => {
                        terminated = true;
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                        break;
                    }
                    _ => break,
                }
            }

            if !terminated {
                let _ = stream.write_all(
                    b"data: {\"error\":{\"message\":\"daemon stream ended before completion\",\"type\":\"api_error\"}}\n\ndata: [DONE]\n\n",
                );
                let _ = stream.flush();
            }
            watcher.finish();
            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            return Ok(());
        } else {
            // Buffered single JSON response
            let mut full_text = String::new();
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;
            let mut ipc_err: Option<InferenceFailure> = None;
            let mut done = false;
            let mut loop_stopped = false;

            loop {
                let line = match next_inference_frame(&mut ipc, &mut first_frame) {
                    Ok(Some(line)) => line,
                    Ok(None) => break,
                    Err(failure) => {
                        ipc_err = Some(failure);
                        break;
                    }
                };
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        if let Some(text) = extract_json_string(&line, "text") {
                            full_text.push_str(&text);
                        }
                    }
                    Some("done") => {
                        (prompt_tok, cached_tok, output_tok) = parse_done_usage(&line);
                        loop_stopped = loop_guard_stopped(&line);
                        done = true;
                        break;
                    }
                    Some("cancelled") => {
                        ipc_err = Some(InferenceFailure::new("request cancelled".to_string()));
                        break;
                    }
                    _ => break,
                }
            }

            if ipc_err.is_none() && !done {
                ipc_err = Some(InferenceFailure::new(
                    "daemon stream ended before completion".to_string(),
                ));
            }
            if let Some(failure) = ipc_err {
                write_inference_failure(&mut stream, &failure)?;
                return Ok(());
            }

            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let mut parser = oktin_protocol::structured::StructuredStreamParser::with_options(
                parse_reasoning,
                parse_tool_calls,
            );
            let mut content_out = String::new();
            let mut reasoning_out = String::new();
            let mut tool_calls_json = Vec::new();
            let mut all_events = parser.push(&full_text);
            all_events.extend(parser.finish());
            for ev in all_events {
                match ev {
                    oktin_protocol::structured::ParsedEvent::Content(c) => content_out.push_str(&c),
                    oktin_protocol::structured::ParsedEvent::Reasoning(r) => {
                        reasoning_out.push_str(&r)
                    }
                    oktin_protocol::structured::ParsedEvent::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        tool_calls_json.push(format!(
                            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                            oktin_ipc::escape_json(&id),
                            oktin_ipc::escape_json(&name),
                            oktin_ipc::escape_json(&arguments)
                        ));
                    }
                }
            }
            let reasoning_field = if reasoning_out.is_empty() {
                String::new()
            } else {
                format!(
                    ",\"reasoning_content\":\"{}\"",
                    oktin_ipc::escape_json(&reasoning_out)
                )
            };
            let tool_calls_field = if tool_calls_json.is_empty() {
                String::new()
            } else {
                format!(",\"tool_calls\":[{}]", tool_calls_json.join(","))
            };
            let finish_reason = if loop_stopped {
                "loop_guard"
            } else if tool_calls_json.is_empty() {
                "stop"
            } else {
                "tool_calls"
            };
            let resp_json = format!(
                "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{}{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"cached_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                req_id,
                now,
                oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME)),
                oktin_ipc::escape_json(&content_out),
                reasoning_field,
                tool_calls_field,
                finish_reason,
                prompt_tok,
                cached_tok,
                output_tok,
                prompt_tok + output_tok
            );
            write_http_response(
                &mut stream,
                200,
                "OK",
                "application/json",
                resp_json.as_bytes(),
            )?;
            return Ok(());
        }
    }

    // Route: POST /v1/embeddings (OpenAI Embeddings API compatible)
    if method == "POST" && path == "/v1/embeddings" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = top_level_string(&body_str, "model");
        let pooling =
            extract_json_string(&body_str, "pooling").unwrap_or_else(|| "mean".to_string());
        let normalize = oktin_ipc::extract_json_bool(&body_str, "normalize").unwrap_or(true);
        let mut inputs = oktin_ipc::extract_json_string_array(&body_str, "input");
        if inputs.is_empty()
            && let Some(single) = extract_json_string(&body_str, "input")
        {
            inputs.push(single);
        }
        if inputs.is_empty() {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"message\":\"input string or array is required\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        if inputs.len() > MAX_EMBED_INPUTS {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"message\":\"input array exceeds 2048 items\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        let mut data_items = Vec::with_capacity(inputs.len());
        let mut total_prompt = 0u64;
        for (idx, text) in inputs.iter().enumerate() {
            let req_id = next_req_id(&format!("emb-{idx}"));
            if ipc
                .send_request(&Request {
                    id: req_id,
                    method: Method::Embed,
                    model: gw.ipc_model(model.as_deref()),
                    prompt: Some(text.clone()),
                    system: Some(format!("pooling={pooling};normalize={normalize}")),
                    target_id: None,
                })
                .is_err()
            {
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    b"{\"error\":{\"message\":\"IPC embed request failed\"}}",
                )?;
                return Ok(());
            }
            let Some(line) = ipc.read_line().ok().flatten() else {
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    b"{\"error\":{\"message\":\"empty embed response from daemon\"}}",
                )?;
                return Ok(());
            };
            if line.contains("\"ok\":false") {
                let code = extract_json_string(&line, "code").unwrap_or_default();
                let (status, status_text) =
                    if code.starts_with("missing_") || code == "invalid_request" {
                        (400, "Bad Request")
                    } else if code.contains("unsupported") || code == "feature_disabled" {
                        (501, "Not Implemented")
                    } else {
                        (502, "Bad Gateway")
                    };
                write_http_response(
                    &mut stream,
                    status,
                    status_text,
                    "application/json",
                    line.as_bytes(),
                )?;
                return Ok(());
            }
            let vec_json = line
                .split("\"embedding\":")
                .nth(1)
                .and_then(|s| s.split(']').next())
                .map(|s| format!("{s}]"))
                .unwrap_or_else(|| "[]".to_string());
            total_prompt += parse_u64_field(&line, "prompt_tokens").unwrap_or(0);
            data_items.push(format!(
                "{{\"object\":\"embedding\",\"embedding\":{vec_json},\"index\":{idx}}}"
            ));
        }
        gw.record_tokens(&tenant, total_prompt, 0, 0);
        let model_esc = oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME));
        let resp_json = format!(
            "{{\"object\":\"list\",\"data\":[{}],\"model\":\"{model_esc}\",\"usage\":{{\"prompt_tokens\":{total_prompt},\"total_tokens\":{total_prompt}}}}}",
            data_items.join(",")
        );
        write_http_response(
            &mut stream,
            200,
            "OK",
            "application/json",
            resp_json.as_bytes(),
        )?;
        return Ok(());
    }

    // Route: POST /v1/rerank, /rerank, /v1/score (Cohere/Jina Rerank API compatible)
    if method == "POST" && (path == "/v1/rerank" || path == "/rerank" || path == "/v1/score") {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = top_level_string(&body_str, "model");
        let query = extract_json_string(&body_str, "query").unwrap_or_default();
        if query.is_empty() {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"message\":\"query is required\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        let ipc_method = if path == "/v1/score" {
            Method::Score
        } else {
            Method::Rerank
        };
        if ipc
            .send_request(&Request {
                id: next_req_id("rk"),
                method: ipc_method,
                model: gw.ipc_model(model.as_deref()),
                prompt: Some(body_str.to_string()),
                system: Some(query),
                target_id: None,
            })
            .is_err()
        {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"IPC rerank request failed\"}}",
            )?;
            return Ok(());
        }
        let resp_line = ipc.read_line().ok().flatten().unwrap_or_else(|| {
            "{\"ok\":false,\"error\":{\"message\":\"no reply from daemon\"}}".to_string()
        });
        let (status, status_text, resp_body) = if resp_line.contains("\"ok\":false") {
            let code = extract_json_string(&resp_line, "code").unwrap_or_default();
            if code.starts_with("missing_") || code == "invalid_request" {
                (400, "Bad Request", resp_line)
            } else if code.ends_with("_unsupported") || code == "feature_disabled" {
                (501, "Not Implemented", resp_line)
            } else {
                (502, "Bad Gateway", resp_line)
            }
        } else {
            let prompt_tok = parse_u64_field(&resp_line, "prompt_tokens").unwrap_or(0);
            gw.record_tokens(&tenant, prompt_tok, 0, 0);
            (
                200,
                "OK",
                resp_line.replace("\"score\":", "\"relevance_score\":"),
            )
        };
        write_http_response(
            &mut stream,
            status,
            status_text,
            "application/json",
            resp_body.as_bytes(),
        )?;
        return Ok(());
    }

    // Route: POST /v1/classify
    if method == "POST" && path == "/v1/classify" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = top_level_string(&body_str, "model");
        let input = extract_json_string(&body_str, "input")
            .or_else(|| extract_json_string(&body_str, "text"))
            .unwrap_or_default();
        if input.is_empty() {
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "application/json",
                b"{\"error\":{\"message\":\"input is required\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        if ipc
            .send_request(&Request {
                id: next_req_id("cls"),
                method: Method::Classify,
                model: gw.ipc_model(model.as_deref()),
                prompt: Some(input),
                system: None,
                target_id: None,
            })
            .is_err()
        {
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                b"{\"error\":{\"message\":\"IPC classify request failed\"}}",
            )?;
            return Ok(());
        }
        let resp_line = ipc.read_line().ok().flatten().unwrap_or_else(|| {
            "{\"ok\":false,\"error\":{\"message\":\"no reply from daemon\"}}".to_string()
        });
        let (status, status_text) = if resp_line.contains("\"ok\":false") {
            let code = extract_json_string(&resp_line, "code").unwrap_or_default();
            if code.starts_with("missing_") || code == "invalid_request" {
                (400, "Bad Request")
            } else if code.ends_with("_unsupported") || code == "feature_disabled" {
                (501, "Not Implemented")
            } else {
                (502, "Bad Gateway")
            }
        } else {
            let prompt_tok = parse_u64_field(&resp_line, "prompt_tokens").unwrap_or(0);
            gw.record_tokens(&tenant, prompt_tok, 0, 0);
            (200, "OK")
        };
        write_http_response(
            &mut stream,
            status,
            status_text,
            "application/json",
            resp_line.as_bytes(),
        )?;
        return Ok(());
    }

    // Route: POST /v1/audio/transcriptions
    if method == "POST" && path == "/v1/audio/transcriptions" {
        if content_length > MAX_BODY_BYTES {
            write_http_response(
                &mut stream,
                413,
                "Payload Too Large",
                "application/json",
                b"{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}",
            )?;
            return Ok(());
        }
        let mut body_bytes = ZeroizeBuf::new(content_length);
        reader.read_exact(&mut body_bytes)?;
        let mut audio_b64 = if body_bytes.starts_with(b"RIFF") {
            Some(encode_base64_simple(&body_bytes))
        } else {
            let body_str = String::from_utf8_lossy(&body_bytes);
            extract_json_string(&body_str, "audio_b64")
                .or_else(|| extract_json_string(&body_str, "audio"))
        };
        oktin_protocol::zeroize_bytes(&mut body_bytes);
        let mut ipc = match IpcClient::connect_at(gw.oktin_socket()) {
            Ok(c) => c,
            Err(e) => {
                if let Some(ref mut s) = audio_b64 {
                    oktin_protocol::zeroize_bytes(unsafe { s.as_bytes_mut() });
                }
                let body =
                    format!("{{\"error\":{{\"message\":\"Cannot connect to Oktin UDS: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
        };
        let mut asr_req = Request {
            id: next_req_id("asr"),
            method: Method::Transcribe,
            model: None,
            prompt: audio_b64.take(),
            system: None,
            target_id: None,
        };
        let send_res = ipc.send_request(&asr_req);
        if let Some(ref mut s) = asr_req.prompt {
            oktin_protocol::zeroize_bytes(unsafe { s.as_bytes_mut() });
        }
        if let Err(e) = send_res {
            let body = format!(
                "{{\"error\":{{\"message\":\"IPC transcribe send failed: {}\",\"type\":\"api_error\"}}}}",
                oktin_ipc::escape_json(&e.to_string())
            );
            write_http_response(
                &mut stream,
                502,
                "Bad Gateway",
                "application/json",
                body.as_bytes(),
            )?;
            return Ok(());
        }
        let resp_line = ipc.read_line().ok().flatten().unwrap_or_else(|| {
            "{\"ok\":false,\"error\":{\"message\":\"no reply from daemon\"}}".to_string()
        });
        let (status, status_text) = if resp_line.contains("\"ok\":false") {
            let code = extract_json_string(&resp_line, "code").unwrap_or_default();
            if code.starts_with("missing_") || code == "invalid_request" {
                (400, "Bad Request")
            } else if code.contains("unsupported") || code == "feature_disabled" {
                (501, "Not Implemented")
            } else {
                (502, "Bad Gateway")
            }
        } else {
            let prompt_tok = parse_u64_field(&resp_line, "prompt_tokens").unwrap_or(0);
            gw.record_tokens(&tenant, prompt_tok, 0, 0);
            (200, "OK")
        };
        write_http_response(
            &mut stream,
            status,
            status_text,
            "application/json",
            resp_line.as_bytes(),
        )?;
        return Ok(());
    }

    write_http_response(
        &mut stream,
        404,
        "Not Found",
        "application/json",
        b"{\"error\":\"endpoint not found\"}",
    )?;
    Ok(())
}

mod helpers;
mod models;

fn model_not_found(stream: &mut TcpStream) -> io::Result<()> {
    write_http_response(
        stream,
        404,
        "Not Found",
        "application/json",
        br#"{"error":{"message":"model not found","type":"invalid_request_error"}}"#,
    )
}

mod worker;
use helpers::*;

fn encode_base64_simple(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn test_try_acquire_conn_enforces_cap_and_releases_on_drop() {
        let gw = Arc::new(CommercialGateway::new("/tmp/oktin-nonexistent-test.sock"));
        let addr: SocketAddr = "127.0.0.1:0".parse().expect("valid addr");
        let server = EdgeServer::bind(addr, gw)
            .expect("bind ephemeral port")
            .with_max_connections(2);

        assert_eq!(server.active_connections(), 0);
        assert_eq!(OVERLOADED_BODY.len(), 84);

        let g1 = server.try_acquire_conn().expect("first conn");
        assert_eq!(server.active_connections(), 1);
        let g2 = server.try_acquire_conn().expect("second conn");
        assert_eq!(server.active_connections(), 2);
        assert!(server.try_acquire_conn().is_none(), "must reject at cap");

        drop(g1);
        assert_eq!(server.active_connections(), 1);
        let g3 = server.try_acquire_conn().expect("slot released after drop");
        assert_eq!(server.active_connections(), 2);
        assert!(server.try_acquire_conn().is_none(), "must reject at cap");

        drop(g2);
        drop(g3);
        assert_eq!(server.active_connections(), 0);
    }

    #[test]
    fn test_is_loopback_host() {
        for good in [
            "localhost",
            "LOCALHOST",
            "localhost:8080",
            "127.0.0.1",
            "127.0.0.1:9",
            "[::1]",
            "[::1]:8080",
            "::1",
        ] {
            assert!(is_loopback_host(good), "should accept: {good}");
        }
        for bad in [
            "",
            "evil.com",
            "evil.com:8080",
            "localhost.evil.com",
            "127.0.0.1.evil.com",
            "127.0.0.2",
            "0.0.0.0",
            "[::1]evil",
            "[::1]:",
            "[::1]:abc",
            "[::2]",
            "localhost:",
            "localhost:abc",
            "localhost:80:90",
            "foo:bar",
        ] {
            assert!(!is_loopback_host(bad), "should reject: {bad}");
        }
    }

    #[test]
    fn test_bind_rejects_non_loopback_without_api_key() {
        let gw = Arc::new(CommercialGateway::new("/tmp/oktin-nonexistent-test.sock"));
        let addr: SocketAddr = "0.0.0.0:0".parse().expect("valid addr");
        let err = EdgeServer::bind(addr, gw)
            .err()
            .expect("must refuse non-loopback without API key");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }
}
