use oktin_ipc::{extract_json_string, IpcClient, Method, Request};
use std::collections::HashMap;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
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
    buckets: Mutex<HashMap<String, TokenBucket>>,
    metering: Mutex<HashMap<String, TenantUsage>>,
    oktin_sock: PathBuf,
    allow_loopback_no_auth: bool,
}

impl CommercialGateway {
    pub fn new<P: AsRef<Path>>(oktin_sock: P) -> Self {
        Self {
            keys: HashMap::new(),
            buckets: Mutex::new(HashMap::new()),
            metering: Mutex::new(HashMap::new()),
            oktin_sock: oktin_sock.as_ref().to_path_buf(),
            allow_loopback_no_auth: false,
        }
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

pub struct EdgeServer {
    listener: TcpListener,
    gateway: Arc<CommercialGateway>,
}

impl EdgeServer {
    pub fn bind(addr: SocketAddr, gateway: Arc<CommercialGateway>) -> Result<Self, io::Error> {
        let listener = TcpListener::bind(addr)?;
        Ok(Self { listener, gateway })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, io::Error> {
        self.listener.local_addr()
    }

    pub fn serve(&self) -> Result<(), io::Error> {
        for stream in self.listener.incoming() {
            let stream = stream?;
            let gw = Arc::clone(&self.gateway);
            std::thread::spawn(move || {
                let _ = handle_http_connection(stream, gw);
            });
        }
        Ok(())
    }
}

fn handle_http_connection(
    mut stream: TcpStream,
    gw: Arc<CommercialGateway>,
) -> Result<(), io::Error> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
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

    let mut header_line = String::new();
    loop {
        header_line.clear();
        if reader.read_line(&mut header_line)? == 0 {
            break;
        }
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(val) = trimmed.strip_prefix("Authorization:") {
            auth_header = Some(val.trim().to_string());
        } else if let Some(val) = trimmed.strip_prefix("authorization:") {
            auth_header = Some(val.trim().to_string());
        } else if let Some(val) = trimmed.strip_prefix("Content-Length:") {
            content_length = val.trim().parse().unwrap_or(0);
        } else if let Some(val) = trimmed.strip_prefix("content-length:") {
            content_length = val.trim().parse().unwrap_or(0);
        }
    }

    // Health check (/health, /healthz, /ping)
    if method == "GET" && (path == "/health" || path == "/healthz" || path == "/ping") {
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

    // Authenticate client (or allow unauthenticated / empty-Bearer loopback when explicitly enabled)
    let is_loopback = stream
        .peer_addr()
        .map(|a| a.ip().is_loopback())
        .unwrap_or(false);
    let is_empty_auth = match auth_header.as_deref().map(str::trim) {
        None | Some("") | Some("Bearer") => true,
        Some(v) => v
            .strip_prefix("Bearer ")
            .map(|t| t.trim().is_empty())
            .unwrap_or(false),
    };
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
                let body = format!("{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"code\":\"unauthorized\"}}}}");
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
        let mut body_bytes = vec![0u8; content_length];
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
        const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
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
        let mut body_bytes = vec![0u8; content_length];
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
        const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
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
        let mut body_bytes = vec![0u8; content_length];
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);
        let model = extract_json_string(&body_str, "model");
        let is_stream =
            body_str.contains("\"stream\":true") || body_str.contains("\"stream\": true");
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
        let req_id = format!("msg_{}", now_nanos());
        let samp_parts = build_sampling_config(&body_str, false);
        if !samp_parts.is_empty() {
            if let Err(e) = ipc.send_request(&Request {
                id: format!("{req_id}-cfg"),
                method: Method::SessionConfig,
                model: model.clone(),
                prompt: Some(samp_parts.join(";")),
                target_id: None,
            }) {
                let body = format!("{{\"error\":{{\"message\":\"IPC config failed: {e}\"}}}}");
                write_http_response(
                    &mut stream,
                    502,
                    "Bad Gateway",
                    "application/json",
                    body.as_bytes(),
                )?;
                return Ok(());
            }
            let _ = ipc.read_line();
        }
        if let Err(e) = ipc.send_request(&Request {
            id: req_id.clone(),
            method: Method::InferStream,
            model: model.clone(),
            prompt: Some(full_prompt),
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
        let model_esc = oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME));
        if is_stream {
            let sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            stream.write_all(sse_hdr.as_bytes())?;
            let start_ev = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{req_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_esc}\",\"content\":[],\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\nevent: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
            );
            stream.write_all(start_ev.as_bytes())?;
            let _ = stream.flush();
            let stream_done = spawn_sse_cancel_watcher(&stream, gw.oktin_socket(), &req_id);
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;
            while let Ok(Some(line)) = ipc.read_line() {
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        let text = extract_json_string(&line, "text").unwrap_or_default();
                        let ev = format!(
                            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
                            oktin_ipc::escape_json(&text)
                        );
                        if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                            send_ipc_cancel(gw.oktin_socket(), &req_id);
                            break;
                        }
                    }
                    Some("done") => {
                        prompt_tok = parse_u64_field(&line, "prompt_tokens").unwrap_or(0);
                        cached_tok = parse_u64_field(&line, "cached_tokens").unwrap_or(0);
                        output_tok = parse_u64_field(&line, "output_tokens").unwrap_or(0);
                        let end_ev = format!(
                            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":{output_tok}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
                        );
                        let _ = stream.write_all(end_ev.as_bytes());
                        let _ = stream.flush();
                        break;
                    }
                    Some("cancelled") => {
                        let _ = stream.write_all(
                            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                        );
                        let _ = stream.flush();
                        break;
                    }
                    _ => break,
                }
            }
            stream_done.store(true, Ordering::Release);
            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            return Ok(());
        } else {
            let mut full_text = String::new();
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;
            while let Ok(Some(line)) = ipc.read_line() {
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        if let Some(t) = extract_json_string(&line, "text") {
                            full_text.push_str(&t);
                        }
                    }
                    Some("done") => {
                        prompt_tok = parse_u64_field(&line, "prompt_tokens").unwrap_or(0);
                        cached_tok = parse_u64_field(&line, "cached_tokens").unwrap_or(0);
                        output_tok = parse_u64_field(&line, "output_tokens").unwrap_or(0);
                        break;
                    }
                    _ => break,
                }
            }
            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            let resp_json = format!(
                "{{\"id\":\"{req_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model_esc}\",\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"stop_reason\":\"end_turn\",\"usage\":{{\"input_tokens\":{prompt_tok},\"output_tokens\":{output_tok}}}}}",
                oktin_ipc::escape_json(&full_text)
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

    // Route: GET /v1/models
    if method == "GET" && path == "/v1/models" {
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
        let _ = ipc.send_request(&Request {
            id: "edge-models".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            target_id: None,
        });

        let mut models_json = "[]".to_string();
        if let Ok(Some(line)) = ipc.read_line() {
            if let Some(idx) = line.find("\"models\":[") {
                if let Some(end) = line.rfind(']') {
                    models_json = line[idx + 9..=end].to_string();
                }
            }
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let body = format!("{{\"object\":\"list\",\"data\":{models_json},\"created\":{now}}}");
        write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        return Ok(());
    }

    // Route: GET /v1/metering
    if method == "GET" && path == "/v1/metering" {
        let usage = gw
            .get_tenant_metering(&tenant.tenant_id)
            .unwrap_or_default();
        let body = format!(
            "{{\"tenant_id\":\"{}\",\"total_requests\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"output_tokens\":{},\"billed_usd\":{:.6}}}",
            tenant.tenant_id,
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
        const MAX_BODY_BYTES: usize = 16 * 1024 * 1024; // 16 MiB DoS cap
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
        let mut body_bytes = vec![0u8; content_length];
        reader.read_exact(&mut body_bytes)?;
        let body_str = String::from_utf8_lossy(&body_bytes);

        let model = extract_json_string(&body_str, "model");
        let is_stream =
            body_str.contains("\"stream\":true") || body_str.contains("\"stream\": true");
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

        let req_id = format!("chatcmpl-{}", now_nanos());
        // Forward sampling parameters (temperature, top_p, top_k, repeat_penalty, seed, max_tokens) if present
        let samp_parts = build_sampling_config(&body_str, true);
        if !samp_parts.is_empty() {
            let _ = ipc.send_request(&Request {
                id: format!("{req_id}-cfg"),
                method: Method::SessionConfig,
                model: model.clone(),
                prompt: Some(samp_parts.join(";")),
                target_id: None,
            });
            let _ = ipc.read_line();
        }
        let ipc_req = Request {
            id: req_id.clone(),
            method: Method::InferStream,
            model: model.clone(),
            prompt: Some(prompt),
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

        if is_stream {
            // Write SSE headers
            let sse_header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            stream.write_all(sse_header.as_bytes())?;
            stream.flush()?;

            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let model_escaped =
                oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME));
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;

            // Background disconnect watcher so mid-prefill client aborts send InferCancel
            // immediately instead of waiting until the first token write fails.
            let stream_done = spawn_sse_cancel_watcher(&stream, gw.oktin_socket(), &req_id);

            while let Ok(Some(line)) = ipc.read_line() {
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        let text = extract_json_string(&line, "text").unwrap_or_default();
                        let sse_chunk = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                            req_id,
                            created,
                            model_escaped,
                            oktin_ipc::escape_json(&text)
                        );
                        if stream.write_all(sse_chunk.as_bytes()).is_err()
                            || stream.flush().is_err()
                        {
                            // Client disconnected early; cancel the active generation immediately
                            // so the daemon releases its lock for the next request.
                            send_ipc_cancel(gw.oktin_socket(), &req_id);
                            break;
                        }
                    }
                    Some("done") => {
                        prompt_tok = parse_u64_field(&line, "prompt_tokens").unwrap_or(0);
                        cached_tok = parse_u64_field(&line, "cached_tokens").unwrap_or(0);
                        output_tok = parse_u64_field(&line, "output_tokens").unwrap_or(0);
                        let stop_chunk = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                            req_id,
                            created,
                            model_escaped,
                            prompt_tok,
                            output_tok,
                            prompt_tok + output_tok
                        );
                        let _ = stream.write_all(stop_chunk.as_bytes());
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                        break;
                    }
                    Some("cancelled") => {
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                        break;
                    }
                    _ => break,
                }
            }

            stream_done.store(true, Ordering::Release);
            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            return Ok(());
        } else {
            // Buffered single JSON response
            let mut full_text = String::new();
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut output_tok = 0u64;

            while let Ok(Some(line)) = ipc.read_line() {
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        if let Some(text) = extract_json_string(&line, "text") {
                            full_text.push_str(&text);
                        }
                    }
                    Some("done") => {
                        prompt_tok = parse_u64_field(&line, "prompt_tokens").unwrap_or(0);
                        cached_tok = parse_u64_field(&line, "cached_tokens").unwrap_or(0);
                        output_tok = parse_u64_field(&line, "output_tokens").unwrap_or(0);
                        break;
                    }
                    _ => break,
                }
            }

            gw.record_tokens(&tenant, prompt_tok, cached_tok, output_tok);
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let resp_json = format!(
                "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"cached_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                req_id,
                now,
                oktin_ipc::escape_json(model.as_deref().unwrap_or(DEFAULT_MODEL_NAME)),
                oktin_ipc::escape_json(&full_text),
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

    write_http_response(
        &mut stream,
        404,
        "Not Found",
        "application/json",
        b"{\"error\":\"endpoint not found\"}",
    )?;
    Ok(())
}

fn build_sampling_config(body_str: &str, check_json_mode: bool) -> Vec<String> {
    let mut samp_parts: Vec<String> = Vec::new();
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "repeat_penalty",
        "seed",
        "max_tokens",
    ] {
        if let Some(v) = parse_num_field(body_str, key) {
            samp_parts.push(format!("{key}={v}"));
        }
    }
    if check_json_mode && wants_json_response_format(body_str) {
        samp_parts.push("json_mode=1".to_string());
    }
    samp_parts
}

fn send_ipc_cancel(sock_path: &Path, req_id: &str) {
    if let Ok(mut cancel_ipc) = IpcClient::connect_at(sock_path) {
        let _ = cancel_ipc.send_request(&Request {
            id: format!("{req_id}-cancel"),
            method: Method::InferCancel,
            model: None,
            prompt: None,
            target_id: Some(req_id.to_string()),
        });
    }
}

fn spawn_sse_cancel_watcher(stream: &TcpStream, sock_path: &Path, req_id: &str) -> Arc<AtomicBool> {
    let stream_done = Arc::new(AtomicBool::new(false));
    if let Ok(watch_stream) = stream.try_clone() {
        let _ = watch_stream.set_read_timeout(Some(Duration::from_millis(10)));
        let done_flag = Arc::clone(&stream_done);
        let sock_path = sock_path.to_path_buf();
        let watch_req_id = req_id.to_string();
        std::thread::spawn(move || {
            let mut buf = [0u8; 1];
            while !done_flag.load(Ordering::Acquire) {
                match watch_stream.peek(&mut buf) {
                    Ok(0) => {
                        if !done_flag.load(Ordering::Acquire) {
                            send_ipc_cancel(&sock_path, &watch_req_id);
                        }
                        break;
                    }
                    Ok(_) => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(ref e)
                        if e.kind() == io::ErrorKind::WouldBlock
                            || e.kind() == io::ErrorKind::TimedOut
                            || e.kind() == io::ErrorKind::Interrupted =>
                    {
                        continue;
                    }
                    Err(_) => {
                        if !done_flag.load(Ordering::Acquire) {
                            send_ipc_cancel(&sock_path, &watch_req_id);
                        }
                        break;
                    }
                }
            }
        });
    }
    stream_done
}

fn format_prometheus_metrics(gw: &CommercialGateway) -> String {
    let mut total_reqs = 0u64;
    let mut prompt_tok = 0u64;
    let mut cached_tok = 0u64;
    let mut output_tok = 0u64;
    let mut billed = 0.0f64;
    if let Ok(map) = gw.metering.lock() {
        for u in map.values() {
            total_reqs += u.total_requests;
            prompt_tok += u.prompt_tokens;
            cached_tok += u.cached_tokens;
            output_tok += u.output_tokens;
            billed += u.billed_usd;
        }
    }
    let kv_hit_ratio = if prompt_tok > 0 {
        (cached_tok as f64) / (prompt_tok as f64)
    } else {
        0.0
    };
    format!(
        "# HELP oktin_requests_total Total completed inference requests.\n\
         # TYPE oktin_requests_total counter\n\
         oktin_requests_total {total_reqs}\n\
         # HELP oktin_prompt_tokens_total Total prompt tokens processed.\n\
         # TYPE oktin_prompt_tokens_total counter\n\
         oktin_prompt_tokens_total {prompt_tok}\n\
         # HELP oktin_cached_tokens_total Total KV-prefix cached tokens reused.\n\
         # TYPE oktin_cached_tokens_total counter\n\
         oktin_cached_tokens_total {cached_tok}\n\
         # HELP oktin_kv_cache_hit_ratio Ratio of prompt tokens served from KV prefix cache.\n\
         # TYPE oktin_kv_cache_hit_ratio gauge\n\
         oktin_kv_cache_hit_ratio {kv_hit_ratio:.4}\n\
         # HELP oktin_output_tokens_total Total output tokens generated.\n\
         # TYPE oktin_output_tokens_total counter\n\
         oktin_output_tokens_total {output_tok}\n\
         # HELP oktin_billed_usd_total Total metered cost in USD.\n\
         # TYPE oktin_billed_usd_total counter\n\
         oktin_billed_usd_total {billed:.6}\n"
    )
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    status_text: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), io::Error> {
    let header = format!(
        "HTTP/1.1 {status} {status_text}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn extract_prompt_from_messages(json: &str) -> String {
    if let Some(p) = extract_json_string(json, "prompt") {
        return p;
    }
    // Reverse scan for last user message (handles both compact and spaced JSON, plus multipart text arrays)
    let user_pos = json
        .rfind("\"role\":\"user\"")
        .or_else(|| json.rfind("\"role\": \"user\""));
    if let Some(pos) = user_pos {
        let slice = &json[pos..];
        if let Some(content) = extract_json_string(slice, "content") {
            return content;
        }
        if let Some(text) = extract_json_string(slice, "text") {
            return text;
        }
    }
    // Fallback: last text or content field anywhere in the payload
    extract_json_string(json, "content")
        .or_else(|| extract_json_string(json, "text"))
        .unwrap_or_default()
}

fn wants_json_response_format(json: &str) -> bool {
    let key = "\"response_format\"";
    let mut search = json;
    while let Some(pos) = search.find(key) {
        let after_key = &search[pos + key.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let obj_start = after_colon.trim_start();
            if obj_start.starts_with('{') {
                // Walk balanced braces while skipping string literals.
                let mut depth = 0usize;
                let mut in_str = false;
                let mut esc = false;
                for (idx, ch) in obj_start.char_indices() {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if ch == '\\' {
                            esc = true;
                        } else if ch == '"' {
                            in_str = false;
                        }
                        continue;
                    }
                    match ch {
                        '"' => in_str = true,
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                let rf_obj = &obj_start[..=idx];
                                return matches!(
                                    extract_json_string(rf_obj, "type").as_deref(),
                                    Some("json_object") | Some("json_schema")
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        search = after_key;
    }
    false
}

fn parse_u64_field(json: &str, key: &str) -> Option<u64> {
    let pattern = format!("\"{key}\":");
    let pos = json.find(&pattern)?;
    let rest = &json[pos + pattern.len()..];
    let num_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num_str.parse().ok()
}

fn parse_num_field(json: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{key}\":");
    let pos = json.find(&pattern)?;
    let rest = json[pos + pattern.len()..].trim_start();
    let num_str: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    if num_str.is_empty() {
        None
    } else {
        Some(num_str)
    }
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use oktin_ipc::default_socket_path;

    #[test]
    fn test_wants_json_response_format_ignores_prompt_text() {
        let prose_prompt = r#"{"messages":[{"role":"user","content":"compare \"json_object\" vs \"json_schema\""}]}"#;
        assert!(!wants_json_response_format(prose_prompt));

        let text_mode =
            r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}}"#;
        assert!(!wants_json_response_format(text_mode));

        let json_obj = r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#;
        assert!(wants_json_response_format(json_obj));

        let json_schema = r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"out"}}}"#;
        assert!(wants_json_response_format(json_schema));
    }

    #[test]
    fn test_auth_and_metering_calculation() {
        let mut gw = CommercialGateway::new(default_socket_path());
        gw.register_key(
            "sk-secret-123",
            TenantProfile {
                tenant_id: "acme-corp".to_string(),
                rps_limit: 10.0,
                price_per_1m_tokens: 2.0, // $2.00 per 1M tokens
            },
        );

        // Good auth
        let tenant = gw
            .authenticate(Some("Bearer sk-secret-123"))
            .expect("auth ok");
        assert_eq!(tenant.tenant_id, "acme-corp");

        // Bad auth
        let err = gw.authenticate(Some("Bearer wrong-key")).unwrap_err();
        assert!(matches!(err, EdgeError::Unauthorized(_)));

        // Record tokens: 1000 prompt (500 cached) + 500 output = 1000 chargeable tokens
        let usage = gw.record_tokens(&tenant, 1000, 500, 500);
        assert_eq!(usage.total_requests, 1);
        assert_eq!(usage.prompt_tokens, 1000);
        assert_eq!(usage.cached_tokens, 500);
        assert_eq!(usage.output_tokens, 500);
        assert!((usage.billed_usd - 0.002).abs() < 1e-6);
    }

    #[test]
    fn test_rate_limiter() {
        let gw = CommercialGateway::new(default_socket_path());
        // 2 RPS limit
        assert!(gw.check_rate_limit("t1", 2.0));
        assert!(gw.check_rate_limit("t1", 2.0));
        // 3rd rapid request should be rejected
        assert!(!gw.check_rate_limit("t1", 2.0));
    }
}
