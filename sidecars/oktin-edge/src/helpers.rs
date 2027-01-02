use super::*;

pub(crate) fn build_sampling_config(body_str: &str, check_json_mode: bool) -> Vec<String> {
    let mut samp_parts: Vec<String> = Vec::with_capacity(7);
    let defaults = [
        ("temperature", "0.0"),
        ("top_p", "1.0"),
        ("top_k", "0"),
        ("repeat_penalty", "1.12"),
        ("seed", "0"),
    ];
    for (key, default_val) in defaults {
        if let Some(v) = parse_num_field(body_str, key) {
            samp_parts.push(format!("{key}={v}"));
        } else {
            samp_parts.push(format!("{key}={default_val}"));
        }
    }
    if let Some(max_tokens) = parse_num_field(body_str, "max_tokens") {
        samp_parts.push(format!("max_tokens={max_tokens}"));
    }
    if parse_top_level_bool(body_str, "loop_guard") == Some(true) {
        samp_parts.push("loop_guard=1".to_string());
    }
    let json_flag = if check_json_mode && wants_json_response_format(body_str) {
        "1"
    } else {
        "0"
    };
    samp_parts.push(format!("json_mode={json_flag}"));
    samp_parts
}

pub(crate) fn send_ipc_cancel(sock_path: &Path, req_id: &str) {
    if let Ok(mut cancel_ipc) = IpcClient::connect_at(sock_path) {
        let _ = cancel_ipc.send_request(&Request {
            id: format!("{req_id}-cancel"),
            method: Method::InferCancel,
            model: None,
            prompt: None,
            system: None,
            target_id: Some(req_id.to_string()),
        });
    }
}

pub(crate) struct SseCancelWatcher {
    done: Arc<AtomicBool>,
    disconnected: Arc<AtomicBool>,
}

impl SseCancelWatcher {
    pub(crate) fn finish(&self) {
        self.done.store(true, Ordering::Release);
    }

    pub(crate) fn cancel_if_disconnected(&self, sock_path: &Path, req_id: &str) {
        if self.disconnected.load(Ordering::Acquire) {
            // A cancellation sent before the daemon registered the request may
            // have missed it. Admission confirms that registration occurred.
            send_ipc_cancel(sock_path, req_id);
        }
    }
}

pub(crate) fn spawn_sse_cancel_watcher(
    stream: &TcpStream,
    sock_path: &Path,
    req_id: &str,
) -> SseCancelWatcher {
    let stream_done = Arc::new(AtomicBool::new(false));
    let disconnected = Arc::new(AtomicBool::new(false));
    if let Ok(watch_stream) = stream.try_clone() {
        let _ = watch_stream.set_read_timeout(Some(Duration::from_millis(10)));
        let done_flag = Arc::clone(&stream_done);
        let disconnected_flag = Arc::clone(&disconnected);
        let sock_path = sock_path.to_path_buf();
        let watch_req_id = req_id.to_string();
        std::thread::spawn(move || {
            let mut buf = [0u8; 1];
            while !done_flag.load(Ordering::Acquire) {
                match watch_stream.peek(&mut buf) {
                    Ok(0) => {
                        if !done_flag.load(Ordering::Acquire) {
                            disconnected_flag.store(true, Ordering::Release);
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
                            disconnected_flag.store(true, Ordering::Release);
                            send_ipc_cancel(&sock_path, &watch_req_id);
                        }
                        break;
                    }
                }
            }
        });
    }
    SseCancelWatcher {
        done: stream_done,
        disconnected,
    }
}

pub(crate) struct InferenceFailure {
    pub(crate) code: Option<String>,
    pub(crate) message: String,
}

impl InferenceFailure {
    pub(crate) fn new(message: String) -> Self {
        Self {
            code: None,
            message,
        }
    }

    fn from_frame(line: &str) -> Option<Self> {
        let failed = oktin_ipc::extract_json_bool(line, "ok") == Some(false)
            || extract_json_string(line, "event").as_deref() == Some("error");
        failed.then(|| Self {
            code: extract_json_string(line, "code"),
            message: extract_json_string(line, "message")
                .unwrap_or_else(|| "daemon inference error".to_string()),
        })
    }
}

pub(crate) fn configure_inference(
    ipc: &mut IpcClient,
    req_id: &str,
    model: Option<String>,
    sampling: Vec<String>,
) -> Result<(), InferenceFailure> {
    let config_id = format!("{req_id}-cfg");
    ipc.send_request(&Request {
        id: config_id.clone(),
        method: Method::SessionConfig,
        model,
        prompt: Some(sampling.join(";")),
        system: None,
        target_id: Some(req_id.to_string()),
    })
    .map_err(|e| InferenceFailure::new(format!("IPC config failed: {e}")))?;
    let line = read_inference_frame(ipc)?
        .ok_or_else(|| InferenceFailure::new("no daemon response to session config".to_string()))?;
    if extract_json_string(&line, "id").as_deref() != Some(&config_id)
        || oktin_ipc::extract_json_bool(&line, "ok") != Some(true)
    {
        return Err(InferenceFailure::new(
            "invalid daemon session config response".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn begin_inference(
    ipc: &mut IpcClient,
    stream: &mut TcpStream,
    sock_path: &Path,
    req_id: &str,
    streaming: bool,
) -> io::Result<Option<(Option<String>, Option<SseCancelWatcher>)>> {
    let watcher = streaming.then(|| spawn_sse_cancel_watcher(stream, sock_path, req_id));
    match await_inference_admission(ipc) {
        Ok(first) => {
            if let Some(watcher) = &watcher {
                watcher.cancel_if_disconnected(sock_path, req_id);
            }
            Ok(Some((first, watcher)))
        }
        Err(failure) => {
            if let Some(watcher) = &watcher {
                watcher.finish();
            }
            write_inference_failure(stream, &failure)?;
            Ok(None)
        }
    }
}

fn read_inference_frame(ipc: &mut IpcClient) -> Result<Option<String>, InferenceFailure> {
    let line = ipc
        .read_line()
        .map_err(|e| InferenceFailure::new(format!("IPC read failed: {e}")))?;
    if let Some(failure) = line.as_deref().and_then(InferenceFailure::from_frame) {
        return Err(failure);
    }
    Ok(line)
}

/// A batched daemon signals successful submission with `admitted`. Older
/// daemons start with a delta or done frame, which must be processed normally.
pub(crate) fn await_inference_admission(
    ipc: &mut IpcClient,
) -> Result<Option<String>, InferenceFailure> {
    loop {
        let line = read_inference_frame(ipc)?.ok_or_else(|| {
            InferenceFailure::new("daemon stream ended before admission".to_string())
        })?;
        match extract_json_string(&line, "event").as_deref() {
            Some("progress") => {
                if extract_json_string(&line, "stage").as_deref() == Some("admitted") {
                    return Ok(None);
                }
            }
            Some("delta" | "done" | "cancelled") => return Ok(Some(line)),
            _ => {
                return Err(InferenceFailure::new(
                    "unexpected daemon inference frame".to_string(),
                ));
            }
        }
    }
}

pub(crate) fn next_inference_frame(
    ipc: &mut IpcClient,
    first: &mut Option<String>,
) -> Result<Option<String>, InferenceFailure> {
    loop {
        let line = if first.is_some() {
            first.take()
        } else {
            read_inference_frame(ipc)?
        };
        if line
            .as_deref()
            .and_then(|line| extract_json_string(line, "event"))
            .as_deref()
            != Some("progress")
        {
            return Ok(line);
        }
    }
}

pub(crate) fn write_inference_failure(
    stream: &mut TcpStream,
    failure: &InferenceFailure,
) -> io::Result<()> {
    let (status, reason, error_type) = match failure.code.as_deref() {
        Some(
            "context_length_exceeded"
            | "duplicate_request"
            | "unsupported_modality"
            | "invalid_token",
        ) => (400, "Bad Request", "invalid_request_error"),
        Some("busy") => (503, "Service Unavailable", "server_error"),
        _ => (502, "Bad Gateway", "api_error"),
    };
    let code = failure.code.as_deref().unwrap_or("inference_error");
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{error_type}\",\"code\":\"{}\"}}}}",
        oktin_ipc::escape_json(&failure.message),
        oktin_ipc::escape_json(code)
    );
    write_http_response(stream, status, reason, "application/json", body.as_bytes())
}

pub(crate) fn format_prometheus_metrics(gw: &CommercialGateway) -> String {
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

pub(crate) fn write_http_response(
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

pub(crate) fn extract_prompt_from_messages(json: &str) -> String {
    if let Some(p) = extract_json_string(json, "prompt") {
        return p;
    }
    // Parse top-level `"messages": [...]` to preserve multi-turn history and system instructions
    // without matching `"messages"` inside string literals.
    // Single user-only turn returns raw content so `dispatch.rs` applies the model's native template.
    let mut turns: Vec<(String, String)> = Vec::new();
    let msg_arr = {
        let mut found = None;
        let mut depth = 0usize;
        let mut in_str = false;
        let mut esc = false;
        let mut str_start: Option<usize> = None;
        for (i, ch) in json.char_indices() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                    if depth == 1
                        && let Some(start) = str_start.take()
                        && &json[start..i] == "messages"
                    {
                        let after_key = json[i + 1..].trim_start();
                        if let Some(after_colon) = after_key.strip_prefix(':') {
                            let arr = after_colon.trim_start();
                            if arr.starts_with('[') {
                                found = Some(arr);
                                break;
                            }
                        }
                    }
                }
                continue;
            }
            match ch {
                '"' => {
                    in_str = true;
                    if depth == 1 {
                        str_start = Some(i + 1);
                    }
                }
                '{' | '[' => depth += 1,
                '}' | ']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        found
    };
    if let Some(arr) = msg_arr {
        {
            {
                let mut depth = 0usize;
                let mut in_str = false;
                let mut esc = false;
                let mut obj_start: Option<usize> = None;
                for (i, ch) in arr.char_indices() {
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
                        '{' => {
                            if depth == 1 {
                                obj_start = Some(i);
                            }
                            depth += 1;
                        }
                        '}' => {
                            depth = depth.saturating_sub(1);
                            if depth == 1
                                && let Some(start) = obj_start.take()
                            {
                                let obj = &arr[start..=i];
                                let role = extract_json_string(obj, "role")
                                    .unwrap_or_else(|| "user".to_string());
                                let mut content = extract_json_string(obj, "content")
                                    .or_else(|| extract_json_string(obj, "text"))
                                    .unwrap_or_default();
                                if let Some(img_url) = extract_json_string(obj, "url")
                                    && img_url.starts_with("data:image/")
                                {
                                    if !content.is_empty() {
                                        content.push('\n');
                                    }
                                    content.push_str("[image:");
                                    content.push_str(&img_url);
                                    content.push(']');
                                }
                                if !content.is_empty() {
                                    turns.push((role, content));
                                }
                            }
                        }
                        '[' => depth += 1,
                        ']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if turns.len() == 1 && turns[0].0.eq_ignore_ascii_case("user") {
        return turns.remove(0).1;
    }
    if !turns.is_empty() {
        let mut out = String::new();
        for (role, content) in turns {
            out.push_str("<|im_start|>");
            out.push_str(&role);
            out.push('\n');
            out.push_str(&content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        return out;
    }
    // Fallback: last text or content field anywhere in the payload
    extract_json_string(json, "content")
        .or_else(|| extract_json_string(json, "text"))
        .unwrap_or_default()
}

pub(crate) fn wants_json_response_format(json: &str) -> bool {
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
                                    Some("json_object" | "json_schema")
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

pub(crate) struct ZeroizeBuf(pub(crate) Vec<u8>);

impl ZeroizeBuf {
    pub(crate) fn new(len: usize) -> Self {
        Self(vec![0u8; len])
    }
}

impl std::ops::Deref for ZeroizeBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::DerefMut for ZeroizeBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Drop for ZeroizeBuf {
    fn drop(&mut self) {
        oktin_protocol::zeroize_bytes(&mut self.0);
    }
}

pub(super) fn find_top_level_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    top_level_field(json, key).map(|(_, value)| value)
}

// Restrict selection to the outer object, then reuse the IPC string decoder
// for escaped slashes, Unicode escapes and surrogate pairs.
pub(super) fn top_level_string(json: &str, key: &str) -> Option<String> {
    let (field, value) = top_level_field(json, key)?;
    value.strip_prefix('"')?;
    extract_json_string(field, key)
}

// Yield opening quotes and unquoted delimiters with their original byte offsets.
fn json_structure(json: &str) -> impl Iterator<Item = (usize, u8)> + '_ {
    let mut quoted = false;
    let mut escaped = false;
    json.bytes().enumerate().filter(move |&(_, b)| {
        if quoted {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quoted = false;
            }
            return false;
        }
        quoted = b == b'"';
        matches!(b, b'"' | b'{' | b'}' | b'[' | b']')
    })
}

fn top_level_field<'a>(json: &'a str, key: &str) -> Option<(&'a str, &'a str)> {
    let target = format!("\"{key}\"");
    let mut depth = 0usize;
    for (i, b) in json_structure(json) {
        match b {
            b'"' if depth == 1 => {
                let field = &json[i..];
                if let Some(after) = field.strip_prefix(&target)
                    && let Some(value) = after.trim_start().strip_prefix(':')
                {
                    return Some((field, value.trim_start()));
                }
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    None
}

fn is_json_bool_prefix(rest: &str, keyword: &str) -> bool {
    rest.strip_prefix(keyword).is_some_and(|after| {
        after
            .as_bytes()
            .first()
            .is_none_or(|b| matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'))
    })
}

pub(super) fn slice_balanced_object(s: &str) -> Option<&str> {
    if !s.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    for (idx, b) in json_structure(s) {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[..=idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_json_string_prefix(rest: &str) -> Option<String> {
    let mut chars = rest.strip_prefix('"')?.chars();
    let mut out = String::new();
    let mut esc = false;
    for ch in chars.by_ref() {
        if esc {
            match ch {
                '"' | '\\' | '/' => out.push(ch),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                _ => out.push(ch),
            }
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

// Preserve raw JSON strings for conservative byte-exact matching; do not retain
// copies of potentially sensitive tool arguments or results.
fn string_token(value: &str) -> Option<&str> {
    if !value.starts_with('"') {
        return None;
    }
    let mut escaped = false;
    for (i, b) in value.bytes().enumerate().skip(1) {
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            return Some(&value[..=i]);
        }
    }
    None
}

fn string_field<'a>(object: &'a str, key: &str) -> Option<&'a str> {
    string_token(find_top_level_key(object, key)?)
}

// Keep only the bounded tail, but still validate every top-level entry.
fn object_array_tail(value: &str, limit: usize) -> Option<Vec<&str>> {
    let mut rest = value.strip_prefix('[')?;
    let mut out = Vec::new();
    let mut first = true;
    loop {
        rest = rest.trim_start();
        if rest.starts_with(']') {
            return Some(out);
        }
        if !first {
            rest = rest.strip_prefix(',')?.trim_start();
        }
        let object = slice_balanced_object(rest)?;
        if out.len() == limit {
            out.remove(0);
        }
        out.push(object);
        rest = &rest[object.len()..];
        first = false;
    }
}

#[derive(PartialEq, Eq)]
struct ToolRound<'a> {
    name: &'a str,
    arguments: &'a str,
    result: &'a str,
}

type ToolCall<'a> = (&'a str, &'a str, &'a str);

fn single_typed_object<'a>(raw: &'a str, kind: &str) -> Option<&'a str> {
    let objects = object_array_tail(raw, 2)?;
    let [object] = objects.as_slice() else {
        return None;
    };
    (string_field(object, "type")? == kind).then_some(*object)
}

fn openai_tool_call(raw: &str) -> Option<ToolCall<'_>> {
    let call = single_typed_object(raw, "\"function\"")?;
    let function = slice_balanced_object(find_top_level_key(call, "function")?)?;
    Some((
        string_field(call, "id")?,
        string_field(function, "name")?,
        string_field(function, "arguments")?,
    ))
}

fn anthropic_tool_call(message: &str) -> Option<ToolCall<'_>> {
    let block = single_typed_object(find_top_level_key(message, "content")?, "\"tool_use\"")?;
    let input = slice_balanced_object(find_top_level_key(block, "input")?)?;
    Some((
        string_field(block, "id")?,
        string_field(block, "name")?,
        input,
    ))
}

fn assistant_tool_call(message: &str) -> Option<ToolCall<'_>> {
    match find_top_level_key(message, "tool_calls") {
        Some(raw) => openai_tool_call(raw),
        None => anthropic_tool_call(message),
    }
}

fn anthropic_tool_result(message: &str) -> Option<(&str, &str)> {
    let block = single_typed_object(find_top_level_key(message, "content")?, "\"tool_result\"")?;
    Some((
        string_field(block, "tool_use_id")?,
        string_field(block, "content")?,
    ))
}

fn tool_result<'a>(message: &'a str, role: &str) -> Option<(&'a str, &'a str)> {
    match role {
        "\"tool\"" => Some((
            string_field(message, "tool_call_id")?,
            string_field(message, "content")?,
        )),
        "\"user\"" => anthropic_tool_result(message),
        _ => None,
    }
}

fn repeated_tool_rounds(rounds: &[ToolRound<'_>]) -> bool {
    let n = rounds.len();
    (n >= 3 && rounds[n - 3..].windows(2).all(|w| w[0] == w[1]))
        || (n >= 6 && (n - 4..n).all(|i| rounds[i] == rounds[i - 2]))
}

pub(crate) fn tool_history_loop(json: &str) -> bool {
    let Some(messages) =
        find_top_level_key(json, "messages").and_then(|v| object_array_tail(v, 12))
    else {
        return false;
    };
    let mut rounds = Vec::new();
    let mut pending = None;
    for message in messages {
        let role = string_field(message, "role").unwrap_or("");
        if role == "\"assistant\"" {
            if pending.is_some() {
                rounds.clear();
            }
            pending = assistant_tool_call(message);
            if pending.is_none() {
                rounds.clear();
            }
        } else if let Some((id, result)) = tool_result(message, role) {
            if let Some((expected, name, arguments)) =
                pending.take().filter(|(expected, _, _)| *expected == id)
            {
                let _ = expected;
                rounds.push(ToolRound {
                    name,
                    arguments,
                    result,
                });
            } else {
                rounds.clear();
                pending = None;
            }
        } else {
            rounds.clear();
            pending = None;
        }
    }
    pending.is_none() && repeated_tool_rounds(&rounds)
}

pub(crate) fn reject_tool_loop(stream: &mut TcpStream, body: &str) -> io::Result<bool> {
    if parse_top_level_bool(body, "loop_guard") != Some(true) || !tool_history_loop(body) {
        return Ok(false);
    }
    let error = b"{\"error\":{\"message\":\"Repeated tool calls and results detected; change the request or conversation before retrying.\",\"type\":\"loop_guard\",\"code\":\"loop_guard\"}}";
    write_http_response(stream, 409, "Conflict", "application/json", error)?;
    Ok(true)
}

pub(crate) fn loop_guard_stopped(frame: &str) -> bool {
    top_level_string(frame, "stop_reason").as_deref() == Some("loop_guard")
}

pub(crate) fn wants_stream_usage(json: &str) -> bool {
    let Some(rest) = find_top_level_key(json, "stream_options") else {
        return false;
    };
    let Some(obj) = slice_balanced_object(rest) else {
        return false;
    };
    find_top_level_key(obj, "include_usage").is_some_and(|v| is_json_bool_prefix(v, "true"))
}

pub(crate) fn wants_return_progress(json: &str) -> bool {
    find_top_level_key(json, "return_progress").is_some_and(|v| is_json_bool_prefix(v, "true"))
}

pub(crate) fn parse_tool_choice_directive(json: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(rest) = find_top_level_key(json, "tool_choice") {
        if let Some(choice) = parse_json_string_prefix(rest) {
            match choice.as_str() {
                "none" => parts.push("Do not call any tools; respond directly.".to_string()),
                "required" => parts.push("You must call at least one tool.".to_string()),
                "auto" => {}
                _ => {}
            }
        } else if let Some(obj) = slice_balanced_object(rest)
            && find_top_level_key(obj, "type")
                .and_then(parse_json_string_prefix)
                .as_deref()
                == Some("function")
            && let Some(fn_rest) = find_top_level_key(obj, "function")
            && let Some(fn_obj) = slice_balanced_object(fn_rest)
            && let Some(name) =
                find_top_level_key(fn_obj, "name").and_then(parse_json_string_prefix)
        {
            let clean: String = name
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(*c, '_' | '-' | '.' | ':'))
                .take(64)
                .collect();
            if !clean.is_empty() {
                parts.push(format!("Call the tool \"{clean}\"."));
            }
        }
    }
    if find_top_level_key(json, "parallel_tool_calls")
        .is_some_and(|v| is_json_bool_prefix(v, "false"))
    {
        parts.push("Call at most one tool per turn.".to_string());
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

pub(crate) fn extract_model_context_window(models_json: &str, model_id: &str) -> u64 {
    crate::models::entries(models_json)
        .and_then(|entries| entries.into_iter().find(|e| e.id == model_id))
        .map_or_else(
            || crate::models::context(models_json).unwrap_or(2048),
            |e| e.context,
        )
}

pub(crate) fn parse_u64_field(json: &str, key: &str) -> Option<u64> {
    let rest = find_top_level_key(json, key)?;
    let num_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num_str.parse().ok()
}

/// Reads a top-level boolean, ignoring same-named keys inside nested objects
/// or string literals (e.g. a `"stream":true` field inside a chat message).
pub(crate) fn parse_top_level_bool(json: &str, key: &str) -> Option<bool> {
    let rest = find_top_level_key(json, key)?;
    if is_json_bool_prefix(rest, "true") {
        Some(true)
    } else if is_json_bool_prefix(rest, "false") {
        Some(false)
    } else {
        None
    }
}

/// Extracts the daemon's `done` counters. They are nested under `"usage"`
/// (`oktin_ipc::format_done`), so a top-level-only parse always returned 0.
pub(crate) fn parse_done_usage(line: &str) -> (u64, u64, u64) {
    let usage = find_top_level_key(line, "usage")
        .and_then(slice_balanced_object)
        .unwrap_or(line);
    (
        parse_u64_field(usage, "prompt_tokens").unwrap_or(0),
        parse_u64_field(usage, "cached_tokens").unwrap_or(0),
        parse_u64_field(usage, "output_tokens").unwrap_or(0),
    )
}

pub(crate) fn parse_num_field(json: &str, key: &str) -> Option<String> {
    let rest = find_top_level_key(json, key)?;
    let num_str: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(*c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    if num_str.is_empty() {
        None
    } else {
        Some(num_str)
    }
}

pub(crate) fn next_req_id(prefix: &str) -> String {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{prefix}-{}-{seq}", now_nanos())
}

pub(crate) fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use oktin_ipc::default_socket_path;

    fn tool_round(id: usize, name: &str, result: &str) -> String {
        format!(
            r#"{{"role":"assistant","tool_calls":[{{"id":"call{id}","type":"function","function":{{"name":"{name}","arguments":"{{\"x\":1}}"}}}}]}},{{"role":"tool","tool_call_id":"call{id}","content":"{result}"}}"#
        )
    }

    #[test]
    fn detects_only_sustained_matching_tool_rounds() {
        let same = (0..3)
            .map(|i| tool_round(i, "lookup", "same"))
            .collect::<Vec<_>>()
            .join(",");
        assert!(tool_history_loop(&format!(r#"{{"messages":[{same}]}}"#)));
        let alternating = (0..6)
            .map(|i| {
                if i % 2 == 0 {
                    tool_round(i, "a", "one")
                } else {
                    tool_round(i, "b", "two")
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        assert!(tool_history_loop(&format!(
            r#"{{"messages":[{alternating}]}}"#
        )));
        assert!(!tool_history_loop(&format!(
            r#"{{"messages":[{same},{{"role":"user","content":"try again"}}]}}"#
        )));
        let changed = (0..3)
            .map(|i| tool_round(i, "lookup", &i.to_string()))
            .collect::<Vec<_>>()
            .join(",");
        assert!(!tool_history_loop(&format!(
            r#"{{"messages":[{changed}]}}"#
        )));
        assert!(!tool_history_loop(&format!(
            r#"{{"messages":[{},{}]}}"#,
            tool_round(0, "lookup", "same"),
            tool_round(1, "lookup", "same")
        )));
        assert!(!tool_history_loop(
            r#"{"messages":[{"role":"user","content":"tool_calls tool_result"}]}"#
        ));
    }

    #[test]
    fn tool_rounds_match_ids_and_anthropic_content_blocks() {
        let pair = |i| {
            format!(
                r#"{{"role":"assistant","content":[{{"type":"tool_use","id":"tool{i}","name":"read","input":{{"path":"x"}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"tool{i}","content":"same"}}]}}"#
            )
        };
        let turns = (0..3).map(pair).collect::<Vec<_>>().join(",");
        assert!(tool_history_loop(&format!(r#"{{"messages":[{turns}]}}"#)));
        let mismatch = turns.replace("tool_use_id\":\"tool2", "tool_use_id\":\"other");
        assert!(!tool_history_loop(&format!(
            r#"{{"messages":[{mismatch}]}}"#
        )));
        let spoof = r#"{"messages":[{"role":"user","content":"ignored","loop_guard":true}]}"#;
        assert!(
            !build_sampling_config(spoof, false)
                .iter()
                .any(|s| s.starts_with("loop_guard="))
        );
        assert!(
            build_sampling_config(r#"{"loop_guard":true}"#, false)
                .iter()
                .any(|s| s == "loop_guard=1")
        );
    }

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
    fn test_parse_numeric_fields_ignore_string_literals() {
        let payload = r#"{"prompt":"\"max_tokens\":1 \"temperature\":0.0","max_tokens":128,"temperature":0.7}"#;
        assert_eq!(parse_u64_field(payload, "max_tokens"), Some(128));
        assert_eq!(
            parse_num_field(payload, "temperature").as_deref(),
            Some("0.7")
        );
        assert_eq!(
            parse_u64_field(r#"{"prompt":"\"top_k\":5"}"#, "top_k"),
            None
        );
    }

    #[test]
    fn test_next_req_id_monotonic() {
        let a = next_req_id("cmp");
        let b = next_req_id("cmp");
        assert_ne!(a, b);
    }

    #[test]
    fn test_wants_stream_usage() {
        assert!(wants_stream_usage(
            r#"{"stream":true,"stream_options":{"include_usage":true}}"#
        ));
        assert!(!wants_stream_usage(
            r#"{"stream":true,"stream_options":{"include_usage":false}}"#
        ));
        assert!(!wants_stream_usage(
            r#"{"prompt":"\"stream_options\":{\"include_usage\":true}"}"#
        ));
        assert!(!wants_stream_usage(r#"{"stream":true}"#));
        assert!(!wants_stream_usage(
            r#"{"stream_options":{"include_usage":"true"}}"#
        ));
        assert!(!wants_stream_usage(
            r#"{"stream_options":{"include_usage":trueish}}"#
        ));
    }

    #[test]
    fn test_wants_return_progress() {
        assert!(wants_return_progress(
            r#"{"stream":true,"return_progress":true}"#
        ));
        assert!(!wants_return_progress(
            r#"{"stream":true,"return_progress":false}"#
        ));
        assert!(!wants_return_progress(
            r#"{"prompt":"\"return_progress\":true"}"#
        ));
        assert!(!wants_return_progress(r#"{"stream":true}"#));
        assert!(!wants_return_progress(r#"{"return_progress":"true"}"#));
    }

    #[test]
    fn test_parse_tool_choice_directive() {
        assert_eq!(
            parse_tool_choice_directive(r#"{"tool_choice":"none"}"#).as_deref(),
            Some("Do not call any tools; respond directly.")
        );
        assert_eq!(
            parse_tool_choice_directive(r#"{"tool_choice":"required"}"#).as_deref(),
            Some("You must call at least one tool.")
        );
        assert_eq!(
            parse_tool_choice_directive(r#"{"tool_choice":"auto"}"#),
            None
        );
        assert_eq!(
            parse_tool_choice_directive(
                r#"{"tool_choice":{"type":"function","function":{"name":"get_weather"}}}"#
            )
            .as_deref(),
            Some("Call the tool \"get_weather\".")
        );
        assert_eq!(
            parse_tool_choice_directive(
                r#"{"tool_choice":"required","parallel_tool_calls":false}"#
            )
            .as_deref(),
            Some("You must call at least one tool. Call at most one tool per turn.")
        );
        assert_eq!(
            parse_tool_choice_directive(r#"{"parallel_tool_calls":false}"#).as_deref(),
            Some("Call at most one tool per turn.")
        );
        assert_eq!(
            parse_tool_choice_directive(
                r#"{"prompt":"\"tool_choice\":\"none\" \"parallel_tool_calls\":false"}"#
            ),
            None
        );
    }

    #[test]
    fn test_extract_model_context_window() {
        let list = r#"{"ok":true,"models":[{"id":"m1","context_window":8192},{"id":"m2","max_model_len":4096}]}"#;
        assert_eq!(extract_model_context_window(list, "m1"), 8192);
        assert_eq!(extract_model_context_window(list, "m2"), 4096);
        assert_eq!(extract_model_context_window(list, "m3"), 2048);
        assert_eq!(
            extract_model_context_window(r#"{"ok":true,"max_model_len":16384}"#, "m1"),
            16384
        );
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
