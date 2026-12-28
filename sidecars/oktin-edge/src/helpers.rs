use super::*;

pub(crate) fn build_sampling_config(body_str: &str, check_json_mode: bool) -> Vec<String> {
    let mut samp_parts: Vec<String> = Vec::with_capacity(7);
    let defaults = [
        ("temperature", "0.0"),
        ("top_p", "1.0"),
        ("top_k", "0"),
        ("repeat_penalty", "1.12"),
        ("seed", "0"),
        ("max_tokens", "512"),
    ];
    for (key, default_val) in defaults {
        if let Some(v) = parse_num_field(body_str, key) {
            samp_parts.push(format!("{key}={v}"));
        } else {
            samp_parts.push(format!("{key}={default_val}"));
        }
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

pub(crate) fn spawn_sse_cancel_watcher(
    stream: &TcpStream,
    sock_path: &Path,
    req_id: &str,
) -> Arc<AtomicBool> {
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

fn find_top_level_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let target = format!("\"{key}\"");
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                if depth == 1 && json[i..].starts_with(&target) {
                    let after = json[i + target.len()..].trim_start();
                    if let Some(rest) = after.strip_prefix(':') {
                        return Some(rest.trim_start());
                    }
                }
                in_str = true;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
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

fn slice_balanced_object(s: &str) -> Option<&str> {
    if !s.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (idx, ch) in s.char_indices() {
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
                depth = depth.saturating_sub(1);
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
    if let Some(arr_rest) = find_top_level_key(models_json, "models")
        && arr_rest.starts_with('[')
    {
        let rest = arr_rest;
        let mut depth = 0usize;
        let mut in_str = false;
        let mut esc = false;
        let mut obj_start: Option<usize> = None;
        for (i, ch) in rest.char_indices() {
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
                        let obj = &rest[start..=i];
                        if extract_json_string(obj, "id").as_deref() == Some(model_id)
                            && let Some(ctx) = parse_u64_field(obj, "context_window")
                                .or_else(|| parse_u64_field(obj, "max_model_len"))
                                .or_else(|| parse_u64_field(obj, "context_len"))
                        {
                            return ctx;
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
    parse_u64_field(models_json, "context_window")
        .or_else(|| parse_u64_field(models_json, "max_model_len"))
        .unwrap_or(2048)
}

pub(crate) fn parse_u64_field(json: &str, key: &str) -> Option<u64> {
    let rest = find_top_level_key(json, key)?;
    let num_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num_str.parse().ok()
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
