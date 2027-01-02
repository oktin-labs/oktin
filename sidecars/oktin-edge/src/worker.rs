//! Dedicated worker dispatch. The ordinary daemon's text and streaming routes
//! remain unchanged. Preserve complete JSON for images and paired text inputs.
use super::*;
use oktin_ipc::IpcError;

fn route(verb: &str, path: &str) -> Option<(Method, Option<String>)> {
    if verb == "GET"
        && let Some(suffix) = path.strip_prefix("/v1/models/")
    {
        let id = suffix.split_once('?').map_or(suffix, |(id, _)| id);
        return Some((Method::ModelsList, Some(models::decode_id(id)?)));
    }
    let method = match (verb, path) {
        ("GET", "/health" | "/healthz" | "/ping") => Method::Ping,
        ("GET", "/info") => Method::parse("info"),
        ("GET", "/v1/models") => Method::ModelsList,
        ("POST", "/v1/point") => Method::Point,
        ("POST", "/v1/chat/completions") => Method::InferStream,
        ("POST", "/v1/embeddings") => Method::Embed,
        ("POST", "/embed") => Method::parse("embed.dense"),
        ("POST", "/embed_all") => Method::parse("embed.all"),
        ("POST", "/similarity") => Method::parse("similarity"),
        ("POST", "/predict") => Method::parse("predict"),
        ("POST", "/tokenize") => Method::Tokenize,
        ("POST", "/decode" | "/detokenize") => Method::Detokenize,
        ("POST", "/rerank") => Method::Rerank,
        ("POST", "/v1/rerank") => Method::parse("rerank.documents"),
        _ => return None,
    };
    Some((method, None))
}

struct Output {
    status: u16,
    body: String,
    usage: (u64, u64, u64),
}

struct Sse<W> {
    writer: W,
    started: bool,
}

impl<W: Write> Sse<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            started: false,
        }
    }

    fn forward(&mut self, data: &str) -> io::Result<()> {
        if !self.started {
            // A partial header also commits the response. Never append a JSON error.
            self.started = true;
            self.writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n")?;
        }
        self.writer.write_all(data.as_bytes())?;
        self.writer.flush()
    }
}

fn stream_requested(req: &Request) -> bool {
    req.method == Method::InferStream
        && req
            .prompt
            .as_deref()
            .is_some_and(|s| parse_top_level_bool(s, "stream") == Some(true))
}

fn receive(
    req: &Request,
    mut read_line: impl FnMut() -> Result<Option<String>, IpcError>,
    sse: &mut Sse<impl Write>,
) -> Result<Output, IpcError> {
    let invalid = || IpcError::InvalidJson("invalid worker reply".into());
    let mut body = String::new();
    let limit = if req.method.as_str() == "embed.all" {
        512 * 1024 * 1024
    } else {
        oktin_ipc::MAX_IPC_FRAME_BYTES
    };
    let mut deltas = 0;
    loop {
        let line = read_line()?.ok_or_else(invalid)?;
        if extract_json_string(&line, "id").as_deref() != Some(&req.id) {
            return Err(invalid());
        }
        match extract_json_string(&line, "event").as_deref() {
            Some("worker.sse") if deltas == 0 && (sse.started || stream_requested(req)) => {
                // The worker supplies complete SSE bytes, including any [DONE] marker.
                let event = extract_json_string(&line, "text")
                    .filter(|s| !s.is_empty() && s.len() <= 1024 * 1024)
                    .ok_or_else(invalid)?;
                sse.forward(&event)?;
            }
            Some("delta") if !sse.started && deltas < 512 => {
                deltas += 1;
                let delta = extract_json_string(&line, "text").ok_or_else(invalid)?;
                if delta.len() > limit - body.len() {
                    return Err(invalid());
                }
                body.push_str(&delta)
            }
            Some("worker.done") if sse.started || !body.is_empty() => {
                let status = parse_u64_field(&line, "status")
                    .filter(|x| (200..=599).contains(x) && (!sse.started || *x == 200))
                    .ok_or_else(invalid)? as u16;
                return Ok(Output {
                    status,
                    body,
                    usage: parse_done_usage(&line),
                });
            }
            _ => return Err(invalid()),
        }
    }
}

fn send(stream: &mut TcpStream, result: Output, start: Instant) -> io::Result<()> {
    let status = result.status;
    let text = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        424 => "Failed Dependency",
        429 => "Too Many Requests",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Worker Response",
    };
    let ms = start.elapsed().as_millis();
    write!(
        stream,
        "HTTP/1.1 {status} {text}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nx-compute-tokens: {}\r\nx-total-time: {ms}\r\nConnection: close\r\n\r\n",
        result.body.len(),
        result.usage.0
    )?;
    stream.write_all(result.body.as_bytes())
}

pub(super) struct Input<'a> {
    pub verb: &'a str,
    pub path: &'a str,
    pub length: usize,
    pub json: bool,
}
impl Input<'_> {
    pub(super) fn dispatch(
        self,
        stream: &mut TcpStream,
        reader: &mut impl Read,
        gw: &CommercialGateway,
        tenant: Option<&TenantProfile>,
    ) -> io::Result<()> {
        let start = Instant::now();
        let Some((method, model)) = route(self.verb, self.path) else {
            return write_http_response(
                stream,
                404,
                "Not Found",
                "application/json",
                br#"{"error":"unsupported worker route"}"#,
            );
        };
        let limit = match method {
            Method::Point | Method::InferStream => MAX_BODY_BYTES,
            _ => 2 * 1024 * 1024,
        };
        if self.length > limit {
            return write_http_response(
                stream,
                413,
                "Payload Too Large",
                "application/json",
                br#"{"error":"request too large"}"#,
            );
        }
        if method == Method::Point && !self.json {
            return write_http_response(
                stream,
                415,
                "Unsupported Media Type",
                "application/json",
                br#"{"error":"expected application/json"}"#,
            );
        }
        // Avoid queueing a stale frame while another proposal is in flight.
        let _slot = if method == Method::Point {
            let Ok(slot) = gw.point_slot.try_lock() else {
                return write_http_response(
                    stream,
                    429,
                    "Too Many Requests",
                    "application/json",
                    br#"{"error":"busy"}"#,
                );
            };
            Some(slot)
        } else {
            None
        };
        let prompt = if self.verb == "POST" {
            let mut buf = ZeroizeBuf::new(self.length);
            reader.read_exact(&mut buf)?;
            let Ok(s) = std::str::from_utf8(&buf) else {
                return write_http_response(
                    stream,
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"error":"invalid UTF-8"}"#,
                );
            };
            Some(s.to_owned())
        } else {
            None
        };
        let req = Request {
            id: next_req_id("worker"),
            method,
            model,
            prompt,
            system: tenant.map(|t| t.tenant_id.clone()),
            target_id: None,
        };
        let mut sse = Sse::new(&mut *stream);
        let response = IpcClient::connect_at(gw.oktin_socket()).and_then(|mut ipc| {
            ipc.send_request(&req)?;
            receive(&req, || ipc.read_line(), &mut sse)
        });
        if let Ok(result) = &response
            && let Some(t) = tenant
            && result.status == 200
            && self.verb == "POST"
        {
            let (p, c, o) = result.usage;
            gw.record_tokens(t, p, c, o);
        }
        if sse.started {
            return response.map(|_| ()).map_err(io::Error::other);
        }
        let Ok(result) = response else {
            let code = if tenant.is_none() { 503 } else { 502 };
            return write_http_response(
                stream,
                code,
                if code == 503 {
                    "Service Unavailable"
                } else {
                    "Bad Gateway"
                },
                "application/json",
                br#"{"error":"worker unavailable"}"#,
            );
        };
        send(stream, result, start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_route_decodes_once_and_rejects_bad_ids() {
        for (path, want) in [
            ("/v1/models/org/model", "org/model"),
            ("/v1/models/org%2fmodel?extra=true", "org/model"),
            ("/v1/models/org%252Fmodel", "org%2Fmodel"),
        ] {
            assert_eq!(
                route("GET", path),
                Some((Method::ModelsList, Some(want.into())))
            );
        }
        for suffix in [
            "",
            "/",
            "a/",
            "a//b",
            "a/%2e%2E/b",
            "a%5Cb",
            "%",
            "%ZZ",
            "%ff",
            "%00",
            "%20",
        ] {
            assert!(
                route("GET", &format!("/v1/models/{suffix}")).is_none(),
                "{suffix}"
            );
        }
        assert!(route("POST", "/v1/models/org/model").is_none());
    }

    const SSE: &str = r#"{"id":"w","event":"worker.sse","text":"data: hello ✓\n\n"}"#;
    const DONE: &str = r#"{"id":"w","event":"worker.done","status":200,"prompt_tokens":7,"cached_tokens":2,"output_tokens":5}"#;
    const DELTA: &str = r#"{"id":"w","event":"delta","text":"{}"}"#;

    fn chat(prompt: &str) -> Request {
        Request {
            id: "w".into(),
            method: Method::InferStream,
            model: None,
            prompt: Some(prompt.into()),
            system: None,
            target_id: None,
        }
    }

    #[test]
    fn streams_more_than_512_events_without_collecting_a_json_body() {
        let req = chat(r#"{"stream":true}"#);
        let mut events = std::iter::repeat_n(SSE, 513).chain([DONE]);
        let mut sse = Sse::new(Vec::new());
        let output = receive(&req, || Ok(events.next().map(String::from)), &mut sse).unwrap();
        assert_eq!(output.usage, (7, 2, 5));
        assert!(output.body.is_empty());
        assert!(sse.started);
        let response = String::from_utf8(sse.writer).unwrap();
        let (header, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(header.contains("Content-Type: text/event-stream"));
        assert_eq!(body, "data: hello ✓\n\n".repeat(513));
    }

    #[test]
    fn sse_limit_counts_decoded_bytes_including_the_event_delimiter() {
        let req = chat(r#"{"stream":true}"#);
        let prefix = "data: ";
        let suffix = "\n\n";
        for extra in [0, 1] {
            let payload = "x".repeat(1024 * 1024 - prefix.len() - suffix.len() + extra);
            let mut events = [SSE.replace("hello ✓", &payload), DONE.into()].into_iter();
            let mut sse = Sse::new(Vec::new());
            let response = receive(&req, || Ok(events.next()), &mut sse);
            if extra == 0 {
                assert!(response.is_ok());
                assert!(
                    sse.writer
                        .ends_with(format!("{prefix}{payload}{suffix}").as_bytes())
                );
            } else {
                assert!(response.is_err());
                assert!(sse.writer.is_empty());
            }
        }
    }

    #[test]
    fn buffered_workers_keep_the_delta_limit_for_stream_requests() {
        let req = chat(r#"{"stream":true}"#);
        let blank = DELTA.replace("{}", " ");
        for count in [512, 513] {
            let mut events = std::iter::repeat_n(blank.as_str(), count - 1).chain([DELTA, DONE]);
            let mut sse = Sse::new(Vec::new());
            let response = receive(&req, || Ok(events.next().map(String::from)), &mut sse);
            assert!(sse.writer.is_empty());
            if count == 512 {
                let output = response.unwrap();
                assert_eq!(output.body, " ".repeat(511) + "{}");
                assert_eq!(output.usage, (7, 2, 5));
            } else {
                assert!(response.is_err());
            }
        }
    }

    #[test]
    fn a_stream_flag_on_an_embedding_request_still_only_accepts_json() {
        let mut req = chat(r#"{"stream":true}"#);
        req.method = route("POST", "/embed_all").unwrap().0;
        let mut sse = Sse::new(Vec::new());
        let mut events = [SSE, DONE].into_iter();
        assert!(receive(&req, || Ok(events.next().map(String::from)), &mut sse).is_err());
        assert!(sse.writer.is_empty());

        let data = format!("[{}0]", "1,".repeat(256));
        let mut events = [DELTA.replace("{}", &data), DONE.into()].into_iter();
        let reply = receive(&req, || Ok(events.next()), &mut sse).unwrap();
        assert_eq!(reply.body, data);
    }

    #[test]
    fn streaming_can_fail_before_or_after_http_headers() {
        let bad_end = DONE.replace("200", "500");
        let wrong_id = SSE.replace(r#""w""#, r#""wrong""#);
        for (request, events, started) in [
            (r#"{"stream":true}"#, vec![DONE], false),
            (r#"{"stream":true}"#, vec![&wrong_id, DONE], false),
            (r#"{"stream":true}"#, vec![SSE, &bad_end], true),
            (
                r#"{"nested":{"stream":true},"stream":false}"#,
                vec![SSE, DONE],
                false,
            ),
            (r#"{"stream":true}"#, vec![DELTA, SSE, DONE], false),
            (r#"{"stream":true}"#, vec![SSE, DELTA, DONE], true),
            (r#"{"stream":true}"#, vec![SSE], true),
        ] {
            let mut events = events.into_iter();
            let mut sse = Sse::new(Vec::new());
            assert!(
                receive(
                    &chat(request),
                    || Ok(events.next().map(String::from)),
                    &mut sse
                )
                .is_err()
            );
            assert_eq!(sse.started, started);
            assert_eq!(sse.writer.is_empty(), !started);
        }
    }

    #[test]
    fn client_write_failure_stops_reading_worker_frames() {
        let req = chat(r#"{"stream":true}"#);
        let mut events = [SSE, DONE].into_iter();
        let mut sse = Sse::new(&mut [][..]);
        let result = receive(&req, || Ok(events.next().map(String::from)), &mut sse);
        assert!(matches!(result, Err(IpcError::Io(_))));
        assert!(sse.started);
        assert_eq!(events.next(), Some(DONE));
    }
}
