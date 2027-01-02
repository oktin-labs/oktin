use super::*;
use oktin_loader::json_min::{JsonValue as Value, parse_json};
use std::collections::BTreeMap;
use std::io;
type Obj = BTreeMap<String, Value>;
const FLASH: [&str; 2] = [
    "Qwen/Qwen3.8-Flash-Next",
    "RadixArk/Qwen3.8-Flash-Next-NVFP4",
];
const NAMES: [&str; 2] = ["Qwen/Qwen4-35B-A3B", "RadixArk/Qwen4-35B-A3B-NVFP4"];

pub(super) struct Output {
    tx: SyncSender<String>,
    id: String,
    model: String,
    prompt: usize,
    pub cached: usize,
    generated: usize,
    stream: bool,
    usage: bool,
    thinking: bool,
    reason: String,
    content: String,
    tail: Vec<u8>,
}
fn done(id: &str, status: u16, p: usize, c: usize, o: usize) -> String {
    format!(
        r#"{{"id":"{id}","event":"worker.done","status":{status},"prompt_tokens":{p},"cached_tokens":{c},"output_tokens":{o}}}"#
    )
}
impl Output {
    fn send(&self, event: &str, body: &str) -> bool {
        self.tx
            .try_send(format!(
                r#"{{"id":"{}","event":"{event}","text":"{}"}}"#,
                self.id,
                esc(body)
            ))
            .is_ok()
    }
    fn chunk(&self, delta: &str, finish: &str) -> bool {
        self.send("worker.sse",&format!("data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"created\":0,\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]}}\n\n",self.id,self.model))
    }
    pub(super) fn push(&mut self, token: u32, tok: &Tokenizer, limit: usize) -> bool {
        if self.generated == 0 && self.stream && !self.chunk(r#"{"role":"assistant"}"#, "null") {
            return true;
        }
        self.generated += 1;
        let stop = matches!(token, EOT | END);
        if matches!(token, THINK | FINISH) {
            self.thinking = token == THINK;
        } else if !stop {
            self.tail
                .extend_from_slice(tok.bytes(token).unwrap_or_default());
            if std::str::from_utf8(&self.tail).is_ok()
                || self.tail.len() >= 8
                || self.generated == limit
            {
                let piece = String::from_utf8_lossy(&self.tail).into_owned();
                self.tail.clear();
                let key = if self.thinking {
                    self.reason.push_str(&piece);
                    "reasoning_content"
                } else {
                    self.content.push_str(&piece);
                    "content"
                };
                if self.stream && !self.chunk(&format!(r#"{{"{key}":"{}"}}"#, esc(&piece)), "null")
                {
                    return true;
                }
            }
        }
        if !stop && self.generated < limit {
            return false;
        }
        let finish = if stop { r#""stop""# } else { r#""length""# };
        let usage = format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
            self.prompt,
            self.generated,
            self.prompt + self.generated,
            self.cached
        );
        if self.stream {
            self.chunk("{}", finish);
            if self.usage {
                self.send("worker.sse",&format!("data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[],\"usage\":{usage}}}\n\n",self.id,self.model));
            }
            self.send("worker.sse", "data: [DONE]\n\n");
        } else {
            self.send("delta",&format!(r#"{{"id":"{}","object":"chat.completion","created":0,"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}","reasoning_content":"{}"}},"finish_reason":{finish}}}],"usage":{usage}}}"#,self.id,self.model,esc(&self.content),esc(&self.reason)));
        }
        let _ = self.tx.try_send(done(
            &self.id,
            200,
            self.prompt,
            self.cached,
            self.generated,
        ));
        true
    }
}
fn number(obj: &Obj, key: &str, default: f64) -> Result<f64, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("invalid {key}")),
    }
}
fn prompt(obj: &Obj, tok: &Tokenizer) -> Result<Vec<u32>, String> {
    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty() && v.len() <= 4096)
        .ok_or("invalid messages")?;
    let opts = obj
        .get("chat_template_kwargs")
        .and_then(Value::as_object)
        .unwrap_or(obj);
    let thinking = opts
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let effort = if thinking {
        opts.get("reasoning_effort")
            .and_then(Value::as_str)
            .unwrap_or(if tok.is_flash() { "medium" } else { "high" })
    } else {
        "off"
    };
    let mut turns = Vec::new();
    for m in messages {
        let m = m.as_object().ok_or("invalid chat message")?;
        turns.push((
            m.get("role")
                .and_then(Value::as_str)
                .ok_or("invalid role")?,
            m.get("content")
                .and_then(Value::as_str)
                .ok_or("expected text content")?,
            m.get("reasoning_content")
                .and_then(Value::as_str)
                .unwrap_or(""),
        ));
    }
    tok.chat(&turns, effort)
}
fn handle(
    req: Request,
    tok: &Tokenizer,
    ctx: usize,
    jobs: &SyncSender<Job>,
    out: &SyncSender<String>,
    cache: bool,
    shared: bool,
) -> Result<Option<String>, String> {
    let names = if tok.is_flash() { FLASH } else { NAMES };
    let root = names[0];
    let descriptor = |n: &str| {
        format!(
            r#"{{"id":"{n}","object":"model","root":"{root}","created":0,"owned_by":"oktin","max_model_len":{ctx}}}"#
        )
    };
    if req.method == Method::Ping {
        return Ok(Some(r#"{"status":"ok"}"#.into()));
    }
    if req.method == Method::ModelsList {
        if let Some(n) = req.model {
            if !names.contains(&n.as_str()) {
                return Err("unknown model".into());
            }
            return Ok(Some(descriptor(&n)));
        }
        return Ok(Some(format!(
            r#"{{"object":"list","data":[{}]}}"#,
            names.map(descriptor).join(",")
        )));
    }
    let data = parse_json(req.prompt.as_deref().ok_or("missing request body")?)?;
    let obj = data.as_object().ok_or("expected JSON object")?;
    let name = obj.get("model").and_then(Value::as_str).unwrap_or(root);
    if !names.contains(&name) {
        return Err("unknown model".into());
    }
    if req.method == Method::Detokenize {
        let mut bytes = Vec::new();
        for v in obj
            .get("tokens")
            .and_then(Value::as_array)
            .filter(|v| v.len() <= ctx)
            .ok_or("invalid tokens")?
        {
            let id = v
                .as_f64()
                .filter(|x| *x >= 0. && x.fract() == 0. && *x < VOCAB as f64)
                .ok_or("invalid token")?;
            bytes.extend_from_slice(tok.bytes(id as u32).ok_or("invalid token")?);
        }
        return Ok(Some(format!(
            r#"{{"prompt":"{}"}}"#,
            esc(&String::from_utf8_lossy(&bytes))
        )));
    }
    let ids = if req.method == Method::Tokenize
        && let Some(s) = obj.get("prompt").and_then(Value::as_str)
    {
        let mut ids = Vec::new();
        tok.encode(s, &mut ids);
        ids
    } else {
        prompt(obj, tok)?
    };
    if ids.len() > ctx {
        return Err("context length exceeded".into());
    }
    if req.method == Method::Tokenize {
        return Ok(Some(format!(
            r#"{{"tokens":{ids:?},"count":{},"max_model_len":{ctx}}}"#,
            ids.len()
        )));
    }
    if req.method != Method::InferStream {
        return Err("unsupported method".into());
    }
    if obj
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|v| !v.is_empty())
    {
        return Err("tool calling is unsupported".into());
    }
    let temperature = number(obj, "temperature", 1.)?;
    let top_p = number(obj, "top_p", 0.95)?;
    let top_k = number(obj, "top_k", 20.)?;
    let limit = number(
        obj,
        "max_completion_tokens",
        number(obj, "max_tokens", (ctx - ids.len()).min(1024) as f64)?,
    )?;
    if !(0.0..=2.).contains(&temperature)
        || !(0.0..=1.).contains(&top_p)
        || top_p == 0.
        || top_k.fract() != 0.
        || top_k < -1.
        || limit.fract() != 0.
        || limit < 1.
        || limit > (ctx - ids.len()) as f64
        || number(obj, "n", 1.)? != 1.
    {
        return Err("invalid sampling options or context exceeded".into());
    }
    let sampling = SamplingConfig {
        temperature: temperature as f32,
        top_p: top_p as f32,
        top_k: top_k as usize,
        max_tokens: limit as usize,
        repeat_penalty: 1.,
        seed: number(obj, "seed", 42.)? as u64,
    };
    let tenant = if !cache {
        None
    } else if let Some(id) = req.system.filter(|s| !s.is_empty()) {
        Some(format!("tenant:{id}"))
    } else {
        shared.then(|| "local".to_owned())
    };
    let output = Output {
        tx: out.clone(),
        id: esc(&req.id),
        model: name.into(),
        prompt: ids.len(),
        cached: 0,
        generated: 0,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        usage: obj
            .get("stream_options")
            .and_then(Value::as_object)
            .and_then(|v| v.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        thinking: ids.iter().rev().find(|&&id| id == THINK || id == FINISH) == Some(&THINK),
        reason: String::new(),
        content: String::new(),
        tail: Vec::new(),
    };
    jobs.try_send(Job {
        prompt: ids,
        tenant,
        rng: sampling.seed,
        sampling,
        out: output,
    })
    .map_err(|_| "queue full".to_string())?;
    Ok(None)
}
pub(super) fn request(
    mut conn: IpcStream,
    tok: &Tokenizer,
    ctx: usize,
    jobs: &SyncSender<Job>,
    cache: bool,
    shared: bool,
) -> io::Result<()> {
    conn.set_read_timeout(Some(Duration::from_secs(10)))?;
    conn.set_write_timeout(Some(Duration::from_secs(10)))?;
    let Some(line) = oktin_ipc::read_bounded_ipc_line(
        &mut BufReader::new(&conn),
        oktin_ipc::MAX_IPC_FRAME_BYTES,
    )
    .map_err(io::Error::other)?
    else {
        return Ok(());
    };
    let req = Request::parse_ndjson_line(&line).map_err(io::Error::other)?;
    let id = esc(&req.id);
    let (tx, rx) = sync_channel::<String>(256);
    let result = handle(req, tok, ctx, jobs, &tx, cache, shared);
    drop(tx);
    let (status, body) = match result {
        Ok(None) => {
            for line in rx {
                writeln!(conn, "{line}")?;
            }
            return Ok(());
        }
        Ok(Some(body)) => (200, body),
        Err(e) => {
            let code = match e.as_str() {
                "unknown model" => 404,
                "queue full" => 429,
                _ => 400,
            };
            (
                code,
                format!(
                    r#"{{"error":{{"message":"{}","type":"invalid_request_error"}}}}"#,
                    esc(&e)
                ),
            )
        }
    };
    writeln!(conn, "{}", oktin_ipc::format_delta(&id, &body))?;
    writeln!(conn, "{}", done(&id, status, 0, 0, 0))
}
