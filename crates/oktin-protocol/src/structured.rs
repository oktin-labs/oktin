//! Zero-dependency streaming parser separating reasoning traces and tool-call envelopes
//! from assistant content tokens.
//!
//! Strictly a pure inference-engine wire-format parser: Oktin never executes tools,
//! runs shell commands, or implements an agent loop.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    Content(String),
    Reasoning(String),
    ToolCall {
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Normal,
    InThink,
    InToolCall,
    InMistralToolCalls,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const MISTRAL_OPEN: &str = "[TOOL_CALLS]";

/// Stateful streaming parser supporting `<think>...</think>`, `<tool_call>...</tool_call>`
/// (both JSON and `qwen3_coder` XML `<function=...><parameter=...>...</parameter></function>`),
/// and Mistral-style `[TOOL_CALLS][...]` split arbitrarily across token boundaries.
#[derive(Debug, Default)]
pub struct StructuredStreamParser {
    state: Option<State>,
    buf: String,
    call_seq: usize,
    parse_reasoning: bool,
    parse_tool_calls: bool,
}

impl StructuredStreamParser {
    pub fn new() -> Self {
        Self::with_options(true, true)
    }

    pub fn with_options(parse_reasoning: bool, parse_tool_calls: bool) -> Self {
        Self {
            state: Some(State::Normal),
            buf: String::new(),
            call_seq: 0,
            parse_reasoning,
            parse_tool_calls,
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParsedEvent> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            let state = self.state.unwrap_or(State::Normal);
            match state {
                State::Normal => {
                    let next_think = if self.parse_reasoning {
                        self.buf.find(THINK_OPEN)
                    } else {
                        None
                    };
                    let next_tool = if self.parse_tool_calls {
                        self.buf.find(TOOL_OPEN)
                    } else {
                        None
                    };
                    let next_mistral = if self.parse_tool_calls {
                        self.buf.find(MISTRAL_OPEN)
                    } else {
                        None
                    };

                    let first = [
                        next_think.map(|i| (i, THINK_OPEN.len(), State::InThink)),
                        next_tool.map(|i| (i, TOOL_OPEN.len(), State::InToolCall)),
                        next_mistral.map(|i| (i, MISTRAL_OPEN.len(), State::InMistralToolCalls)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|(i, _, _)| *i);

                    if let Some((idx, len, new_state)) = first {
                        if idx > 0 {
                            out.push(ParsedEvent::Content(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + len);
                        self.state = Some(new_state);
                        continue;
                    }

                    // Keep only the longest trailing prefix that could start an enabled tag.
                    let mut active_tags = Vec::with_capacity(3);
                    if self.parse_reasoning {
                        active_tags.push(THINK_OPEN);
                    }
                    if self.parse_tool_calls {
                        active_tags.push(TOOL_OPEN);
                        active_tags.push(MISTRAL_OPEN);
                    }
                    let hold = if active_tags.is_empty() {
                        0
                    } else {
                        max_partial_prefix_len(&self.buf, &active_tags)
                    };
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 {
                        let split = floor_char_boundary(&self.buf, emit_len);
                        if split > 0 {
                            out.push(ParsedEvent::Content(self.buf[..split].to_string()));
                            self.buf.drain(..split);
                        }
                    }
                    break;
                }
                State::InThink => {
                    if let Some(idx) = self.buf.find(THINK_CLOSE) {
                        if idx > 0 {
                            out.push(ParsedEvent::Reasoning(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + THINK_CLOSE.len());
                        self.state = Some(State::Normal);
                        continue;
                    }
                    let hold = max_partial_prefix_len(&self.buf, &[THINK_CLOSE]);
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 {
                        let split = floor_char_boundary(&self.buf, emit_len);
                        if split > 0 {
                            out.push(ParsedEvent::Reasoning(self.buf[..split].to_string()));
                            self.buf.drain(..split);
                        }
                    }
                    break;
                }
                State::InToolCall => {
                    if let Some(idx) = self.buf.find(TOOL_CLOSE) {
                        let body = self.buf[..idx].trim().to_string();
                        self.buf.drain(..idx + TOOL_CLOSE.len());
                        self.state = Some(State::Normal);
                        if let Some(ev) = self.parse_single_tool_json(&body) {
                            out.push(ev);
                        } else {
                            out.push(ParsedEvent::Content(format!(
                                "{TOOL_OPEN}{body}{TOOL_CLOSE}"
                            )));
                        }
                        continue;
                    }
                    break;
                }
                State::InMistralToolCalls => {
                    let trimmed = self.buf.trim_start();
                    if trimmed.is_empty() {
                        break;
                    }
                    if !trimmed.starts_with('[') {
                        let raw = std::mem::take(&mut self.buf);
                        self.state = Some(State::Normal);
                        out.push(ParsedEvent::Content(format!("{MISTRAL_OPEN}{raw}")));
                        continue;
                    }
                    let leading = self.buf.len() - trimmed.len();
                    if let Some(end_rel) = find_matching_bracket(trimmed, b'[', b']') {
                        let json_arr = trimmed[..=end_rel].to_string();
                        self.buf.drain(..leading + end_rel + 1);
                        self.state = Some(State::Normal);
                        let calls = self.parse_tool_array_json(&json_arr);
                        if calls.is_empty() {
                            out.push(ParsedEvent::Content(format!("{MISTRAL_OPEN}{json_arr}")));
                        } else {
                            out.extend(calls);
                        }
                        continue;
                    }
                    break;
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ParsedEvent> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            self.state = Some(State::Normal);
            return out;
        }
        let rem = std::mem::take(&mut self.buf);
        match self.state.unwrap_or(State::Normal) {
            State::InThink => out.push(ParsedEvent::Reasoning(rem)),
            State::InToolCall => {
                if let Some(ev) = self.parse_single_tool_json(rem.trim()) {
                    out.push(ev);
                } else {
                    out.push(ParsedEvent::Content(format!("{TOOL_OPEN}{rem}")));
                }
            }
            State::InMistralToolCalls => {
                let calls = self.parse_tool_array_json(rem.trim());
                if calls.is_empty() {
                    out.push(ParsedEvent::Content(format!("{MISTRAL_OPEN}{rem}")));
                } else {
                    out.extend(calls);
                }
            }
            State::Normal => out.push(ParsedEvent::Content(rem)),
        }
        self.state = Some(State::Normal);
        out
    }

    fn parse_single_tool_json(&mut self, raw: &str) -> Option<ParsedEvent> {
        let trimmed = raw.trim();
        if trimmed.starts_with("<function=") {
            return self.parse_qwen3_xml_tool(trimmed);
        }
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return None;
        }
        let name = extract_json_string_field(trimmed, "name")?;
        let arguments =
            extract_json_value_raw(trimmed, "arguments").unwrap_or_else(|| "{}".to_string());
        let id = format!("call_{}", self.call_seq);
        self.call_seq += 1;
        Some(ParsedEvent::ToolCall {
            id,
            name,
            arguments,
        })
    }

    /// Parses `qwen3_coder`-style XML tool calls:
    /// `<function=get_weather><parameter=city>Tokyo</parameter></function>`
    fn parse_qwen3_xml_tool(&mut self, raw: &str) -> Option<ParsedEvent> {
        let after_fn = raw.strip_prefix("<function=")?;
        let fn_end = after_fn.find('>')?;
        let name = after_fn[..fn_end].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body = after_fn[fn_end + 1..]
            .split("</function>")
            .next()
            .unwrap_or("");
        let mut params = Vec::new();
        let mut rest = body;
        while let Some(p_idx) = rest.find("<parameter=") {
            let after_p = &rest[p_idx + "<parameter=".len()..];
            let Some(gt) = after_p.find('>') else {
                break;
            };
            let key = after_p[..gt].trim();
            let val_rest = &after_p[gt + 1..];
            let Some(close) = val_rest.find("</parameter>") else {
                break;
            };
            let val = val_rest[..close].trim();
            if !key.is_empty() {
                params.push(format!(
                    "\"{}\":\"{}\"",
                    crate::escape_json(key),
                    crate::escape_json(val)
                ));
            }
            rest = &val_rest[close + "</parameter>".len()..];
        }
        let arguments = format!("{{{}}}", params.join(","));
        let id = format!("call_{}", self.call_seq);
        self.call_seq += 1;
        Some(ParsedEvent::ToolCall {
            id,
            name,
            arguments,
        })
    }

    fn parse_tool_array_json(&mut self, raw: &str) -> Vec<ParsedEvent> {
        let trimmed = raw.trim();
        if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
            return Vec::new();
        }
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < inner.len() {
            let rest = &inner[pos..];
            let Some(obj_start) = rest.find('{') else {
                break;
            };
            let slice = &rest[obj_start..];
            let Some(obj_end) = find_matching_bracket(slice, b'{', b'}') else {
                break;
            };
            if let Some(ev) = self.parse_single_tool_json(&slice[..=obj_end]) {
                out.push(ev);
            }
            pos += obj_start + obj_end + 1;
        }
        out
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn max_partial_prefix_len(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for tag in tags {
        let max_len = (tag.len().saturating_sub(1)).min(buf.len());
        for len in (1..=max_len).rev() {
            if buf.ends_with(&tag[..len]) {
                if len > best {
                    best = len;
                }
                break;
            }
        }
    }
    best
}

fn find_matching_bracket(s: &str, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let kpos = json.find(&needle)?;
    let after_key = json[kpos + needle.len()..].trim_start();
    let after_colon = after_key.strip_prefix(':')?.trim_start();
    let rest = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_json_value_raw(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let kpos = json.find(&needle)?;
    let after_key = json[kpos + needle.len()..].trim_start();
    let after_colon = after_key.strip_prefix(':')?.trim_start();
    let first = *after_colon.as_bytes().first()?;
    if first == b'{' {
        let end = find_matching_bracket(after_colon, b'{', b'}')?;
        return Some(after_colon[..=end].to_string());
    }
    if first == b'[' {
        let end = find_matching_bracket(after_colon, b'[', b']')?;
        return Some(after_colon[..=end].to_string());
    }
    if first == b'"' {
        return extract_json_string_field(json, key);
    }
    let end = after_colon.find([',', '}']).unwrap_or(after_colon.len());
    Some(after_colon[..end].trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_char_by_char_think_and_content() {
        let input = "Hi <think>step 1\nstep 2</think>done!";
        let mut p = StructuredStreamParser::new();
        let mut content = String::new();
        let mut reasoning = String::new();
        for ch in input.chars() {
            for ev in p.push(&ch.to_string()) {
                match ev {
                    ParsedEvent::Content(s) => content.push_str(&s),
                    ParsedEvent::Reasoning(s) => reasoning.push_str(&s),
                    ParsedEvent::ToolCall { .. } => panic!("unexpected tool call"),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ParsedEvent::Content(s) => content.push_str(&s),
                ParsedEvent::Reasoning(s) => reasoning.push_str(&s),
                ParsedEvent::ToolCall { .. } => panic!("unexpected tool call"),
            }
        }
        assert_eq!(content, "Hi done!");
        assert_eq!(reasoning, "step 1\nstep 2");
    }

    #[test]
    fn test_tool_call_and_mistral_array() {
        let mut p = StructuredStreamParser::new();
        let mut events = p.push(
            r#"<think>need weather</think><tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}</tool_call> ok"#,
        );
        events.extend(p.finish());
        assert_eq!(events.len(), 3);
        assert_eq!(events[0], ParsedEvent::Reasoning("need weather".into()));
        assert_eq!(
            events[1],
            ParsedEvent::ToolCall {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: r#"{"city":"Tokyo"}"#.into(),
            }
        );
        assert_eq!(events[2], ParsedEvent::Content(" ok".into()));

        let mut p2 = StructuredStreamParser::new();
        let mut m_events =
            p2.push(r#"[TOOL_CALLS][{"name":"ping","arguments":{"host":"localhost"}}]"#);
        m_events.extend(p2.finish());
        assert_eq!(
            m_events,
            vec![ParsedEvent::ToolCall {
                id: "call_0".into(),
                name: "ping".into(),
                arguments: r#"{"host":"localhost"}"#.into(),
            }]
        );
    }

    #[test]
    fn test_malformed_tool_call_falls_back_to_content() {
        let mut p = StructuredStreamParser::new();
        let mut events = p.push("<tool_call>not json</tool_call>");
        events.extend(p.finish());
        assert_eq!(
            events,
            vec![ParsedEvent::Content(
                "<tool_call>not json</tool_call>".into()
            )]
        );
    }

    #[test]
    fn test_qwen3_coder_xml_tool_call_and_raw_opt_out() {
        let mut p = StructuredStreamParser::new();
        let mut events = p.push(
            "<tool_call><function=get_weather><parameter=city>Tokyo</parameter><parameter=unit>celsius</parameter></function></tool_call>",
        );
        events.extend(p.finish());
        assert_eq!(
            events,
            vec![ParsedEvent::ToolCall {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: r#"{"city":"Tokyo","unit":"celsius"}"#.into(),
            }]
        );

        let raw_in = "<think>hmm</think><tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>";
        let mut raw_p = StructuredStreamParser::with_options(false, false);
        let mut raw_ev = raw_p.push(raw_in);
        raw_ev.extend(raw_p.finish());
        assert_eq!(raw_ev, vec![ParsedEvent::Content(raw_in.into())]);
    }
}
