//! Minimal, zero-dependency streaming JSON grammar constraint for structured outputs.
//!
//! Tracks valid next UTF-8 bytes for a JSON object (`{ ... }`) or any JSON value so
//! callers can mask disallowed vocabulary tokens during greedy/sampled decoding.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    ObjectExpectKeyOrEnd,
    ObjectExpectKey,
    ObjectExpectColon,
    ObjectExpectValue,
    ObjectExpectCommaOrEnd,
    ArrayExpectValueOrEnd,
    ArrayExpectValue,
    ArrayExpectCommaOrEnd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Mode {
    Value,
    InString {
        escaped: bool,
        unicode_rem: u8,
        for_key: bool,
    },
    InNumber {
        seen_dot: bool,
        seen_exp: bool,
        seen_exp_sign: bool,
        leading_zero: bool,
        need_digit: bool,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    Done,
}

/// Finite-state streaming JSON grammar validator and token-logits mask.
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    stack: Vec<Container>,
    mode: Mode,
    require_object: bool,
}

impl JsonConstraint {
    /// Creates a constraint accepting any valid JSON value.
    pub fn any_value() -> Self {
        Self {
            stack: Vec::new(),
            mode: Mode::Value,
            require_object: false,
        }
    }

    /// Creates a constraint requiring a top-level JSON object (`{ ... }`).
    pub fn object() -> Self {
        Self {
            stack: Vec::new(),
            mode: Mode::Value,
            require_object: true,
        }
    }

    /// Returns true when the stream so far forms a complete, valid JSON value/object.
    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        match self.mode {
            Mode::Done => true,
            Mode::InNumber {
                need_digit: false, ..
            } => !self.require_object,
            _ => false,
        }
    }

    /// Returns true if `b` is allowed as the next byte without breaking JSON validity.
    pub fn is_allowed_next_byte(&self, b: u8) -> bool {
        let mut copy = self.clone();
        copy.push_byte(b)
    }

    /// Advances the constraint by one byte; returns `false` if invalid (leaving state unchanged).
    pub fn push_byte(&mut self, b: u8) -> bool {
        let prev = self.clone();
        if self.step_byte(b) {
            true
        } else {
            *self = prev;
            false
        }
    }

    /// Advances the constraint by a slice of bytes; returns `false` on the first invalid byte
    /// (rolling back to the state before the slice).
    pub fn advance_str(&mut self, s: &str) -> bool {
        let prev = self.clone();
        for b in s.bytes() {
            if !self.step_byte(b) {
                *self = prev;
                return false;
            }
        }
        true
    }

    /// Masks disallowed token IDs in `logits` to `-inf` using each token's decoded byte piece.
    /// Pre-filters on the first byte via a 256-entry table and reuses a single scratch state
    /// to avoid cloning the constraint stack for every token in the vocabulary.
    /// Returns the number of tokens left unmasked.
    pub fn mask_logits(&self, logits: &mut [f32], token_pieces: &[&str]) -> usize {
        let mut scratch = self.clone();
        let mut first_byte_ok = [false; 256];
        for b in 0u8..=255u8 {
            scratch.clone_from(self);
            first_byte_ok[b as usize] = scratch.step_byte(b);
        }

        let mut allowed = 0usize;
        let limit = logits.len().min(token_pieces.len());
        for (i, &piece) in token_pieces.iter().take(limit).enumerate() {
            let bytes = piece.as_bytes();
            if bytes.is_empty() || !first_byte_ok[bytes[0] as usize] {
                logits[i] = f32::NEG_INFINITY;
                continue;
            }
            if bytes.len() == 1 {
                allowed += 1;
                continue;
            }
            scratch.clone_from(self);
            if bytes.iter().all(|&b| scratch.step_byte(b)) {
                allowed += 1;
            } else {
                logits[i] = f32::NEG_INFINITY;
            }
        }
        allowed
    }

    fn finish_value(&mut self) {
        self.mode = match self.stack.last() {
            Some(Container::ObjectExpectValue) => {
                if let Some(top) = self.stack.last_mut() {
                    *top = Container::ObjectExpectCommaOrEnd;
                }
                Mode::Value
            }
            Some(Container::ArrayExpectValueOrEnd | Container::ArrayExpectValue) => {
                if let Some(top) = self.stack.last_mut() {
                    *top = Container::ArrayExpectCommaOrEnd;
                }
                Mode::Value
            }
            None => Mode::Done,
            _ => Mode::Done,
        };
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn is_delim(b: u8) -> bool {
        Self::is_ws(b) || matches!(b, b',' | b'}' | b']')
    }

    fn step_byte(&mut self, b: u8) -> bool {
        match self.mode.clone() {
            Mode::Done => Self::is_ws(b),
            Mode::InString {
                escaped,
                unicode_rem,
                for_key,
            } => {
                if unicode_rem > 0 {
                    if b.is_ascii_hexdigit() {
                        self.mode = Mode::InString {
                            escaped: false,
                            unicode_rem: unicode_rem - 1,
                            for_key,
                        };
                        true
                    } else {
                        false
                    }
                } else if escaped {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.mode = Mode::InString {
                                escaped: false,
                                unicode_rem: 0,
                                for_key,
                            };
                            true
                        }
                        b'u' => {
                            self.mode = Mode::InString {
                                escaped: false,
                                unicode_rem: 4,
                                for_key,
                            };
                            true
                        }
                        _ => false,
                    }
                } else if b == b'\\' {
                    self.mode = Mode::InString {
                        escaped: true,
                        unicode_rem: 0,
                        for_key,
                    };
                    true
                } else if b == b'"' {
                    if for_key {
                        if let Some(top) = self.stack.last_mut() {
                            *top = Container::ObjectExpectColon;
                        }
                        self.mode = Mode::Value;
                    } else {
                        self.finish_value();
                    }
                    true
                } else {
                    b >= 0x20
                }
            }
            Mode::InNumber {
                seen_dot,
                seen_exp,
                seen_exp_sign,
                leading_zero,
                need_digit,
            } => {
                if b.is_ascii_digit() {
                    if leading_zero && !seen_dot && !seen_exp {
                        return false;
                    }
                    let next_leading_zero = need_digit && !seen_dot && !seen_exp && b == b'0';
                    self.mode = Mode::InNumber {
                        seen_dot,
                        seen_exp,
                        seen_exp_sign,
                        leading_zero: next_leading_zero,
                        need_digit: false,
                    };
                    true
                } else if b == b'.' && !seen_dot && !seen_exp && !need_digit {
                    self.mode = Mode::InNumber {
                        seen_dot: true,
                        seen_exp: false,
                        seen_exp_sign: false,
                        leading_zero: false,
                        need_digit: true,
                    };
                    true
                } else if matches!(b, b'e' | b'E') && !seen_exp && !need_digit {
                    self.mode = Mode::InNumber {
                        seen_dot,
                        seen_exp: true,
                        seen_exp_sign: false,
                        leading_zero: false,
                        need_digit: true,
                    };
                    true
                } else if matches!(b, b'+' | b'-') && seen_exp && need_digit && !seen_exp_sign {
                    self.mode = Mode::InNumber {
                        seen_dot,
                        seen_exp: true,
                        seen_exp_sign: true,
                        leading_zero: false,
                        need_digit: true,
                    };
                    true
                } else if !need_digit && Self::is_delim(b) {
                    self.finish_value();
                    self.step_byte(b)
                } else {
                    false
                }
            }
            Mode::InLiteral { target, pos } => {
                if target.get(pos) == Some(&b) {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.mode = Mode::InLiteral {
                            target,
                            pos: pos + 1,
                        };
                    }
                    true
                } else {
                    false
                }
            }
            Mode::Value => {
                if Self::is_ws(b) {
                    return true;
                }
                if let Some(&top) = self.stack.last() {
                    match top {
                        Container::ObjectExpectKeyOrEnd => {
                            if b == b'"' {
                                self.mode = Mode::InString {
                                    escaped: false,
                                    unicode_rem: 0,
                                    for_key: true,
                                };
                                return true;
                            }
                            if b == b'}' {
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            return false;
                        }
                        Container::ObjectExpectKey => {
                            if b == b'"' {
                                self.mode = Mode::InString {
                                    escaped: false,
                                    unicode_rem: 0,
                                    for_key: true,
                                };
                                return true;
                            }
                            return false;
                        }
                        Container::ObjectExpectColon => {
                            if b == b':' {
                                if let Some(last) = self.stack.last_mut() {
                                    *last = Container::ObjectExpectValue;
                                }
                                return true;
                            }
                            return false;
                        }
                        Container::ObjectExpectCommaOrEnd => {
                            if b == b',' {
                                if let Some(last) = self.stack.last_mut() {
                                    *last = Container::ObjectExpectKey;
                                }
                                return true;
                            }
                            if b == b'}' {
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            return false;
                        }
                        Container::ArrayExpectCommaOrEnd => {
                            if b == b',' {
                                if let Some(last) = self.stack.last_mut() {
                                    *last = Container::ArrayExpectValue;
                                }
                                return true;
                            }
                            if b == b']' {
                                self.stack.pop();
                                self.finish_value();
                                return true;
                            }
                            return false;
                        }
                        Container::ArrayExpectValueOrEnd if b == b']' => {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        _ => {}
                    }
                } else if self.require_object && b != b'{' {
                    return false;
                }

                match b {
                    b'{' => {
                        self.stack.push(Container::ObjectExpectKeyOrEnd);
                        true
                    }
                    b'[' => {
                        self.stack.push(Container::ArrayExpectValueOrEnd);
                        true
                    }
                    b'"' => {
                        self.mode = Mode::InString {
                            escaped: false,
                            unicode_rem: 0,
                            for_key: false,
                        };
                        true
                    }
                    b'-' => {
                        self.mode = Mode::InNumber {
                            seen_dot: false,
                            seen_exp: false,
                            seen_exp_sign: false,
                            leading_zero: false,
                            need_digit: true,
                        };
                        true
                    }
                    b'0' => {
                        self.mode = Mode::InNumber {
                            seen_dot: false,
                            seen_exp: false,
                            seen_exp_sign: false,
                            leading_zero: true,
                            need_digit: false,
                        };
                        true
                    }
                    b'1'..=b'9' => {
                        self.mode = Mode::InNumber {
                            seen_dot: false,
                            seen_exp: false,
                            seen_exp_sign: false,
                            leading_zero: false,
                            need_digit: false,
                        };
                        true
                    }
                    b't' => {
                        self.mode = Mode::InLiteral {
                            target: b"true",
                            pos: 1,
                        };
                        true
                    }
                    b'f' => {
                        self.mode = Mode::InLiteral {
                            target: b"false",
                            pos: 1,
                        };
                        true
                    }
                    b'n' => {
                        self.mode = Mode::InLiteral {
                            target: b"null",
                            pos: 1,
                        };
                        true
                    }
                    _ => false,
                }
            }
        }
    }
}

/// Supported JSON field types for lightweight schema enforcement (`properties` / `type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonFieldType {
    String,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

/// Lightweight zero-dependency subset of JSON Schema (`required`, `properties.type`, `enum`).
#[derive(Debug, Clone, Default)]
pub struct JsonSchemaSubset {
    pub required: Vec<String>,
    pub types: Vec<(String, JsonFieldType)>,
    pub enums: Vec<(String, Vec<String>)>,
}

/// Validates a top-level JSON object against `schema` (`required`, `properties.type`, `enum`).
pub fn validate_json_schema_subset(json: &str, schema: &JsonSchemaSubset) -> Result<(), String> {
    let mut g = JsonConstraint::object();
    if !g.advance_str(json) || !g.is_complete() {
        return Err("invalid JSON object syntax".to_string());
    }
    let fields = parse_top_level_object_fields(json);
    for req in &schema.required {
        if !fields.iter().any(|(k, _)| k == req) {
            return Err(format!("missing required field '{req}'"));
        }
    }
    for (key, expected) in &schema.types {
        if let Some((_, raw)) = fields.iter().find(|(k, _)| k == key)
            && !matches_json_type(raw.trim(), *expected)
        {
            return Err(format!("field '{key}' does not match type {expected:?}"));
        }
    }
    for (key, allowed) in &schema.enums {
        if let Some((_, raw)) = fields.iter().find(|(k, _)| k == key) {
            let trimmed = raw.trim();
            let val = trimmed
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(trimmed);
            if !allowed.iter().any(|a| a == val) {
                return Err(format!(
                    "field '{key}' value '{val}' is not in allowed enum"
                ));
            }
        }
    }
    Ok(())
}

fn matches_json_type(val: &str, ty: JsonFieldType) -> bool {
    match ty {
        JsonFieldType::String => val.len() >= 2 && val.starts_with('"') && val.ends_with('"'),
        JsonFieldType::Number => val.parse::<f64>().is_ok_and(|n| n.is_finite()),
        JsonFieldType::Boolean => val == "true" || val == "false",
        JsonFieldType::Null => val == "null",
        JsonFieldType::Object => val.starts_with('{') && val.ends_with('}'),
        JsonFieldType::Array => val.starts_with('[') && val.ends_with(']'),
    }
}

fn parse_top_level_object_fields(json: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let trimmed = json.trim();
    let Some(inner) = trimmed.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        return out;
    };
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'"' {
            break;
        }
        let k_start = i + 1;
        i += 1;
        let mut esc = false;
        while i < bytes.len() {
            if esc {
                esc = false;
            } else if bytes[i] == b'\\' {
                esc = true;
            } else if bytes[i] == b'"' {
                break;
            }
            i += 1;
        }
        let key = inner[k_start..i].to_string();
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b':') {
            i += 1;
        }
        let v_start = i;
        let mut depth = 0usize;
        let mut in_str = false;
        esc = false;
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
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => depth = depth.saturating_sub(1),
                    b',' if depth == 0 => break,
                    _ => {}
                }
            }
            i += 1;
        }
        out.push((key, inner[v_start..i].to_string()));
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_json_objects_and_nested_values() {
        for sample in [
            "{}",
            r#"{"ok":true,"n":42,"x":-3.14e+2,"empty":null}"#,
            r#"{"arr":[1,"two\nline",{"u":"\u0041"}]}"#,
        ] {
            let mut g = JsonConstraint::object();
            assert!(g.advance_str(sample), "failed on valid sample: {sample}");
            assert!(g.is_complete(), "incomplete on valid sample: {sample}");
        }
    }

    #[test]
    fn test_rejects_invalid_json_and_masks_logits() {
        let mut g = JsonConstraint::object();
        assert!(!g.is_allowed_next_byte(b'['));
        assert!(!g.is_allowed_next_byte(b'"'));
        assert!(g.advance_str(r#"{"a":"#));

        let mut logits = [1.0f32, 2.0, 3.0, 4.0];
        let pieces = ["true", "hello", "123", "}"];
        let kept = g.mask_logits(&mut logits, &pieces);
        assert_eq!(kept, 2);
        assert!(logits[0].is_finite());
        assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
        assert!(logits[2].is_finite());
        assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
    }

    #[test]
    fn test_rollback_on_bad_chunk() {
        let mut g = JsonConstraint::object();
        assert!(g.advance_str(r#"{"k":"#));
        assert!(!g.advance_str("trux"));
        assert!(g.advance_str("true}"));
        assert!(g.is_complete());
    }

    #[test]
    fn test_rfc8259_number_and_trailing_comma_rejections() {
        for bad in [
            r#"{"a":1,}"#,
            r#"{"a":[1,]}"#,
            r#"{"a":007}"#,
            r#"{"a":1e+-2}"#,
            r#"{"a":1e+++2}"#,
        ] {
            let mut g = JsonConstraint::object();
            assert!(!g.advance_str(bad), "should reject invalid JSON: {bad}");
        }
        let mut num = JsonConstraint::any_value();
        assert!(num.advance_str("42"));
        assert!(num.is_complete());
        let mut zero_ok = JsonConstraint::any_value();
        assert!(zero_ok.advance_str("0.5"));
        assert!(zero_ok.is_complete());
    }

    #[test]
    fn test_mask_logits_matches_bruteforce_oracle() {
        let mut g = JsonConstraint::object();
        assert!(g.advance_str(r#"{"x":"#));
        let pieces = [
            "", " ", "{", "[", "}", "t", "f", "n", "1", "0", "-", "\"", "true", "trux", "false",
            "null", "123", "007", "0.5", "hello", ", ", "1e+2", "1e++",
        ];
        let mut fast = vec![1.0f32; pieces.len()];
        let kept_fast = g.mask_logits(&mut fast, &pieces);

        let mut kept_ref = 0usize;
        for (i, &p) in pieces.iter().enumerate() {
            let ok = !p.is_empty() && g.clone().advance_str(p);
            if ok {
                kept_ref += 1;
                assert!(fast[i].is_finite(), "expected valid token: {p:?}");
            } else {
                assert!(
                    fast[i].is_infinite() && fast[i].is_sign_negative(),
                    "expected masked token: {p:?}"
                );
            }
        }
        assert_eq!(kept_fast, kept_ref);
    }

    #[test]
    fn test_validate_json_schema_subset() {
        let schema = JsonSchemaSubset {
            required: vec!["name".to_string(), "role".to_string()],
            types: vec![
                ("name".to_string(), JsonFieldType::String),
                ("age".to_string(), JsonFieldType::Number),
                ("active".to_string(), JsonFieldType::Boolean),
                ("role".to_string(), JsonFieldType::String),
            ],
            enums: vec![(
                "role".to_string(),
                vec!["admin".to_string(), "user".to_string()],
            )],
        };
        assert!(
            validate_json_schema_subset(
                r#"{"name":"Alice","age":30,"active":true,"role":"admin"}"#,
                &schema
            )
            .is_ok()
        );
        assert!(
            validate_json_schema_subset(r#"{"name":"Alice","role":"guest"}"#, &schema).is_err()
        );
        assert!(validate_json_schema_subset(r#"{"name":"Alice"}"#, &schema).is_err());
        assert!(
            validate_json_schema_subset(
                r#"{"name":"Alice","age":"thirty","role":"user"}"#,
                &schema
            )
            .is_err()
        );
    }
}
