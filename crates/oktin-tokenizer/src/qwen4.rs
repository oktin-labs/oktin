//! Byte BPE and text-only Qwen4 / Flash Next chat wire formats.
//!
//! Flash Next uses the checkpoint's ByteLevel BPE merge order. Its NFC
//! normalizer and complete Unicode-category matching are not implemented here;
//! ASCII parity is verified, while other Unicode can produce different IDs.
use oktin_loader::json_min::{JsonValue, parse_json};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fs,
    path::Path,
};
pub const EOT: u32 = 248044;
pub const START: u32 = 248045;
pub const END: u32 = 248046;
pub const THINK: u32 = 248068;
pub const FINISH: u32 = 248069;
const VOCAB: usize = 248320;
const PRETOKENIZE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const FLASH_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const FLASH_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

fn field<'a>(value: &'a JsonValue, name: &str) -> Option<&'a JsonValue> {
    value.as_object()?.get(name)
}
fn token_id(value: &JsonValue) -> Result<u32, String> {
    value
        .as_f64()
        .filter(|&n| n >= 0. && n < VOCAB as f64 && n.fract() == 0.)
        .map(|n| n as u32)
        .ok_or_else(|| "invalid tokenizer token ID".into())
}
fn bytelevel(piece: &str) -> Result<Vec<u8>, String> {
    piece
        .chars()
        .map(|c| crate::gpt2_char_to_byte(c).ok_or_else(|| "invalid ByteLevel vocabulary".into()))
        .collect()
}
fn special_vocabulary(bytes: &[Vec<u8>]) -> Result<(), String> {
    for (id, text) in [
        (START, "<|im_start|>"),
        (END, "<|im_end|>"),
        (EOT, "<|endoftext|>"),
        (THINK, "<think>"),
        (FINISH, "</think>"),
    ] {
        if bytes[id as usize] != text.as_bytes() {
            return Err("wrong Qwen4 special vocabulary".into());
        }
    }
    Ok(())
}

fn flash_template(path: &Path) -> Result<(), String> {
    let template = fs::read(path.join("chat_template.jinja")).map_err(|e| e.to_string())?;
    // Compatibility fingerprint of the supplied RadixArk Flash Next template.
    // This is a version check, not an authenticity or integrity guarantee.
    let fingerprint = template.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    if template.len() != 8952 || fingerprint != 0x8b6b0871c5db260b {
        return Err("unsupported Flash Next chat template".into());
    }
    Ok(())
}

fn flash_preprocessor(root: &JsonValue) -> Result<(), String> {
    let pre = field(root, "pre_tokenizer").ok_or("missing Flash pre-tokenizer")?;
    let list = field(pre, "pretokenizers")
        .and_then(JsonValue::as_array)
        .ok_or("missing Flash pre-tokenizers")?;
    let [split, level] = list else {
        return Err("unsupported Flash pre-tokenizer sequence".into());
    };
    if field(pre, "type").and_then(JsonValue::as_str) != Some("Sequence")
        || field(split, "type").and_then(JsonValue::as_str) != Some("Split")
        || field(split, "pattern")
            .and_then(|v| field(v, "Regex"))
            .and_then(JsonValue::as_str)
            != Some(PRETOKENIZE)
        || field(split, "behavior").and_then(JsonValue::as_str) != Some("Isolated")
        || field(split, "invert").and_then(JsonValue::as_bool) != Some(false)
        || field(level, "type").and_then(JsonValue::as_str) != Some("ByteLevel")
        || field(level, "add_prefix_space").and_then(JsonValue::as_bool) != Some(false)
        || field(level, "use_regex").and_then(JsonValue::as_bool) != Some(false)
    {
        return Err("unsupported Flash pre-tokenizer".into());
    }
    if let Some(normalizer) = field(root, "normalizer")
        && !matches!(normalizer, JsonValue::Null)
        && field(normalizer, "type").and_then(JsonValue::as_str) != Some("NFC")
    {
        return Err("unsupported Flash normalizer".into());
    }
    Ok(())
}

fn unbase64(s: &str) -> Result<Vec<u8>, String> {
    let mut bits = 0u32;
    let mut left = 0;
    let mut out = Vec::new();
    for c in s.bytes() {
        let d = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return Err("invalid BPE alphabet".into()),
        };
        bits = (bits << 6) | d as u32;
        left += 6;
        if left >= 8 {
            left -= 8;
            out.push((bits >> left) as u8);
        }
    }
    if out.is_empty() || left >= 6 || bits & ((1 << left) - 1) != 0 {
        return Err("invalid BPE piece".into());
    }
    Ok(out)
}

fn letter(c: char) -> bool {
    c.is_alphabetic()
        || matches!(c,'\u{300}'..='\u{36f}'|'\u{1ab0}'..='\u{1aff}'|'\u{fe00}'..='\u{fe0f}')
}
fn newline(c: char) -> bool {
    matches!(c, '\n' | '\r')
}
fn take(s: &str, test: impl Fn(char) -> bool) -> usize {
    s.char_indices()
        .find(|(_, c)| !test(*c))
        .map_or(s.len(), |(i, _)| i)
}
// Qwen's pre-tokenizer includes one optional leading non-letter before
// words, contractions, single digits and runs of punctuation or whitespace.
fn piece_len(s: &str) -> usize {
    let mut chars = s.chars();
    let first = chars.next().unwrap();
    if first == '\'' {
        for tail in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if s.get(1..=tail.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(tail))
            {
                return 1 + tail.len();
            }
        }
    }
    if first.is_numeric() {
        return first.len_utf8();
    }
    if letter(first) {
        return take(s, letter);
    }
    let next = chars.next();
    if !newline(first) && next.is_some_and(letter) {
        return first.len_utf8() + take(&s[first.len_utf8()..], letter);
    }
    let punct = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();
    if punct(first) || (first == ' ' && next.is_some_and(punct)) {
        let prefix = usize::from(first == ' ');
        let n = prefix + take(&s[prefix..], punct);
        return n + take(&s[n..], newline);
    }
    let n = take(s, char::is_whitespace);
    if let Some(i) = s[..n].rfind(['\n', '\r']) {
        return i + 1;
    }
    if n == s.len() || n == first.len_utf8() {
        return n;
    }
    s[..n].char_indices().next_back().unwrap().0
}

pub struct Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    bytes: Vec<Vec<u8>>,
    longest: usize,
    merges: Option<HashMap<(u32, u32), u32>>,
    added: Vec<(String, u32)>,
}
impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let config =
            fs::read_to_string(path.join("tokenizer_config.json")).map_err(|e| e.to_string())?;
        let json = parse_json(&config)?;
        if field(&json, "tokenizer_class").and_then(JsonValue::as_str) == Some("Qwen2Tokenizer")
            || !path.join("tiktoken.model").is_file()
        {
            flash_template(path)?;
            let source =
                fs::read_to_string(path.join("tokenizer.json")).map_err(|e| e.to_string())?;
            return Self::from_flash_json(&source);
        }
        let file = fs::read_to_string(path.join("tiktoken.model")).map_err(|e| e.to_string())?;
        let mut ranks = HashMap::with_capacity(EOT as usize);
        let mut bytes = vec![Vec::new(); VOCAB];
        let mut longest = 1;
        for line in file.lines() {
            let (s, id) = line.split_once(' ').ok_or("malformed BPE line")?;
            let id: u32 = id.parse().map_err(|_| "invalid BPE rank")?;
            let b = unbase64(s)?;
            if id >= EOT || !bytes[id as usize].is_empty() || ranks.insert(b.clone(), id).is_some()
            {
                return Err("duplicate or out-of-range rank".into());
            }
            longest = longest.max(b.len());
            bytes[id as usize] = b;
        }
        if ranks.len() != EOT as usize || (0..=255u8).any(|b| !ranks.contains_key(&[b][..])) {
            return Err("incomplete Qwen4 BPE vocabulary".into());
        }
        let special = json
            .as_object()
            .and_then(|v| v.get("added_tokens_decoder"))
            .and_then(|v| v.as_object())
            .ok_or("missing special tokens")?;
        for (k, v) in special {
            let id: usize = k.parse().map_err(|_| "invalid special token")?;
            if !(EOT as usize..bytes.len()).contains(&id) {
                return Err("invalid special id".into());
            }
            bytes[id] = v
                .as_object()
                .and_then(|r| r.get("content"))
                .and_then(|x| x.as_str())
                .ok_or("missing special token text")?
                .as_bytes()
                .to_vec();
        }
        special_vocabulary(&bytes)?;
        Ok(Self {
            ranks,
            bytes,
            longest,
            merges: None,
            added: Vec::new(),
        })
    }
    fn from_flash_json(source: &str) -> Result<Self, String> {
        let root = parse_json(source)?;
        flash_preprocessor(&root)?;
        let model = field(&root, "model").ok_or("missing Flash BPE model")?;
        if field(model, "type").and_then(JsonValue::as_str) != Some("BPE")
            || field(model, "ignore_merges").and_then(JsonValue::as_bool) == Some(true)
            || field(model, "byte_fallback").and_then(JsonValue::as_bool) == Some(true)
            || field(model, "unk_token").is_some_and(|v| !matches!(v, JsonValue::Null))
            || ["continuing_subword_prefix", "end_of_word_suffix"]
                .iter()
                .any(|k| {
                    field(model, k)
                        .and_then(JsonValue::as_str)
                        .is_some_and(|s| !s.is_empty())
                })
            || field(model, "dropout").is_some_and(|v| !matches!(v, JsonValue::Null))
        {
            return Err("unsupported Flash BPE model".into());
        }
        let vocab = field(model, "vocab")
            .and_then(JsonValue::as_object)
            .ok_or("missing Flash BPE vocabulary")?;
        let mut ranks = HashMap::with_capacity(vocab.len());
        let mut bytes = vec![Vec::new(); VOCAB];
        let mut longest = 1;
        for (piece, id) in vocab {
            let id = token_id(id)?;
            let raw = bytelevel(piece)?;
            if raw.is_empty()
                || !bytes[id as usize].is_empty()
                || ranks.insert(raw.clone(), id).is_some()
            {
                return Err("duplicate or empty Flash BPE token".into());
            }
            longest = longest.max(raw.len());
            bytes[id as usize] = raw;
        }
        if (0..=255u8).any(|b| !ranks.contains_key(&[b][..])) {
            return Err("incomplete Flash ByteLevel alphabet".into());
        }
        let entries = field(model, "merges")
            .and_then(JsonValue::as_array)
            .ok_or("missing Flash BPE merges")?;
        let mut merges = HashMap::with_capacity(entries.len());
        for (rank, entry) in entries.iter().enumerate() {
            let (left, right) = if let Some(s) = entry.as_str() {
                s.split_once(' ').ok_or("invalid Flash BPE merge")?
            } else if let Some([a, b]) = entry.as_array() {
                (
                    a.as_str().ok_or("invalid merge token")?,
                    b.as_str().ok_or("invalid merge token")?,
                )
            } else {
                return Err("invalid Flash BPE merge".into());
            };
            let a = token_id(vocab.get(left).ok_or("missing merge token")?)?;
            let b = token_id(vocab.get(right).ok_or("missing merge token")?)?;
            let mut merged = bytes[a as usize].clone();
            merged.extend_from_slice(&bytes[b as usize]);
            if !ranks.contains_key(&merged) || merges.insert((a, b), rank as u32).is_some() {
                return Err("invalid or duplicate Flash BPE merge".into());
            }
        }
        let mut added = Vec::new();
        for entry in field(&root, "added_tokens")
            .and_then(JsonValue::as_array)
            .ok_or("missing Flash added tokens")?
        {
            let id = token_id(field(entry, "id").ok_or("missing added token ID")?)?;
            let text = field(entry, "content")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
                .ok_or("invalid added token")?;
            if ["single_word", "lstrip", "rstrip", "normalized"]
                .iter()
                .any(|k| field(entry, k).and_then(JsonValue::as_bool) == Some(true))
                || !bytes[id as usize].is_empty()
                || added.iter().any(|(s, _)| s == text)
            {
                return Err("unsupported Flash added token".into());
            }
            bytes[id as usize] = text.as_bytes().to_vec();
            added.push((text.to_owned(), id));
        }
        special_vocabulary(&bytes)?;
        Ok(Self {
            ranks,
            bytes,
            longest,
            merges: Some(merges),
            added,
        })
    }
    pub fn is_flash(&self) -> bool {
        self.merges.is_some()
    }
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).map(Vec::as_slice)
    }
    fn piece(&self, s: &[u8], out: &mut Vec<u32>) {
        if self.merges.is_none()
            && let Some(id) = self.ranks.get(s)
        {
            out.push(*id);
            return;
        }
        let n = s.len();
        let mut next: Vec<_> = (1..=n + 1).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |i: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            if i >= n || next[i] >= n {
                return;
            }
            let end = next[next[i]];
            let rank = if let Some(merges) = &self.merges {
                let a = self.ranks.get(&s[i..next[i]]);
                let b = self.ranks.get(&s[next[i]..end]);
                a.zip(b).and_then(|(&a, &b)| merges.get(&(a, b))).copied()
            } else {
                self.ranks.get(&s[i..end]).copied()
            };
            if end - i <= self.longest
                && let Some(rank) = rank
            {
                heap.push(Reverse((rank, i, end)));
            }
        };
        for i in 0..n {
            push(i, &next, &mut heap)
        }
        while let Some(Reverse((_, i, end))) = heap.pop() {
            let mid = next[i];
            if mid >= n || next[mid] != end {
                continue;
            }
            next[i] = end;
            next[mid] = n;
            prev[end] = i;
            push(prev[i], &next, &mut heap);
            push(i, &next, &mut heap);
        }
        let mut i = 0;
        while i < n {
            out.push(self.ranks[&s[i..next[i]]]);
            i = next[i];
        }
    }
    fn ordinary(&self, mut text: &str, out: &mut Vec<u32>) {
        while !text.is_empty() {
            let n = piece_len(text);
            self.piece(&text.as_bytes()[..n], out);
            text = &text[n..];
        }
    }
    pub fn encode(&self, mut text: &str, out: &mut Vec<u32>) {
        if !self.is_flash() {
            self.ordinary(text, out);
            return;
        }
        while !text.is_empty() {
            let next = self
                .added
                .iter()
                .filter_map(|(s, id)| text.find(s).map(|pos| (pos, s, id)))
                .min_by_key(|(pos, s, _)| (*pos, Reverse(s.len())));
            let Some((pos, token, &id)) = next else {
                self.ordinary(text, out);
                break;
            };
            self.ordinary(&text[..pos], out);
            out.push(id);
            text = &text[pos + token.len()..];
        }
    }
    fn flash_chat(&self, turns: &[(&str, &str, &str)], effort: &str) -> Result<Vec<u32>, String> {
        let instructions = match effort {
            "off" | "medium" => "",
            "low" => FLASH_LOW,
            "xhigh" => FLASH_XHIGH,
            _ => {
                return Err("Flash Next reasoning effort must be off, low, medium or xhigh".into());
            }
        };
        if !turns.iter().any(|(role, text, _)| {
            let text = text.trim();
            *role == "user"
                && !(text.starts_with("<tool_response>") && text.ends_with("</tool_response>"))
        }) {
            return Err("No user query found in messages.".into());
        }
        let mut wire = String::new();
        let system = turns
            .first()
            .filter(|(r, _, _)| *r == "system")
            .map_or("", |(_, text, _)| text.trim());
        if !instructions.is_empty() || !system.is_empty() {
            wire.push_str("<|im_start|>system\n");
            wire.push_str(instructions);
            if !instructions.is_empty() && !system.is_empty() {
                wire.push_str("\n\n");
            }
            wire.push_str(system);
            wire.push_str("<|im_end|>\n");
        }
        for (i, &(role, text, reason)) in turns.iter().enumerate() {
            let text = text.trim();
            match role {
                "system" if i == 0 => {}
                "system" => return Err("System message must be at the beginning.".into()),
                "user" => {
                    wire.push_str("<|im_start|>user\n");
                    wire.push_str(text);
                    wire.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    wire.push_str("<|im_start|>assistant\n<think>\n");
                    wire.push_str(reason.trim());
                    wire.push_str("\n</think>\n\n");
                    wire.push_str(text);
                    wire.push_str("<|im_end|>\n");
                }
                "tool" => {
                    if i > 0 && turns[i - 1].0 != "tool" {
                        wire.push_str("<|im_start|>user");
                    }
                    wire.push_str("\n<tool_response>\n");
                    wire.push_str(text);
                    wire.push_str("\n</tool_response>");
                    if turns.get(i + 1).is_none_or(|t| t.0 != "tool") {
                        wire.push_str("<|im_end|>\n");
                    }
                }
                _ => return Err("unsupported role".into()),
            }
        }
        wire.push_str("<|im_start|>assistant\n<think>\n");
        if effort == "off" {
            wire.push_str("\n</think>\n\n");
        }
        let mut ids = Vec::new();
        self.encode(&wire, &mut ids);
        Ok(ids)
    }
    pub fn chat(&self, turns: &[(&str, &str, &str)], effort: &str) -> Result<Vec<u32>, String> {
        if self.is_flash() {
            return self.flash_chat(turns, effort);
        }
        if !matches!(effort, "off" | "low" | "high" | "xhigh") {
            return Err("invalid reasoning effort".into());
        }
        let mut tokens = Vec::new();
        let intro = format!("Reasoning effort is set to {effort}.");
        for (role, text, reason) in
            std::iter::once(("system", intro.as_str(), "")).chain(turns.iter().copied())
        {
            if !matches!(role, "system" | "user" | "assistant" | "tool") {
                return Err("unsupported role".into());
            }
            tokens.push(START);
            self.encode(role, &mut tokens);
            self.encode("\n", &mut tokens);
            if role == "assistant" {
                tokens.push(THINK);
                self.encode(reason.trim(), &mut tokens);
                tokens.push(FINISH);
                self.encode(text.trim(), &mut tokens);
            } else {
                self.encode(text, &mut tokens)
            }
            tokens.push(END);
            self.encode("\n", &mut tokens);
        }
        tokens.push(START);
        self.encode("assistant\n", &mut tokens);
        tokens.push(THINK);
        if effort == "off" {
            tokens.push(FINISH)
        }
        Ok(tokens)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn flash_json() -> String {
        let mut vocab = (0..=255u8)
            .map(|b| {
                let c = (0..=511)
                    .filter_map(char::from_u32)
                    .find(|&c| crate::gpt2_char_to_byte(c) == Some(b))
                    .unwrap();
                let s = c.to_string().replace('\\', "\\\\").replace('"', "\\\"");
                format!("\"{s}\":{b}")
            })
            .collect::<Vec<_>>();
        vocab.extend(["\"ab\":256", "\"bc\":257", "\"abc\":258"].map(str::to_owned));
        let special = [
            (EOT, "<|endoftext|>"),
            (START, "<|im_start|>"),
            (END, "<|im_end|>"),
            (THINK, "<think>"),
            (FINISH, "</think>"),
        ]
        .map(|(id, content)| format!(r#"{{"id":{id},"content":"{content}","special":true}}"#))
        .join(",");
        let pattern = PRETOKENIZE.replace('\\', "\\\\");
        format!(
            r#"{{"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":"{pattern}"}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}}]}},"model":{{"type":"BPE","vocab":{{{}}},"merges":[["b","c"],"a b",["ab","c"]]}},"added_tokens":[{special}]}}"#,
            vocab.join(",")
        )
    }

    #[test]
    fn flash_bytelevel_uses_merge_order_and_added_tokens() {
        let t = Tokenizer::from_flash_json(&flash_json()).unwrap();
        assert!(t.is_flash());
        let mut ids = Vec::new();
        t.encode("abc<think>ab Привет🙂", &mut ids);
        assert_eq!(&ids[..4], &[b'a' as u32, 257, THINK, 256]);
        let decoded = ids
            .iter()
            .flat_map(|&id| t.bytes(id).unwrap().iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(decoded, "abc<think>ab Привет🙂".as_bytes());
    }

    #[test]
    fn flash_rejects_bad_merge_pairs() {
        let json = flash_json().replace("[\"ab\",\"c\"]", "[\"missing\",\"c\"]");
        assert!(Tokenizer::from_flash_json(&json).is_err());
    }

    fn decoded(t: &Tokenizer, ids: &[u32]) -> String {
        String::from_utf8(
            ids.iter()
                .flat_map(|&id| t.bytes(id).unwrap().to_vec())
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn flash_chat_matches_text_template() {
        let t = Tokenizer::from_flash_json(&flash_json()).unwrap();
        let turns = [
            ("system", "  Be precise.  ", ""),
            ("user", " Ping ", ""),
            ("assistant", " Pong ", " First check. "),
            ("tool", " one ", ""),
            ("tool", " two ", ""),
            ("user", " Again ", ""),
        ];
        assert_eq!(
            decoded(&t, &t.chat(&turns, "off").unwrap()),
            concat!(
                "<|im_start|>system\nBe precise.<|im_end|>\n",
                "<|im_start|>user\nPing<|im_end|>\n",
                "<|im_start|>assistant\n<think>\nFirst check.\n</think>\n\nPong<|im_end|>\n",
                "<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n",
                "<|im_start|>user\nAgain<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        );
        let user = [("user", " Ping ", "")];
        assert_eq!(
            decoded(&t, &t.chat(&user, "medium").unwrap()),
            "<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        let low = decoded(&t, &t.chat(&user, "low").unwrap());
        assert!(low.starts_with("<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n"));
        assert!(t.chat(&user, "high").is_err());
        assert!(t.chat(&[("assistant", "answer", "")], "off").is_err());
        assert!(
            t.chat(&[("user", "Q", ""), ("system", "S", "")], "off")
                .is_err()
        );
    }

    #[test]
    fn flash_snapshot_when_supplied() {
        let Some(path) = std::env::var_os("OKTIN_FLASH_TOKENIZER_FIXTURE") else {
            return;
        };
        let t = Tokenizer::load(Path::new(&path)).unwrap();
        let prompt = "Problem 0. Write a full Python async job queue with tests and detailed documentation. Include at least 100 lines of code.";
        let ids = t.chat(&[("user", prompt, "")], "off").unwrap();
        // Frozen Transformers fixture count recorded in the supplied Qwen3.8
        // benchmark bundle. Its template ends with two newlines after </think>.
        assert_eq!(ids.len(), 40);
        assert_eq!(
            decoded(&t, &ids),
            format!(
                "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        );
        eprintln!("flash snapshot speed0 token IDs: {ids:?}");
    }

    #[test]
    fn boundaries() {
        for (s, p) in [
            (" Привет!", " Привет"),
            ("123", "1"),
            ("'RE!", "'RE"),
            ("  word", " "),
            ("...\nhello", "...\n"),
            ("你好，", "你好"),
        ] {
            assert_eq!(&s[..piece_len(s)], p)
        }
        assert_eq!(unbase64("SGk=").unwrap(), b"Hi");
        assert!(unbase64("!").is_err());
    }
    #[test]
    fn merge_leftmost_minimum() {
        let ranks = [("a", 0), ("b", 1), ("ba", 2), ("ab", 3), ("aba", 4)]
            .into_iter()
            .map(|(s, i)| (s.as_bytes().to_vec(), i))
            .collect();
        let t = Tokenizer {
            ranks,
            bytes: vec![],
            longest: 3,
            merges: None,
            added: Vec::new(),
        };
        let mut ids = Vec::new();
        t.encode("ababa", &mut ids);
        assert_eq!(ids, [4, 2]);
    }
}
