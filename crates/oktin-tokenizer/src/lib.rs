use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab_to_id: HashMap<String, u32>,
    id_to_vocab: HashMap<u32, String>,
    merges: HashMap<String, u32>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    uses_gpt2_space: bool,
}

impl BpeTokenizer {
    pub fn empty() -> Self {
        Self {
            vocab_to_id: HashMap::new(),
            id_to_vocab: HashMap::new(),
            merges: HashMap::new(),
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            uses_gpt2_space: false,
        }
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let content =
            fs::read_to_string(path).map_err(|e| format!("failed to read tokenizer.json: {e}"))?;
        Self::from_json_str(&content)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let root = oktin_loader::json_min::parse_json(json_str)
            .map_err(|e| format!("failed to parse tokenizer JSON: {e}"))?;
        let root_obj = root
            .as_object()
            .ok_or_else(|| "root is not an object".to_string())?;

        let model_obj = root_obj
            .get("model")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "missing 'model' in tokenizer.json".to_string())?;

        let vocab_cap = model_obj
            .get("vocab")
            .and_then(|v| v.as_object())
            .map_or(0, |v| v.len());
        let mut vocab_to_id = HashMap::with_capacity(vocab_cap);
        let mut id_to_vocab = HashMap::with_capacity(vocab_cap);

        if let Some(vocab_obj) = model_obj.get("vocab").and_then(|v| v.as_object()) {
            for (token, id_val) in vocab_obj {
                if let Some(id) = id_val.as_u64() {
                    let id_u32 = id as u32;
                    vocab_to_id.insert(token.clone(), id_u32);
                    id_to_vocab.insert(id_u32, token.clone());
                }
            }
        }

        let merges_cap = model_obj
            .get("merges")
            .and_then(|v| v.as_array())
            .map_or(0, |a| a.len());
        let mut merges = HashMap::with_capacity(merges_cap);
        if let Some(merges_arr) = model_obj.get("merges").and_then(|v| v.as_array()) {
            for (rank, merge_val) in merges_arr.iter().enumerate() {
                if let Some(s) = merge_val.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        let mut key = String::with_capacity(a.len() + 1 + b.len());
                        key.push_str(a);
                        key.push('\0');
                        key.push_str(b);
                        merges.insert(key, rank as u32);
                    }
                } else if let Some(pair_arr) = merge_val.as_array()
                    && pair_arr.len() == 2
                    && let (Some(a), Some(b)) = (pair_arr[0].as_str(), pair_arr[1].as_str())
                {
                    let mut key = String::with_capacity(a.len() + 1 + b.len());
                    key.push_str(a);
                    key.push('\0');
                    key.push_str(b);
                    merges.insert(key, rank as u32);
                }
            }
        }

        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut pad_token_id = None;

        if let Some(added) = root_obj.get("added_tokens").and_then(|v| v.as_array()) {
            for tok in added {
                if let Some(obj) = tok.as_object() {
                    let id = obj.get("id").and_then(|v| v.as_u64()).map(|n| n as u32);
                    let content = obj.get("content").and_then(|v| v.as_str());
                    if let (Some(id), Some(content)) = (id, content) {
                        vocab_to_id.insert(content.to_string(), id);
                        id_to_vocab.insert(id, content.to_string());
                        match content {
                            "<|im_start|>" | "<s>" | "<|begin_of_text|>" | "<bos>"
                                if bos_token_id.is_none() =>
                            {
                                bos_token_id = Some(id);
                            }
                            "<|im_end|>" | "<|endoftext|>" | "</s>" | "<|end_of_text|>"
                            | "<eos>" | "<|eot_id|>" | "<end_of_turn>" | "<|end|>"
                                if eos_token_id.is_none() =>
                            {
                                eos_token_id = Some(id);
                            }
                            "<|pad|>" | "<pad>" if pad_token_id.is_none() => {
                                pad_token_id = Some(id);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        let uses_gpt2_space = vocab_to_id.keys().any(|k| k.starts_with('Ġ'));

        Ok(Self {
            vocab_to_id,
            id_to_vocab,
            merges,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            uses_gpt2_space,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_to_id.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.vocab_to_id.is_empty() {
            // Fallback deterministik berbasis kata jika tidak ada tokenizer.json
            return text
                .split_whitespace()
                .map(|word| {
                    let mut h = 5381u32;
                    for b in word.bytes() {
                        h = ((h << 5).wrapping_add(h)).wrapping_add(b as u32);
                    }
                    h % 1000
                })
                .collect();
        }

        let uses_gpt2_space = self.uses_gpt2_space;

        // Split into chunks preserving leading space on words for GPT-2/Qwen2 byte-level BPE (`Ġ`)
        let mut tokens = Vec::new();
        let mut chunks: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == ' ' {
                if !cur.is_empty() {
                    chunks.push(cur);
                    cur = String::new();
                }
                if uses_gpt2_space {
                    cur.push(byte_to_gpt2_char(b' '));
                }
            } else if uses_gpt2_space {
                let mut buf = [0u8; 4];
                for b in ch.encode_utf8(&mut buf).as_bytes() {
                    cur.push(byte_to_gpt2_char(*b));
                }
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }

        let mut pair_key = String::with_capacity(64);
        for word in chunks {
            if let Some(&id) = self.vocab_to_id.get(&word) {
                tokens.push(id);
                continue;
            }

            // Byte/char piece segmentation
            let mut pieces: Vec<String> = word.chars().map(|c| c.to_string()).collect();
            loop {
                let mut best_idx = None;
                let mut best_rank = u32::MAX;
                for i in 0..pieces.len().saturating_sub(1) {
                    pair_key.clear();
                    pair_key.push_str(&pieces[i]);
                    pair_key.push('\0');
                    pair_key.push_str(&pieces[i + 1]);
                    if let Some(&rank) = self.merges.get(pair_key.as_str())
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }

                if let Some(idx) = best_idx {
                    let next = pieces.remove(idx + 1);
                    pieces[idx].push_str(&next);
                } else {
                    break;
                }
            }

            for p in pieces {
                if let Some(&id) = self.vocab_to_id.get(&p) {
                    tokens.push(id);
                } else {
                    // byte-fallback
                    for b in p.bytes() {
                        let hex = format!("<0x{b:02X}>");
                        if let Some(&id) = self.vocab_to_id.get(&hex) {
                            tokens.push(id);
                        }
                    }
                }
            }
        }

        tokens
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let uses_gpt2_space = self.uses_gpt2_space;
        let mut raw_bytes = Vec::new();
        for &tok in tokens {
            if Some(tok) == self.eos_token_id {
                break;
            }
            if let Some(piece) = self.id_to_vocab.get(&tok) {
                if (piece.starts_with("<|") && piece.ends_with("|>"))
                    || matches!(
                        piece.as_str(),
                        "<start_of_turn>"
                            | "<end_of_turn>"
                            | "<bos>"
                            | "<eos>"
                            | "<s>"
                            | "</s>"
                            | "<pad>"
                    )
                {
                    continue;
                }
                if piece.len() == 6
                    && piece.starts_with("<0x")
                    && piece.ends_with('>')
                    && let Ok(byte) = u8::from_str_radix(&piece[3..5], 16)
                {
                    raw_bytes.push(byte);
                    continue;
                }
                for ch in piece.chars() {
                    if !uses_gpt2_space && ch == '▁' {
                        raw_bytes.push(b' ');
                        continue;
                    }
                    if uses_gpt2_space && let Some(b) = gpt2_char_to_byte(ch) {
                        raw_bytes.push(b);
                        continue;
                    }
                    let mut buf = [0u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }

    pub fn encode_special(&self, token: &str) -> Option<u32> {
        self.vocab_to_id.get(token).copied()
    }

    pub fn has_special_tokens(&self, a: &str, b: &str) -> bool {
        self.vocab_to_id.contains_key(a) && self.vocab_to_id.contains_key(b)
    }

    /// Tokenizes prompt with special token recognition (e.g. `<|im_start|>`, `<|user|>`,
    /// `<start_of_turn>`, `<|start_header_id|>`). Only tokens present in the tokenizer
    /// vocabulary are matched as special IDs.
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        if self.vocab_to_id.is_empty() {
            return self.encode(text);
        }

        let mut out = Vec::new();
        let mut remaining = text;

        const SPECIALS: &[&str] = &[
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|pad|>",
            "<pad>",
            "<bos>",
            "<eos>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "<｜User｜>",
            "<｜Assistant｜>",
        ];

        while !remaining.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for &sp in SPECIALS {
                if !self.vocab_to_id.contains_key(sp) {
                    continue;
                }
                if let Some(pos) = remaining.find(sp) {
                    match earliest {
                        None => earliest = Some((pos, sp)),
                        Some((cur_pos, cur_sp))
                            if pos < cur_pos || (pos == cur_pos && sp.len() > cur_sp.len()) =>
                        {
                            earliest = Some((pos, sp));
                        }
                        _ => {}
                    }
                }
            }

            if let Some((pos, sp)) = earliest {
                if pos > 0 {
                    out.extend(self.encode(&remaining[..pos]));
                }
                if let Some(&id) = self.vocab_to_id.get(sp) {
                    out.push(id);
                }
                remaining = &remaining[pos + sp.len()..];
            } else {
                out.extend(self.encode(remaining));
                break;
            }
        }
        out
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }
}

fn byte_to_gpt2_char(b: u8) -> char {
    match b {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
        0x00..=0x20 => char::from_u32(256 + (b as u32)).unwrap_or(' '),
        0x7F..=0xA0 => char::from_u32(256 + 33 + ((b - 0x7F) as u32)).unwrap_or(' '),
        0xAD => char::from_u32(256 + 33 + (0xA1 - 0x7F)).unwrap_or(' '),
    }
}

fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let code = ch as u32;
    match code {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(code as u8),
        256..=288 => Some((code - 256) as u8),
        289..=322 => Some((code - 256 - 33 + 0x7F) as u8),
        323 => Some(0xAD),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_tokenizer_encode_decode() {
        let json_data = r#"{
            "model": {
                "vocab": {
                    "hello": 1,
                    "world": 2,
                    "h": 3,
                    "e": 4,
                    "l": 5,
                    "o": 6
                },
                "merges": [
                    "h e",
                    "he l",
                    "hel l",
                    "hell o"
                ]
            },
            "added_tokens": [
                {"id": 0, "content": "<s>"}
            ]
        }"#;

        let tok = BpeTokenizer::from_json_str(json_data).expect("tokenizer parse");
        let enc = tok.encode("hello world");
        assert_eq!(enc, vec![1, 2]);
        let dec = tok.decode(&enc);
        assert!(dec.contains("hello"));
        assert!(dec.contains("world"));
    }

    #[test]
    fn test_bpe_tokenizer_empty_and_bos_and_invalid_json() {
        let json_data = r#"{
            "model": {
                "vocab": { "a": 1, "b": 2 },
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<s>"}
            ]
        }"#;
        let tok = BpeTokenizer::from_json_str(json_data).expect("parse");
        assert!(tok.encode("").is_empty());
        assert_eq!(tok.bos_token_id(), Some(0));
        assert_eq!(tok.encode_special("<s>"), Some(0));
        assert_eq!(tok.encode_special("<missing>"), None);
        assert!(BpeTokenizer::from_json_str("{not valid json").is_err());
    }

    #[test]
    fn test_bpe_multistep_merge_and_gpt2_space() {
        let json_data = r#"{
            "model": {
                "vocab": {
                    "Ġ": 0,
                    "a": 1,
                    "b": 2,
                    "c": 3,
                    "ab": 4,
                    "abc": 5,
                    "Ġa": 6,
                    "Ġabc": 7
                },
                "merges": [
                    ["Ġ", "a"],
                    "a b",
                    "ab c",
                    "Ġa b",
                    "Ġab c"
                ]
            }
        }"#;
        let tok = BpeTokenizer::from_json_str(json_data).expect("parse");
        let enc = tok.encode("abc a");
        assert_eq!(enc, vec![5, 6]);
        assert_eq!(tok.decode(&enc), "abc a");
    }
}
