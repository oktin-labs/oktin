use oktin_core::BpeTokenizer;
use std::fmt;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

pub const KV_BLOCK_SIZE: usize = 16;
pub const DEFAULT_PROJECT_RULES_MAX_BYTES: usize = 8192;
pub const COMPACT_THRESHOLD_PCT: f64 = 78.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "system" => Role::System,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => Role::User,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn {
    pub role: Role,
    pub content: String,
    pub token_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedFile {
    pub path: String,
    pub content_hash: u64,
    pub content: String,
    pub token_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactSummary {
    pub intent: String,
    pub decisions: Vec<String>,
    pub changed_files: Vec<String>,
    pub next_steps: Vec<String>,
}

impl CompactSummary {
    pub fn is_empty(&self) -> bool {
        self.intent.is_empty()
            && self.decisions.is_empty()
            && self.changed_files.is_empty()
            && self.next_steps.is_empty()
    }

    pub fn render(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut out = String::from("[COMPACTED_CONTEXT]\n");
        if !self.intent.is_empty() {
            out.push_str(&format!("Intent: {}\n", self.intent));
        }
        if !self.decisions.is_empty() {
            out.push_str("Decisions:\n");
            for d in &self.decisions {
                out.push_str(&format!("- {d}\n"));
            }
        }
        if !self.changed_files.is_empty() {
            out.push_str("Changed Files:\n");
            for f in &self.changed_files {
                out.push_str(&format!("- {f}\n"));
            }
        }
        if !self.next_steps.is_empty() {
            out.push_str("Next Steps:\n");
            for s in &self.next_steps {
                out.push_str(&format!("- {s}\n"));
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BudgetMeter {
    pub system_tokens: usize,
    pub project_rules_tokens: usize,
    pub pinned_files_tokens: usize,
    pub summary_tokens: usize,
    pub history_tokens: usize,
    pub active_prompt_tokens: usize,
    pub total_tokens: usize,
    pub max_budget_tokens: usize,
}

impl BudgetMeter {
    pub fn usage_pct(&self) -> f64 {
        if self.max_budget_tokens == 0 {
            return 100.0;
        }
        ((self.total_tokens as f64) / (self.max_budget_tokens as f64)) * 100.0
    }

    pub fn needs_compaction(&self) -> bool {
        self.usage_pct() >= COMPACT_THRESHOLD_PCT
    }

    pub fn remaining_tokens(&self) -> usize {
        self.max_budget_tokens.saturating_sub(self.total_tokens)
    }
}

#[derive(Debug, Clone)]
pub struct AssembledContext {
    /// Static prefix tokens (System + Project Rules + Pinned Files), aligned to `KV_BLOCK_SIZE` (16)
    pub static_prefix_tokens: Vec<u32>,
    /// Dynamic tail tokens (Summary + History + Active Prompt)
    pub dynamic_tokens: Vec<u32>,
    /// Combined token sequence ready for `TransformerEngine::forward`
    pub full_tokens: Vec<u32>,
    /// Exact number of leading tokens belonging to the KV-pinned static prefix
    pub pinned_prefix_len: usize,
    pub text_prompt: String,
    pub meter: BudgetMeter,
}

#[derive(Debug)]
pub enum ContextError {
    Io(io::Error),
    FileTooLarge { path: String, size: usize },
    DuplicateFile(String),
    NotFound(String),
    CircuitBreakerTripped { error: String, count: usize },
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContextError::Io(e) => write!(f, "context I/O error: {e}"),
            ContextError::FileTooLarge { path, size } => {
                write!(f, "file '{path}' too large ({size} bytes)")
            }
            ContextError::DuplicateFile(path) => write!(f, "file '{path}' already attached"),
            ContextError::NotFound(path) => write!(f, "file '{path}' not attached"),
            ContextError::CircuitBreakerTripped { error, count } => {
                write!(
                    f,
                    "circuit breaker tripped after {count} repeated errors: {error}"
                )
            }
        }
    }
}

impl std::error::Error for ContextError {}

impl From<io::Error> for ContextError {
    fn from(value: io::Error) -> Self {
        ContextError::Io(value)
    }
}

#[derive(Debug, Clone)]
pub struct CircuitBreaker {
    max_repeats: usize,
    last_error: Option<String>,
    repeat_count: usize,
}

impl CircuitBreaker {
    pub fn new(max_repeats: usize) -> Self {
        Self {
            max_repeats: max_repeats.max(1),
            last_error: None,
            repeat_count: 0,
        }
    }

    pub fn record_error(&mut self, err: &str) -> Result<(), ContextError> {
        if self.last_error.as_deref() == Some(err) {
            self.repeat_count += 1;
        } else {
            self.last_error = Some(err.to_string());
            self.repeat_count = 1;
        }
        if self.repeat_count >= self.max_repeats {
            return Err(ContextError::CircuitBreakerTripped {
                error: err.to_string(),
                count: self.repeat_count,
            });
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.last_error = None;
        self.repeat_count = 0;
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn fallback_encode(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .map(|w| (fnv1a64(w.as_bytes()) as u32).max(1))
        .collect()
}

pub struct ContextManager {
    tokenizer: Option<BpeTokenizer>,
    pad_token_id: u32,
    max_budget_tokens: usize,
    system_prompt: String,
    project_rules: String,
    pinned_files: Vec<PinnedFile>,
    summary: CompactSummary,
    turns: Vec<ChatTurn>,
    max_file_bytes: usize,
    circuit_breaker: CircuitBreaker,
}

impl ContextManager {
    pub fn new(max_budget_tokens: usize, tokenizer: Option<BpeTokenizer>) -> Self {
        let pad_token_id = tokenizer
            .as_ref()
            .and_then(|t| t.pad_token_id())
            .unwrap_or(0);
        Self {
            tokenizer,
            pad_token_id,
            max_budget_tokens: max_budget_tokens.max(KV_BLOCK_SIZE * 2),
            system_prompt: String::new(),
            project_rules: String::new(),
            pinned_files: Vec::new(),
            summary: CompactSummary::default(),
            turns: Vec::new(),
            max_file_bytes: 256 * 1024,
            circuit_breaker: CircuitBreaker::new(3),
        }
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        match &self.tokenizer {
            Some(tok) => tok.encode(text),
            None => fallback_encode(text),
        }
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenize(text).len()
    }

    pub fn set_system_prompt(&mut self, prompt: &str) {
        self.system_prompt = prompt.to_string();
    }

    /// Loads `OKTIN.md` or `AGENTS.md` from `workspace_dir` (if present), capped at `DEFAULT_PROJECT_RULES_MAX_BYTES`.
    pub fn load_project_rules<P: AsRef<Path>>(
        &mut self,
        workspace_dir: P,
    ) -> Result<Option<PathBuf>, ContextError> {
        let dir = workspace_dir.as_ref();
        for candidate in ["OKTIN.md", "AGENTS.md"] {
            let p = dir.join(candidate);
            if p.is_file() {
                let raw = fs::read_to_string(&p)?;
                let capped = if raw.len() > DEFAULT_PROJECT_RULES_MAX_BYTES {
                    let mut end = DEFAULT_PROJECT_RULES_MAX_BYTES;
                    while end > 0 && !raw.is_char_boundary(end) {
                        end -= 1;
                    }
                    format!("{}\n[truncated]", &raw[..end])
                } else {
                    raw
                };
                self.project_rules = capped;
                return Ok(Some(p));
            }
        }
        Ok(None)
    }

    /// Attaches a file to the KV-pinned static prefix (`/add` or `@file`).
    /// Deduplicates by path and content hash.
    pub fn add_file<P: AsRef<Path>>(&mut self, path: P) -> Result<&PinnedFile, ContextError> {
        let path_ref = path.as_ref();
        let path_str = path_ref.to_string_lossy().to_string();
        let content = fs::read_to_string(path_ref)?;
        if content.len() > self.max_file_bytes {
            return Err(ContextError::FileTooLarge {
                path: path_str,
                size: content.len(),
            });
        }

        let hash = fnv1a64(content.as_bytes());
        if self
            .pinned_files
            .iter()
            .any(|f| f.path == path_str && f.content_hash == hash)
        {
            return Err(ContextError::DuplicateFile(path_str));
        }

        // If same path was updated on disk, replace it
        self.pinned_files.retain(|f| f.path != path_str);

        let token_count = self.count_tokens(&content);
        self.pinned_files.push(PinnedFile {
            path: path_str,
            content_hash: hash,
            content,
            token_count,
        });
        Ok(self.pinned_files.last().expect("just pushed"))
    }

    /// Detaches a file from context (`/drop`).
    pub fn drop_file(&mut self, path: &str) -> Result<(), ContextError> {
        let before = self.pinned_files.len();
        self.pinned_files.retain(|f| f.path != path);
        if self.pinned_files.len() == before {
            return Err(ContextError::NotFound(path.to_string()));
        }
        Ok(())
    }

    /// Parses `@file` references from user prompt and attaches any existing files.
    pub fn attach_at_files(&mut self, prompt: &str, base_dir: &Path) -> Vec<String> {
        let mut attached = Vec::new();
        for token in prompt.split_whitespace() {
            if let Some(rel) = token.strip_prefix('@') {
                let clean = rel.trim_end_matches(|c: char| ",.;:!?)\"'".contains(c));
                if clean.is_empty() {
                    continue;
                }
                let candidate = base_dir.join(clean);
                if candidate.is_file() && self.add_file(&candidate).is_ok() {
                    attached.push(candidate.to_string_lossy().to_string());
                }
            }
        }
        attached
    }

    pub fn push_turn(&mut self, role: Role, content: &str) {
        let token_count = self.count_tokens(content);
        self.turns.push(ChatTurn {
            role,
            content: content.to_string(),
            token_count,
        });
    }

    pub fn clear_history(&mut self) {
        self.turns.clear();
        self.summary = CompactSummary::default();
    }

    pub fn pinned_files(&self) -> &[PinnedFile] {
        &self.pinned_files
    }

    pub fn turns(&self) -> &[ChatTurn] {
        &self.turns
    }

    pub fn append_to_last_turn(&mut self, delta: &str) {
        if let Some(last) = self.turns.last_mut() {
            last.content.push_str(delta);
            last.token_count = last.content.split_whitespace().count().max(1);
        }
    }

    pub fn summary(&self) -> &CompactSummary {
        &self.summary
    }

    pub fn circuit_breaker_mut(&mut self) -> &mut CircuitBreaker {
        &mut self.circuit_breaker
    }

    pub fn meter(&self, active_prompt: &str) -> BudgetMeter {
        let system_tokens = self.count_tokens(&self.system_prompt);
        let project_rules_tokens = self.count_tokens(&self.project_rules);
        let pinned_files_tokens: usize = self.pinned_files.iter().map(|f| f.token_count).sum();
        let summary_text = self.summary.render();
        let summary_tokens = self.count_tokens(&summary_text);
        let history_tokens: usize = self.turns.iter().map(|t| t.token_count).sum();
        let active_prompt_tokens = self.count_tokens(active_prompt);

        let raw_static = system_tokens + project_rules_tokens + pinned_files_tokens;
        let aligned_static = if raw_static == 0 {
            0
        } else {
            raw_static.div_ceil(KV_BLOCK_SIZE) * KV_BLOCK_SIZE
        };

        let total_tokens = aligned_static + summary_tokens + history_tokens + active_prompt_tokens;

        BudgetMeter {
            system_tokens,
            project_rules_tokens,
            pinned_files_tokens,
            summary_tokens,
            history_tokens,
            active_prompt_tokens,
            total_tokens,
            max_budget_tokens: self.max_budget_tokens,
        }
    }

    /// Two-pass context assembly:
    /// Pass 1: Static prefix (system, project rules, pinned files), aligned to `KV_BLOCK_SIZE` (16).
    /// Pass 2: Dynamic tail (anchored summary, history, active prompt).
    pub fn assemble(&self, active_prompt: &str) -> AssembledContext {
        let mut static_text = String::new();
        if !self.system_prompt.is_empty() {
            static_text.push_str(&format!("[SYSTEM]\n{}\n", self.system_prompt));
        }
        if !self.project_rules.is_empty() {
            static_text.push_str(&format!("[PROJECT_RULES]\n{}\n", self.project_rules));
        }
        for f in &self.pinned_files {
            static_text.push_str(&format!("[FILE: {}]\n{}\n", f.path, f.content));
        }

        let mut static_prefix_tokens = self.tokenize(&static_text);
        if !static_prefix_tokens.is_empty() {
            let aligned_len = static_prefix_tokens.len().div_ceil(KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
            static_prefix_tokens.resize(aligned_len, self.pad_token_id);
        }

        let mut dynamic_text = String::new();
        let summary_rendered = self.summary.render();
        if !summary_rendered.is_empty() {
            dynamic_text.push_str(&summary_rendered);
        }
        for t in &self.turns {
            dynamic_text.push_str(&format!("[{}]: {}\n", t.role.as_str(), t.content));
        }
        if !active_prompt.is_empty() {
            dynamic_text.push_str(&format!("[user]: {active_prompt}\n"));
        }

        let dynamic_tokens = self.tokenize(&dynamic_text);

        let mut full_tokens = Vec::with_capacity(static_prefix_tokens.len() + dynamic_tokens.len());
        full_tokens.extend_from_slice(&static_prefix_tokens);
        full_tokens.extend_from_slice(&dynamic_tokens);

        let text_prompt = format!("{static_text}{dynamic_text}");
        let meter = self.meter(active_prompt);

        AssembledContext {
            pinned_prefix_len: static_prefix_tokens.len(),
            static_prefix_tokens,
            dynamic_tokens,
            full_tokens,
            text_prompt,
            meter,
        }
    }

    /// Anchored iterative summarization (`/compact`):
    /// Preserves structured `intent`, `decisions`, `changed_files`, `next_steps`
    /// while trimming older turns beyond `keep_recent_turns` and clearing oversized tool outputs.
    pub fn compact(&mut self, keep_recent_turns: usize, spill_dir: Option<&Path>) -> usize {
        if self.turns.len() <= keep_recent_turns {
            return 0;
        }
        let split_idx = self.turns.len() - keep_recent_turns;
        let drained: Vec<ChatTurn> = self.turns.drain(..split_idx).collect();
        let removed_count = drained.len();

        for (idx, turn) in drained.iter().enumerate() {
            let lower = turn.content.to_lowercase();

            if turn.role == Role::User && self.summary.intent.is_empty() {
                let first_line = turn.content.lines().next().unwrap_or("").trim();
                if !first_line.is_empty() {
                    self.summary.intent = first_line.chars().take(160).collect();
                }
            }

            if turn.role == Role::Tool && turn.content.len() > 512 {
                if let Some(dir) = spill_dir {
                    let _ = fs::create_dir_all(dir);
                    let spill_path = dir.join(format!("tool_output_{idx}.log"));
                    let _ = fs::write(&spill_path, &turn.content);
                }
                continue;
            }

            for line in turn.content.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let l = trimmed.to_lowercase();
                if l.contains("decision:") || l.contains("decided:") || l.contains("keputusan:") {
                    let val: String = trimmed.chars().take(160).collect();
                    if !self.summary.decisions.contains(&val) {
                        self.summary.decisions.push(val);
                    }
                }
                if l.contains("next:") || l.contains("todo:") || l.contains("langkah berikutnya:") {
                    let val: String = trimmed.chars().take(160).collect();
                    if !self.summary.next_steps.contains(&val) {
                        self.summary.next_steps.push(val);
                    }
                }
            }

            // Detect modified file paths mentioned in turns
            for word in turn.content.split_whitespace() {
                let clean = word.trim_matches(|c: char| "`\"',.;:()[]".contains(c));
                if (clean.contains('/') || clean.ends_with(".rs") || clean.ends_with(".md"))
                    && (lower.contains("edit")
                        || lower.contains("create")
                        || lower.contains("update")
                        || lower.contains("modify")
                        || lower.contains("ubah")
                        || lower.contains("buat")
                        || clean.ends_with(".rs"))
                {
                    let val = clean.to_string();
                    if !self.summary.changed_files.contains(&val) {
                        self.summary.changed_files.push(val);
                    }
                }
            }
        }

        // Attach currently pinned files into changed_files awareness if relevant
        for f in &self.pinned_files {
            if !self.summary.changed_files.contains(&f.path) {
                self.summary.changed_files.push(f.path.clone());
            }
        }

        removed_count
    }

    pub fn save_session_jsonl<P: AsRef<Path>>(&self, path: P) -> Result<(), ContextError> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = fs::File::create(p)?;
        let write_rec = |file: &mut fs::File, kind: &str, a: &str, b: &str| -> io::Result<()> {
            writeln!(
                file,
                r#"{{"kind":"{}","a":"{}","b":"{}"}}"#,
                escape_json(kind),
                escape_json(a),
                escape_json(b)
            )
        };

        write_rec(&mut file, "system", &self.system_prompt, "")?;
        if !self.summary.intent.is_empty() {
            write_rec(&mut file, "summary_intent", &self.summary.intent, "")?;
        }
        for d in &self.summary.decisions {
            write_rec(&mut file, "summary_decision", d, "")?;
        }
        for f in &self.summary.changed_files {
            write_rec(&mut file, "summary_file", f, "")?;
        }
        for s in &self.summary.next_steps {
            write_rec(&mut file, "summary_next", s, "")?;
        }
        for t in &self.turns {
            write_rec(&mut file, "turn", t.role.as_str(), &t.content)?;
        }
        Ok(())
    }

    pub fn load_session_jsonl<P: AsRef<Path>>(&mut self, path: P) -> Result<usize, ContextError> {
        let file = fs::File::open(path)?;
        let reader = io::BufReader::new(file);
        self.turns.clear();
        self.summary = CompactSummary::default();
        let mut loaded = 0usize;

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let kind = extract_field(&line, "kind").unwrap_or_default();
            let a = extract_field(&line, "a").unwrap_or_default();
            let b = extract_field(&line, "b").unwrap_or_default();
            match kind.as_str() {
                "system" => self.system_prompt = a,
                "summary_intent" => self.summary.intent = a,
                "summary_decision" => self.summary.decisions.push(a),
                "summary_file" => self.summary.changed_files.push(a),
                "summary_next" => self.summary.next_steps.push(a),
                "turn" => {
                    self.push_turn(Role::parse(&a), &b);
                    loaded += 1;
                }
                _ => {}
            }
        }
        Ok(loaded)
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn extract_field(line: &str, key: &str) -> Option<String> {
    let needle = format!(r#""{key}":"#);
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start();
    let inner = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("oktin_ctx_{tag}_{nanos}"));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn test_kv_aware_prefix_pinning_aligned_to_block_16() {
        let mut ctx = ContextManager::new(512, None);
        ctx.set_system_prompt("You are Oktin, a fast local AI assistant.");
        let first = ctx.assemble("Hello");
        assert_eq!(first.pinned_prefix_len % KV_BLOCK_SIZE, 0);
        assert!(first.pinned_prefix_len >= KV_BLOCK_SIZE);

        ctx.push_turn(Role::User, "What is Rust?");
        ctx.push_turn(Role::Assistant, "A systems programming language.");
        let second = ctx.assemble("Explain ownership.");
        // Static prefix remains byte-for-byte / token-for-token identical across turns
        assert_eq!(first.static_prefix_tokens, second.static_prefix_tokens);
    }

    #[test]
    fn test_three_probes_recall_artifact_continuation_after_compact() {
        let dir = temp_dir("probes");
        let mut ctx = ContextManager::new(128, None);
        ctx.set_system_prompt("System prompt.");

        // Turn 1: establishes intent & decision (Recall probe) + edited file (Artifact probe)
        ctx.push_turn(
            Role::User,
            "Implement KV cache pinning in crates/oktin-kv/src/lib.rs",
        );
        ctx.push_turn(
            Role::Assistant,
            "Decision: use FNV1a prefix block hashing with block_size=16.\nEdited crates/oktin-kv/src/lib.rs.",
        );
        // Turn 2: establishes next steps (Continuation probe) + oversized tool output
        ctx.push_turn(
            Role::Tool,
            &"log line\n".repeat(120), // > 512 bytes, gets spilled to disk
        );
        ctx.push_turn(
            Role::Assistant,
            "Next: wire oktin-ctx into oktin-tui status bar.",
        );
        // Turn 3: recent turn kept intact
        ctx.push_turn(Role::User, "Check status");
        ctx.push_turn(Role::Assistant, "Ready.");

        let pre_assembled = ctx.assemble("Continue");
        let spill_dir = dir.join("spill");
        let removed = ctx.compact(2, Some(&spill_dir));
        assert_eq!(removed, 4);
        assert!(spill_dir.join("tool_output_2.log").is_file());

        let post_assembled = ctx.assemble("Continue");
        // Static KV prefix unchanged
        assert_eq!(
            pre_assembled.static_prefix_tokens,
            post_assembled.static_prefix_tokens
        );

        let rendered = ctx.summary().render();
        // 1. Recall Probe: intent & decision preserved
        assert!(rendered.contains("Implement KV cache pinning"));
        assert!(rendered.contains("FNV1a prefix block hashing"));
        // 2. Artifact Probe: changed file preserved
        assert!(rendered.contains("crates/oktin-kv/src/lib.rs"));
        // 3. Continuation Probe: next steps preserved
        assert!(rendered.contains("wire oktin-ctx into oktin-tui"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_add_drop_at_file_dedup_and_jsonl_session_resume() {
        let dir = temp_dir("files");
        let file_a = dir.join("notes.rs");
        fs::write(&file_a, "fn hello() { println!(\"hi\"); }").unwrap();
        fs::write(dir.join("OKTIN.md"), "Always run cargo clippy.").unwrap();

        let mut ctx = ContextManager::new(1024, None);
        assert!(ctx.load_project_rules(&dir).unwrap().is_some());

        let attached = ctx.attach_at_files("Please review @notes.rs carefully", &dir);
        assert_eq!(attached.len(), 1);
        // Duplicate add_file rejected
        assert!(matches!(
            ctx.add_file(&file_a),
            Err(ContextError::DuplicateFile(_))
        ));

        ctx.push_turn(Role::User, "Review done?");
        ctx.push_turn(Role::Assistant, "Yes, looks clean.");

        let session_path = dir.join("session.jsonl");
        ctx.save_session_jsonl(&session_path).unwrap();

        let mut resumed = ContextManager::new(1024, None);
        let count = resumed.load_session_jsonl(&session_path).unwrap();
        assert_eq!(count, 2);
        assert_eq!(resumed.turns()[0].content, "Review done?");

        ctx.drop_file(&file_a.to_string_lossy()).unwrap();
        assert!(ctx.pinned_files().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_circuit_breaker_trips_on_repeated_identical_errors() {
        let mut cb = CircuitBreaker::new(3);
        assert!(cb.record_error("oom").is_ok());
        assert!(cb.record_error("oom").is_ok());
        let err = cb.record_error("oom").unwrap_err();
        assert!(matches!(
            err,
            ContextError::CircuitBreakerTripped { count: 3, .. }
        ));
        cb.reset();
        assert!(cb.record_error("oom").is_ok());
    }
}
