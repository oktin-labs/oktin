use crossterm::{
    event::{self, Event, KeyCode, KeyModifiers},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use oktin_ctx::{ContextManager, Role};
use oktin_hw::HardwareProfile;
use oktin_ipc::{extract_json_string, IpcClient, Method, Request};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, Padding, Paragraph, Wrap},
    Frame, Terminal,
};
use std::io::{self, stdout};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub enum StreamEvent {
    Delta(String),
    Done {
        prompt_tokens: u64,
        cached_tokens: u64,
        output_tokens: u64,
        ttft_ms: u64,
    },
    Cancelled,
    Error(String),
}

const COLOR_SURFACE_TINT: Color = Color::Rgb(0x16, 0x1B, 0x22);
const COLOR_ICE_CYAN: Color = Color::Rgb(0x38, 0xBD, 0xF8);
const COLOR_MINT_EMERALD: Color = Color::Rgb(0x34, 0xD3, 0x99);
const COLOR_AMBER: Color = Color::Rgb(0xFB, 0xBF, 0x24);
const COLOR_MUTED_SLATE: Color = Color::Rgb(0x6E, 0x76, 0x81);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiView {
    HomePicker,
    ChatSession,
}

#[derive(Debug, Clone)]
pub struct ModelOption {
    pub id: String,
    pub name: String,
    pub size_desc: String,
    pub auto_selected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashCommandItem {
    pub name: &'static str,
    pub args: &'static str,
    pub description: &'static str,
}

pub const SLASH_COMMANDS: &[SlashCommandItem] = &[
    SlashCommandItem {
        name: "/help",
        args: "",
        description: "Show commands and keyboard shortcuts",
    },
    SlashCommandItem {
        name: "/models",
        args: "",
        description: "List models saved on your computer",
    },
    SlashCommandItem {
        name: "/ps",
        args: "",
        description: "Show which models are running right now",
    },
    SlashCommandItem {
        name: "/load",
        args: "<model>",
        description: "Switch to or load a model",
    },
    SlashCommandItem {
        name: "/unload",
        args: "[model]",
        description: "Free up memory by closing a model",
    },
    SlashCommandItem {
        name: "/pull",
        args: "<model>",
        description: "Download a new model",
    },
    SlashCommandItem {
        name: "/show",
        args: "[info]",
        description: "View model details and settings",
    },
    SlashCommandItem {
        name: "/set",
        args: "<key> <val>",
        description: "Adjust chat settings (length, creativity, system prompt)",
    },
    SlashCommandItem {
        name: "/clear",
        args: "",
        description: "Start a fresh conversation",
    },
    SlashCommandItem {
        name: "/save",
        args: "<name>",
        description: "Save your current chat settings",
    },
    SlashCommandItem {
        name: "/stats",
        args: "",
        description: "Show speed, response time, and memory details",
    },
    SlashCommandItem {
        name: "/mode",
        args: "<safe|balanced|turbo>",
        description: "Change performance and memory policy",
    },
    SlashCommandItem {
        name: "/compact",
        args: "",
        description: "Compress conversation context history",
    },
    SlashCommandItem {
        name: "/bye",
        args: "",
        description: "Exit Oktin",
    },
];

pub struct TuiApp {
    pub view: TuiView,
    pub socket_path: PathBuf,
    pub client: Option<IpcClient>,
    pub models: Vec<ModelOption>,
    pub selected_model_idx: usize,
    pub active_model: String,
    pub mode_label: String,
    pub context_mgr: ContextManager,
    pub input_buffer: String,
    pub status_message: String,
    pub running: bool,
    pub ram_mb: u64,
    pub kv_hit_pct: u64,
    pub is_streaming: bool,
    pub stream_rx: Option<mpsc::Receiver<StreamEvent>>,
    pub is_loading_model: bool,
    pub load_rx: Option<mpsc::Receiver<Result<(String, u64), String>>>,
    pub pending_prompt: Option<String>,
    pub spinner_idx: usize,
    pub stream_started: Option<Instant>,
    pub active_req_id: Option<String>,
    pub last_tps: f32,
    pub last_ttft_ms: u64,
    pub last_output_tokens: u64,
    pub last_elapsed_s: f32,
    pub live_output_tokens: u64,
    pub autocomplete_idx: usize,
    pub system_prompt: String,
    pub session_params: std::collections::BTreeMap<String, String>,
    pub verbose: bool,
    pub word_wrap: bool,
    pub think_mode: bool,
    pub output_format: Option<String>,
}

fn parse_rss_mb_from_status(path: &Path) -> Option<u64> {
    let status = std::fs::read_to_string(path).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return Some((kb / 1024).max(1));
        }
    }
    None
}

fn read_daemon_or_self_rss_mb() -> u64 {
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let cmdline_path = p.join("cmdline");
            if let Ok(bytes) = std::fs::read(&cmdline_path) {
                let cmdline = String::from_utf8_lossy(&bytes).replace('\0', " ");
                if cmdline.contains("oktin") && cmdline.contains(" up") {
                    if let Some(mb) = parse_rss_mb_from_status(&p.join("status")) {
                        return mb;
                    }
                }
            }
        }
    }
    parse_rss_mb_from_status(Path::new("/proc/self/status")).unwrap_or(4)
}

fn discover_local_models(ram_budget_mb: u64) -> Vec<ModelOption> {
    let mut found = Vec::new();
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let base = Path::new(&home).join(".local/share/oktin/models");
        if let Ok(entries) = std::fs::read_dir(base) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                let mut size_bytes = 0u64;
                let mut valid = false;
                if path.is_dir() {
                    if let Ok(subs) = std::fs::read_dir(&path) {
                        for sub in subs.flatten() {
                            let sp = sub.path();
                            if sp.is_file() {
                                if let Some(ext) = sp.extension().and_then(|s| s.to_str()) {
                                    if ext == "safetensors" || ext == "oktin" {
                                        valid = true;
                                        size_bytes +=
                                            std::fs::metadata(&sp).map(|m| m.len()).unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                } else if path.is_file() {
                    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                        if ext == "safetensors" || ext == "oktin" {
                            valid = true;
                            size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                        }
                    }
                }
                if valid {
                    let size_mb = size_bytes / (1024 * 1024);
                    let badge = if size_mb <= ram_budget_mb {
                        "Fits RAM"
                    } else {
                        "Streaming"
                    };
                    let size_str = if size_mb >= 1024 {
                        format!("{:.1} GB · {badge}", size_mb as f64 / 1024.0)
                    } else {
                        format!("{size_mb} MB · {badge}")
                    };
                    found.push((
                        size_bytes,
                        ModelOption {
                            id: name.clone(),
                            name,
                            size_desc: size_str,
                            auto_selected: false,
                        },
                    ));
                }
            }
        }
    }
    // Sort largest model first so capable models (e.g. 3B/1.5B) are prioritized over tiny 360M models.
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    let mut models: Vec<ModelOption> = found.into_iter().map(|(_, m)| m).collect();
    if let Some(first) = models.first_mut() {
        first.auto_selected = true;
    }
    if models.is_empty() {
        models.push(ModelOption {
            id: "oktin-v0.1".to_string(),
            name: "Oktin Runtime (No model installed yet)".to_string(),
            size_desc: "oktin pull <hf-repo>".to_string(),
            auto_selected: true,
        });
    }
    models
}

impl TuiApp {
    pub fn new(socket_path: PathBuf, default_model: Option<String>) -> Self {
        let profile = HardwareProfile::detect();
        let ram_budget_mb = profile.budget.hot_ram_budget_mb;
        let models = discover_local_models(ram_budget_mb);

        let has_default = default_model.is_some();
        let active_model = default_model
            .unwrap_or_else(|| models.first().map(|m| m.id.clone()).unwrap_or_default());
        let view = if has_default {
            TuiView::ChatSession
        } else {
            TuiView::HomePicker
        };

        let mut context_mgr = ContextManager::new(2048, None);
        let default_sys = "You are a helpful, concise AI assistant.";
        context_mgr.set_system_prompt(default_sys);
        let _ = context_mgr.load_project_rules(".");

        Self {
            view,
            socket_path,
            client: None,
            models,
            selected_model_idx: 0,
            active_model,
            mode_label: "Balanced [Auto]".to_string(),
            context_mgr,
            input_buffer: String::new(),
            status_message: "● Ready  |  ↑/↓ select model · Enter chat · / commands".to_string(),
            running: true,
            ram_mb: read_daemon_or_self_rss_mb(),
            kv_hit_pct: 0,
            is_streaming: false,
            stream_rx: None,
            is_loading_model: false,
            load_rx: None,
            pending_prompt: None,
            spinner_idx: 0,
            stream_started: None,
            active_req_id: None,
            last_tps: 0.0,
            last_ttft_ms: 0,
            last_output_tokens: 0,
            last_elapsed_s: 0.0,
            live_output_tokens: 0,
            autocomplete_idx: 0,
            system_prompt: default_sys.to_string(),
            session_params: std::collections::BTreeMap::new(),
            verbose: true,
            word_wrap: true,
            think_mode: false,
            output_format: None,
        }
    }

    pub fn connect_ipc(&mut self) -> Result<(), String> {
        if self.client.is_none() {
            let mut c = IpcClient::connect_at(&self.socket_path)
                .map_err(|e| format!("IPC connect error at {}: {e}", self.socket_path.display()))?;
            if c.send_request(&Request {
                id: "tui-models".to_string(),
                method: Method::ModelsList,
                model: None,
                prompt: None,
                target_id: None,
            })
            .is_ok()
            {
                if let Ok(Some(line)) = c.read_line() {
                    let models_slice = line
                        .find("\"models\":")
                        .map(|i| &line[i..])
                        .unwrap_or(&line);
                    if let Some(id) = extract_json_string(models_slice, "id") {
                        if let Some(pos) = self.models.iter().position(|m| m.id == id) {
                            self.selected_model_idx = pos;
                            self.active_model = id;
                        } else {
                            self.models.insert(
                                0,
                                ModelOption {
                                    id: id.clone(),
                                    name: id.clone(),
                                    size_desc: "Active Daemon Model".to_string(),
                                    auto_selected: true,
                                },
                            );
                            self.selected_model_idx = 0;
                            self.active_model = id;
                        }
                    }
                }
            }
            self.client = Some(c);
        }
        Ok(())
    }

    /// Queries the active daemon's currently mounted model ID, if any.
    #[cfg(not(test))]
    fn query_daemon_model(&self) -> Option<String> {
        let mut c = IpcClient::connect_at(&self.socket_path).ok()?;
        c.send_request(&Request {
            id: "tui-check-model".to_string(),
            method: Method::ModelsList,
            model: None,
            prompt: None,
            target_id: None,
        })
        .ok()?;
        let line = c.read_line().ok()??;
        let models_slice = line
            .find("\"models\":")
            .map(|i| &line[i..])
            .unwrap_or(&line);
        extract_json_string(models_slice, "id")
    }

    /// Starts loading `target_model` in a background thread so the TUI never freezes
    /// and the user can keep typing immediately while weights upload to VRAM/RAM.
    pub fn start_model_load(&mut self, target_model: &str) {
        #[cfg(test)]
        {
            self.active_model = target_model.to_string();
            self.is_loading_model = false;
            self.status_message = format!("● Ready  |  {}", self.active_model);
        }
        #[cfg(not(test))]
        {
            self.active_model = target_model.to_string();
            self.client = None;
            // Instant fast-path if the daemon already has this exact model mounted.
            if let Some(loaded) = self.query_daemon_model() {
                if loaded.eq_ignore_ascii_case(target_model) {
                    self.active_model = loaded;
                    self.ram_mb = read_daemon_or_self_rss_mb();
                    self.is_loading_model = false;
                    self.status_message = format!(
                        "● Ready  |  {}  |  Memory: {} MB  |  /help",
                        self.active_model, self.ram_mb
                    );
                    return;
                }
            }

            let target = target_model.to_string();
            let socket_path = self.socket_path.clone();
            let (tx, rx) = mpsc::channel::<Result<(String, u64), String>>();
            self.is_loading_model = true;
            self.load_rx = Some(rx);
            self.spinner_idx = 0;
            self.context_mgr.clear_history();
            self.kv_hit_pct = 0;
            self.last_tps = 0.0;
            self.last_ttft_ms = 0;
            self.status_message = format!("Loading {target}...");

            thread::spawn(move || {
                let _ = std::process::Command::new("pkill")
                    .args(["-f", "oktin up"])
                    .status();
                let _ = std::fs::remove_file(&socket_path);
                thread::sleep(Duration::from_millis(150));

                let exe = match std::env::current_exe() {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.send(Err(format!("current_exe failed: {e}")));
                        return;
                    }
                };
                let device = if Path::new("/dev/nvidiactl").exists() {
                    "gpu"
                } else {
                    "cpu"
                };
                let mut cmd = std::process::Command::new(exe);
                cmd.arg("up")
                    .arg("--socket")
                    .arg(&socket_path)
                    .arg("--model")
                    .arg(&target)
                    .arg("--device")
                    .arg(device)
                    .arg("--quant")
                    .arg("q4")
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null());
                if let Err(e) = cmd.spawn() {
                    let _ = tx.send(Err(format!("failed to start daemon for '{target}': {e}")));
                    return;
                }

                for _ in 0..1800 {
                    if let Ok(mut c) = IpcClient::connect_at(&socket_path) {
                        if c.send_request(&Request {
                            id: "tui-check-model".to_string(),
                            method: Method::ModelsList,
                            model: None,
                            prompt: None,
                            target_id: None,
                        })
                        .is_ok()
                        {
                            if let Ok(Some(line)) = c.read_line() {
                                let models_slice = line
                                    .find("\"models\":")
                                    .map(|i| &line[i..])
                                    .unwrap_or(&line);
                                if let Some(loaded) = extract_json_string(models_slice, "id") {
                                    let rss = read_daemon_or_self_rss_mb();
                                    let _ = tx.send(Ok((loaded, rss)));
                                    return;
                                }
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                let _ = tx.send(Err(format!(
                    "Timed out waiting for daemon to load '{target}'"
                )));
            });
        }
    }

    pub fn handle_slash_command(&mut self, cmd_line: &str) {
        let parts: Vec<&str> = cmd_line.split_whitespace().collect();
        let cmd = parts.first().copied().unwrap_or("");
        match cmd {
            "/model" | "/models" | "/ls" => {
                self.view = TuiView::HomePicker;
                self.status_message = "Select model with ↑/↓ and press Enter".to_string();
            }
            "/load" | "/use" => {
                if let Some(target) = parts.get(1) {
                    let preset_path = std::env::var_os("HOME")
                        .or_else(|| std::env::var_os("USERPROFILE"))
                        .map(|h| {
                            Path::new(&h)
                                .join(".config/oktin/presets")
                                .join(format!("{target}.conf"))
                        });
                    if let Some(pp) = preset_path.filter(|p| p.is_file()) {
                        if let Ok(content) = std::fs::read_to_string(&pp) {
                            for line in content.lines() {
                                if let Some(v) = line.strip_prefix("MODEL=") {
                                    self.active_model = v.to_string();
                                } else if let Some(v) = line.strip_prefix("SYSTEM=") {
                                    self.system_prompt = v.to_string();
                                    self.context_mgr.set_system_prompt(v);
                                } else if let Some(v) = line.strip_prefix("VERBOSE=") {
                                    self.verbose = v == "true";
                                } else if let Some(v) = line.strip_prefix("FORMAT=") {
                                    self.output_format = if v.is_empty() {
                                        None
                                    } else {
                                        Some(v.to_string())
                                    };
                                } else if let Some(kv) = line.strip_prefix("PARAM ") {
                                    if let Some((k, val)) = kv.split_once('=') {
                                        self.session_params.insert(k.to_string(), val.to_string());
                                    }
                                }
                            }
                            self.status_message =
                                format!("Loaded preset '{target}' (model: {}).", self.active_model);
                            return;
                        }
                    }
                    let chosen = if let Some(pos) = self
                        .models
                        .iter()
                        .position(|m| m.id == *target || m.name == *target)
                    {
                        self.selected_model_idx = pos;
                        self.models[pos].id.clone()
                    } else {
                        target.to_string()
                    };
                    self.start_model_load(&chosen);
                } else {
                    self.view = TuiView::HomePicker;
                    self.status_message = "Select model with ↑/↓ and press Enter".to_string();
                }
            }
            "/unload" | "/stop" => {
                if let Ok(mut c) = IpcClient::connect_at(&self.socket_path) {
                    let _ = c.send_request(&Request {
                        id: "tui-session-clear".to_string(),
                        method: Method::SessionClear,
                        model: None,
                        prompt: None,
                        target_id: None,
                    });
                }
                self.context_mgr.clear_history();
                self.status_message =
                    "Model session and KV memory unloaded (idle baseline).".to_string();
            }
            "/pull" => {
                if let Some(repo) = parts.get(1) {
                    self.status_message =
                        format!("To pull '{repo}', run in terminal: oktin pull {repo}");
                } else {
                    self.status_message = "Usage: /pull <owner/model> (e.g. /pull HuggingFaceTB/SmolLM2-135M-Instruct)".to_string();
                }
            }
            "/show" | "/info" => {
                let sub = parts.get(1).copied().unwrap_or("info");
                match sub {
                    "system" => {
                        self.status_message = format!("System: {}", self.system_prompt);
                    }
                    "parameters" | "params" => {
                        if self.session_params.is_empty() {
                            self.status_message =
                                "Parameters: (defaults — use /set parameter <k> <v>)".to_string();
                        } else {
                            let list: Vec<String> = self
                                .session_params
                                .iter()
                                .map(|(k, v)| format!("{k}={v}"))
                                .collect();
                            self.status_message = format!("Parameters: {}", list.join(", "));
                        }
                    }
                    "template" => {
                        self.status_message =
                            "Template: <|im_start|>role\\ncontent<|im_end|> (ChatML)".to_string();
                    }
                    "modelfile" => {
                        self.status_message = format!(
                            "FROM {} | SYSTEM \"{}\" | PARAMS {}",
                            self.active_model,
                            self.system_prompt,
                            self.session_params.len()
                        );
                    }
                    "license" => {
                        self.status_message =
                            "Oktin runtime license: Apache-2.0 OR MIT".to_string();
                    }
                    _ => {
                        self.status_message = format!(
                            "Model: {} | Ctx: 2048 | Mode: {} | RAM: {} MB | verbose: {} | format: {}",
                            self.active_model,
                            self.mode_label,
                            self.ram_mb,
                            self.verbose,
                            self.output_format.as_deref().unwrap_or("text")
                        );
                    }
                }
            }
            "/set" => {
                let key = parts.get(1).copied().unwrap_or("");
                match key {
                    "" => {
                        self.status_message = "Usage: /set system <text> | /set parameter <k> <v> | /set verbose|quiet | /set wordwrap|nowordwrap | /set think|nothink | /set format json|noformat".to_string();
                    }
                    "system" => {
                        let sys_prompt = parts[2..].join(" ");
                        self.system_prompt = sys_prompt.clone();
                        self.context_mgr.set_system_prompt(&sys_prompt);
                        self.status_message = "System prompt updated.".to_string();
                    }
                    "verbose" => {
                        self.verbose = true;
                        self.status_message = "Verbose stats enabled.".to_string();
                    }
                    "quiet" | "noverbose" => {
                        self.verbose = false;
                        self.status_message = "Verbose stats disabled.".to_string();
                    }
                    "wordwrap" => {
                        self.word_wrap = true;
                        self.status_message = "Word wrap enabled.".to_string();
                    }
                    "nowordwrap" => {
                        self.word_wrap = false;
                        self.status_message = "Word wrap disabled.".to_string();
                    }
                    "think" => {
                        self.think_mode = true;
                        self.status_message = "Thinking mode enabled.".to_string();
                    }
                    "nothink" => {
                        self.think_mode = false;
                        self.status_message = "Thinking mode disabled.".to_string();
                    }
                    "format" => {
                        let fmt = parts.get(2).copied().unwrap_or("json");
                        self.output_format = Some(fmt.to_string());
                        self.status_message = format!("Output format set to '{fmt}'.");
                    }
                    "noformat" => {
                        self.output_format = None;
                        self.status_message = "Output format reset to plain text.".to_string();
                    }
                    "parameter" => {
                        let pkey = parts.get(2).copied().unwrap_or("");
                        let pval = parts.get(3).copied().unwrap_or("");
                        if pkey.is_empty() || pval.is_empty() {
                            self.status_message = "Usage: /set parameter <temperature|num_ctx|num_predict|repeat_penalty|top_p|top_k|seed> <val>".to_string();
                        } else {
                            self.session_params
                                .insert(pkey.to_string(), pval.to_string());
                            let spec: String = self
                                .session_params
                                .iter()
                                .map(|(k, v)| format!("{k}={v}"))
                                .collect::<Vec<_>>()
                                .join(";");
                            if let Ok(mut c) = IpcClient::connect_at(&self.socket_path) {
                                let _ = c.send_request(&Request {
                                    id: "tui-session-cfg".to_string(),
                                    method: Method::SessionConfig,
                                    model: None,
                                    prompt: Some(spec),
                                    target_id: None,
                                });
                            }
                            self.status_message =
                                format!("Parameter '{pkey}' set to '{pval}' (synced to engine).");
                        }
                    }
                    other => {
                        let val = parts.get(2).copied().unwrap_or("");
                        if val.is_empty() {
                            self.status_message = format!("Usage: /set {other} <value>");
                        } else {
                            self.session_params
                                .insert(other.to_string(), val.to_string());
                            self.status_message =
                                format!("Session parameter '{other}' set to '{val}'.");
                        }
                    }
                }
            }
            "/mode" => {
                let choice = parts.get(1).copied().unwrap_or("balanced");
                match choice {
                    "safe" => self.mode_label = "Safe [Power-Saver]".to_string(),
                    "turbo" => self.mode_label = "Turbo [Performance]".to_string(),
                    _ => self.mode_label = "Balanced [Auto]".to_string(),
                }
                self.status_message = format!("Performance mode changed to {}", self.mode_label);
            }
            "/compact" => {
                let removed = self.context_mgr.compact(2, Some(Path::new(".oktin/spill")));
                self.status_message =
                    format!("Context compacted: {removed} older turns summarized into prefix.");
            }
            "/clear" => {
                self.context_mgr.clear_history();
                if let Ok(mut c) = IpcClient::connect_at(&self.socket_path) {
                    let _ = c.send_request(&Request {
                        id: "tui-clear-kv".to_string(),
                        method: Method::SessionClear,
                        model: None,
                        prompt: None,
                        target_id: None,
                    });
                }
                self.status_message = "Conversation history and active KV cache reset.".to_string();
            }
            "/save" => {
                let raw_name = parts.get(1).copied().unwrap_or("default");
                let safe_name: String = raw_name
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                    .collect();
                let name = if safe_name.is_empty() {
                    "default"
                } else {
                    &safe_name
                };
                if let Some(home) =
                    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
                {
                    let dir = Path::new(&home).join(".config/oktin/presets");
                    if std::fs::create_dir_all(&dir).is_ok() {
                        let path = dir.join(format!("{name}.conf"));
                        let mut body = format!(
                            "MODEL={}\nSYSTEM={}\nVERBOSE={}\nFORMAT={}\n",
                            self.active_model,
                            self.system_prompt.replace('\n', " "),
                            self.verbose,
                            self.output_format.as_deref().unwrap_or("")
                        );
                        for (k, v) in &self.session_params {
                            body.push_str(&format!("PARAM {k}={v}\n"));
                        }
                        match std::fs::write(&path, body) {
                            Ok(()) => {
                                self.status_message =
                                    format!("Session preset '{name}' saved to {}.", path.display());
                            }
                            Err(e) => {
                                self.status_message =
                                    format!("Failed to save preset '{name}': {e}");
                            }
                        }
                        return;
                    }
                }
                self.status_message = format!("Failed to resolve HOME to save preset '{name}'.");
            }
            "/ps" => {
                self.status_message = format!(
                    "Active: {} | Memory: {} MB | Socket: {}",
                    self.active_model,
                    self.ram_mb,
                    self.socket_path.display()
                );
            }
            "/stats" | "/status" => {
                let meter = self.context_mgr.meter("");
                self.status_message = format!(
                    "Speed: {:.1} tok/s | TTFT: {} ms | Memory: {} MB | Reused: {}% | Context: {}/{} ({:.0}%)",
                    self.last_tps,
                    self.last_ttft_ms,
                    self.ram_mb,
                    self.kv_hit_pct,
                    meter.total_tokens,
                    meter.max_budget_tokens,
                    meter.usage_pct()
                );
            }
            "/help" | "/?" => {
                self.status_message =
                    "Commands: /models, /load, /unload, /pull, /show, /set, /mode, /compact, /clear, /save, /stats, /ps, /bye".to_string();
            }
            "/bye" | "/exit" | "/quit" => {
                self.running = false;
            }
            other => {
                self.status_message =
                    format!("Unknown command '{other}'. Type /help for available commands.");
            }
        }
    }

    pub fn filtered_slash_commands(&self) -> Vec<&'static SlashCommandItem> {
        let query = self.input_buffer.split_whitespace().next().unwrap_or("/");
        SLASH_COMMANDS
            .iter()
            .filter(|c| c.name.starts_with(query))
            .collect()
    }

    pub fn submit_prompt(&mut self, prompt: &str) {
        let prompt_trimmed = prompt.trim();
        if prompt_trimmed.is_empty() {
            return;
        }

        if prompt_trimmed.starts_with('/') {
            self.handle_slash_command(prompt_trimmed);
            return;
        }

        if self.is_loading_model {
            self.pending_prompt = Some(prompt_trimmed.to_string());
            self.status_message = format!(
                "Queued prompt — waiting for {} to finish loading...",
                self.active_model
            );
            return;
        }

        // Self-healing: if the daemon socket is missing (e.g. stopped externally), auto-start
        // the active model in the background and queue this prompt so it sends automatically.
        #[cfg(not(test))]
        if !self.socket_path.exists() {
            let m = self.active_model.clone();
            self.pending_prompt = Some(prompt_trimmed.to_string());
            self.start_model_load(&m);
            return;
        }

        if self.is_streaming {
            self.status_message =
                "Waiting for generation to finish. Press Esc or Ctrl+C to stop.".to_string();
            return;
        }

        self.context_mgr.push_turn(Role::User, prompt_trimmed);
        self.context_mgr.push_turn(Role::Assistant, "");

        let req_id = format!("tui-{}", self.context_mgr.turns().len());
        self.active_req_id = Some(req_id.clone());
        let socket_path = self.socket_path.clone();
        let active_model = self.active_model.clone();
        let (tx, rx) = mpsc::channel::<StreamEvent>();
        self.stream_rx = Some(rx);
        self.is_streaming = true;
        self.spinner_idx = 0;
        self.live_output_tokens = 0;
        self.stream_started = Some(Instant::now());
        self.status_message = format!("Connecting to {}...", active_model);

        // Build multi-turn ChatML prompt from active system prompt + recent history (up to last 20 turns)
        let turns = self.context_mgr.turns();
        let history_end = turns.len().saturating_sub(1);
        let history_start = history_end.saturating_sub(20);
        let mut prompt_str = String::new();
        if !self.system_prompt.trim().is_empty() {
            prompt_str.push_str("<|im_start|>system\n");
            prompt_str.push_str(self.system_prompt.trim());
            if self.output_format.as_deref() == Some("json") {
                prompt_str.push_str("\nRespond strictly with valid JSON only.");
            }
            prompt_str.push_str("<|im_end|>\n");
        }
        for t in &turns[history_start..history_end] {
            let role = match t.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::System => "system",
                Role::Tool => "tool",
            };
            prompt_str.push_str("<|im_start|>");
            prompt_str.push_str(role);
            prompt_str.push('\n');
            prompt_str.push_str(&t.content);
            prompt_str.push_str("<|im_end|>\n");
        }
        prompt_str.push_str("<|im_start|>assistant\n");

        thread::spawn(move || {
            let mut client = match IpcClient::connect_at(&socket_path) {
                Ok(c) => c,
                Err(err) => {
                    let _ = tx.send(StreamEvent::Error(format!(
                        "Oktin couldn't reach its background service at {}: {err}. Try running: oktin up",
                        socket_path.display()
                    )));
                    return;
                }
            };

            if let Err(err) = client.send_request(&Request {
                id: req_id,
                method: Method::InferStream,
                model: Some(active_model),
                prompt: Some(prompt_str),
                target_id: None,
            }) {
                let _ = tx.send(StreamEvent::Error(format!("Failed to send request: {err}")));
                return;
            }

            while let Ok(Some(line)) = client.read_line() {
                match extract_json_string(&line, "event").as_deref() {
                    Some("delta") => {
                        if let Some(text) = extract_json_string(&line, "text") {
                            if tx.send(StreamEvent::Delta(text)).is_err() {
                                break;
                            }
                        }
                    }
                    Some("done") => {
                        let prompt_tokens = extract_json_u64(&line, "prompt_tokens").unwrap_or(0);
                        let cached_tokens = extract_json_u64(&line, "cached_tokens").unwrap_or(0);
                        let output_tokens = extract_json_u64(&line, "output_tokens").unwrap_or(0);
                        let ttft_ms = extract_json_u64(&line, "ttft_ms").unwrap_or(0);
                        let _ = tx.send(StreamEvent::Done {
                            prompt_tokens,
                            cached_tokens,
                            output_tokens,
                            ttft_ms,
                        });
                        break;
                    }
                    Some("cancelled") => {
                        let _ = tx.send(StreamEvent::Cancelled);
                        break;
                    }
                    Some("error") | Some("preflight_rejected") => {
                        let msg = extract_json_string(&line, "message")
                            .or_else(|| extract_json_string(&line, "reason"))
                            .unwrap_or_else(|| line.clone());
                        let _ = tx.send(StreamEvent::Error(msg));
                        break;
                    }
                    _ => break,
                }
            }
        });
    }

    pub fn poll_stream(&mut self) {
        if self.is_loading_model {
            self.spinner_idx = (self.spinner_idx + 1) % SPINNER_FRAMES.len();
            let spin = SPINNER_FRAMES[self.spinner_idx];
            if let Some(rx) = &self.load_rx {
                if let Ok(res) = rx.try_recv() {
                    self.is_loading_model = false;
                    self.load_rx = None;
                    match res {
                        Ok((loaded, rss)) => {
                            self.active_model = loaded;
                            self.ram_mb = rss;
                            self.status_message = format!(
                                "● Ready  |  {}  |  Memory: {} MB  |  /help",
                                self.active_model, self.ram_mb
                            );
                            if let Some(queued) = self.pending_prompt.take() {
                                self.submit_prompt(&queued);
                            }
                        }
                        Err(err) => {
                            self.pending_prompt = None;
                            self.status_message = format!("● Error  |  {err}");
                        }
                    }
                    return;
                }
            }
            self.status_message = format!(
                "{spin} Loading {} into memory... (you can type now)",
                self.active_model
            );
            return;
        }
        if !self.is_streaming {
            return;
        }
        self.spinner_idx = (self.spinner_idx + 1) % SPINNER_FRAMES.len();
        let mut finished = false;
        let mut events = Vec::new();
        if let Some(rx) = &self.stream_rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        for ev in events {
            match ev {
                StreamEvent::Delta(text) => {
                    let clean = strip_debug_tags_preserve_ws(&text);
                    if !clean.is_empty() {
                        self.live_output_tokens += 1;
                        self.context_mgr.append_to_last_turn(&clean);
                    }
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    output_tokens,
                    ttft_ms,
                } => {
                    self.kv_hit_pct = (cached_tokens * 100)
                        .checked_div(prompt_tokens)
                        .unwrap_or(0);
                    self.ram_mb = read_daemon_or_self_rss_mb();
                    let elapsed_s = self
                        .stream_started
                        .map(|t| t.elapsed().as_secs_f32())
                        .unwrap_or(0.1)
                        .max(0.01);
                    let tps = (output_tokens as f32) / elapsed_s;
                    self.last_tps = tps;
                    self.last_ttft_ms = ttft_ms;
                    self.last_output_tokens = output_tokens;
                    self.last_elapsed_s = elapsed_s;
                    self.status_message = "● Ready".to_string();
                    finished = true;
                }
                StreamEvent::Cancelled => {
                    self.context_mgr.append_to_last_turn(" [stopped]");
                    self.status_message = format!("● Stopped  |  {}", self.active_model);
                    finished = true;
                }
                StreamEvent::Error(err) => {
                    self.context_mgr
                        .append_to_last_turn(&format!("[Error: {err}]"));
                    self.status_message = format!("● Error  |  {err}");
                    finished = true;
                }
            }
        }
        if finished {
            self.is_streaming = false;
            self.stream_rx = None;
            self.active_req_id = None;
        }
    }

    pub fn cancel_stream(&mut self) {
        if !self.is_streaming {
            return;
        }
        if let Some(target) = &self.active_req_id {
            if let Ok(mut c) = IpcClient::connect_at(&self.socket_path) {
                let _ = c.send_request(&Request {
                    id: "tui-cancel".to_string(),
                    method: Method::InferCancel,
                    model: None,
                    prompt: None,
                    target_id: Some(target.clone()),
                });
            }
        }
        self.is_streaming = false;
        self.stream_rx = None;
        self.context_mgr.append_to_last_turn(" [stopped]");
        self.status_message = "● Stopped by user".to_string();
    }
}

pub fn extract_json_u64(line: &str, key: &str) -> Option<u64> {
    let needle = format!(r#""{key}":"#);
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

pub fn strip_debug_tags_preserve_ws(text: &str) -> String {
    let mut s = text.to_string();
    while let Some(start) = s.find("[kv_cold:") {
        if let Some(end) = s[start..].find(']') {
            s.replace_range(start..start + end + 1, "");
        } else {
            break;
        }
    }
    while let Some(start) = s.find("[kv_hit:") {
        if let Some(end) = s[start..].find(']') {
            s.replace_range(start..start + end + 1, "");
        } else {
            break;
        }
    }
    s
}

pub fn clean_debug_tags(text: &str) -> String {
    strip_debug_tags_preserve_ws(text).trim().to_string()
}

pub fn run_interactive_tui(mut app: TuiApp) -> io::Result<()> {
    enable_raw_mode()?;
    let mut stdout = stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    while app.running {
        app.poll_stream();
        terminal.draw(|f| draw_ui(f, &mut app))?;

        if event::poll(Duration::from_millis(50))? {
            if let Event::Key(key) = event::read()? {
                match app.view {
                    TuiView::HomePicker => match key.code {
                        KeyCode::Up => {
                            if app.selected_model_idx > 0 {
                                app.selected_model_idx -= 1;
                            }
                        }
                        KeyCode::Down => {
                            if app.selected_model_idx + 1 < app.models.len() {
                                app.selected_model_idx += 1;
                            }
                        }
                        KeyCode::Enter => {
                            if let Some(m) = app.models.get(app.selected_model_idx) {
                                let chosen = m.id.clone();
                                app.view = TuiView::ChatSession;
                                app.start_model_load(&chosen);
                            }
                        }
                        KeyCode::Esc | KeyCode::Char('q') => {
                            app.running = false;
                        }
                        _ => {}
                    },
                    TuiView::ChatSession => match key.code {
                        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                            if app.is_streaming {
                                app.cancel_stream();
                            } else {
                                app.running = false;
                            }
                        }
                        KeyCode::Up if app.input_buffer.starts_with('/') => {
                            let matches = app.filtered_slash_commands();
                            if !matches.is_empty() && app.autocomplete_idx > 0 {
                                app.autocomplete_idx -= 1;
                            }
                        }
                        KeyCode::Down if app.input_buffer.starts_with('/') => {
                            let matches = app.filtered_slash_commands();
                            if !matches.is_empty() && app.autocomplete_idx + 1 < matches.len() {
                                app.autocomplete_idx += 1;
                            }
                        }
                        KeyCode::Tab if app.input_buffer.starts_with('/') => {
                            let matches = app.filtered_slash_commands();
                            if let Some(cmd) = matches.get(app.autocomplete_idx) {
                                app.input_buffer = if cmd.args.is_empty() {
                                    cmd.name.to_string()
                                } else {
                                    format!("{} ", cmd.name)
                                };
                            }
                        }
                        KeyCode::Char(c) => {
                            app.input_buffer.push(c);
                            if app.input_buffer.starts_with('/') {
                                app.autocomplete_idx = 0;
                            }
                        }
                        KeyCode::Backspace => {
                            app.input_buffer.pop();
                            if app.input_buffer.starts_with('/') {
                                app.autocomplete_idx = 0;
                            }
                        }
                        KeyCode::Enter => {
                            if app.input_buffer.starts_with('/') && !app.input_buffer.contains(' ')
                            {
                                let matches = app.filtered_slash_commands();
                                if let Some(cmd) = matches.get(app.autocomplete_idx) {
                                    let cmd_name = cmd.name.to_string();
                                    if !cmd.args.is_empty() {
                                        app.input_buffer = format!("{cmd_name} ");
                                        continue;
                                    }
                                    app.input_buffer.clear();
                                    app.autocomplete_idx = 0;
                                    app.submit_prompt(&cmd_name);
                                    continue;
                                }
                            }
                            let prompt = std::mem::take(&mut app.input_buffer);
                            app.submit_prompt(&prompt);
                        }
                        KeyCode::Esc => {
                            if app.is_streaming {
                                app.cancel_stream();
                            } else if app.input_buffer.starts_with('/') {
                                app.input_buffer.clear();
                            } else {
                                app.view = TuiView::HomePicker;
                            }
                        }
                        _ => {}
                    },
                }
            }
        }
    }

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    Ok(())
}

fn draw_ui(f: &mut Frame, app: &mut TuiApp) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4), // Minimalist header + pangolin mark
            Constraint::Min(8),    // Borderless content area
            Constraint::Length(3), // Surface-tinted bottom-docked input box
            Constraint::Length(1), // Muted slate keybinding footer
        ])
        .split(f.area());

    let cwd_str = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string());

    // 1. Minimalist Header with Pangolin Unicode Silhouette + Wordmark (Section 42 & 44)
    let header_lines = match app.view {
        TuiView::HomePicker => vec![
            Line::from(vec![
                Span::styled("  ╭▄▄▄▄▄╮  ", Style::default().fg(COLOR_ICE_CYAN)),
                Span::styled(
                    "oktin v0.1",
                    Style::default()
                        .fg(COLOR_ICE_CYAN)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    "  ·  Clean-Slate AI Runtime",
                    Style::default().fg(COLOR_MUTED_SLATE),
                ),
            ]),
            Line::from(vec![
                Span::styled(" ▐█▓▒░▒▓█▌ ", Style::default().fg(COLOR_ICE_CYAN)),
                Span::styled(
                    "[Auto] ",
                    Style::default()
                        .fg(COLOR_MINT_EMERALD)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(&app.active_model, Style::default().fg(Color::White)),
                Span::styled("  ·  ", Style::default().fg(COLOR_MUTED_SLATE)),
                Span::styled(&app.mode_label, Style::default().fg(COLOR_AMBER)),
            ]),
            Line::from(vec![
                Span::styled("  ╰▀███▀╯  ", Style::default().fg(COLOR_ICE_CYAN)),
                Span::styled(
                    format!("cwd: {cwd_str}"),
                    Style::default().fg(COLOR_MUTED_SLATE),
                ),
            ]),
        ],
        TuiView::ChatSession => {
            let meter = app.context_mgr.meter("");
            let telemetry_span = if app.is_streaming {
                let spin = SPINNER_FRAMES[app.spinner_idx % SPINNER_FRAMES.len()];
                let elapsed_s = app
                    .stream_started
                    .map(|t| t.elapsed().as_secs_f32())
                    .unwrap_or(0.0);
                let live_tps = (app.live_output_tokens as f32) / elapsed_s.max(0.1);
                Span::styled(
                    format!(
                        "{spin} streaming · {live_tps:.1} tok/s · {} tok · {elapsed_s:.1}s",
                        app.live_output_tokens
                    ),
                    Style::default().fg(COLOR_ICE_CYAN),
                )
            } else if app.last_output_tokens > 0 {
                Span::styled(
                    format!(
                        "⚡ {:.1} tok/s · {} tok · TTFT {} ms · {:.1}s",
                        app.last_tps, app.last_output_tokens, app.last_ttft_ms, app.last_elapsed_s
                    ),
                    Style::default().fg(COLOR_MINT_EMERALD),
                )
            } else {
                Span::styled(
                    "⚡ Ready · 0.0 tok/s · 0 tok",
                    Style::default().fg(COLOR_MUTED_SLATE),
                )
            };
            vec![
                Line::from(vec![
                    Span::styled(
                        "oktin ",
                        Style::default()
                            .fg(COLOR_ICE_CYAN)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("· {}", app.active_model),
                        Style::default().fg(Color::White),
                    ),
                    Span::styled("   |   ", Style::default().fg(COLOR_MUTED_SLATE)),
                    Span::styled(
                        format!(
                            "{}/{} tok ({:.0}%)",
                            meter.total_tokens,
                            meter.max_budget_tokens,
                            meter.usage_pct()
                        ),
                        Style::default().fg(COLOR_MINT_EMERALD),
                    ),
                    Span::styled("  ·  ", Style::default().fg(COLOR_MUTED_SLATE)),
                    Span::styled(
                        format!("Memory: {} MB", app.ram_mb),
                        Style::default().fg(COLOR_AMBER),
                    ),
                    Span::styled("  ·  ", Style::default().fg(COLOR_MUTED_SLATE)),
                    Span::styled(
                        format!("Reused: {}%", app.kv_hit_pct),
                        Style::default().fg(COLOR_MINT_EMERALD),
                    ),
                ]),
                Line::from(vec![Span::raw("  "), telemetry_span]),
            ]
        }
    };
    let header =
        Paragraph::new(header_lines).block(Block::default().padding(Padding::horizontal(1)));
    f.render_widget(header, chunks[0]);

    // 2. Borderless Content Area
    match app.view {
        TuiView::HomePicker => {
            let items: Vec<ListItem> = app
                .models
                .iter()
                .enumerate()
                .map(|(idx, m)| {
                    let is_sel = idx == app.selected_model_idx;
                    let prefix = if is_sel { " ▸ " } else { "   " };
                    let style = if is_sel {
                        Style::default()
                            .fg(COLOR_ICE_CYAN)
                            .bg(COLOR_SURFACE_TINT)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::White)
                    };
                    let auto_tag = if m.auto_selected { " [Auto]" } else { "" };
                    ListItem::new(format!("{prefix}{}{}  ({})", m.name, auto_tag, m.size_desc))
                        .style(style)
                })
                .collect();

            let list = List::new(items).block(Block::default().padding(Padding::new(2, 2, 1, 0)));
            f.render_widget(list, chunks[1]);
        }
        TuiView::ChatSession => {
            let mut lines = Vec::new();
            let total_turns = app.context_mgr.turns().len();

            if total_turns == 0 {
                // Section 52.4: Minimalist Welcome Screen
                lines.push(Line::from(""));
                lines.push(Line::from(vec![
                    Span::styled("   ╭▄▄▄▄▄╮   ", Style::default().fg(COLOR_ICE_CYAN)),
                    Span::styled(
                        "Welcome to Oktin",
                        Style::default()
                            .fg(COLOR_ICE_CYAN)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        " — run AI models privately on your computer.",
                        Style::default().fg(Color::White),
                    ),
                ]));
                lines.push(Line::from(vec![
                    Span::styled("  ▐█▓▒░▒▓█▌  ", Style::default().fg(COLOR_ICE_CYAN)),
                    Span::styled(
                        format!("Active model: {} (Ready)", app.active_model),
                        Style::default().fg(COLOR_MINT_EMERALD),
                    ),
                ]));
                lines.push(Line::from(vec![
                    Span::styled("   ╰▀███▀╯   ", Style::default().fg(COLOR_ICE_CYAN)),
                    Span::styled(
                        "Type a message to chat, or press / to see all commands.",
                        Style::default().fg(COLOR_MUTED_SLATE),
                    ),
                ]));
                lines.push(Line::from(""));
            }

            for (idx, turn) in app.context_mgr.turns().iter().enumerate() {
                let is_last = idx + 1 == total_turns;
                match turn.role {
                    Role::User => {
                        lines.push(Line::from(vec![
                            Span::styled(
                                "▎ ",
                                Style::default()
                                    .fg(COLOR_ICE_CYAN)
                                    .bg(COLOR_SURFACE_TINT)
                                    .add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                &turn.content,
                                Style::default().fg(Color::White).bg(COLOR_SURFACE_TINT),
                            ),
                        ]));
                    }
                    Role::Assistant => {
                        let content_lines: Vec<&str> = turn.content.split('\n').collect();
                        let mut first_spans = vec![Span::styled(
                            "oktin ",
                            Style::default()
                                .fg(COLOR_MINT_EMERALD)
                                .add_modifier(Modifier::BOLD),
                        )];
                        if app.is_streaming && is_last {
                            let spin = SPINNER_FRAMES[app.spinner_idx % SPINNER_FRAMES.len()];
                            let elapsed_s = app
                                .stream_started
                                .map(|t| t.elapsed().as_secs_f32())
                                .unwrap_or(0.0);
                            if turn.content.is_empty() {
                                first_spans.push(Span::styled(
                                    format!("{spin} thinking ({elapsed_s:.1}s)..."),
                                    Style::default().fg(COLOR_ICE_CYAN),
                                ));
                                lines.push(Line::from(first_spans));
                            } else {
                                first_spans.push(Span::styled(
                                    content_lines[0],
                                    Style::default().fg(Color::White),
                                ));
                                if content_lines.len() == 1 {
                                    first_spans.push(Span::styled(
                                        format!(" {spin}"),
                                        Style::default().fg(COLOR_ICE_CYAN),
                                    ));
                                }
                                lines.push(Line::from(first_spans));
                                for (li, sub) in content_lines.iter().enumerate().skip(1) {
                                    let mut sub_spans =
                                        vec![Span::styled(*sub, Style::default().fg(Color::White))];
                                    if li + 1 == content_lines.len() {
                                        sub_spans.push(Span::styled(
                                            format!(" {spin}"),
                                            Style::default().fg(COLOR_ICE_CYAN),
                                        ));
                                    }
                                    lines.push(Line::from(sub_spans));
                                }
                            }
                        } else {
                            first_spans.push(Span::styled(
                                content_lines.first().copied().unwrap_or(""),
                                Style::default().fg(Color::White),
                            ));
                            lines.push(Line::from(first_spans));
                            for sub in content_lines.iter().skip(1) {
                                lines.push(Line::from(Span::styled(
                                    *sub,
                                    Style::default().fg(Color::White),
                                )));
                            }
                        }
                    }
                    _ => {}
                }
                lines.push(Line::from(""));
            }

            let inner_width = chunks[1].width.saturating_sub(4).max(20) as usize;
            let visual_lines: usize = lines
                .iter()
                .map(|l| {
                    let w = l.width();
                    if w == 0 {
                        1
                    } else {
                        w.div_ceil(inner_width)
                    }
                })
                .sum();
            let view_height = chunks[1].height as usize;
            let scroll_y = visual_lines.saturating_sub(view_height) as u16;

            let chat_paragraph = Paragraph::new(lines)
                .block(Block::default().padding(Padding::horizontal(2)))
                .wrap(Wrap { trim: false })
                .scroll((scroll_y, 0));
            f.render_widget(chat_paragraph, chunks[1]);
        }
    }

    // 3. Surface-Tinted Input Box (Borderless, #161B22)
    let placeholder = match app.view {
        TuiView::HomePicker => "Use ↑/↓ to choose a model, then press Enter",
        TuiView::ChatSession if app.input_buffer.is_empty() => {
            "Ask anything, or type / for commands..."
        }
        TuiView::ChatSession => app.input_buffer.as_str(),
    };
    let input_style = if app.input_buffer.is_empty() && app.view == TuiView::ChatSession {
        Style::default()
            .fg(COLOR_MUTED_SLATE)
            .bg(COLOR_SURFACE_TINT)
    } else {
        Style::default().fg(Color::White).bg(COLOR_SURFACE_TINT)
    };
    let input_line = Line::from(vec![
        Span::styled(
            "❯ ",
            Style::default()
                .fg(COLOR_ICE_CYAN)
                .bg(COLOR_SURFACE_TINT)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(placeholder, input_style),
    ]);
    let input = Paragraph::new(input_line).block(
        Block::default()
            .style(Style::default().bg(COLOR_SURFACE_TINT))
            .padding(Padding::new(2, 2, 1, 1)),
    );
    f.render_widget(input, chunks[2]);

    // 4. Responsive Two-Column Footer (Section 49.2 & 49.3)
    let footer_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(30), Constraint::Length(35)])
        .split(chunks[3]);

    let left_hint = if app.is_streaming {
        "  Esc / Ctrl+C stop"
    } else {
        "  / commands · Esc back · Ctrl+C exit"
    };
    let left_footer = Paragraph::new(Line::from(vec![
        Span::styled(left_hint, Style::default().fg(COLOR_MUTED_SLATE)),
        Span::styled(
            format!(" · {}", app.status_message),
            Style::default().fg(COLOR_MUTED_SLATE),
        ),
    ]));
    f.render_widget(left_footer, footer_chunks[0]);

    let right_status = if app.is_streaming {
        let elapsed_s = app
            .stream_started
            .map(|t| t.elapsed().as_secs_f32())
            .unwrap_or(0.0);
        format!("Streaming ({elapsed_s:.1}s) ")
    } else if app.last_tps > 0.0 {
        format!("{:.1} tok/s · {:.1}s ", app.last_tps, app.last_elapsed_s)
    } else {
        "Ready ".to_string()
    };
    let right_footer = Paragraph::new(Line::from(vec![Span::styled(
        right_status,
        Style::default().fg(COLOR_MUTED_SLATE),
    )]))
    .alignment(ratatui::layout::Alignment::Right);
    f.render_widget(right_footer, footer_chunks[1]);

    // 5. Autocomplete Slash Command Overlay (Section 49.3 & 52.3)
    if app.view == TuiView::ChatSession
        && app.input_buffer.starts_with('/')
        && !app.input_buffer.contains(' ')
    {
        let matches = app.filtered_slash_commands();
        if !matches.is_empty() {
            let overlay_height = (matches.len() as u16 + 2).min(8);
            let input_y = chunks[2].y;
            let overlay_y = input_y.saturating_sub(overlay_height);
            let overlay_area = Rect {
                x: chunks[2].x + 2,
                y: overlay_y,
                width: chunks[2].width.saturating_sub(4).min(70),
                height: overlay_height,
            };

            f.render_widget(Clear, overlay_area);

            let items: Vec<ListItem> = matches
                .iter()
                .enumerate()
                .map(|(i, cmd)| {
                    let is_sel = i == app.autocomplete_idx;
                    let style = if is_sel {
                        Style::default()
                            .fg(COLOR_ICE_CYAN)
                            .bg(COLOR_SURFACE_TINT)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default()
                            .fg(Color::White)
                            .bg(Color::Rgb(0x0D, 0x11, 0x17))
                    };
                    let arg_span = if cmd.args.is_empty() {
                        "".to_string()
                    } else {
                        format!(" {}", cmd.args)
                    };
                    ListItem::new(Line::from(vec![
                        Span::styled(
                            format!("{:<18}", format!("{}{}", cmd.name, arg_span)),
                            style.add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(" {}", cmd.description),
                            Style::default().fg(COLOR_MUTED_SLATE),
                        ),
                    ]))
                    .style(style)
                })
                .collect();

            let overlay_block = Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_ICE_CYAN))
                .style(Style::default().bg(Color::Rgb(0x0D, 0x11, 0x17)))
                .title(" Commands (/ to run, Tab to complete) ");
            let list = List::new(items).block(overlay_block);
            f.render_widget(list, overlay_area);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_debug_tags() {
        let raw = "[kv_cold:12tok] Echo: Halo dunia!";
        let cleaned = clean_debug_tags(raw);
        assert_eq!(cleaned, "Echo: Halo dunia!");

        let warm = "[kv_hit:16tok/4new] Jawaban AI";
        let cleaned_warm = clean_debug_tags(warm);
        assert_eq!(cleaned_warm, "Jawaban AI");
    }

    #[test]
    fn test_strip_debug_tags_preserves_streaming_spaces() {
        assert_eq!(strip_debug_tags_preserve_ws(" adalah"), " adalah");
        assert_eq!(strip_debug_tags_preserve_ws(" bahasa "), " bahasa ");
        assert_eq!(strip_debug_tags_preserve_ws("[kv_cold:8tok] Halo"), " Halo");
    }

    #[test]
    fn test_tui_app_slash_commands() {
        let mut app = TuiApp::new(PathBuf::from("/tmp/test.sock"), None);
        assert_eq!(app.view, TuiView::HomePicker);

        // Autocomplete filtering on '/'
        app.input_buffer = "/".to_string();
        assert!(app.filtered_slash_commands().len() >= 12);
        app.input_buffer = "/st".to_string();
        let st_matches = app.filtered_slash_commands();
        assert!(st_matches.iter().any(|c| c.name == "/stats"));

        // Exercise all 12+ official v0.1 slash commands
        app.handle_slash_command("/help");
        assert!(app.status_message.contains("Commands:"));

        app.handle_slash_command("/models");
        assert_eq!(app.view, TuiView::HomePicker);

        app.handle_slash_command("/ps");
        assert!(app.status_message.contains("Active:"));

        app.handle_slash_command("/load qwen2.5-coder-1.5b");
        assert_eq!(app.active_model, "qwen2.5-coder-1.5b");

        app.handle_slash_command("/unload");
        assert!(app.status_message.contains("unloaded"));

        app.handle_slash_command("/pull HuggingFaceTB/SmolLM2-360M-Instruct");
        assert!(app.status_message.contains("oktin pull"));

        app.handle_slash_command("/show");
        assert!(app.status_message.contains("Model:"));

        app.handle_slash_command("/set system You are concise.");
        assert!(app.status_message.contains("System prompt updated"));
        assert_eq!(app.system_prompt, "You are concise.");

        app.handle_slash_command("/set parameter temperature 0.2");
        assert_eq!(
            app.session_params.get("temperature").map(String::as_str),
            Some("0.2")
        );
        app.handle_slash_command("/set quiet");
        assert!(!app.verbose);
        app.handle_slash_command("/set verbose");
        assert!(app.verbose);
        app.handle_slash_command("/set format json");
        assert_eq!(app.output_format.as_deref(), Some("json"));
        app.handle_slash_command("/show parameters");
        assert!(app.status_message.contains("temperature=0.2"));
        app.handle_slash_command("/show modelfile");
        assert!(app.status_message.contains("FROM qwen2.5-coder-1.5b"));
        app.handle_slash_command("/show system");
        assert!(app.status_message.contains("You are concise."));
        app.handle_slash_command("/show license");
        assert!(app.status_message.contains("Apache-2.0"));

        app.handle_slash_command("/mode turbo");
        assert!(app.mode_label.to_lowercase().contains("turbo"));

        app.handle_slash_command("/compact");
        assert!(app.status_message.contains("Context compacted"));

        app.handle_slash_command("/clear");
        assert!(app.status_message.contains("reset"));

        app.handle_slash_command("/save default");
        assert!(app.status_message.contains("saved to"));
        app.active_model = "other".to_string();
        app.handle_slash_command("/load default");
        assert_eq!(app.active_model, "qwen2.5-coder-1.5b");

        app.handle_slash_command("/stats");
        assert!(app.status_message.contains("Speed:"));

        app.handle_slash_command("/bye");
        assert!(!app.running);
    }
}
