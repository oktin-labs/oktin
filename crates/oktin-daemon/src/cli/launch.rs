use super::parse_flag_value;
use std::process;

pub fn cmd_launch(args: &[String]) {
    let url =
        parse_flag_value(args, "--url").unwrap_or_else(|| "http://127.0.0.1:8080".to_string());
    let mut agent: Option<String> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--url" {
            skip_next = true;
            continue;
        }
        if !a.starts_with('-') {
            agent = Some(a.to_ascii_lowercase());
            break;
        }
    }
    let bind_addr = url
        .trim_end_matches('/')
        .strip_prefix("http://")
        .or_else(|| url.trim_end_matches('/').strip_prefix("https://"))
        .and_then(|s| s.split('/').next())
        .filter(|s| !s.is_empty())
        .unwrap_or("127.0.0.1:8080");
    match agent.as_deref() {
        Some("opencode") => {
            println!(
                "# Start Oktin:\noktin serve --device auto --quant q4\noktin-edge --bind {bind_addr} --no-auth-loopback\n"
            );
            println!(
                "# OpenCode OpenAI-compatible env:\nexport OPENAI_BASE_URL={url}/v1\nexport OPENAI_API_KEY=oktin-local"
            );
        }
        Some("claude") => {
            println!(
                "# Start Oktin:\noktin serve --device auto --quant q4\noktin-edge --bind {bind_addr} --no-auth-loopback\n"
            );
            println!(
                "# Claude Code Anthropic-compatible env:\nexport ANTHROPIC_BASE_URL={url}\nexport ANTHROPIC_AUTH_TOKEN=oktin-local"
            );
        }
        Some("pi" | "hermes" | "openclaw") => {
            let name = agent.unwrap_or_default();
            println!(
                "# Point {name} to Oktin local OpenAI-compatible gateway:\nexport OPENAI_BASE_URL={url}/v1\nexport OPENAI_API_KEY=oktin-local"
            );
        }
        _ => {
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Error,
                "oktin-cli",
                "invalid_launch_agent",
                "Usage: oktin launch <opencode|claude|pi|hermes|openclaw> [--url http://127.0.0.1:8080]"
            );
            process::exit(1);
        }
    }
}
