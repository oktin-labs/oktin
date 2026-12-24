use super::parse_flag_value;
use std::path::PathBuf;

pub fn cmd_runs(args: &[String]) {
    let limit: usize = parse_flag_value(args, "--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let path = if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        PathBuf::from(xdg).join("oktin").join("runs.jsonl")
    } else if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
    {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("oktin")
            .join("runs.jsonl")
    } else {
        std::env::temp_dir().join("oktin-runs.jsonl")
    };
    let Ok(txt) = std::fs::read_to_string(&path) else {
        println!("No run receipts recorded yet at {}", path.display());
        return;
    };
    let lines: Vec<&str> = txt.lines().filter(|l| !l.trim().is_empty()).collect();
    for line in lines.iter().rev().take(limit).rev() {
        println!("{line}");
    }
}
