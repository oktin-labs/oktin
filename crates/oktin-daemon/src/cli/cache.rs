use std::fs;
use std::path::PathBuf;

fn cache_root() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("oktin");
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(".cache").join("oktin");
    }
    PathBuf::from(".oktin-cache")
}

fn dir_size(path: &std::path::Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let Ok(entries) = fs::read_dir(path) else {
        return (0, 0);
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            let (f, b) = dir_size(&p);
            files += f;
            bytes += b;
        } else if let Ok(m) = p.metadata() {
            files += 1;
            bytes += m.len();
        }
    }
    (files, bytes)
}

pub fn cmd_cache(args: &[String]) {
    let action = args.first().map(String::as_str).unwrap_or("ls");
    let root = cache_root();
    match action {
        "ls" | "list" | "info" => {
            let (files, bytes) = dir_size(&root);
            println!("Cache Root : {}", root.display());
            println!(
                "Entries    : {} file(s), {:.2} MiB",
                files,
                bytes as f64 / (1024.0 * 1024.0)
            );
            let hw = root.join("hw_profile.json");
            println!(
                "HW Profile : {}",
                if hw.is_file() { "present" } else { "absent" }
            );
            let kernels = root.join("kernels");
            let (kf, kb) = dir_size(&kernels);
            println!(
                "PTX Kernels: {} file(s), {:.2} MiB",
                kf,
                kb as f64 / (1024.0 * 1024.0)
            );
        }
        "clean" => {
            if root.exists() {
                let _ = fs::remove_dir_all(&root);
                println!("Cleaned cache directory {}", root.display());
            } else {
                println!("Cache directory does not exist: {}", root.display());
            }
        }
        "verify" => {
            let hw = root.join("hw_profile.json");
            if hw.is_file() {
                match fs::read_to_string(&hw) {
                    Ok(txt) if txt.contains("fingerprint") => println!("[OK] hw_profile.json"),
                    _ => println!("[WARN] hw_profile.json appears malformed"),
                }
            } else {
                println!("[INFO] no hw_profile.json cached yet");
            }
            println!(
                "Tip: pass --verify-cache to 'oktin serve' or 'oktin run' to verify full .oktin payload checksums."
            );
        }
        other => {
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Error,
                "oktin-cli",
                "unknown_cache_subcmd",
                "Unknown cache subcommand '{other}'. Usage: oktin cache <ls|info|clean|verify>"
            );
            std::process::exit(1);
        }
    }
}
