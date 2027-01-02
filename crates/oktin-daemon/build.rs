use std::path::Path;
use std::process::Command;

fn strip_leading_v(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix('v').unwrap_or(trimmed).to_string()
}

fn git_output(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(oktin_blackwell)");
    if std::env::var_os("DEP_OKTIN_KERNELS_BLACKWELL").is_some() {
        println!("cargo::rustc-cfg=oktin_blackwell");
    }
    println!("cargo:rerun-if-env-changed=OKTIN_VERSION");
    for rel in ["../../.git/HEAD", "../../.git/packed-refs"] {
        if Path::new(rel).exists() {
            println!("cargo:rerun-if-changed={rel}");
        }
    }

    let version = std::env::var("OKTIN_VERSION")
        .ok()
        .map(|v| strip_leading_v(&v))
        .filter(|v| !v.is_empty())
        .or_else(|| {
            git_output(&["describe", "--tags", "--exact-match"]).map(|v| strip_leading_v(&v))
        })
        .or_else(|| {
            git_output(&["describe", "--tags", "--abbrev=7", "--always"])
                .map(|v| strip_leading_v(&v))
        })
        .unwrap_or_else(|| {
            std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.4".to_string())
        });

    println!("cargo:rustc-env=OKTIN_DISPLAY_VERSION={version}");
}
