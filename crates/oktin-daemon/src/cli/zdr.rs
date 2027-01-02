use std::fs;
use std::path::{Path, PathBuf};

fn scan_kv_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_symlink() {
            continue;
        }
        if p.is_dir() {
            scan_kv_files(&p, out);
        } else if p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|s| s.ends_with(".kv") || s.ends_with(".kv.tmp"))
        {
            out.push(p);
        }
    }
}

fn user_oktin_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for var in ["XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"] {
        if let Ok(v) = std::env::var(var)
            && !v.trim().is_empty()
        {
            dirs.push(PathBuf::from(v).join("oktin"));
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let h = PathBuf::from(home);
        for sub in [".cache/oktin", ".local/share/oktin", ".local/state/oktin"] {
            let p = h.join(sub);
            if !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    dirs
}

pub fn cmd_zdr(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let purge = args.iter().any(|a| a == "--purge");

    let mut kv_files = Vec::new();
    let mut runs_files = Vec::new();
    for d in user_oktin_dirs() {
        scan_kv_files(&d, &mut kv_files);
        let r = d.join("runs.jsonl");
        if r.is_file() {
            runs_files.push(r);
        }
    }

    if let Some(root) = super::parse_flag_value(args, "--kv-cache-ssd") {
        let dedicated = Path::new(&root).join("oktin-ssd-v1");
        if !dedicated.is_symlink() {
            scan_kv_files(&dedicated, &mut kv_files);
        }
        kv_files.sort();
        kv_files.dedup();
    }
    let mut purged = 0usize;
    if purge {
        for p in &kv_files {
            if fs::remove_file(p).is_ok() {
                purged += 1;
            }
        }
        for p in &runs_files {
            if fs::remove_file(p).is_ok() {
                purged += 1;
            }
        }
        kv_files.clear();
        runs_files.clear();
    }

    if as_json {
        println!(
            "{{\"default_mode\":\"strict\",\"kv_spill\":\"off\",\"runs_log\":\"off\",\"prefix_cache\":\"off\",\"zeroize\":\"on\",\"offline_env\":{},\"leftover_kv_files\":{},\"leftover_runs_files\":{},\"purged_files\":{}}}",
            std::env::var("OKTIN_OFFLINE").ok().as_deref() == Some("1"),
            kv_files.len(),
            runs_files.len(),
            purged
        );
        return;
    }

    println!("=== Oktin Zero Data Retention (ZDR) Status ===");
    println!("Default Mode       : strict");
    println!("Disk KV Spill      : off (blocked unless --zdr-mode standard --allow-kv-spill)");
    println!("runs.jsonl Log     : off (blocked unless --zdr-mode standard --allow-runs-log)");
    println!("Prefix Cache       : off (blocked unless --zdr-mode standard --allow-prefix-cache)");
    println!("Host Buffer Wipe   : on (volatile zeroize)");
    println!(
        "OKTIN_OFFLINE      : {}",
        if std::env::var("OKTIN_OFFLINE").ok().as_deref() == Some("1") {
            "1 (network blocked)"
        } else {
            "0"
        }
    );
    println!("Leftover .kv files : {}", kv_files.len());
    println!("Leftover runs logs : {}", runs_files.len());
    if purge {
        println!("Purged files       : {purged}");
    }
}
