//! Bounded micro-probe (`<= 250 ms`) and `~/.cache/oktin/hw_profile.json` cache.
//!
//! Measures CPU memory bandwidth cleanly without loading any model weights or shelling out.
//! GPU, L2 plateau, PCIe, and tile probes remain strictly `Option<f32>` / `Option<u32>` and
//! degrade cleanly to `None` when no matching device or probe deadline is met.

use crate::profile::MicroArchCaps;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Hard wall-clock budget for the CPU triad bandwidth probe.
pub const CPU_PROBE_BUDGET: Duration = Duration::from_millis(40);

/// Returns the default cached hardware profile path (`~/.cache/oktin/hw_profile.json`).
pub fn default_hw_profile_cache_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("oktin").join("hw_profile.json");
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("oktin")
            .join("hw_profile.json");
    }
    std::env::temp_dir().join("oktin-hw-profile.json")
}

/// Runs a bounded STREAM-triad-like CPU memory bandwidth probe (`a[i] = b[i] + s * c[i]`).
/// Returns GB/s, or `None` if buffer size is 0 or elapsed time is invalid.
pub fn probe_cpu_stream_bw_gbs(buffer_bytes: usize, deadline: Duration) -> Option<f32> {
    let elem_count = (buffer_bytes / std::mem::size_of::<f32>()).clamp(1024, 4 * 1024 * 1024);
    let mut a = vec![0.0f32; elem_count];
    let b = vec![1.25f32; elem_count];
    let c = vec![0.75f32; elem_count];
    let s = 3.0f32;

    let started = Instant::now();
    let mut iters: usize = 0;
    loop {
        for i in 0..elem_count {
            a[i] = b[i] + s * c[i];
        }
        std::hint::black_box(a[iters % elem_count]);
        iters += 1;
        if iters >= 2 || started.elapsed() >= deadline {
            break;
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    if elapsed <= 0.0 || !elapsed.is_finite() {
        return None;
    }
    // 2 reads + 1 write = 3 * 4 bytes per element per iteration
    let total_bytes = (elem_count as f64) * 12.0 * (iters as f64);
    let gbs = (total_bytes / elapsed) / 1e9;
    if gbs.is_finite() && gbs > 0.0 {
        Some(gbs as f32)
    } else {
        None
    }
}

/// Runs the bounded micro-probe suite and fills available fields in [`MicroArchCaps`].
pub fn run_bounded_microprobe(mut caps: MicroArchCaps) -> MicroArchCaps {
    if caps.measured_bw_cpu_gbs.is_none() {
        // 4 MiB triad fits cleanly within the 40 ms deadline on all hosts.
        caps.measured_bw_cpu_gbs = probe_cpu_stream_bw_gbs(4 * 1024 * 1024, CPU_PROBE_BUDGET);
    }
    caps
}

/// Saves a lightweight JSON summary of measured micro-arch capabilities.
pub fn save_microprobe_cache(
    path: &Path,
    fingerprint: &str,
    caps: &MicroArchCaps,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let opt_f32 = |v: Option<f32>| match v {
        Some(x) if x.is_finite() => format!("{x:.3}"),
        _ => "null".to_string(),
    };
    let opt_u32 = |v: Option<u32>| match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    };
    let json = format!(
        "{{\"fingerprint\":\"{fingerprint}\",\"measured_bw_cpu_gbs\":{},\"measured_bw_gpu_gbs\":{},\"measured_bw_pcie_h2d_gbs\":{},\"measured_bw_pcie_d2h_gbs\":{},\"measured_l2_speedup\":{},\"measured_prefill_tile_opt\":{}}}\n",
        opt_f32(caps.measured_bw_cpu_gbs),
        opt_f32(caps.measured_bw_gpu_gbs),
        opt_f32(caps.measured_bw_pcie_h2d_gbs),
        opt_f32(caps.measured_bw_pcie_d2h_gbs),
        opt_f32(caps.measured_l2_speedup),
        opt_u32(caps.measured_prefill_tile_opt),
    );
    fs::write(path, json)
}

/// Loads a cached `measured_bw_cpu_gbs` if the fingerprint matches.
pub fn load_microprobe_cache(path: &Path, expected_fingerprint: &str) -> Option<MicroArchCaps> {
    let raw = fs::read_to_string(path).ok()?;
    let marker = format!("\"fingerprint\":\"{expected_fingerprint}\"");
    if !raw.contains(&marker) {
        return None;
    }
    let mut caps = MicroArchCaps::default();
    if let Some(val) = extract_json_f32(&raw, "measured_bw_cpu_gbs") {
        caps.measured_bw_cpu_gbs = Some(val);
    }
    if let Some(val) = extract_json_f32(&raw, "measured_bw_gpu_gbs") {
        caps.measured_bw_gpu_gbs = Some(val);
    }
    if let Some(val) = extract_json_f32(&raw, "measured_bw_pcie_h2d_gbs") {
        caps.measured_bw_pcie_h2d_gbs = Some(val);
    }
    if let Some(val) = extract_json_f32(&raw, "measured_bw_pcie_d2h_gbs") {
        caps.measured_bw_pcie_d2h_gbs = Some(val);
    }
    if let Some(val) = extract_json_f32(&raw, "measured_l2_speedup") {
        caps.measured_l2_speedup = Some(val);
    }
    Some(caps)
}

fn extract_json_f32(json: &str, key: &str) -> Option<f32> {
    let pat = format!("\"{key}\":");
    let start = json.find(&pat)? + pat.len();
    let rest = json[start..].trim_start();
    if rest.starts_with("null") {
        return None;
    }
    let end = rest
        .find(|c: char| {
            !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+'
        })
        .unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_microprobe_and_cache_roundtrip() {
        let caps = run_bounded_microprobe(MicroArchCaps::default());
        assert!(caps.measured_bw_cpu_gbs.is_some_and(|v| v > 0.0));

        let path = std::env::temp_dir().join(format!("oktin_hw_probe_{}.json", std::process::id()));
        save_microprobe_cache(&path, "abc123", &caps).expect("save cache");
        assert!(load_microprobe_cache(&path, "wrong").is_none());
        let loaded = load_microprobe_cache(&path, "abc123").expect("load cache");
        assert!(loaded.measured_bw_cpu_gbs.is_some());
        let _ = fs::remove_file(&path);
    }
}
