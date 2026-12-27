//! Cross-platform power, energy (RAPL / NVML), and thermal telemetry helpers.
//! Pure standard library — zero extra crate dependencies.

#[cfg(target_os = "linux")]
use std::fs;
use std::process::Command;

/// Instantaneous power/thermal snapshot from the host GPU/CPU.
#[derive(Debug, Clone, Default)]
pub struct PowerSnapshot {
    /// GPU board power draw in Watts (from `nvidia-smi` when available).
    pub gpu_power_w: Option<f64>,
    /// GPU core temperature in degrees Celsius.
    pub gpu_temp_c: Option<f64>,
    /// Active GPU clock throttle reasons bitmask string (e.g. `0x0000000000000000`).
    pub gpu_throttle_reasons: Option<String>,
    /// Cumulative CPU package energy counter in microjoules (Linux RAPL).
    pub cpu_energy_uj: Option<u64>,
    /// Highest CPU/SoC thermal zone reading in degrees Celsius.
    pub cpu_temp_c: Option<f64>,
}

/// Reads Linux RAPL package energy counter (`energy_uj`) if readable by current user.
pub fn read_cpu_rapl_energy_uj() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        for path in [
            "/sys/class/powercap/intel-rapl:0/energy_uj",
            "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj",
        ] {
            if let Ok(raw) = fs::read_to_string(path)
                && let Ok(v) = raw.trim().parse::<u64>()
            {
                return Some(v);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Reads the hottest readable thermal zone from `/sys/class/thermal/thermal_zone*/temp`.
pub fn read_cpu_temp_c() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let entries = fs::read_dir("/sys/class/thermal").ok()?;
        let mut max_c: Option<f64> = None;
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("thermal_zone") {
                continue;
            }
            let p = entry.path().join("temp");
            if let Ok(raw) = fs::read_to_string(p)
                && let Ok(milli_c) = raw.trim().parse::<f64>()
                && (0.0..150_000.0).contains(&milli_c)
            {
                let c = milli_c / 1000.0;
                max_c = Some(max_c.map_or(c, |prev| prev.max(c)));
            }
        }
        max_c
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Queries NVIDIA GPU power draw, temperature, and throttle bitmask via `nvidia-smi`.
/// Filters out spurious driver power readings (e.g. idle sensor glitches > 2.5x `power.limit`).
pub fn read_nvidia_power_snapshot() -> (Option<f64>, Option<f64>, Option<String>) {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=power.draw,power.limit,power.max_limit,temperature.gpu,clocks_throttle_reasons.active",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, None, None);
    };
    if !out.status.success() {
        return (None, None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(first) = text.lines().next() else {
        return (None, None, None);
    };
    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
    let raw_power = parts.first().and_then(|s| s.parse::<f64>().ok());
    let power_limit = parts
        .get(1)
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| parts.get(2).and_then(|s| s.parse::<f64>().ok()));
    let power = raw_power.filter(|&p| {
        if !p.is_finite() || p < 0.0 {
            return false;
        }
        if let Some(lim) = power_limit
            && lim > 0.0
            && p > lim * 2.5
        {
            return false;
        }
        true
    });
    let temp = parts.get(3).and_then(|s| s.parse::<f64>().ok());
    let throttle = parts.get(4).map(|s| s.to_string());
    (power, temp, throttle)
}

/// Captures a complete best-effort power & thermal snapshot.
pub fn sample_power() -> PowerSnapshot {
    let (gpu_power_w, gpu_temp_c, gpu_throttle_reasons) = read_nvidia_power_snapshot();
    PowerSnapshot {
        gpu_power_w,
        gpu_temp_c,
        gpu_throttle_reasons,
        cpu_energy_uj: read_cpu_rapl_energy_uj(),
        cpu_temp_c: read_cpu_temp_c(),
    }
}

/// Computes energy efficiency (`tok_per_s_per_w` and `mj_per_mtok`) from throughput and watts.
pub fn compute_efficiency(decode_tps: f64, power_w: f64) -> (f64, f64) {
    if decode_tps <= 0.0 || power_w <= 0.0 {
        return (0.0, 0.0);
    }
    let tps_per_w = decode_tps / power_w;
    // mJ per 1M tokens = (J/tok) * 1000 * 1e6 = (power_w / decode_tps) * 1e9
    let mj_per_mtok = (power_w / decode_tps) * 1_000_000_000.0;
    (tps_per_w, mj_per_mtok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_efficiency_math() {
        let (tps_w, mj_mtok) = compute_efficiency(100.0, 25.0);
        assert!((tps_w - 4.0).abs() < 1e-6);
        // 0.25 J/tok = 250 mJ/tok = 250_000_000 mJ/Mtok
        assert!((mj_mtok - 250_000_000.0).abs() < 1.0);
        assert_eq!(compute_efficiency(0.0, 25.0), (0.0, 0.0));
        assert_eq!(compute_efficiency(100.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn test_sample_power_no_panic() {
        let snap = sample_power();
        if let Some(t) = snap.cpu_temp_c {
            assert!((0.0..150.0).contains(&t));
        }
        if let Some(t) = snap.gpu_temp_c {
            assert!((0.0..150.0).contains(&t));
        }
    }
}
