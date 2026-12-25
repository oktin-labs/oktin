//! Elastic Resource Governor for coexistence (`shared`), full-silicon (`dedicated`),
//! and adaptive (`auto`) execution across laptops, desktops, servers, and ARM64 SBCs.

use std::fmt;
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;

/// Live-switchable resource governance profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GovernorMode {
    /// Adapts smoothly between `Shared` and `Dedicated` based on host pressure.
    #[default]
    Auto,
    /// Protects OS/desktop compositor headroom with adaptive yields and thermal backoff.
    Shared,
    /// Unlocks full silicon bandwidth with minimal safety floor and zero voluntary yields.
    Dedicated,
}

impl GovernorMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "shared" | "coexist" => Some(Self::Shared),
            "dedicated" | "full" | "max" => Some(Self::Dedicated),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Shared => "shared",
            Self::Dedicated => "dedicated",
        }
    }
}

impl fmt::Display for GovernorMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic pressure & thermal escalation ladder (Levels 0–4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum TrimLevel {
    #[default]
    Normal = 0,
    Mild = 1,
    Moderate = 2,
    High = 3,
    Critical = 4,
}

impl TrimLevel {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Mild => "mild",
            Self::Moderate => "moderate",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// Parsed Linux Pressure Stall Information (PSI) reading from `/proc/pressure/*`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PsiSample {
    pub some_avg10: f32,
    pub some_avg60: f32,
    pub full_avg10: f32,
    pub full_avg60: f32,
}

/// Parses Linux `/proc/pressure/memory` or `/proc/pressure/cpu` contents.
pub fn parse_psi_pressure(contents: &str) -> PsiSample {
    let mut sample = PsiSample::default();
    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        let kind = parts.next().unwrap_or("");
        let mut avg10 = 0.0f32;
        let mut avg60 = 0.0f32;
        for kv in parts {
            if let Some(v) = kv.strip_prefix("avg10=") {
                avg10 = v.parse::<f32>().unwrap_or(0.0);
            } else if let Some(v) = kv.strip_prefix("avg60=") {
                avg60 = v.parse::<f32>().unwrap_or(0.0);
            }
        }
        match kind {
            "some" => {
                sample.some_avg10 = avg10;
                sample.some_avg60 = avg60;
            }
            "full" => {
                sample.full_avg10 = avg10;
                sample.full_avg60 = avg60;
            }
            _ => {}
        }
    }
    sample
}

/// Reads Linux `/proc/pressure/memory` if available.
pub fn read_psi_memory() -> PsiSample {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/pressure/memory") {
            return parse_psi_pressure(&text);
        }
    }
    PsiSample::default()
}

/// Reads Linux `/proc/pressure/cpu` if available.
pub fn read_psi_cpu() -> PsiSample {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/pressure/cpu") {
            return parse_psi_pressure(&text);
        }
    }
    PsiSample::default()
}

/// Parses a thermal zone temperature value (millidegrees C on Linux sysfs) to °C.
pub fn parse_thermal_millic(raw: &str) -> Option<f32> {
    let val = raw.trim().parse::<i64>().ok()?;
    if val <= -40_000 || val >= 200_000 {
        return None;
    }
    Some(val as f32 / 1000.0)
}

/// Reads the hottest valid temperature (°C) across `/sys/class/thermal/thermal_zone*/temp`.
pub fn read_thermal_max_c() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let base = Path::new("/sys/class/thermal");
        let entries = fs::read_dir(base).ok()?;
        let mut hottest: Option<f32> = None;
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("thermal_zone") {
                continue;
            }
            let temp_path = entry.path().join("temp");
            if let Ok(raw) = fs::read_to_string(temp_path)
                && let Some(c) = parse_thermal_millic(&raw)
            {
                hottest = Some(hottest.map_or(c, |prev| prev.max(c)));
            }
        }
        hottest
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// CPU topology summary supporting homogeneous cores, x86 P/E, and ARM `big.LITTLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreTopology {
    pub logical_cores: usize,
    pub big_cores: usize,
    pub little_cores: usize,
}

/// Detects big/LITTLE or P/E topology using Linux `cpu_capacity` sysfs entries when present.
pub fn detect_core_topology(logical_cores: usize) -> CoreTopology {
    #[cfg(target_os = "linux")]
    {
        let base = Path::new("/sys/devices/system/cpu");
        let mut caps: Vec<u64> = Vec::new();
        if let Ok(entries) = fs::read_dir(base) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if let Some(idx) = s.strip_prefix("cpu")
                    && !idx.is_empty()
                    && idx.chars().all(|c| c.is_ascii_digit())
                {
                    let cap_path = entry.path().join("cpu_capacity");
                    if let Ok(raw) = fs::read_to_string(cap_path)
                        && let Ok(c) = raw.trim().parse::<u64>()
                    {
                        caps.push(c);
                    }
                }
            }
        }
        if !caps.is_empty() {
            let max_cap = *caps.iter().max().unwrap_or(&0);
            if max_cap > 0 {
                let big = caps.iter().filter(|&&c| c * 10 >= max_cap * 8).count();
                let little = caps.len().saturating_sub(big);
                if little > 0 {
                    return CoreTopology {
                        logical_cores,
                        big_cores: big.max(1),
                        little_cores: little,
                    };
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let sysctl_usize = |key: &str| -> Option<usize> {
            let out = std::process::Command::new("sysctl")
                .args(["-n", key])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<usize>()
                .ok()
        };
        if let (Some(p), Some(e)) = (
            sysctl_usize("hw.perflevel0.physicalcpu"),
            sysctl_usize("hw.perflevel1.physicalcpu"),
        ) {
            if p > 0 && e > 0 {
                return CoreTopology {
                    logical_cores,
                    big_cores: p,
                    little_cores: e,
                };
            }
        }
    }
    CoreTopology {
        logical_cores,
        big_cores: logical_cores.max(1),
        little_cores: 0,
    }
}

/// Evaluates the deterministic `TRIM` escalation level from memory, PSI, and thermal inputs.
pub fn evaluate_trim_level(
    mode: GovernorMode,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    thermal_c: Option<f32>,
) -> TrimLevel {
    if avail_ram_mb < 256 || thermal_c.is_some_and(|t| t >= 90.0) {
        return TrimLevel::Critical;
    }

    if mode == GovernorMode::Dedicated {
        // Dedicated mode ignores soft coexistence pressure and only backs off on severe hazards.
        return if avail_ram_mb < 512
            || psi_mem.full_avg10 >= 15.0
            || thermal_c.is_some_and(|t| t >= 85.0)
        {
            TrimLevel::High
        } else {
            TrimLevel::Normal
        };
    }

    if avail_ram_mb < 512 || psi_mem.full_avg10 >= 5.0 || thermal_c.is_some_and(|t| t >= 82.0) {
        return TrimLevel::High;
    }
    if avail_ram_mb < 1024 || psi_mem.some_avg10 >= 15.0 || thermal_c.is_some_and(|t| t >= 76.0) {
        return TrimLevel::Moderate;
    }
    if psi_mem.some_avg10 >= 5.0 || thermal_c.is_some_and(|t| t >= 70.0) {
        return TrimLevel::Mild;
    }
    TrimLevel::Normal
}

/// Effective runtime parameters derived by the Elastic Resource Governor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GovernorPlan {
    pub mode: GovernorMode,
    pub trim_level: TrimLevel,
    pub prefill_chunk: usize,
    pub yield_ms: u64,
    pub recommended_kv_quant: &'static str,
    pub psi_mem_some: f32,
    pub thermal_c: Option<f32>,
}

/// Computes the live governor plan for the current host state.
pub fn compute_governor_plan(
    mode: GovernorMode,
    total_ram_mb: u64,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    thermal_c: Option<f32>,
) -> GovernorPlan {
    let trim_level = evaluate_trim_level(mode, avail_ram_mb, psi_mem, thermal_c);
    let prefill_chunk = match (mode, trim_level) {
        (GovernorMode::Dedicated, TrimLevel::Normal) => 64,
        (_, TrimLevel::Normal) => 32,
        (_, TrimLevel::Mild) => 16,
        (_, TrimLevel::Moderate | TrimLevel::High | TrimLevel::Critical) => 8,
    };
    let yield_ms = match (mode, trim_level) {
        (GovernorMode::Dedicated, _) => 0,
        (_, TrimLevel::Normal) => 0,
        (_, TrimLevel::Mild) => 1,
        (_, TrimLevel::Moderate | TrimLevel::High | TrimLevel::Critical) => 2,
    };
    // Adaptive low-RAM rule derived from available memory headroom (pure, no fixed total-RAM ceiling).
    let recommended_kv_quant = if (avail_ram_mb > 0 && avail_ram_mb <= 4096)
        || (total_ram_mb > 0 && avail_ram_mb > 0 && avail_ram_mb * 4 < total_ram_mb)
    {
        "k8v4"
    } else {
        "bf16"
    };
    GovernorPlan {
        mode,
        trim_level,
        prefill_chunk,
        yield_ms,
        recommended_kv_quant,
        psi_mem_some: psi_mem.some_avg10,
        thermal_c,
    }
}

/// Applies best-effort OS-native scheduling priority / QoS for the active governor mode:
/// - Linux: `setpriority(PRIO_PROCESS, 0, nice)` (`+5` in `shared`, `0` otherwise)
/// - macOS: `pthread_set_qos_class_self_np` (`UTILITY` in `shared`, `USER_INTERACTIVE` in `dedicated`)
/// - Windows: `SetProcessInformation(ProcessPowerThrottling)` (`EcoQoS` on in `shared`, off in `dedicated`)
pub fn apply_os_qos(mode: GovernorMode) {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        const PRIO_PROCESS: i32 = 0;
        let prio = match mode {
            GovernorMode::Shared => 5,
            GovernorMode::Auto | GovernorMode::Dedicated => 0,
        };
        // SAFETY: Standard POSIX setpriority syscall on current process (who=0).
        let _ = unsafe { setpriority(PRIO_PROCESS, 0, prio) };
    }

    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        const QOS_CLASS_DEFAULT: u32 = 0x15;
        const QOS_CLASS_UTILITY: u32 = 0x11;
        let cls = match mode {
            GovernorMode::Shared => QOS_CLASS_UTILITY,
            GovernorMode::Auto => QOS_CLASS_DEFAULT,
            GovernorMode::Dedicated => QOS_CLASS_USER_INTERACTIVE,
        };
        // SAFETY: Standard Apple libpthread QoS hint for the current thread.
        let _ = unsafe { pthread_set_qos_class_self_np(cls, 0) };
    }

    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessPowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetProcessInformation(
                hprocess: *mut core::ffi::c_void,
                class: u32,
                info: *const core::ffi::c_void,
                size: u32,
            ) -> i32;
        }
        const PROCESS_POWER_THROTTLING: u32 = 4;
        const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
        const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
        let state = ProcessPowerThrottlingState {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: if mode == GovernorMode::Shared {
                PROCESS_POWER_THROTTLING_EXECUTION_SPEED
            } else {
                0
            },
        };
        // SAFETY: Valid repr(C) PROCESS_POWER_THROTTLING_STATE for current process handle.
        let _ = unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                (&state as *const ProcessPowerThrottlingState).cast(),
                core::mem::size_of::<ProcessPowerThrottlingState>() as u32,
            )
        };
    }
}

/// Convenience helper sampling live host metrics and computing the active plan.
pub fn sample_live_plan(mode: GovernorMode, total_ram_mb: u64) -> GovernorPlan {
    let avail = crate::available_ram_mb();
    let psi_mem = read_psi_memory();
    let thermal = read_thermal_max_c();
    compute_governor_plan(mode, total_ram_mb, avail, psi_mem, thermal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_psi_pressure() {
        let sample = "\
some avg10=12.50 avg60=4.20 avg300=1.00 total=123456
full avg10=2.75 avg60=0.50 avg300=0.10 total=4567
";
        let psi = parse_psi_pressure(sample);
        assert!((psi.some_avg10 - 12.5).abs() < 1e-4);
        assert!((psi.some_avg60 - 4.2).abs() < 1e-4);
        assert!((psi.full_avg10 - 2.75).abs() < 1e-4);
    }

    #[test]
    fn test_trim_escalation_and_dedicated_mode() {
        let calm = PsiSample::default();
        assert_eq!(
            evaluate_trim_level(GovernorMode::Auto, 4096, calm, Some(55.0)),
            TrimLevel::Normal
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Shared, 4096, calm, Some(72.0)),
            TrimLevel::Mild
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Shared, 900, calm, Some(60.0)),
            TrimLevel::Moderate
        );
        let severe = PsiSample {
            some_avg10: 25.0,
            full_avg10: 8.0,
            ..Default::default()
        };
        assert_eq!(
            evaluate_trim_level(GovernorMode::Auto, 4096, severe, Some(60.0)),
            TrimLevel::High
        );
        // Dedicated ignores mild/moderate pressure until severe hazard.
        assert_eq!(
            evaluate_trim_level(GovernorMode::Dedicated, 4096, severe, Some(75.0)),
            TrimLevel::Normal
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Dedicated, 200, calm, Some(60.0)),
            TrimLevel::Critical
        );
    }

    #[test]
    fn test_sbc_low_ram_selects_k8v4() {
        let p = compute_governor_plan(GovernorMode::Auto, 8192, 4096, PsiSample::default(), None);
        assert_eq!(p.recommended_kv_quant, "k8v4");
        let p16 =
            compute_governor_plan(GovernorMode::Auto, 16384, 8192, PsiSample::default(), None);
        assert_eq!(p16.recommended_kv_quant, "bf16");
    }

    #[test]
    fn test_thermal_parsing() {
        assert_eq!(parse_thermal_millic("68500\n"), Some(68.5));
        assert_eq!(parse_thermal_millic("bad"), None);
        assert_eq!(parse_thermal_millic("-50000"), None);
    }
}
