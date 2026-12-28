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

/// User-selectable OOM/memory guard tier (inspired by oMLX memory-guard profiles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryGuardTier {
    /// Conservative headroom: caps hot AI RAM to ~60% of available (keeps OS/desktop responsive).
    Safe,
    /// Default balanced headroom: caps hot AI RAM to ~75% of available.
    #[default]
    Balanced,
    /// Maximum capacity: caps hot AI RAM to ~90% of available (min 512 MB safety floor).
    Aggressive,
}

impl MemoryGuardTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::Balanced => "balanced",
            Self::Aggressive => "aggressive",
        }
    }
}

/// Parses `--memory-guard <safe|balanced|aggressive|NG>` (e.g. `safe`, `aggressive`, `12` / `12g` / `12gb`).
pub fn parse_memory_guard(raw: &str) -> Option<(MemoryGuardTier, Option<u64>)> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "safe" => Some((MemoryGuardTier::Safe, None)),
        "balanced" | "default" => Some((MemoryGuardTier::Balanced, None)),
        "aggressive" | "max" => Some((MemoryGuardTier::Aggressive, None)),
        _ => {
            let num = s
                .strip_suffix("gb")
                .or_else(|| s.strip_suffix('g'))
                .unwrap_or(&s);
            let gb = num.parse::<u64>().ok()?;
            if gb == 0 {
                return None;
            }
            Some((MemoryGuardTier::Balanced, Some(gb.saturating_mul(1024))))
        }
    }
}

/// Computes effective hot RAM budget (MB) enforcing OOM safety floor and optional explicit cap.
pub fn apply_memory_guard(
    total_mb: u64,
    avail_mb: u64,
    tier: MemoryGuardTier,
    cap_mb: Option<u64>,
) -> u64 {
    let floor_mb = match tier {
        MemoryGuardTier::Safe => 2048,
        MemoryGuardTier::Balanced => 1024,
        MemoryGuardTier::Aggressive => 512,
    };
    let pct = match tier {
        MemoryGuardTier::Safe => 60,
        MemoryGuardTier::Balanced => 75,
        MemoryGuardTier::Aggressive => 90,
    };
    let base = avail_mb.min(total_mb);
    let safe_avail = base.saturating_sub(floor_mb);
    let tier_budget = (base.saturating_mul(pct) / 100).min(safe_avail);
    let guarded = match cap_mb {
        Some(cap) => tier_budget.min(cap),
        None => tier_budget,
    };
    guarded.max(if base > 256 { 256 } else { base })
}

pub use oktin_protocol::TrimLevel;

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
        return TrimLevel::L4RejectNew;
    }

    if mode == GovernorMode::Dedicated {
        // Dedicated mode ignores soft coexistence pressure and only backs off on severe hazards.
        return if avail_ram_mb < 512
            || psi_mem.full_avg10 >= 15.0
            || thermal_c.is_some_and(|t| t >= 85.0)
        {
            TrimLevel::L3DowngradeOrUnload
        } else {
            TrimLevel::L0Normal
        };
    }

    if avail_ram_mb < 512 || psi_mem.full_avg10 >= 5.0 || thermal_c.is_some_and(|t| t >= 82.0) {
        return TrimLevel::L3DowngradeOrUnload;
    }
    if avail_ram_mb < 1024 || psi_mem.some_avg10 >= 15.0 || thermal_c.is_some_and(|t| t >= 76.0) {
        return TrimLevel::L2EvictColdKv;
    }
    if psi_mem.some_avg10 >= 5.0 || thermal_c.is_some_and(|t| t >= 70.0) {
        return TrimLevel::L1ShrinkScratch;
    }
    TrimLevel::L0Normal
}

/// Threshold constants for zero-freeze desktop coexistence.
const AUTO_PRESSURE_CPU_SOME_AVG10: f32 = 15.0;
const AUTO_PRESSURE_MEM_SOME_AVG10: f32 = 5.0;
const AUTO_PRESSURE_THERMAL_C: f32 = 80.0;
const AUTO_IDLE_CPU_SOME_AVG10: f32 = 2.0;
const AUTO_IDLE_MEM_SOME_AVG10: f32 = 1.0;
const AUTO_IDLE_THERMAL_C: f32 = 75.0;
const DEDICATED_CRITICAL_THERMAL_C: f32 = 92.0;

/// Returns `true` when CPU/memory PSI or thermal readings indicate active host contention.
pub fn is_desktop_pressured(
    psi_mem: PsiSample,
    psi_cpu: PsiSample,
    thermal_c: Option<f32>,
) -> bool {
    psi_cpu.some_avg10 >= AUTO_PRESSURE_CPU_SOME_AVG10
        || psi_mem.some_avg10 >= AUTO_PRESSURE_MEM_SOME_AVG10
        || thermal_c.is_some_and(|t| t >= AUTO_PRESSURE_THERMAL_C)
}

/// Returns `true` when the host is cool and idle enough to unlock full throughput in `Auto` mode.
fn is_host_idle_and_cool(psi_mem: PsiSample, psi_cpu: PsiSample, thermal_c: Option<f32>) -> bool {
    psi_cpu.some_avg10 < AUTO_IDLE_CPU_SOME_AVG10
        && psi_mem.some_avg10 < AUTO_IDLE_MEM_SOME_AVG10
        && thermal_c.is_none_or(|t| t < AUTO_IDLE_THERMAL_C)
}

/// Target POSIX `nice` value for the given governor mode and contention state.
fn target_nice(mode: GovernorMode, pressured: bool) -> i32 {
    match mode {
        GovernorMode::Shared => 5,
        GovernorMode::Auto if pressured => 5,
        GovernorMode::Auto | GovernorMode::Dedicated => 0,
    }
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

/// Computes the live governor plan for the current host state (memory PSI + thermal).
pub fn compute_governor_plan(
    mode: GovernorMode,
    total_ram_mb: u64,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    thermal_c: Option<f32>,
) -> GovernorPlan {
    compute_governor_plan_with_cpu(
        mode,
        total_ram_mb,
        avail_ram_mb,
        psi_mem,
        PsiSample::default(),
        thermal_c,
    )
}

/// Computes the live governor plan using memory PSI, CPU PSI, and thermal inputs.
pub fn compute_governor_plan_with_cpu(
    mode: GovernorMode,
    total_ram_mb: u64,
    avail_ram_mb: u64,
    psi_mem: PsiSample,
    psi_cpu: PsiSample,
    thermal_c: Option<f32>,
) -> GovernorPlan {
    let trim_level = evaluate_trim_level(mode, avail_ram_mb, psi_mem, thermal_c);
    let (prefill_chunk, yield_ms) = match mode {
        GovernorMode::Dedicated => {
            if thermal_c.is_some_and(|t| t >= DEDICATED_CRITICAL_THERMAL_C) {
                // Keep chunk >= 32 so GPU stays on the SMEM INT8 DP4A path (4x less DRAM energy/token)
                // while yielding 2ms between chunks for thermal relief.
                (32, 2)
            } else {
                // Full silicon throughput: unrestricted chunk (0) and zero voluntary yield.
                (0, 0)
            }
        }
        GovernorMode::Shared => match trim_level {
            TrimLevel::L0Normal => (32, 1),
            TrimLevel::L1ShrinkScratch => (16, 2),
            TrimLevel::L2EvictColdKv | TrimLevel::L3DowngradeOrUnload | TrimLevel::L4RejectNew => {
                (8, 4)
            }
        },
        GovernorMode::Auto => {
            let critical = matches!(
                trim_level,
                TrimLevel::L3DowngradeOrUnload | TrimLevel::L4RejectNew
            ) || psi_cpu.some_avg10 >= 40.0
                || psi_mem.some_avg10 >= 15.0
                || thermal_c.is_some_and(|t| t >= 88.0);
            let high = matches!(trim_level, TrimLevel::L2EvictColdKv)
                || psi_cpu.some_avg10 >= 25.0
                || psi_mem.some_avg10 >= 10.0
                || thermal_c.is_some_and(|t| t >= 84.0);
            let moderate = is_desktop_pressured(psi_mem, psi_cpu, thermal_c)
                || matches!(trim_level, TrimLevel::L1ShrinkScratch);

            if critical {
                // Keep chunk >= 32 to avoid the 4x slower/hotter DRAM-bound fallback below SMEM DP4A crossover.
                (32, 4)
            } else if high {
                (64, 2)
            } else if moderate {
                (64, 1)
            } else if is_host_idle_and_cool(psi_mem, psi_cpu, thermal_c) {
                // Idle/cool: unlock full speed (0 = unrestricted 128).
                (0, 0)
            } else {
                // Transition hysteresis band between idle and pressured.
                (64, 1)
            }
        }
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

/// Applies best-effort OS-native scheduling priority / QoS for the active governor mode
/// using live host pressure signals for `Auto` mode.
/// - Linux: `setpriority(PRIO_PROCESS, 0, nice)` (`+5` in `shared` or pressured `auto`, `0` otherwise)
/// - macOS: `pthread_set_qos_class_self_np` (`UTILITY` in `shared` or pressured `auto`, `USER_INTERACTIVE` in `dedicated`)
/// - Windows: `SetProcessInformation(ProcessPowerThrottling)` (`EcoQoS` on in `shared` or pressured `auto`, off otherwise)
pub fn apply_os_qos(mode: GovernorMode) {
    let pressured = mode == GovernorMode::Auto
        && is_desktop_pressured(read_psi_memory(), read_psi_cpu(), read_thermal_max_c());
    apply_os_qos_with_pressure(mode, pressured);
}

/// Applies best-effort OS-native scheduling priority / QoS for an explicit contention state.
pub fn apply_os_qos_with_pressure(mode: GovernorMode, pressured: bool) {
    let soften = matches!(mode, GovernorMode::Shared) || (mode == GovernorMode::Auto && pressured);

    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        const PRIO_PROCESS: i32 = 0;
        let prio = target_nice(mode, pressured);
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
        let cls = if soften {
            QOS_CLASS_UTILITY
        } else if mode == GovernorMode::Dedicated {
            QOS_CLASS_USER_INTERACTIVE
        } else {
            QOS_CLASS_DEFAULT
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
            state_mask: if soften {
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

    let _ = soften;
}

/// Convenience helper sampling live host metrics and computing the active plan.
pub fn sample_live_plan(mode: GovernorMode, total_ram_mb: u64) -> GovernorPlan {
    let avail = crate::available_ram_mb();
    let psi_mem = read_psi_memory();
    let psi_cpu = read_psi_cpu();
    let thermal = read_thermal_max_c();
    compute_governor_plan_with_cpu(mode, total_ram_mb, avail, psi_mem, psi_cpu, thermal)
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
            TrimLevel::L0Normal
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Shared, 4096, calm, Some(72.0)),
            TrimLevel::L1ShrinkScratch
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Shared, 900, calm, Some(60.0)),
            TrimLevel::L2EvictColdKv
        );
        let severe = PsiSample {
            some_avg10: 25.0,
            full_avg10: 8.0,
            ..Default::default()
        };
        assert_eq!(
            evaluate_trim_level(GovernorMode::Auto, 4096, severe, Some(60.0)),
            TrimLevel::L3DowngradeOrUnload
        );
        // Dedicated ignores mild/moderate pressure until severe hazard.
        assert_eq!(
            evaluate_trim_level(GovernorMode::Dedicated, 4096, severe, Some(75.0)),
            TrimLevel::L0Normal
        );
        assert_eq!(
            evaluate_trim_level(GovernorMode::Dedicated, 200, calm, Some(60.0)),
            TrimLevel::L4RejectNew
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

    #[test]
    fn test_auto_mode_idle_cool_and_pressure_step_down() {
        let calm = PsiSample {
            some_avg10: 0.5,
            ..Default::default()
        };
        // Idle & cool unlocks unrestricted throughput (0 = 128) with zero yield.
        let idle = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            calm,
            Some(55.0),
        );
        assert_eq!(idle.prefill_chunk, 0);
        assert_eq!(idle.yield_ms, 0);
        assert!(!is_desktop_pressured(calm, calm, Some(55.0)));
        assert_eq!(target_nice(GovernorMode::Auto, false), 0);

        // Moderate CPU pressure (>= 15.0) steps down to 64 / 1ms and softens OS priority.
        let cpu_mod = PsiSample {
            some_avg10: 15.0,
            ..Default::default()
        };
        let p_cpu_mod = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            cpu_mod,
            Some(55.0),
        );
        assert_eq!(p_cpu_mod.prefill_chunk, 64);
        assert_eq!(p_cpu_mod.yield_ms, 1);
        assert!(is_desktop_pressured(calm, cpu_mod, Some(55.0)));
        assert_eq!(target_nice(GovernorMode::Auto, true), 5);

        // Higher CPU pressure (>= 25.0) keeps SMEM DP4A active at 64 / 2ms.
        let cpu_high = PsiSample {
            some_avg10: 30.0,
            ..Default::default()
        };
        let p_cpu_high = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            cpu_high,
            Some(55.0),
        );
        assert_eq!(p_cpu_high.prefill_chunk, 64);
        assert_eq!(p_cpu_high.yield_ms, 2);

        // Severe CPU pressure (>= 40.0) steps down to 32 / 4ms (SMEM DP4A floor).
        let cpu_sev = PsiSample {
            some_avg10: 42.0,
            ..Default::default()
        };
        let p_cpu_sev = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            cpu_sev,
            Some(55.0),
        );
        assert_eq!(p_cpu_sev.prefill_chunk, 32);
        assert_eq!(p_cpu_sev.yield_ms, 4);

        // Memory pressure (>= 5.0) and thermal pressure (>= 80.0) trigger coexistence backoff.
        let mem_press = PsiSample {
            some_avg10: 5.0,
            ..Default::default()
        };
        let p_mem = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            mem_press,
            calm,
            Some(55.0),
        );
        assert_eq!(p_mem.prefill_chunk, 64);
        assert!(p_mem.yield_ms >= 1);
        assert!(is_desktop_pressured(mem_press, calm, Some(55.0)));

        let p_therm = compute_governor_plan_with_cpu(
            GovernorMode::Auto,
            16384,
            12288,
            calm,
            calm,
            Some(80.0),
        );
        assert_eq!(p_therm.prefill_chunk, 64);
        assert!(p_therm.yield_ms >= 2);
        assert!(is_desktop_pressured(calm, calm, Some(80.0)));
    }

    #[test]
    fn test_shared_mode_always_protects_desktop() {
        let calm = PsiSample::default();
        let p = compute_governor_plan_with_cpu(
            GovernorMode::Shared,
            16384,
            12288,
            calm,
            calm,
            Some(45.0),
        );
        assert!(p.prefill_chunk > 0 && p.prefill_chunk <= 32);
        assert!(p.yield_ms >= 1);
        assert_eq!(target_nice(GovernorMode::Shared, false), 5);
        assert_eq!(target_nice(GovernorMode::Shared, true), 5);

        let pressured = PsiSample {
            some_avg10: 20.0,
            full_avg10: 6.0,
            ..Default::default()
        };
        let p_high = compute_governor_plan_with_cpu(
            GovernorMode::Shared,
            16384,
            12288,
            pressured,
            pressured,
            Some(83.0),
        );
        assert!(p_high.prefill_chunk > 0 && p_high.prefill_chunk <= 32);
        assert!(p_high.yield_ms >= 1);
    }

    #[test]
    fn test_dedicated_mode_full_throughput_and_critical_thermal_backoff() {
        let heavy = PsiSample {
            some_avg10: 50.0,
            full_avg10: 10.0,
            ..Default::default()
        };
        let normal = compute_governor_plan_with_cpu(
            GovernorMode::Dedicated,
            16384,
            12288,
            heavy,
            heavy,
            Some(88.0),
        );
        assert_eq!(normal.prefill_chunk, 0);
        assert_eq!(normal.yield_ms, 0);
        assert_eq!(target_nice(GovernorMode::Dedicated, true), 0);

        let critical = compute_governor_plan_with_cpu(
            GovernorMode::Dedicated,
            16384,
            12288,
            PsiSample::default(),
            PsiSample::default(),
            Some(92.0),
        );
        assert_eq!(critical.prefill_chunk, 32);
        assert!(critical.yield_ms >= 1);
    }

    #[test]
    fn test_memory_guard_tiers_and_caps() {
        assert_eq!(
            parse_memory_guard("safe"),
            Some((MemoryGuardTier::Safe, None))
        );
        assert_eq!(
            parse_memory_guard("balanced"),
            Some((MemoryGuardTier::Balanced, None))
        );
        assert_eq!(
            parse_memory_guard("aggressive"),
            Some((MemoryGuardTier::Aggressive, None))
        );
        assert_eq!(
            parse_memory_guard("12gb"),
            Some((MemoryGuardTier::Balanced, Some(12 * 1024)))
        );
        assert_eq!(parse_memory_guard("0g"), None);
        assert_eq!(parse_memory_guard("bogus"), None);

        let safe = apply_memory_guard(16_384, 14_000, MemoryGuardTier::Safe, None);
        let bal = apply_memory_guard(16_384, 14_000, MemoryGuardTier::Balanced, None);
        let agg = apply_memory_guard(16_384, 14_000, MemoryGuardTier::Aggressive, None);
        assert!(safe < bal && bal < agg);
        assert_eq!(
            apply_memory_guard(16_384, 14_000, MemoryGuardTier::Aggressive, Some(4096)),
            4096
        );
    }
}
