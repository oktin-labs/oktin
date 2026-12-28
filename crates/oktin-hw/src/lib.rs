pub mod backend;
pub mod governor;
pub mod microprobe;
pub mod plan;
pub mod power;
pub mod profile;

use std::fmt;
use std::fs;
use std::path::Path;
use std::thread;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    SharedDevice,
    Dedicated,
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionMode::SharedDevice => write!(f, "SharedDevice (Personal Self-Host)"),
            ExecutionMode::Dedicated => write!(f, "Dedicated (Server / Datacenter)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyPreset {
    Safe,
    Balanced,
    Turbo,
}

impl PolicyPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "safe" | "hemat" => Some(Self::Safe),
            "balanced" | "seimbang" => Some(Self::Balanced),
            "turbo" | "maksimal" | "dedicated-max" => Some(Self::Turbo),
            _ => None,
        }
    }
}

impl fmt::Display for PolicyPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PolicyPreset::Safe => write!(f, "safe"),
            PolicyPreset::Balanced => write!(f, "balanced"),
            PolicyPreset::Turbo => write!(f, "turbo"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MadviseHint {
    Sequential,
    WillNeed,
}

impl fmt::Display for MadviseHint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MadviseHint::Sequential => write!(f, "MADV_SEQUENTIAL"),
            MadviseHint::WillNeed => write!(f, "MADV_WILLNEED"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimePolicy {
    pub preset: PolicyPreset,
    pub os_reserve_mb: Option<u64>,
    pub swap_spill_ratio: f64,
    pub madvise: MadviseHint,
    pub mlock_weights: bool,
    pub hugepages: bool,
    pub cpu_pinning: bool,
}

impl RuntimePolicy {
    pub fn from_preset(preset: PolicyPreset) -> Self {
        match preset {
            PolicyPreset::Safe => Self {
                preset,
                os_reserve_mb: None,
                swap_spill_ratio: 0.25,
                madvise: MadviseHint::Sequential,
                mlock_weights: false,
                hugepages: false,
                cpu_pinning: false,
            },
            PolicyPreset::Balanced => Self {
                preset,
                os_reserve_mb: None,
                swap_spill_ratio: 0.40,
                madvise: MadviseHint::Sequential,
                mlock_weights: false,
                hugepages: false,
                cpu_pinning: false,
            },
            PolicyPreset::Turbo => Self {
                preset,
                os_reserve_mb: None,
                swap_spill_ratio: 0.0,
                madvise: MadviseHint::WillNeed,
                mlock_weights: true,
                hugepages: false,
                cpu_pinning: true,
            },
        }
    }

    pub fn default_for_mode(mode: ExecutionMode) -> Self {
        match mode {
            ExecutionMode::SharedDevice => Self::from_preset(PolicyPreset::Balanced),
            ExecutionMode::Dedicated => Self::from_preset(PolicyPreset::Turbo),
        }
    }

    pub fn load_for_mode(mode: ExecutionMode) -> Self {
        let mut policy = Self::default_for_mode(mode);

        // Layer 1: Optional oktin.toml in current directory
        let toml_path = Path::new("oktin.toml");
        if let Ok(contents) = fs::read_to_string(toml_path) {
            policy.apply_toml(&contents);
        }

        // Layer 2: Environment variable overrides (OKTIN_*)
        policy.apply_env();
        policy
    }

    pub fn apply_toml(&mut self, contents: &str) {
        for raw_line in contents.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');

            match key {
                "preset" => {
                    if let Some(p) = PolicyPreset::parse(val) {
                        *self = Self::from_preset(p);
                    }
                }
                "os_reserve_mb" => {
                    if let Ok(n) = val.parse::<u64>() {
                        self.os_reserve_mb = Some(n);
                    }
                }
                "swap_spill_ratio" => {
                    if let Ok(r) = val.parse::<f64>() {
                        self.swap_spill_ratio = r.clamp(0.0, 0.70);
                    }
                }
                "madvise" => match val.to_ascii_lowercase().as_str() {
                    "willneed" | "madv_willneed" => self.madvise = MadviseHint::WillNeed,
                    "sequential" | "madv_sequential" => self.madvise = MadviseHint::Sequential,
                    _ => {}
                },
                "mlock_weights" => {
                    if let Ok(b) = val.parse::<bool>() {
                        self.mlock_weights = b;
                    }
                }
                "hugepages" => {
                    if let Ok(b) = val.parse::<bool>() {
                        self.hugepages = b;
                    }
                }
                "cpu_pinning" => {
                    if let Ok(b) = val.parse::<bool>() {
                        self.cpu_pinning = b;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn apply_env(&mut self) {
        if let Ok(val) = std::env::var("OKTIN_POLICY")
            && let Some(p) = PolicyPreset::parse(&val)
        {
            *self = Self::from_preset(p);
        }
        if let Ok(val) = std::env::var("OKTIN_OS_RESERVE_MB")
            && let Ok(n) = val.parse::<u64>()
        {
            self.os_reserve_mb = Some(n);
        }
        if let Ok(val) = std::env::var("OKTIN_SWAP_SPILL_RATIO")
            && let Ok(r) = val.parse::<f64>()
        {
            self.swap_spill_ratio = r.clamp(0.0, 0.70);
        }
        if let Ok(val) = std::env::var("OKTIN_MADVISE") {
            match val.trim().to_ascii_lowercase().as_str() {
                "willneed" | "madv_willneed" => self.madvise = MadviseHint::WillNeed,
                "sequential" | "madv_sequential" => self.madvise = MadviseHint::Sequential,
                _ => {}
            }
        }
        if let Ok(val) = std::env::var("OKTIN_MLOCK_WEIGHTS")
            && let Ok(b) = val.trim().parse::<bool>()
        {
            self.mlock_weights = b;
        }
        if let Ok(val) = std::env::var("OKTIN_HUGEPAGES")
            && let Ok(b) = val.trim().parse::<bool>()
        {
            self.hugepages = b;
        }
        if let Ok(val) = std::env::var("OKTIN_CPU_PINNING")
            && let Ok(b) = val.trim().parse::<bool>()
        {
            self.cpu_pinning = b;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryInfo {
    pub total_mb: u64,
    pub available_mb: u64,
    pub swap_total_mb: u64,
    pub swap_free_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceBudget {
    /// Active physical RAM budget (primary memory for hot compute / decode).
    pub ram_budget_mb: u64,
    /// Explicit alias for physical active RAM.
    pub hot_ram_budget_mb: u64,
    /// Spill swap budget for warm parking/KV cache buffer.
    pub spill_swap_budget_mb: u64,
    /// Amount of physical RAM reserved for OS and non-AI applications.
    pub reserved_os_mb: u64,
    /// Thread budget for inference execution.
    pub thread_budget: usize,
    /// Indicates whether the system is under memory pressure and running in degraded mode.
    pub is_degraded: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    pub os: &'static str,
    pub arch: &'static str,
    pub logical_cores: usize,
    pub memory: MemoryInfo,
    pub simd_features: Vec<&'static str>,
    pub mode: ExecutionMode,
    pub policy: RuntimePolicy,
    pub budget: ResourceBudget,
}

impl HardwareProfile {
    pub fn detect() -> Self {
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;
        let logical_cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let memory = read_memory_info();
        let simd_features = detect_simd_features();
        let env_mode = std::env::var("OKTIN_MODE").ok();
        let mode = choose_mode(memory.total_mb, logical_cores, env_mode.as_deref());
        let policy = RuntimePolicy::load_for_mode(mode);
        let budget = calculate_budget_with_policy(&memory, logical_cores, mode, &policy);

        Self {
            os,
            arch,
            logical_cores,
            memory,
            simd_features,
            mode,
            policy,
            budget,
        }
    }

    pub fn format_report(&self) -> String {
        let simd = if self.simd_features.is_empty() {
            "none".to_string()
        } else {
            self.simd_features.join(", ")
        };

        let health_status = if self.budget.is_degraded {
            "Degraded (Low RAM & Swap)"
        } else {
            "Nominal"
        };

        format!(
            "=== Oktin Hardware Auto-Profile ===\n\
             OS / Arch          : {} / {}\n\
             Logical Cores      : {}\n\
             RAM Total          : {} MB\n\
             RAM Available      : {} MB\n\
             Swap Total / Free  : {} MB / {} MB\n\
             SIMD Features      : {}\n\
             Execution Mode     : {}\n\
             Runtime Policy     : {} (madvise={}, mlock={}, cpu_pin={})\n\
             RAM Budget (Hot)   : {} MB (OS reserved: {} MB)\n\
             Spill Swap Budget  : {} MB (ratio: {:.0}% free swap)\n\
             Health Status      : {}\n\
             Thread Budget      : {} threads",
            self.os,
            self.arch,
            self.logical_cores,
            self.memory.total_mb,
            self.memory.available_mb,
            self.memory.swap_total_mb,
            self.memory.swap_free_mb,
            simd,
            self.mode,
            self.policy.preset,
            self.policy.madvise,
            self.policy.mlock_weights,
            self.policy.cpu_pinning,
            self.budget.hot_ram_budget_mb,
            self.budget.reserved_os_mb,
            self.budget.spill_swap_budget_mb,
            self.policy.swap_spill_ratio * 100.0,
            health_status,
            self.budget.thread_budget,
        )
    }
}

pub fn choose_mode(
    total_ram_mb: u64,
    logical_cores: usize,
    env_override: Option<&str>,
) -> ExecutionMode {
    if let Some(val) = env_override {
        match val.trim().to_ascii_lowercase().as_str() {
            "dedicated" | "server" | "datacenter" => return ExecutionMode::Dedicated,
            "shared" | "personal" | "shared_device" => return ExecutionMode::SharedDevice,
            _ => {}
        }
    }

    const DEDICATED_MIN_RAM_MB: u64 = 64 * 1024;
    const DEDICATED_MIN_CORES: usize = 16;

    if total_ram_mb >= DEDICATED_MIN_RAM_MB && logical_cores >= DEDICATED_MIN_CORES {
        ExecutionMode::Dedicated
    } else {
        ExecutionMode::SharedDevice
    }
}

pub fn calculate_budget(
    memory: &MemoryInfo,
    logical_cores: usize,
    mode: ExecutionMode,
) -> ResourceBudget {
    let policy = RuntimePolicy::default_for_mode(mode);
    calculate_budget_with_policy(memory, logical_cores, mode, &policy)
}

pub fn calculate_budget_with_policy(
    memory: &MemoryInfo,
    logical_cores: usize,
    mode: ExecutionMode,
    policy: &RuntimePolicy,
) -> ResourceBudget {
    let cores = logical_cores.max(1);

    match mode {
        ExecutionMode::SharedDevice => {
            // Base physical RAM reserve for OS & applications:
            // - On SBCs / small systems (<= 8 GiB): 25% clamped to [512, 2048] MiB so 4 GiB boards stay usable.
            // - On larger machines (> 8 GiB): 25% with a 4096 MiB floor.
            let quarter_ram = memory.total_mb / 4;
            let base_reserved_os = if memory.total_mb <= 8192 {
                quarter_ram.clamp(512, 2048).min(memory.total_mb)
            } else {
                quarter_ram.max(4096).min(memory.total_mb)
            };

            // Adaptive OS reserve with optional RuntimePolicy override.
            let reserved_os_mb = if let Some(explicit) = policy.os_reserve_mb {
                explicit.min(memory.total_mb)
            } else if memory.swap_free_mb >= 4096 {
                1536.min(base_reserved_os)
            } else if memory.swap_free_mb >= 2048 {
                2048.min(base_reserved_os)
            } else {
                base_reserved_os
            };

            let max_by_total = memory.total_mb.saturating_sub(reserved_os_mb);
            let mut hot_ram_budget_mb = if memory.available_mb > 0 {
                max_by_total.min(memory.available_mb.saturating_sub(reserved_os_mb))
            } else {
                max_by_total
            };

            // Spill swap: governed by policy.swap_spill_ratio (default 0.40, capped at 0.70).
            let ratio = policy.swap_spill_ratio.clamp(0.0, 0.70);
            let spill_swap_budget_mb = ((memory.swap_free_mb as f64) * ratio) as u64;

            // Degraded mode handling:
            // If physical RAM is severely limited (< 256 MB) and swap is also depleted (< 512 MB).
            let is_degraded = hot_ram_budget_mb < 256 && memory.swap_free_mb < 512;
            if is_degraded && hot_ram_budget_mb == 0 && memory.available_mb > 0 {
                hot_ram_budget_mb = 64.min(memory.available_mb);
            }

            let thread_budget = match policy.preset {
                PolicyPreset::Safe => (cores / 2).max(1),
                PolicyPreset::Balanced => ((cores * 3) / 4).max(1),
                PolicyPreset::Turbo => cores,
            };

            ResourceBudget {
                ram_budget_mb: hot_ram_budget_mb,
                hot_ram_budget_mb,
                spill_swap_budget_mb,
                reserved_os_mb,
                thread_budget,
                is_degraded,
            }
        }
        ExecutionMode::Dedicated => {
            let base_ram = if memory.available_mb > 0 {
                memory.available_mb
            } else {
                memory.total_mb
            };
            let (hot_ram_budget_mb, reserved_os_mb) = if let Some(explicit) = policy.os_reserve_mb {
                let res = explicit.min(base_ram);
                (base_ram.saturating_sub(res), res)
            } else {
                let hot = (base_ram * 92) / 100;
                (hot, base_ram.saturating_sub(hot))
            };
            let ratio = policy.swap_spill_ratio.clamp(0.0, 0.70);
            let spill_swap_budget_mb = ((memory.swap_free_mb as f64) * ratio) as u64;

            ResourceBudget {
                ram_budget_mb: hot_ram_budget_mb,
                hot_ram_budget_mb,
                spill_swap_budget_mb,
                reserved_os_mb,
                thread_budget: cores,
                is_degraded: false,
            }
        }
    }
}

pub fn parse_proc_meminfo(contents: &str) -> MemoryInfo {
    let mut total_kb: u64 = 0;
    let mut available_kb: Option<u64> = None;
    let mut free_kb: u64 = 0;
    let mut swap_total_kb: u64 = 0;
    let mut swap_free_kb: u64 = 0;

    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<u64>() else {
            continue;
        };

        match key {
            "MemTotal:" => total_kb = val,
            "MemAvailable:" => available_kb = Some(val),
            "MemFree:" => free_kb = val,
            "SwapTotal:" => swap_total_kb = val,
            "SwapFree:" => swap_free_kb = val,
            _ => {}
        }
    }

    let avail_kb = available_kb.unwrap_or(free_kb);
    MemoryInfo {
        total_mb: total_kb / 1024,
        available_mb: avail_kb / 1024,
        swap_total_mb: swap_total_kb / 1024,
        swap_free_mb: swap_free_kb / 1024,
    }
}

/// Lightweight RAM availability probe reading the OS memory API without full hardware scan.
pub fn available_ram_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(contents) = fs::read_to_string("/proc/meminfo") {
            for line in contents.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:")
                    && let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                {
                    return kb / 1024;
                }
            }
        }
    }
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        let mem = read_memory_info();
        if mem.available_mb > 0 {
            return mem.available_mb;
        }
    }
    u64::MAX
}

/// Checks whether the host has safe `MemAvailable` headroom before allocating the next
/// transformer layer, aborting cleanly before the OS OOM killer can freeze or kill other apps.
pub fn check_load_headroom(layer_idx: usize, total_layers: usize) -> Result<(), String> {
    let mem = read_memory_info();
    check_load_headroom_with_mem(&mem, layer_idx, total_layers)
}

/// Pure, unit-testable implementation of [`check_load_headroom`].
pub fn check_load_headroom_with_mem(
    mem: &MemoryInfo,
    layer_idx: usize,
    total_layers: usize,
) -> Result<(), String> {
    if mem.total_mb == 0 && mem.available_mb == 0 {
        return Ok(());
    }
    let floor_mb = if mem.total_mb >= 4096 {
        512
    } else if mem.total_mb >= 2048 {
        256
    } else {
        128
    };
    let hard_floor_mb = (floor_mb / 2).max(64);
    let critically_low =
        mem.available_mb < hard_floor_mb || (mem.available_mb < floor_mb && mem.swap_free_mb < 512);
    if critically_low {
        return Err(format!(
            "load aborted safely at layer {layer_idx}/{total_layers}: available RAM dropped to {} MiB (safe floor {floor_mb} MiB, swap free {} MiB). Close heavy apps or use a smaller model/quant to prevent system freeze or OOM.",
            mem.available_mb, mem.swap_free_mb
        ));
    }
    Ok(())
}

pub fn read_memory_info() -> MemoryInfo {
    #[cfg(target_os = "linux")]
    {
        if let Ok(contents) = fs::read_to_string("/proc/meminfo") {
            let mut info = parse_proc_meminfo(&contents);
            if let Some(limit_bytes) = crate::profile::detect_cgroup_memory_limit_bytes() {
                let limit_mb = limit_bytes / (1024 * 1024);
                if limit_mb > 0 {
                    info.total_mb = info.total_mb.min(limit_mb);
                    info.available_mb = info.available_mb.min(info.total_mb);
                }
            }
            return info;
        }
        MemoryInfo {
            total_mb: 0,
            available_mb: 0,
            swap_total_mb: 0,
            swap_free_mb: 0,
        }
    }

    #[cfg(target_os = "macos")]
    {
        read_macos_memory_info()
    }

    #[cfg(target_os = "windows")]
    {
        read_windows_memory_info().unwrap_or(MemoryInfo {
            total_mb: 0,
            available_mb: 0,
            swap_total_mb: 0,
            swap_free_mb: 0,
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        MemoryInfo {
            total_mb: 0,
            available_mb: 0,
            swap_total_mb: 0,
            swap_free_mb: 0,
        }
    }
}

#[cfg(target_os = "macos")]
fn read_macos_memory_info() -> MemoryInfo {
    let total_mb = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| {
            o.status
                .success()
                .then(|| {
                    String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
                .flatten()
        })
        .map(|bytes| bytes / (1024 * 1024))
        .unwrap_or(0);

    let available_mb = std::process::Command::new("vm_stat")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_macos_vm_stat(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or(0);

    MemoryInfo {
        total_mb,
        available_mb: available_mb.min(total_mb),
        swap_total_mb: 0,
        swap_free_mb: 0,
    }
}

#[cfg(any(target_os = "macos", test))]
fn parse_macos_vm_stat(contents: &str) -> u64 {
    let mut page_size: u64 = 4096;
    let mut reclaimable_pages: u64 = 0;
    for line in contents.lines() {
        if let Some(rest) = line.split("page size of ").nth(1) {
            if let Some(num) = rest.split_whitespace().next()
                && let Ok(ps) = num.parse::<u64>()
            {
                page_size = ps;
            }
            continue;
        }
        if (line.starts_with("Pages free:")
            || line.starts_with("Pages inactive:")
            || line.starts_with("Pages speculative:")
            || line.starts_with("Pages purgeable:"))
            && let Some(val) = line.split(':').nth(1)
        {
            let digits = val.trim().trim_end_matches('.').replace('.', "");
            if let Ok(pages) = digits.parse::<u64>() {
                reclaimable_pages = reclaimable_pages.saturating_add(pages);
            }
        }
    }
    reclaimable_pages.saturating_mul(page_size) / (1024 * 1024)
}

#[cfg(target_os = "windows")]
fn read_windows_memory_info() -> Option<MemoryInfo> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: Valid repr(C) MEMORYSTATUSEX with dwLength initialized.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    let mib = 1024 * 1024;
    let total_mb = status.ull_total_phys / mib;
    let available_mb = status.ull_avail_phys / mib;
    let swap_total_mb = status
        .ull_total_page_file
        .saturating_sub(status.ull_total_phys)
        / mib;
    let swap_free_mb = status
        .ull_avail_page_file
        .saturating_sub(status.ull_avail_phys)
        / mib;
    Some(MemoryInfo {
        total_mb,
        available_mb,
        swap_total_mb,
        swap_free_mb,
    })
}

fn detect_simd_features() -> Vec<&'static str> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let mut features = Vec::new();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let features = Vec::new();

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("avx512f");
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            features.push("avx512vnni");
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("fma");
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            features.push("f16c");
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            features.push("sse4.2");
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("neon");
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            features.push("fp16");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            features.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            features.push("i8mm");
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            features.push("sve2");
        }
    }

    features
}

/// Current process resident set size (RSS) in MiB.
/// Reads `/proc/self/status` `VmRSS:` on Linux and `K32GetProcessMemoryInfo` on Windows (`0` elsewhere).
pub fn process_rss_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        parse_proc_status_kb("VmRSS:") / 1024
    }
    #[cfg(windows)]
    {
        win32_current_process_memory_counters()
            .map(|c| (c.working_set_size as u64) / (1024 * 1024))
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        0
    }
}

/// Peak process resident set size (high-water mark) in MiB.
/// Reads `/proc/self/status` `VmHWM:` on Linux and `K32GetProcessMemoryInfo` on Windows (`0` elsewhere).
pub fn peak_process_rss_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        parse_proc_status_kb("VmHWM:") / 1024
    }
    #[cfg(windows)]
    {
        win32_current_process_memory_counters()
            .map(|c| (c.peak_working_set_size as u64) / (1024 * 1024))
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        0
    }
}

/// Verifies that the executable name (or Linux `/proc/<pid>/cmdline`) of `pid` contains
/// `expected_name_substr` (case-insensitive) to guard against stale PID reuse.
pub fn process_matches_name(pid: u32, expected_name_substr: &str) -> bool {
    if pid == 0 {
        return false;
    }
    let expected_lower = expected_name_substr.to_ascii_lowercase();
    #[cfg(target_os = "linux")]
    {
        let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
            return false;
        };
        let text = String::from_utf8_lossy(&cmdline)
            .replace('\0', " ")
            .to_ascii_lowercase();
        text.contains(&expected_lower)
    }
    #[cfg(windows)]
    {
        let Some(handle) = win32_open_process_limited(pid) else {
            return false;
        };
        let Some(image_name) = win32_process_image_basename(handle.0) else {
            return false;
        };
        image_name.to_ascii_lowercase().contains(&expected_lower)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        std::process::Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "comm="])
            .output()
            .map(|o| {
                o.status.success()
                    && String::from_utf8_lossy(&o.stdout)
                        .to_ascii_lowercase()
                        .contains(&expected_lower)
            })
            .unwrap_or(false)
    }
}

/// Returns resident set size (RSS) in MiB for an arbitrary `pid`.
/// When `expected_name_substr` is provided, verifies that the process executable name
/// (or Linux `cmdline`) contains that substring (case-insensitive) to guard against stale PID reuse.
pub fn process_rss_mb_for_pid(pid: u32, expected_name_substr: Option<&str>) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(expected) = expected_name_substr
            && !process_matches_name(pid, expected)
        {
            return None;
        }
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        let kb = parse_proc_status_kb_in(&status, "VmRSS:")?;
        Some(kb / 1024)
    }
    #[cfg(windows)]
    {
        if let Some(expected) = expected_name_substr
            && !process_matches_name(pid, expected)
        {
            return None;
        }
        let handle = win32_open_process_limited(pid)?;
        let counters = win32_query_memory_counters(handle.0)?;
        Some((counters.working_set_size as u64) / (1024 * 1024))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = expected_name_substr;
        None
    }
}

#[cfg(target_os = "linux")]
fn parse_proc_status_kb(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|txt| parse_proc_status_kb_in(&txt, key))
        .unwrap_or(0)
}

#[cfg(target_os = "linux")]
fn parse_proc_status_kb_in(txt: &str, key: &str) -> Option<u64> {
    txt.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u64>().ok())
}

#[cfg(windows)]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
    fn GetCurrentProcess() -> *mut core::ffi::c_void;
    fn K32GetProcessMemoryInfo(
        process: *mut core::ffi::c_void,
        ppsmem_counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
    fn OpenProcess(
        dw_desired_access: u32,
        b_inherit_handle: i32,
        dw_process_id: u32,
    ) -> *mut core::ffi::c_void;
    fn QueryFullProcessImageNameW(
        h_process: *mut core::ffi::c_void,
        dw_flags: u32,
        lp_exe_name: *mut u16,
        lpdw_size: *mut u32,
    ) -> i32;
}

#[cfg(windows)]
struct Win32Handle(*mut core::ffi::c_void);

#[cfg(windows)]
impl Drop for Win32Handle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Handle was returned by OpenProcess and is closed exactly once on drop.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

#[cfg(windows)]
fn win32_open_process_limited(pid: u32) -> Option<Win32Handle> {
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    // SAFETY: Standard Win32 OpenProcess call with read-only limited-information access.
    let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    (!raw.is_null()).then_some(Win32Handle(raw))
}

#[cfg(windows)]
fn win32_process_image_basename(handle: *mut core::ffi::c_void) -> Option<String> {
    let mut buf = [0u16; 1024];
    let mut len = buf.len() as u32;
    // SAFETY: Valid process handle and initialized UTF-16 output buffer with matching length.
    let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
    if ok == 0 || len == 0 {
        return None;
    }
    let full = String::from_utf16_lossy(&buf[..len as usize]);
    let basename = full.rsplit(['\\', '/']).next().unwrap_or(&full);
    Some(basename.to_string())
}

#[cfg(windows)]
fn win32_query_memory_counters(handle: *mut core::ffi::c_void) -> Option<ProcessMemoryCounters> {
    let cb = core::mem::size_of::<ProcessMemoryCounters>() as u32;
    let mut counters = ProcessMemoryCounters {
        cb,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: Valid repr(C) PROCESS_MEMORY_COUNTERS with cb initialized to struct size.
    let ok = unsafe { K32GetProcessMemoryInfo(handle, &mut counters, cb) };
    (ok != 0).then_some(counters)
}

#[cfg(windows)]
fn win32_current_process_memory_counters() -> Option<ProcessMemoryCounters> {
    // SAFETY: GetCurrentProcess returns a pseudo-handle valid for the current process.
    let handle = unsafe { GetCurrentProcess() };
    win32_query_memory_counters(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_choose_mode_auto_shared_vs_dedicated() {
        assert_eq!(choose_mode(16 * 1024, 8, None), ExecutionMode::SharedDevice);
        assert_eq!(
            choose_mode(64 * 1024, 15, None),
            ExecutionMode::SharedDevice
        );
        assert_eq!(choose_mode(64 * 1024, 16, None), ExecutionMode::Dedicated);
        assert_eq!(choose_mode(128 * 1024, 32, None), ExecutionMode::Dedicated);
    }

    #[test]
    fn test_choose_mode_env_override() {
        assert_eq!(
            choose_mode(8 * 1024, 4, Some("dedicated")),
            ExecutionMode::Dedicated
        );
        assert_eq!(
            choose_mode(256 * 1024, 64, Some("SHARED")),
            ExecutionMode::SharedDevice
        );
        assert_eq!(
            choose_mode(8 * 1024, 4, Some("unknown")),
            ExecutionMode::SharedDevice
        );
    }

    #[test]
    fn test_calculate_budget_shared_device_without_swap() {
        let mem = MemoryInfo {
            total_mb: 16_384,
            available_mb: 14_000,
            swap_total_mb: 0,
            swap_free_mb: 0,
        };
        let budget = calculate_budget(&mem, 8, ExecutionMode::SharedDevice);
        assert_eq!(budget.reserved_os_mb, 4096);
        assert_eq!(budget.hot_ram_budget_mb, 9_904);
        assert_eq!(budget.ram_budget_mb, 9_904);
        assert_eq!(budget.spill_swap_budget_mb, 0);
        assert_eq!(budget.thread_budget, 6);
        assert!(!budget.is_degraded);
    }

    #[test]
    fn test_calculate_budget_shared_device_adaptive_with_swap() {
        let mem_with_4g_swap = MemoryInfo {
            total_mb: 15_725,
            available_mb: 2_917,
            swap_total_mb: 8_192,
            swap_free_mb: 6_000,
        };
        let budget = calculate_budget(&mem_with_4g_swap, 12, ExecutionMode::SharedDevice);
        assert_eq!(budget.reserved_os_mb, 1536);
        assert_eq!(budget.hot_ram_budget_mb, 1_381);
        assert_eq!(budget.spill_swap_budget_mb, 2_400);
        assert!(!budget.is_degraded);

        let mem_with_2g_swap = MemoryInfo {
            total_mb: 15_725,
            available_mb: 2_917,
            swap_total_mb: 4_096,
            swap_free_mb: 2_500,
        };
        let budget2 = calculate_budget(&mem_with_2g_swap, 12, ExecutionMode::SharedDevice);
        assert_eq!(budget2.reserved_os_mb, 2048);
        assert_eq!(budget2.hot_ram_budget_mb, 869);
        assert_eq!(budget2.spill_swap_budget_mb, 1_000);
        assert!(!budget2.is_degraded);
    }

    #[test]
    fn test_calculate_budget_sbc_4gb_rpi4() {
        let mem = MemoryInfo {
            total_mb: 4096,
            available_mb: 3200,
            swap_total_mb: 256,
            swap_free_mb: 100,
        };
        let budget = calculate_budget(&mem, 4, ExecutionMode::SharedDevice);
        assert_eq!(budget.reserved_os_mb, 1024);
        assert_eq!(budget.hot_ram_budget_mb, 2176);
        assert_eq!(budget.thread_budget, 3);
        assert!(!budget.is_degraded);
    }

    #[test]
    fn test_calculate_budget_sbc_8gb_rpi5() {
        let mem = MemoryInfo {
            total_mb: 8192,
            available_mb: 6500,
            swap_total_mb: 512,
            swap_free_mb: 512,
        };
        let budget = calculate_budget(&mem, 4, ExecutionMode::SharedDevice);
        assert_eq!(budget.reserved_os_mb, 2048);
        assert_eq!(budget.hot_ram_budget_mb, 4452);
        assert!(!budget.is_degraded);
    }

    #[test]
    fn test_calculate_budget_sbc_2gb() {
        let mem = MemoryInfo {
            total_mb: 2048,
            available_mb: 1500,
            swap_total_mb: 0,
            swap_free_mb: 0,
        };
        let budget = calculate_budget(&mem, 4, ExecutionMode::SharedDevice);
        assert_eq!(budget.reserved_os_mb, 512);
        assert_eq!(budget.hot_ram_budget_mb, 988);
        assert!(!budget.is_degraded);
    }

    #[test]
    fn test_calculate_budget_degraded_mode() {
        let severe_mem = MemoryInfo {
            total_mb: 8_000,
            available_mb: 120,
            swap_total_mb: 1_000,
            swap_free_mb: 200,
        };
        let budget = calculate_budget(&severe_mem, 4, ExecutionMode::SharedDevice);
        assert!(budget.is_degraded);
        assert!(budget.hot_ram_budget_mb > 0);
    }

    #[test]
    fn test_calculate_budget_dedicated() {
        let mem = MemoryInfo {
            total_mb: 65_536,
            available_mb: 60_000,
            swap_total_mb: 16_384,
            swap_free_mb: 16_000,
        };
        let budget = calculate_budget(&mem, 16, ExecutionMode::Dedicated);
        assert_eq!(budget.hot_ram_budget_mb, 55_200);
        assert_eq!(budget.reserved_os_mb, 4_800);
        assert_eq!(budget.spill_swap_budget_mb, 0);
        assert_eq!(budget.thread_budget, 16);
        assert!(!budget.is_degraded);
    }

    #[test]
    fn test_runtime_policy_toml_override() {
        let toml = r#"
# Konfigurasi Oktin
preset = "safe"
os_reserve_mb = 2048
swap_spill_ratio = 0.50
madvise = "willneed"
mlock_weights = true
cpu_pinning = true
"#;
        let mut policy = RuntimePolicy::default_for_mode(ExecutionMode::SharedDevice);
        policy.apply_toml(toml);
        assert_eq!(policy.preset, PolicyPreset::Safe);
        assert_eq!(policy.os_reserve_mb, Some(2048));
        assert!((policy.swap_spill_ratio - 0.50).abs() < 1e-6);
        assert_eq!(policy.madvise, MadviseHint::WillNeed);
        assert!(policy.mlock_weights);
        assert!(policy.cpu_pinning);

        let mem = MemoryInfo {
            total_mb: 16_000,
            available_mb: 8_000,
            swap_total_mb: 4_000,
            swap_free_mb: 4_000,
        };
        let budget = calculate_budget_with_policy(&mem, 12, ExecutionMode::SharedDevice, &policy);
        assert_eq!(budget.reserved_os_mb, 2048);
        assert_eq!(budget.hot_ram_budget_mb, 5952);
        assert_eq!(budget.spill_swap_budget_mb, 2000);
        assert_eq!(budget.thread_budget, 6); // Safe preset = 50% of 12 cores
    }

    #[test]
    fn test_parse_proc_meminfo_with_swap() {
        let sample = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
MemAvailable:   12288000 kB
SwapTotal:       8192000 kB
SwapFree:        6144000 kB
";
        let info = parse_proc_meminfo(sample);
        assert_eq!(info.total_mb, 16_000);
        assert_eq!(info.available_mb, 12_000);
        assert_eq!(info.swap_total_mb, 8_000);
        assert_eq!(info.swap_free_mb, 6_000);
    }

    #[test]
    fn test_parse_macos_vm_stat() {
        let sample = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10240.
Pages inactive:                           20480.
Pages speculative:                         4096.
Pages purgeable:                           2048.
";
        // (10240 + 20480 + 4096 + 2048) * 16384 / 1 MiB = 576 MiB
        assert_eq!(parse_macos_vm_stat(sample), 576);
    }

    #[test]
    fn test_detect_runs_without_panic() {
        let profile = HardwareProfile::detect();
        assert!(profile.logical_cores >= 1);
        assert!(profile.budget.thread_budget >= 1);
        assert!(!profile.format_report().is_empty());
    }

    #[test]
    fn test_check_load_headroom_with_mem() {
        let healthy = MemoryInfo {
            total_mb: 16_000,
            available_mb: 4_000,
            swap_total_mb: 4_000,
            swap_free_mb: 4_000,
        };
        assert!(check_load_headroom_with_mem(&healthy, 5, 32).is_ok());

        let low_no_swap = MemoryInfo {
            total_mb: 16_000,
            available_mb: 400,
            swap_total_mb: 0,
            swap_free_mb: 0,
        };
        assert!(check_load_headroom_with_mem(&low_no_swap, 12, 32).is_err());

        let imminent_oom_even_with_swap = MemoryInfo {
            total_mb: 16_000,
            available_mb: 180,
            swap_total_mb: 8_000,
            swap_free_mb: 4_000,
        };
        assert!(check_load_headroom_with_mem(&imminent_oom_even_with_swap, 20, 32).is_err());

        let unknown_probe = MemoryInfo {
            total_mb: 0,
            available_mb: 0,
            swap_total_mb: 0,
            swap_free_mb: 0,
        };
        assert!(check_load_headroom_with_mem(&unknown_probe, 0, 16).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn test_windows_process_rss_and_identity_check() {
        let rss = process_rss_mb();
        let peak = peak_process_rss_mb();
        assert!(rss > 0, "expected non-zero RSS on Windows");
        assert!(peak >= rss, "expected peak RSS >= current RSS");
        let self_pid = std::process::id();
        assert!(process_rss_mb_for_pid(self_pid, None).is_some());
        let exe_name = std::env::current_exe()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .expect("current_exe basename");
        assert!(process_rss_mb_for_pid(self_pid, Some(&exe_name)).is_some());
        assert_eq!(
            process_rss_mb_for_pid(self_pid, Some("definitely-not-this-process-name")),
            None
        );
        assert_eq!(process_rss_mb_for_pid(0, None), None);
    }
}
