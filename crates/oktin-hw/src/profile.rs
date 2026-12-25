//! Universal Capability Graph (`OktinDeviceProfile`) and deterministic execution planner.
//!
//! Probes OS, kernel capabilities, page/sector sizes, storage class, CPU ISA/topology,
//! unified memory, and GPU preflights without assuming any feature exists.

use crate::HardwareProfile;
use crate::backend::{MetalPreflight, RocmPreflight, VulkanPreflight, is_unified_memory_host};
use crate::governor::{CoreTopology, GovernorMode, detect_core_topology};
#[cfg(target_os = "linux")]
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsKind {
    Linux,
    Windows,
    MacOs,
    Android,
    Bsd,
    Other,
}

impl OsKind {
    pub fn detect() -> Self {
        if cfg!(target_os = "android") {
            Self::Android
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(any(
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        )) {
            Self::Bsd
        } else {
            Self::Other
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::MacOs => "macos",
            Self::Android => "android",
            Self::Bsd => "bsd",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageClass {
    Nvme,
    SataSsd,
    Ufs,
    EmmcSd,
    Unknown,
}

impl StorageClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::SataSsd => "sata_ssd",
            Self::Ufs => "ufs",
            Self::EmmcSd => "emmc_sd",
            Self::Unknown => "unknown",
        }
    }

    pub fn recommended_read_chunk_bytes(self) -> usize {
        match self {
            Self::Nvme => 512 * 1024,
            Self::SataSsd => 256 * 1024,
            Self::Ufs | Self::EmmcSd => 512 * 1024,
            Self::Unknown => 256 * 1024,
        }
    }
}

/// Per-device low-level microarchitecture capabilities (all optional/default false).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MicroArchCaps {
    pub l2_cache_bytes: Option<usize>,
    pub bw_plateau_bytes: Option<usize>,
    pub wave_or_warp_size: u16,
    pub supports_cp_async: bool,
    pub supports_tma_wgmma: bool,
    pub supports_l2_persist: bool,
    pub supports_native_fp4: bool,
    pub supports_dp4a: bool,
    pub supports_mfma_wmma: bool,
    pub supports_coop_matrix: bool,
    pub supports_subgroup_shuffle: bool,
    pub supports_nvrtc_jit: bool,
    pub metal_recommended_ws_bytes: Option<u64>,
    pub pcie_gen_lanes: Option<(u8, u8)>,
    pub rebar_enabled: Option<bool>,
    // Populated by bounded micro-probe (~/.cache/oktin/hw_profile.json)
    pub measured_bw_gpu_gbs: Option<f32>,
    pub measured_bw_cpu_gbs: Option<f32>,
    pub measured_bw_pcie_h2d_gbs: Option<f32>,
    pub measured_bw_pcie_d2h_gbs: Option<f32>,
    pub measured_l2_speedup: Option<f32>,
    pub measured_prefill_tile_opt: Option<u32>,
}

/// Parses `/proc/sys/kernel/io_uring_disabled` content safely.
/// Only `Some(0)` (enabled for all processes) is treated as usable.
pub fn parse_io_uring_disabled(contents: Option<&str>) -> bool {
    matches!(contents.and_then(|s| s.trim().parse::<u8>().ok()), Some(0))
}

/// Detects whether Linux `io_uring` is enabled for unprivileged processes.
pub fn detect_io_uring_usable() -> bool {
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read_to_string("/proc/sys/kernel/io_uring_disabled").ok();
        parse_io_uring_disabled(raw.as_deref())
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Reads the container cgroup v2 (`memory.max`) or v1 (`memory.limit_in_bytes`) limit in bytes.
pub fn detect_cgroup_memory_limit_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        for path in [
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ] {
            if let Ok(raw) = fs::read_to_string(path) {
                let s = raw.trim();
                if s == "max" {
                    return None;
                }
                if let Ok(v) = s.parse::<u64>() {
                    // Treat absurdly large v1 sentinels (> 1 PiB) as unlimited.
                    if v > 0 && v < (1u64 << 50) {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KernelCaps {
    pub psi: bool,
    pub io_uring: bool,
    pub madvise: bool,
    pub o_direct: bool,
    pub f_nocache: bool,
    pub eco_qos: bool,
    pub seccomp_restricted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuIsaFlags {
    pub avx512_vnni: bool,
    pub avx2_fma: bool,
    pub sse42: bool,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub sve2: bool,
    pub rvv10: bool,
}

impl CpuIsaFlags {
    pub fn from_features(features: &[&str]) -> Self {
        Self {
            avx512_vnni: features.contains(&"avx512vnni"),
            avx2_fma: features.contains(&"avx2") && features.contains(&"fma"),
            sse42: features.contains(&"sse4.2"),
            neon: features.contains(&"neon"),
            dotprod: features.contains(&"dotprod"),
            i8mm: features.contains(&"i8mm"),
            sve2: features.contains(&"sve2"),
            rvv10: features.contains(&"rvv1.0"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuCaps {
    Cuda { name: String, compute_cap: String },
    Rocm { name: String, gfx_arch: String },
    Metal { name: String, family: String },
    Vulkan { name: String, api_version: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudgetSummary {
    pub total_mb: u64,
    pub available_mb: u64,
    pub hot_ram_budget_mb: u64,
    pub unified_flag: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OktinDeviceProfile {
    pub os: OsKind,
    pub kernel_features: KernelCaps,
    pub page_size: usize,
    pub fs_sector_size: usize,
    pub storage_class: StorageClass,
    pub cpu_isa: CpuIsaFlags,
    pub cpu_topology: CoreTopology,
    pub mem_budget: MemoryBudgetSummary,
    pub gpu: Option<GpuCaps>,
    pub governor_mode: GovernorMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoStrategy {
    IoUringDirect,
    PosixPreadMadvise,
    MacOsNoCachePread,
    WindowsOverlapped,
    BufferedFallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub io_strategy: IoStrategy,
    pub io_chunk_bytes: usize,
    pub alignment_bytes: usize,
    pub kv_compressor: &'static str,
    pub prefer_unified_zero_copy: bool,
    pub thread_budget: usize,
    pub warnings: Vec<String>,
}

pub fn detect_page_size() -> usize {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn sysconf(name: i32) -> isize;
        }
        #[cfg(target_os = "linux")]
        const SC_PAGESIZE: i32 = 30;
        #[cfg(target_os = "android")]
        const SC_PAGESIZE: i32 = 39;
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: i32 = 29;
        #[cfg(target_os = "freebsd")]
        const SC_PAGESIZE: i32 = 47;
        #[cfg(any(target_os = "openbsd", target_os = "netbsd"))]
        const SC_PAGESIZE: i32 = 28;
        #[cfg(not(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        )))]
        const SC_PAGESIZE: i32 = 30;
        // SAFETY: Standard POSIX sysconf(_SC_PAGESIZE) query.
        let ps = unsafe { sysconf(SC_PAGESIZE) };
        if ps > 0 {
            return ps as usize;
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        16384
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        4096
    }
}

pub fn detect_storage_class_linux() -> (StorageClass, usize) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = fs::read_dir("/sys/block") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("loop") || name.starts_with("ram") || name.starts_with("zram") {
                    continue;
                }
                let sector = fs::read_to_string(entry.path().join("queue/physical_block_size"))
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&v| v >= 512)
                    .unwrap_or(4096);
                if name.starts_with("nvme") {
                    return (StorageClass::Nvme, sector);
                }
                if name.starts_with("mmcblk") {
                    return (StorageClass::EmmcSd, sector);
                }
                if name.starts_with("sd") {
                    let rot = fs::read_to_string(entry.path().join("queue/rotational"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u8>().ok())
                        .unwrap_or(1);
                    if rot == 0 {
                        return (StorageClass::SataSsd, sector);
                    }
                }
            }
        }
    }
    (StorageClass::Unknown, 4096)
}

fn detect_kernel_caps(os: OsKind) -> KernelCaps {
    match os {
        OsKind::Linux | OsKind::Android => {
            let psi = Path::new("/proc/pressure/memory").exists();
            let io_uring = os == OsKind::Linux && detect_io_uring_usable();
            KernelCaps {
                psi,
                io_uring,
                madvise: true,
                o_direct: true,
                f_nocache: false,
                eco_qos: false,
                seccomp_restricted: false,
            }
        }
        OsKind::MacOs => KernelCaps {
            psi: false,
            io_uring: false,
            madvise: true,
            o_direct: false,
            f_nocache: true,
            eco_qos: true,
            seccomp_restricted: false,
        },
        OsKind::Windows => KernelCaps {
            psi: false,
            io_uring: false,
            madvise: false,
            o_direct: true,
            f_nocache: false,
            eco_qos: true,
            seccomp_restricted: false,
        },
        OsKind::Bsd | OsKind::Other => KernelCaps {
            madvise: true,
            ..Default::default()
        },
    }
}

impl OktinDeviceProfile {
    pub fn detect(governor_mode: GovernorMode, cuda_gpu: Option<(String, String)>) -> Self {
        let os = OsKind::detect();
        let hw = HardwareProfile::detect();
        let page_size = detect_page_size();
        let (storage_class, fs_sector_size) = detect_storage_class_linux();
        let kernel_features = detect_kernel_caps(os);
        let cpu_isa = CpuIsaFlags::from_features(&hw.simd_features);
        let cpu_topology = detect_core_topology(hw.logical_cores);
        let unified_flag = is_unified_memory_host();

        let gpu = if let Some((name, compute_cap)) = cuda_gpu {
            Some(GpuCaps::Cuda { name, compute_cap })
        } else {
            let metal = MetalPreflight::detect();
            if metal.available {
                Some(GpuCaps::Metal {
                    name: metal.device_name,
                    family: metal.metal_family,
                })
            } else {
                let rocm = RocmPreflight::detect();
                if rocm.available {
                    Some(GpuCaps::Rocm {
                        name: rocm.device_name,
                        gfx_arch: rocm.gfx_arch,
                    })
                } else {
                    let vk = VulkanPreflight::detect();
                    if vk.fp64_free_ready {
                        Some(GpuCaps::Vulkan {
                            name: vk.device_name,
                            api_version: vk.api_version,
                        })
                    } else {
                        None
                    }
                }
            }
        };

        Self {
            os,
            kernel_features,
            page_size,
            fs_sector_size,
            storage_class,
            cpu_isa,
            cpu_topology,
            mem_budget: MemoryBudgetSummary {
                total_mb: hw.memory.total_mb,
                available_mb: hw.memory.available_mb,
                hot_ram_budget_mb: hw.budget.hot_ram_budget_mb,
                unified_flag,
            },
            gpu,
            governor_mode,
        }
    }

    pub fn build_execution_plan(&self, simulate_io_error: Option<&str>) -> ExecutionPlan {
        let mut warnings = Vec::new();
        let alignment = self.page_size.max(self.fs_sector_size).max(512);
        let raw_chunk = self.storage_class.recommended_read_chunk_bytes();
        let io_chunk_bytes = align_up(raw_chunk, alignment);

        let io_strategy = if let Some(err_kind) = simulate_io_error {
            warnings.push(format!(
                "I/O probe failed ({err_kind}); downgraded cleanly to safe pread/buffered fallback."
            ));
            if self.kernel_features.madvise {
                IoStrategy::PosixPreadMadvise
            } else {
                IoStrategy::BufferedFallback
            }
        } else if self.os == OsKind::Linux
            && self.kernel_features.io_uring
            && self.kernel_features.o_direct
        {
            IoStrategy::IoUringDirect
        } else if self.os == OsKind::MacOs && self.kernel_features.f_nocache {
            IoStrategy::MacOsNoCachePread
        } else if self.os == OsKind::Windows {
            IoStrategy::WindowsOverlapped
        } else if self.kernel_features.madvise {
            IoStrategy::PosixPreadMadvise
        } else {
            IoStrategy::BufferedFallback
        };

        let kv_compressor = if (self.mem_budget.available_mb > 0
            && self.mem_budget.available_mb < 4096)
            || (self.mem_budget.hot_ram_budget_mb > 0 && self.mem_budget.hot_ram_budget_mb < 6144)
        {
            "fast_turboquant_k8v4"
        } else {
            "k8v4"
        };

        ExecutionPlan {
            io_strategy,
            io_chunk_bytes,
            alignment_bytes: alignment,
            kv_compressor,
            prefer_unified_zero_copy: self.mem_budget.unified_flag,
            thread_budget: self.cpu_topology.big_cores.max(1),
            warnings,
        }
    }
}

#[inline]
pub fn align_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    value.div_ceil(align) * align
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile_fixture(page_size: usize, sector: usize, io_uring: bool) -> OktinDeviceProfile {
        OktinDeviceProfile {
            os: OsKind::Linux,
            kernel_features: KernelCaps {
                psi: true,
                io_uring,
                madvise: true,
                o_direct: true,
                f_nocache: false,
                eco_qos: false,
                seccomp_restricted: false,
            },
            page_size,
            fs_sector_size: sector,
            storage_class: StorageClass::Nvme,
            cpu_isa: CpuIsaFlags::default(),
            cpu_topology: CoreTopology {
                logical_cores: 8,
                big_cores: 4,
                little_cores: 4,
            },
            mem_budget: MemoryBudgetSummary {
                total_mb: 8192,
                available_mb: 4096,
                hot_ram_budget_mb: 3072,
                unified_flag: false,
            },
            gpu: None,
            governor_mode: GovernorMode::Auto,
        }
    }

    #[test]
    fn test_u2_page_sector_alignment_and_fallback_torture() {
        for page in [4096usize, 16384, 65536] {
            for sector in [512usize, 4096] {
                let p = profile_fixture(page, sector, true);
                let plan = p.build_execution_plan(None);
                assert_eq!(plan.io_strategy, IoStrategy::IoUringDirect);
                assert_eq!(plan.io_chunk_bytes % page, 0);
                assert_eq!(plan.io_chunk_bytes % sector, 0);
                assert_eq!(plan.kv_compressor, "fast_turboquant_k8v4");

                // Simulated EPERM / EINVAL on io_uring / O_DIRECT must downgrade without panic.
                for sim in ["EPERM", "EINVAL"] {
                    let degraded = p.build_execution_plan(Some(sim));
                    assert_eq!(degraded.io_strategy, IoStrategy::PosixPreadMadvise);
                    assert_eq!(degraded.warnings.len(), 1);
                    assert_eq!(degraded.io_chunk_bytes % page, 0);
                }
            }
        }
    }
}
