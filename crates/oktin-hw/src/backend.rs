//! Platform backend discovery and out-of-core layer streaming planner.
//!
//! Only `Cpu` and `Cuda` execute kernels on this host; `Metal`, `Vulkan`, and `Rocm` are
//! surfaced for cross-platform build/routing compatibility without faking execution.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Metal,
    Vulkan,
    Rocm,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Rocm => "rocm",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(Self::Cpu),
            "cuda" | "gpu" => Some(Self::Cuda),
            "metal" => Some(Self::Metal),
            "vulkan" => Some(Self::Vulkan),
            "rocm" | "hip" => Some(Self::Rocm),
            _ => None,
        }
    }

    pub fn is_supported_on_current_host(&self, has_cuda: bool) -> bool {
        match self {
            Self::Cpu => true,
            Self::Cuda => has_cuda,
            Self::Metal => cfg!(target_os = "macos") && MetalPreflight::detect().available,
            Self::Vulkan => VulkanPreflight::detect().available,
            Self::Rocm => RocmPreflight::detect().available,
        }
    }

    pub fn unsupported_reason(&self, has_cuda: bool) -> String {
        format!(
            "Backend '{}' is not enabled or available on this platform ({}/{}). Supported backends on this host: cpu{}.",
            self.as_str(),
            std::env::consts::OS,
            std::env::consts::ARCH,
            if has_cuda { ", cuda" } else { "" }
        )
    }
}

/// Out-of-core SSD/RAM layer streaming budget plan for models exceeding available VRAM/RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingPlan {
    pub resident_gpu_layers: usize,
    pub resident_ram_layers: usize,
    pub streamed_ssd_layers: usize,
}

impl StreamingPlan {
    pub fn compute(
        total_layers: usize,
        bytes_per_layer: usize,
        usable_vram_bytes: usize,
        usable_ram_bytes: usize,
    ) -> Self {
        if bytes_per_layer == 0 {
            return Self {
                resident_gpu_layers: total_layers,
                resident_ram_layers: 0,
                streamed_ssd_layers: 0,
            };
        }
        let gpu = (usable_vram_bytes / bytes_per_layer).min(total_layers);
        let rem_after_gpu = total_layers - gpu;
        let ram = (usable_ram_bytes / bytes_per_layer).min(rem_after_gpu);
        let ssd = rem_after_gpu - ram;
        Self {
            resident_gpu_layers: gpu,
            resident_ram_layers: ram,
            streamed_ssd_layers: ssd,
        }
    }
}

/// Unified-memory pool budget (prevents double-counting RAM + VRAM on Jetson Orin & Apple Silicon).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedMemoryBudget {
    pub is_unified: bool,
    pub total_pool_mb: u64,
    pub os_reserve_mb: u64,
    pub usable_ai_pool_mb: u64,
}

impl UnifiedMemoryBudget {
    /// Computes a single shared memory ceiling for unified-memory systems.
    pub fn compute(is_unified: bool, total_ram_mb: u64, os_reserve_mb: u64) -> Self {
        let reserve = os_reserve_mb.min(total_ram_mb);
        Self {
            is_unified,
            total_pool_mb: total_ram_mb,
            os_reserve_mb: reserve,
            usable_ai_pool_mb: total_ram_mb.saturating_sub(reserve),
        }
    }
}

/// Detects whether the current host uses a unified CPU/GPU physical memory pool
/// (Apple Silicon macOS or NVIDIA Jetson Tegra SoCs).
pub fn is_unified_memory_host() -> bool {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(model) = std::fs::read_to_string("/proc/device-tree/model") {
            let lower = model.to_ascii_lowercase();
            if lower.contains("jetson") || lower.contains("orin") || lower.contains("tegra") {
                return true;
            }
        }
    }
    false
}

/// Preflight result for Vulkan 1.3 FP64-free compute availability (AMD, Intel Arc, lavapipe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanPreflight {
    pub available: bool,
    pub api_version: String,
    pub device_name: String,
    pub meets_vulkan_1_3: bool,
    pub fp64_free_ready: bool,
}

impl VulkanPreflight {
    /// Parses `vulkaninfo --summary` output into a structured preflight result.
    /// Scans all GPU entries and prefers a real hardware GPU over software rasterizers
    /// (`llvmpipe`, `lavapipe`, `swiftshader`) when multiple devices are reported.
    pub fn parse_vulkaninfo(summary: &str) -> Self {
        let mut devices: Vec<(String, String)> = Vec::new();
        let mut cur_api = String::new();
        let mut cur_name = String::new();
        let flush = |devices: &mut Vec<(String, String)>, api: &mut String, name: &mut String| {
            if !api.is_empty() && !name.is_empty() {
                devices.push((std::mem::take(api), std::mem::take(name)));
            } else {
                api.clear();
                name.clear();
            }
        };
        for line in summary.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("GPU") && trimmed.ends_with(':') {
                flush(&mut devices, &mut cur_api, &mut cur_name);
            } else if cur_api.is_empty() && trimmed.starts_with("apiVersion") {
                if let Some((_, val)) = trimmed.split_once('=') {
                    cur_api = val.trim().to_string();
                }
            } else if cur_name.is_empty()
                && trimmed.starts_with("deviceName")
                && let Some((_, val)) = trimmed.split_once('=')
            {
                cur_name = val.trim().to_string();
            }
        }
        flush(&mut devices, &mut cur_api, &mut cur_name);

        let is_software = |name: &str| {
            let l = name.to_ascii_lowercase();
            l.contains("llvmpipe") || l.contains("lavapipe") || l.contains("swiftshader")
        };
        let (api_version, device_name) = devices
            .iter()
            .find(|(_, n)| !is_software(n))
            .or_else(|| devices.first())
            .cloned()
            .unwrap_or_default();

        let ver_token = api_version
            .split_once('(')
            .and_then(|(_, rest)| rest.split_once(')'))
            .map(|(inside, _)| inside)
            .unwrap_or(&api_version);
        let parts: Vec<u32> = ver_token
            .trim()
            .split('.')
            .take(2)
            .filter_map(|p| p.parse::<u32>().ok())
            .collect();
        let meets_1_3 = parts.len() >= 2 && (parts[0], parts[1]) >= (1, 3);
        let available = !device_name.is_empty() && !api_version.is_empty();
        Self {
            available,
            api_version,
            device_name,
            meets_vulkan_1_3: meets_1_3,
            fp64_free_ready: available && meets_1_3,
        }
    }

    /// Probes the local host for Vulkan 1.3 via `vulkaninfo --summary` (cached via `OnceLock`).
    pub fn detect() -> Self {
        static CACHE: std::sync::OnceLock<VulkanPreflight> = std::sync::OnceLock::new();
        CACHE
            .get_or_init(|| {
                if let Ok(out) = std::process::Command::new("vulkaninfo")
                    .arg("--summary")
                    .output()
                    && out.status.success()
                {
                    return Self::parse_vulkaninfo(&String::from_utf8_lossy(&out.stdout));
                }
                Self {
                    available: false,
                    api_version: String::new(),
                    device_name: String::new(),
                    meets_vulkan_1_3: false,
                    fp64_free_ready: false,
                }
            })
            .clone()
    }
}

/// Preflight result for Apple Metal GPU availability (macOS Apple Silicon / Intel).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalPreflight {
    pub available: bool,
    pub device_name: String,
    pub metal_family: String,
    pub unified_memory: bool,
}

impl MetalPreflight {
    /// Parses `system_profiler SPDisplaysDataType` output into a structured Metal preflight result.
    pub fn parse_system_profiler(output: &str, unified_memory: bool) -> Self {
        let mut device_name = String::new();
        let mut metal_family = String::new();
        for line in output.lines() {
            let trimmed = line.trim();
            if device_name.is_empty()
                && let Some(val) = trimmed.strip_prefix("Chipset Model:")
            {
                device_name = val.trim().to_string();
            }
            if metal_family.is_empty()
                && let Some(val) = trimmed
                    .strip_prefix("Metal Support:")
                    .or_else(|| trimmed.strip_prefix("Metal Family:"))
            {
                metal_family = val.trim().to_string();
            }
        }
        let available = !device_name.is_empty() && !metal_family.is_empty();
        Self {
            available,
            device_name,
            metal_family,
            unified_memory,
        }
    }

    /// Probes macOS for Metal GPU support via `system_profiler SPDisplaysDataType`.
    pub fn detect() -> Self {
        #[cfg(target_os = "macos")]
        {
            if let Ok(out) = std::process::Command::new("system_profiler")
                .arg("SPDisplaysDataType")
                .output()
            {
                if out.status.success() {
                    return Self::parse_system_profiler(
                        &String::from_utf8_lossy(&out.stdout),
                        is_unified_memory_host(),
                    );
                }
            }
        }
        Self {
            available: false,
            device_name: String::new(),
            metal_family: String::new(),
            unified_memory: is_unified_memory_host(),
        }
    }
}

/// Preflight result for AMD ROCm / HIP GPU availability (CDNA / RDNA).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmPreflight {
    pub available: bool,
    pub device_name: String,
    pub gfx_arch: String,
}

impl RocmPreflight {
    /// Parses `rocminfo` output into a structured ROCm GPU preflight result.
    pub fn parse_rocminfo(output: &str) -> Self {
        let mut device_name = String::new();
        let mut gfx_arch = String::new();
        let mut cur_name = String::new();
        let mut cur_marketing = String::new();
        for line in output.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("Agent ") {
                if cur_name.starts_with("gfx") && gfx_arch.is_empty() {
                    gfx_arch = cur_name.clone();
                    device_name = if cur_marketing.is_empty() {
                        cur_name.clone()
                    } else {
                        cur_marketing.clone()
                    };
                }
                cur_name.clear();
                cur_marketing.clear();
            } else if let Some(val) = trimmed.strip_prefix("Name:") {
                let candidate = val.trim();
                // Ignore ISA Info lines (`amdgcn-amd-amdhsa--gfx*`) that follow the agent's own Name.
                if !cur_name.starts_with("gfx") && !candidate.starts_with("amdgcn-") {
                    cur_name = candidate.to_string();
                }
            } else if let Some(val) = trimmed.strip_prefix("Marketing Name:") {
                cur_marketing = val.trim().to_string();
            }
        }
        if cur_name.starts_with("gfx") && gfx_arch.is_empty() {
            gfx_arch = cur_name.clone();
            device_name = if cur_marketing.is_empty() {
                cur_name
            } else {
                cur_marketing
            };
        }
        let available = !gfx_arch.is_empty();
        Self {
            available,
            device_name,
            gfx_arch,
        }
    }

    /// Probes the local host for AMD ROCm GPUs via `rocminfo`.
    pub fn detect() -> Self {
        if let Ok(out) = std::process::Command::new("rocminfo").output()
            && out.status.success()
        {
            return Self::parse_rocminfo(&String::from_utf8_lossy(&out.stdout));
        }
        Self {
            available: false,
            device_name: String::new(),
            gfx_arch: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_kind_and_streaming_plan() {
        assert_eq!(BackendKind::parse("cuda"), Some(BackendKind::Cuda));
        assert_eq!(BackendKind::parse("metal"), Some(BackendKind::Metal));
        assert_eq!(BackendKind::parse("vulkan"), Some(BackendKind::Vulkan));
        assert_eq!(BackendKind::parse("rocm"), Some(BackendKind::Rocm));
        assert!(BackendKind::Cpu.is_supported_on_current_host(false));
        assert!(BackendKind::Cuda.is_supported_on_current_host(true));
        assert!(!BackendKind::Metal.is_supported_on_current_host(true));
        assert!(
            BackendKind::Metal
                .unsupported_reason(true)
                .contains("not enabled")
        );

        let plan = StreamingPlan::compute(36, 100, 1000, 1500);
        assert_eq!(plan.resident_gpu_layers, 10);
        assert_eq!(plan.resident_ram_layers, 15);
        assert_eq!(plan.streamed_ssd_layers, 11);
    }

    #[test]
    fn test_unified_memory_and_vulkan_1_3_preflight() {
        let u = UnifiedMemoryBudget::compute(true, 8192, 1536);
        assert!(u.is_unified);
        assert_eq!(u.usable_ai_pool_mb, 6656);

        let sample = "\
GPU0:
    apiVersion         = 1.3.296
    deviceName         = Intel(R) Arc(tm) B580 Graphics
";
        let vk = VulkanPreflight::parse_vulkaninfo(sample);
        assert!(vk.available);
        assert!(vk.meets_vulkan_1_3);
        assert!(vk.fp64_free_ready);
        assert_eq!(vk.device_name, "Intel(R) Arc(tm) B580 Graphics");

        let old_vk = VulkanPreflight::parse_vulkaninfo("apiVersion = 1.2.198\ndeviceName = OldGPU");
        assert!(old_vk.available);
        assert!(!old_vk.meets_vulkan_1_3);
        assert!(!old_vk.fp64_free_ready);

        let mixed = "\
GPU0:
    apiVersion = 1.3.296
    deviceName = llvmpipe (LLVM 17.0.6, 256 bits)
GPU1:
    apiVersion = 1.4.303
    deviceName = AMD Radeon RX 7900 XTX
";
        let vk_hw = VulkanPreflight::parse_vulkaninfo(mixed);
        assert_eq!(vk_hw.device_name, "AMD Radeon RX 7900 XTX");
        assert!(vk_hw.fp64_free_ready);
    }

    #[test]
    fn test_metal_and_rocm_preflight_parsers() {
        let mac_sample = "\
Graphics/Displays:
    Apple M3 Pro:
      Chipset Model: Apple M3 Pro
      Type: GPU
      Metal Support: Metal 3
";
        let metal = MetalPreflight::parse_system_profiler(mac_sample, true);
        assert!(metal.available);
        assert_eq!(metal.device_name, "Apple M3 Pro");
        assert_eq!(metal.metal_family, "Metal 3");
        assert!(metal.unified_memory);

        let rocm_sample = "\
Agent 1
  Name:                    AMD EPYC 9654
  Marketing Name:          AMD EPYC 9654 96-Core Processor
Agent 2
  Name:                    gfx942
  Marketing Name:          AMD Instinct MI300X
";
        let rocm = RocmPreflight::parse_rocminfo(rocm_sample);
        assert!(rocm.available);
        assert_eq!(rocm.gfx_arch, "gfx942");
        assert_eq!(rocm.device_name, "AMD Instinct MI300X");

        let cpu_only = "Agent 1\n  Name: AMD Ryzen 7\n";
        assert!(!RocmPreflight::parse_rocminfo(cpu_only).available);

        let rdna4_isa_sample = "\
Agent 1
  Name:                    AMD Ryzen 9 9950X
  Marketing Name:          AMD Ryzen 9 9950X 16-Core Processor
Agent 2
  Name:                    gfx1201
  Marketing Name:          AMD Radeon RX 9070 XT
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx1201
    ISA 2
      Name:                    amdgcn-amd-amdhsa--gfx12-generic
";
        let rdna4 = RocmPreflight::parse_rocminfo(rdna4_isa_sample);
        assert!(rdna4.available);
        assert_eq!(rdna4.gfx_arch, "gfx1201");
        assert_eq!(rdna4.device_name, "AMD Radeon RX 9070 XT");
    }
}
