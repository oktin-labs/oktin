//! Phase 3 platform backend discovery and out-of-core layer streaming planner.
//!
//! Only `Cpu` and `Cuda` execute kernels on this host; `Metal`, `Vulkan`, and `Rocm` are
//! surfaced cleanly for cross-platform build/routing compatibility without faking execution.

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
            Self::Metal | Self::Vulkan | Self::Rocm => false,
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
    pub fn parse_vulkaninfo(summary: &str) -> Self {
        let mut api_version = String::new();
        let mut device_name = String::new();
        for line in summary.lines() {
            let trimmed = line.trim();
            if api_version.is_empty() && trimmed.starts_with("apiVersion") {
                if let Some((_, val)) = trimmed.split_once('=') {
                    api_version = val.trim().to_string();
                }
            } else if device_name.is_empty() && trimmed.starts_with("deviceName") {
                if let Some((_, val)) = trimmed.split_once('=') {
                    device_name = val.trim().to_string();
                }
            }
        }
        let meets_1_3 = api_version
            .split('.')
            .take(2)
            .filter_map(|p| p.parse::<u32>().ok())
            .collect::<Vec<_>>()
            .as_slice()
            >= &[1, 3];
        let available = !device_name.is_empty() && !api_version.is_empty();
        Self {
            available,
            api_version,
            device_name,
            meets_vulkan_1_3: meets_1_3,
            fp64_free_ready: available && meets_1_3,
        }
    }

    /// Probes the local host for Vulkan 1.3 via `vulkaninfo --summary`.
    pub fn detect() -> Self {
        if let Ok(out) = std::process::Command::new("vulkaninfo")
            .arg("--summary")
            .output()
        {
            if out.status.success() {
                return Self::parse_vulkaninfo(&String::from_utf8_lossy(&out.stdout));
            }
        }
        Self {
            available: false,
            api_version: String::new(),
            device_name: String::new(),
            meets_vulkan_1_3: false,
            fp64_free_ready: false,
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
        assert!(BackendKind::Metal
            .unsupported_reason(true)
            .contains("not enabled"));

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
    }
}
