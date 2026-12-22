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
}
