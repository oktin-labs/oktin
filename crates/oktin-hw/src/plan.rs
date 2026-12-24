//! The 10 deterministic universal fallback ladders and runtime step-down state machine.
//!
//! Every hardware subsystem starts at its highest probed rung and steps down strictly
//! monotonically (`0 -> 1 -> 2 -> 3`) on kernel/driver error, non-finite logits (`NaN`/`Inf`),
//! memory pressure (`TrimLevel`), or thermal throttling.

use crate::profile::{CpuIsaFlags, KernelCaps, MicroArchCaps};

/// The 10 universal subsystems governed by deterministic fallback ladders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Subsystem {
    NvidiaPrefill,
    NvidiaUnpack,
    NvidiaL2Residency,
    AmdRocm,
    AppleMetal,
    Vulkan,
    HybridScheduler,
    KvCache,
    StorageIo,
    CpuSimd,
}

impl Subsystem {
    pub const ALL: [Subsystem; 10] = [
        Self::NvidiaPrefill,
        Self::NvidiaUnpack,
        Self::NvidiaL2Residency,
        Self::AmdRocm,
        Self::AppleMetal,
        Self::Vulkan,
        Self::HybridScheduler,
        Self::KvCache,
        Self::StorageIo,
        Self::CpuSimd,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NvidiaPrefill => "nvidia_prefill",
            Self::NvidiaUnpack => "nvidia_unpack",
            Self::NvidiaL2Residency => "nvidia_l2_residency",
            Self::AmdRocm => "amd_rocm",
            Self::AppleMetal => "apple_metal",
            Self::Vulkan => "vulkan",
            Self::HybridScheduler => "hybrid_scheduler",
            Self::KvCache => "kv_cache",
            Self::StorageIo => "storage_io",
            Self::CpuSimd => "cpu_simd",
        }
    }

    /// Maximum safe floor rung index (`3`).
    pub const FLOOR_RUNG: u8 = 3;
}

/// Reason why a subsystem stepped down to a safer rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    DriverOrKernelError,
    NonFiniteLogit,
    MemoryPressure,
    ThermalThrottle,
}

/// Runtime step-down state machine tracking active rungs across all 10 subsystems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackLadderState {
    pub rungs: [u8; 10],
    pub fallback_events: u64,
    pub last_warning: Option<String>,
    pub paused_prefetch: bool,
    pub thread_budget_scale_pct: u8,
}

impl Default for FallbackLadderState {
    fn default() -> Self {
        Self {
            rungs: [0; 10],
            fallback_events: 0,
            last_warning: None,
            paused_prefetch: false,
            thread_budget_scale_pct: 100,
        }
    }
}

impl FallbackLadderState {
    /// Initializes all 10 ladders from probed capabilities (safe floor when caps are empty).
    pub fn from_caps(
        micro: &MicroArchCaps,
        kernel: &KernelCaps,
        isa: &CpuIsaFlags,
        unified: bool,
    ) -> Self {
        let mut s = Self::default();
        // 1. NVIDIA Prefill: TMA+WGMMA (0) -> cp.async (1) -> DP4A (2) -> scalar (3)
        s.rungs[Subsystem::NvidiaPrefill as usize] = if micro.supports_tma_wgmma {
            0
        } else if micro.supports_cp_async {
            1
        } else if micro.supports_dp4a {
            2
        } else {
            3
        };
        // 2. NVIDIA 4-bit Unpack: permuted 128-bit magic (0) -> native FP4 (1) -> Q4_G64 (2) -> bf16 (3)
        s.rungs[Subsystem::NvidiaUnpack as usize] = if micro.supports_native_fp4 {
            1
        } else if micro.supports_dp4a {
            2
        } else {
            3
        };
        // 3. NVIDIA L2 Residency: persisting pin (0) -> L2 heuristic (1) -> streaming (2) -> driver (3)
        s.rungs[Subsystem::NvidiaL2Residency as usize] = if micro.supports_l2_persist
            && micro.l2_cache_bytes.is_some_and(|b| b >= 4 * 1024 * 1024)
        {
            0
        } else if micro.l2_cache_bytes.is_some() {
            1
        } else {
            3
        };
        // 4. AMD ROCm/HIP: CDNA wave64+plateau (0) -> RDNA wave32 (1) -> portable HIP (2) -> CPU/VK (3)
        s.rungs[Subsystem::AmdRocm as usize] =
            if micro.wave_or_warp_size == 64 && micro.bw_plateau_bytes.is_some() {
                0
            } else if micro.wave_or_warp_size == 32 && micro.supports_mfma_wmma {
                1
            } else if micro.wave_or_warp_size > 0 {
                2
            } else {
                3
            };
        // 5. Apple Metal: UMA zero-copy (0) -> generic simdgroup (1) -> NEON+i8mm (2) -> NEON (3)
        s.rungs[Subsystem::AppleMetal as usize] =
            if unified && micro.metal_recommended_ws_bytes.is_some() {
                0
            } else if micro.supports_subgroup_shuffle {
                1
            } else if isa.i8mm || isa.dotprod {
                2
            } else {
                3
            };
        // 6. Vulkan: coop_matrix (0) -> VK 1.3 (1) -> VK 1.2 shared (2) -> CPU (3)
        s.rungs[Subsystem::Vulkan as usize] = if micro.supports_coop_matrix {
            0
        } else if micro.supports_subgroup_shuffle {
            1
        } else {
            3
        };
        // 7. Hybrid Scheduler: DP (0) -> static BW split (1) -> conservative VRAM (2) -> CPU (3)
        s.rungs[Subsystem::HybridScheduler as usize] =
            if micro.measured_bw_gpu_gbs.is_some() && micro.measured_bw_cpu_gbs.is_some() {
                0
            } else if micro.measured_bw_gpu_gbs.is_some() {
                1
            } else {
                3
            };
        // 8. KV Cache: Turbo (0) -> k8v4 (1) -> q8 (2) -> bf16 (3)
        s.rungs[Subsystem::KvCache as usize] = 1; // k8v4 default; Turbo opt-in
                                                  // 9. Storage I/O: O_DIRECT/F_NOCACHE (0) -> io_uring (1) -> pread+madvise (2) -> buffered (3)
        s.rungs[Subsystem::StorageIo as usize] = if kernel.o_direct || kernel.f_nocache {
            0
        } else if kernel.io_uring {
            1
        } else if kernel.madvise {
            2
        } else {
            3
        };
        // 10. CPU SIMD: AVX-512/SVE2/i8mm/RVV (0) -> AVX2/dotprod (1) -> SSE4.2/NEON (2) -> scalar (3)
        s.rungs[Subsystem::CpuSimd as usize] =
            if isa.avx512_vnni || isa.sve2 || isa.i8mm || isa.rvv10 {
                0
            } else if isa.avx2_fma || isa.dotprod {
                1
            } else if isa.sse42 || isa.neon {
                2
            } else {
                3
            };
        s
    }

    pub fn active_rung(&self, subsys: Subsystem) -> u8 {
        self.rungs[subsys as usize]
    }

    /// Steps a subsystem down by 1 rung (clamped at [`Subsystem::FLOOR_RUNG`]).
    /// Returns the new rung index.
    pub fn step_down(&mut self, subsys: Subsystem, reason: FallbackReason) -> u8 {
        let idx = subsys as usize;
        let cur = self.rungs[idx];
        let next = cur.saturating_add(1).min(Subsystem::FLOOR_RUNG);
        if next != cur {
            self.rungs[idx] = next;
            self.fallback_events += 1;
            self.last_warning = Some(format!(
                "subsystem={} stepped down rung {cur} -> {next} ({reason:?})",
                subsys.as_str()
            ));
        }
        next
    }

    /// Applies thermal/DVFS throttling policy: cuts thread budget & pauses background prefetch.
    pub fn apply_thermal_throttle(&mut self, temp_c: f32) {
        if temp_c >= 90.0 {
            self.paused_prefetch = true;
            self.thread_budget_scale_pct = 50;
            self.fallback_events += 1;
            self.last_warning = Some(format!(
                "thermal throttle active at {temp_c:.1}C: threads=50%, prefetch paused"
            ));
        } else if temp_c >= 82.0 {
            self.paused_prefetch = true;
            self.thread_budget_scale_pct = 75;
        } else {
            self.paused_prefetch = false;
            self.thread_budget_scale_pct = 100;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_caps_host_picks_safe_floors() {
        let state = FallbackLadderState::from_caps(
            &MicroArchCaps::default(),
            &KernelCaps::default(),
            &CpuIsaFlags::default(),
            false,
        );
        assert_eq!(state.active_rung(Subsystem::NvidiaPrefill), 3);
        assert_eq!(state.active_rung(Subsystem::NvidiaUnpack), 3);
        assert_eq!(state.active_rung(Subsystem::Vulkan), 3);
        assert_eq!(state.active_rung(Subsystem::StorageIo), 3);
        assert_eq!(state.active_rung(Subsystem::CpuSimd), 3);
    }

    #[test]
    fn test_step_down_on_error_and_nan_and_thermal() {
        let mut state = FallbackLadderState::default();
        assert_eq!(
            state.step_down(
                Subsystem::NvidiaPrefill,
                FallbackReason::DriverOrKernelError
            ),
            1
        );
        assert_eq!(
            state.step_down(Subsystem::NvidiaPrefill, FallbackReason::NonFiniteLogit),
            2
        );
        assert_eq!(state.fallback_events, 2);
        state.apply_thermal_throttle(95.0);
        assert!(state.paused_prefetch);
        assert_eq!(state.thread_budget_scale_pct, 50);
        assert!(state.last_warning.is_some());
    }
}
