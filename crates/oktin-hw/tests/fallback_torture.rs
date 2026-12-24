//! Chaos & failure-injection torture tests (Section 8C of Universal Architecture Master Spec).

use oktin_hw::governor::{CoreTopology, GovernorMode};
use oktin_hw::plan::{FallbackLadderState, FallbackReason, Subsystem};
use oktin_hw::profile::{
    parse_io_uring_disabled, CpuIsaFlags, IoStrategy, KernelCaps, MemoryBudgetSummary,
    MicroArchCaps, OktinDeviceProfile, OsKind, StorageClass,
};

#[test]
fn chaos_01_zero_caps_host_picks_safe_floor() {
    let ladders = FallbackLadderState::from_caps(
        &MicroArchCaps::default(),
        &KernelCaps::default(),
        &CpuIsaFlags::default(),
        false,
    );
    assert_eq!(ladders.active_rung(Subsystem::NvidiaPrefill), 3);
    assert_eq!(ladders.active_rung(Subsystem::NvidiaUnpack), 3);
    assert_eq!(ladders.active_rung(Subsystem::NvidiaL2Residency), 3);
    assert_eq!(ladders.active_rung(Subsystem::AmdRocm), 3);
    assert_eq!(ladders.active_rung(Subsystem::AppleMetal), 3);
    assert_eq!(ladders.active_rung(Subsystem::Vulkan), 3);
    assert_eq!(ladders.active_rung(Subsystem::HybridScheduler), 3);
    assert_eq!(ladders.active_rung(Subsystem::StorageIo), 3);
    assert_eq!(ladders.active_rung(Subsystem::CpuSimd), 3);
    assert_eq!(ladders.fallback_events, 0);
}

#[test]
fn chaos_02_locked_down_io_uring_disabled_values() {
    assert!(parse_io_uring_disabled(Some("0\n")));
    assert!(!parse_io_uring_disabled(Some("1\n")));
    assert!(!parse_io_uring_disabled(Some("2\n")));
    assert!(!parse_io_uring_disabled(Some("invalid")));
    assert!(!parse_io_uring_disabled(None));
}

#[test]
fn chaos_03_04_sandboxed_io_and_exotic_page_sector_alignment() {
    for page in [4096usize, 16384, 65536] {
        for sector in [512usize, 4096] {
            let profile = OktinDeviceProfile {
                os: OsKind::Linux,
                kernel_features: KernelCaps {
                    psi: true,
                    io_uring: true,
                    madvise: true,
                    o_direct: true,
                    f_nocache: false,
                    eco_qos: false,
                    seccomp_restricted: true,
                },
                page_size: page,
                fs_sector_size: sector,
                storage_class: StorageClass::Ufs,
                cpu_isa: CpuIsaFlags::default(),
                cpu_topology: CoreTopology {
                    logical_cores: 8,
                    big_cores: 4,
                    little_cores: 4,
                },
                mem_budget: MemoryBudgetSummary {
                    total_mb: 4096,
                    available_mb: 2048,
                    hot_ram_budget_mb: 1536,
                    unified_flag: true,
                },
                gpu: None,
                governor_mode: GovernorMode::Auto,
            };
            for err in ["EPERM", "EINVAL"] {
                let plan = profile.build_execution_plan(Some(err));
                assert_eq!(plan.io_strategy, IoStrategy::PosixPreadMadvise);
                assert_eq!(plan.io_chunk_bytes % page, 0);
                assert_eq!(plan.io_chunk_bytes % sector, 0);
                assert_eq!(plan.warnings.len(), 1);
            }
        }
    }
}

#[test]
fn chaos_06_07_08_mid_flight_error_nan_and_thermal_step_down() {
    let mut ladders = FallbackLadderState::default();
    assert_eq!(
        ladders.step_down(
            Subsystem::NvidiaPrefill,
            FallbackReason::DriverOrKernelError
        ),
        1
    );
    assert_eq!(
        ladders.step_down(Subsystem::NvidiaPrefill, FallbackReason::NonFiniteLogit),
        2
    );
    assert_eq!(
        ladders.step_down(Subsystem::NvidiaPrefill, FallbackReason::MemoryPressure),
        3
    );
    // Clamped at floor rung 3
    assert_eq!(
        ladders.step_down(
            Subsystem::NvidiaPrefill,
            FallbackReason::DriverOrKernelError
        ),
        3
    );
    assert_eq!(ladders.fallback_events, 3);

    ladders.apply_thermal_throttle(95.0);
    assert!(ladders.paused_prefetch);
    assert_eq!(ladders.thread_budget_scale_pct, 50);
    assert!(ladders.last_warning.is_some());

    ladders.apply_thermal_throttle(60.0);
    assert!(!ladders.paused_prefetch);
    assert_eq!(ladders.thread_budget_scale_pct, 100);
}
