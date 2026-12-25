//! Contiguous flash/SSD neuron-bundle streamer (`256–512 KB` clusters) with
//! alignment-safe unbuffered/pread fallback.

use oktin_hw::profile::{IoStrategy, StorageClass, align_up};

/// Contiguous bundle descriptor (`up`/`gate` row + `down` column packed together).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeuronBundlePlan {
    pub bundle_offset: usize,
    pub bundle_len: usize,
    pub aligned_read_len: usize,
    pub strategy: IoStrategy,
}

pub fn plan_neuron_bundle_read(
    storage: StorageClass,
    page_size: usize,
    sector_size: usize,
    offset: usize,
    payload_bytes: usize,
    simulated_direct_err: Option<&str>,
) -> (NeuronBundlePlan, Option<String>) {
    let alignment = page_size.max(sector_size).max(512);
    let min_cluster = storage.recommended_read_chunk_bytes();
    let bundle_offset = (offset / alignment) * alignment;
    let prefix_pad = offset.saturating_sub(bundle_offset);
    let aligned_read_len = align_up(
        prefix_pad.saturating_add(payload_bytes).max(min_cluster),
        alignment,
    );

    if let Some(err) = simulated_direct_err {
        return (
            NeuronBundlePlan {
                bundle_offset,
                bundle_len: payload_bytes,
                aligned_read_len,
                strategy: IoStrategy::PosixPreadMadvise,
            },
            Some(format!(
                "Direct/unbuffered read failed ({err}); fell back to pread + madvise."
            )),
        );
    }

    let strategy = match storage {
        StorageClass::Nvme | StorageClass::SataSsd => IoStrategy::IoUringDirect,
        StorageClass::Ufs | StorageClass::EmmcSd => IoStrategy::PosixPreadMadvise,
        StorageClass::Unknown => IoStrategy::BufferedFallback,
    };

    (
        NeuronBundlePlan {
            bundle_offset,
            bundle_len: payload_bytes,
            aligned_read_len,
            strategy,
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flash_stream_ufs_emmc_alignment_and_fallback() {
        let (ufs_plan, warn) =
            plan_neuron_bundle_read(StorageClass::Ufs, 4096, 4096, 12_345, 300 * 1024, None);
        assert!(warn.is_none());
        assert_eq!(ufs_plan.strategy, IoStrategy::PosixPreadMadvise);
        assert_eq!(ufs_plan.bundle_offset % 4096, 0);
        assert_eq!(ufs_plan.aligned_read_len, 512 * 1024);

        let (fallback, warn2) = plan_neuron_bundle_read(
            StorageClass::Nvme,
            16384,
            512,
            32_768,
            100 * 1024,
            Some("EINVAL"),
        );
        assert!(warn2.is_some());
        assert_eq!(fallback.strategy, IoStrategy::PosixPreadMadvise);
        assert_eq!(fallback.aligned_read_len % 16384, 0);
    }
}
