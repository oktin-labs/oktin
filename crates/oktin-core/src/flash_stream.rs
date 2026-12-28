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

/// Reads an exact neuron-bundle payload from `file` using alignment-safe positional I/O
/// (`pread` on Unix, `Seek + Read` on non-Unix) with strict bounds and offset checks.
pub fn read_neuron_bundle(
    file: &std::fs::File,
    offset: u64,
    payload_bytes: usize,
    storage: StorageClass,
    page_size: usize,
    sector_size: usize,
) -> std::io::Result<Vec<u8>> {
    use std::io::{Error, ErrorKind};

    let file_len = file.metadata()?.len();
    let end = offset
        .checked_add(payload_bytes as u64)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "bundle offset + len overflow"))?;
    if end > file_len {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            format!("bundle read [{offset}, {end}) exceeds file length {file_len}"),
        ));
    }
    if payload_bytes == 0 {
        return Ok(Vec::new());
    }

    let offset_usize = usize::try_from(offset)
        .map_err(|_| Error::new(ErrorKind::InvalidInput, "bundle offset exceeds usize"))?;
    let alignment = page_size.max(sector_size).max(512);
    let (plan, _) = plan_neuron_bundle_read(
        storage,
        page_size,
        sector_size,
        offset_usize,
        payload_bytes,
        None,
    );

    let bundle_off_u64 = plan.bundle_offset as u64;
    if !bundle_off_u64.is_multiple_of(alignment as u64) || bundle_off_u64 > offset {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "computed bundle offset is not properly aligned",
        ));
    }

    let prefix_pad = (offset - bundle_off_u64) as usize;
    let needed = prefix_pad
        .checked_add(payload_bytes)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "aligned read size overflow"))?;
    let max_avail = usize::try_from(file_len - bundle_off_u64).unwrap_or(usize::MAX);
    let read_len = plan.aligned_read_len.min(max_avail);
    if read_len < needed {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            "file truncated before end of neuron bundle",
        ));
    }

    let mut buf = vec![0u8; read_len];
    read_exact_at_pos(file, &mut buf, bundle_off_u64)?;
    Ok(buf[prefix_pad..prefix_pad + payload_bytes].to_vec())
}

#[cfg(unix)]
fn read_exact_at_pos(file: &std::fs::File, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::unix::fs::FileExt;

    let mut filled = 0usize;
    while filled < buf.len() {
        match file.read_at(&mut buf[filled..], offset) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF during aligned pread",
                ));
            }
            Ok(n) => {
                filled += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "read offset overflow"))?;
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at_pos(file: &std::fs::File, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::windows::fs::FileExt;

    let mut filled = 0usize;
    while filled < buf.len() {
        match file.seek_read(&mut buf[filled..], offset) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading neuron bundle",
                ));
            }
            Ok(n) => {
                filled += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "read offset overflow"))?;
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at_pos(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};

    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(buf)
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

    #[test]
    fn test_read_neuron_bundle_exact_offsets_and_bounds() {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!(
            "oktin_flash_stream_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));

        let data: Vec<u8> = (0..(16 * 1024 + 137)).map(|i| (i % 251) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).expect("create temp file");
            f.write_all(&data).expect("write temp file");
            f.sync_all().expect("sync temp file");
        }

        let file = std::fs::File::open(&path).expect("open temp file");

        // Unaligned offset & length within file.
        let got = read_neuron_bundle(&file, 5000, 1234, StorageClass::Ufs, 4096, 512)
            .expect("unaligned read");
        assert_eq!(got, data[5000..6234]);

        // Aligned offset.
        let got_aligned = read_neuron_bundle(&file, 4096, 4096, StorageClass::Nvme, 4096, 4096)
            .expect("aligned read");
        assert_eq!(got_aligned, data[4096..8192]);

        // Tail read ending exactly at EOF.
        let tail_off = (data.len() - 77) as u64;
        let got_tail = read_neuron_bundle(&file, tail_off, 77, StorageClass::Ufs, 4096, 512)
            .expect("tail read");
        assert_eq!(got_tail, data[tail_off as usize..]);

        // Zero-length read at EOF.
        let got_empty =
            read_neuron_bundle(&file, data.len() as u64, 0, StorageClass::Ufs, 4096, 512)
                .expect("empty read at EOF");
        assert!(got_empty.is_empty());

        // Out-of-bounds read must return UnexpectedEof.
        let err = read_neuron_bundle(&file, data.len() as u64, 1, StorageClass::Ufs, 4096, 512)
            .expect_err("OOB read must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);

        let err2 = read_neuron_bundle(
            &file,
            (data.len() + 10) as u64,
            0,
            StorageClass::Ufs,
            4096,
            512,
        )
        .expect_err("offset past EOF must fail");
        assert_eq!(err2.kind(), std::io::ErrorKind::UnexpectedEof);

        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
