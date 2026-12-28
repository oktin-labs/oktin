//! Persistent on-disk `.oktin` Q4_G64 quantized weight cache with zero-copy mmap reads,
//! versioned header, source fingerprint, and FNV-1a payload checksum.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const Q4_CACHE_MAGIC: [u8; 8] = *b"OKTQ4C01";
pub const Q4_CACHE_VERSION_V1: u32 = 1;
pub const Q4_CACHE_VERSION: u32 = 2;
pub const Q4_CACHE_HEADER_SIZE_V1: usize = 32;
pub const Q4_CACHE_HEADER_SIZE: usize = 48;

/// Quantization and evaluation provenance persisted inside `.oktin` v2 cache headers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q4CacheMetadata {
    pub hadamard_block: u16,
    pub inverse_folded: bool,
    pub quant_recipe_version: u16,
    pub kl_mean: f32,
    pub ppl_delta: f32,
}

impl Default for Q4CacheMetadata {
    fn default() -> Self {
        Self {
            hadamard_block: 0,
            inverse_folded: false,
            quant_recipe_version: 1,
            kl_mean: 0.0,
            ppl_delta: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Q4CacheEntry<'a> {
    pub name: &'a str,
    pub out_dim: usize,
    pub in_dim: usize,
    pub q4_data: &'a [u8],
    pub scales_bf16: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub struct EntrySpan {
    pub out_dim: usize,
    pub in_dim: usize,
    pub q4_offset: usize,
    pub q4_len: usize,
    pub scales_offset: usize,
    pub scales_len: usize,
}

pub struct Q4CacheMmap {
    mmap: Mmap,
    entries: HashMap<String, EntrySpan>,
    metadata: Q4CacheMetadata,
    version: u32,
}

/// Validates and parses an in-memory `.oktin` cache buffer (v1 or v2).
/// By default (`parse_q4_cache_bytes`), uses lazy-open: validates magic, version,
/// source fingerprint, and all entry bounds without scanning the entire payload with
/// scalar FNV-1a (which would force full-file page faults before layer 0 runs).
/// Use `parse_q4_cache_bytes_with_options(..., true)` for opt-in full checksum verification.
pub fn parse_q4_cache_bytes(
    buf: &[u8],
    expected_fingerprint: u64,
) -> io::Result<(u32, Q4CacheMetadata, HashMap<String, EntrySpan>)> {
    parse_q4_cache_bytes_with_options(buf, expected_fingerprint, false)
}

/// Validates and parses an in-memory `.oktin` cache buffer with optional full-payload
/// FNV-1a checksum verification.
pub fn parse_q4_cache_bytes_with_options(
    buf: &[u8],
    expected_fingerprint: u64,
    verify_checksum: bool,
) -> io::Result<(u32, Q4CacheMetadata, HashMap<String, EntrySpan>)> {
    if buf.len() < Q4_CACHE_HEADER_SIZE_V1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Q4 cache file is truncated",
        ));
    }
    if buf[0..8] != Q4_CACHE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Q4 cache magic",
        ));
    }
    let version = read_u32_at(buf, 8)?;
    let (header_size, metadata) = match version {
        Q4_CACHE_VERSION_V1 => (Q4_CACHE_HEADER_SIZE_V1, Q4CacheMetadata::default()),
        Q4_CACHE_VERSION => {
            if buf.len() < Q4_CACHE_HEADER_SIZE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Truncated v2 Q4 cache header",
                ));
            }
            let hadamard_block = read_u16_at(buf, 32)?;
            let inverse_folded = buf[34] != 0;
            let quant_recipe_version = read_u16_at(buf, 36)?;
            let kl_mean = f32::from_bits(read_u32_at(buf, 40)?);
            let ppl_delta = f32::from_bits(read_u32_at(buf, 44)?);
            (
                Q4_CACHE_HEADER_SIZE,
                Q4CacheMetadata {
                    hadamard_block,
                    inverse_folded,
                    quant_recipe_version,
                    kl_mean,
                    ppl_delta,
                },
            )
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported Q4 cache version: {version}"),
            ));
        }
    };
    let count = read_u32_at(buf, 12)? as usize;
    let fp = read_u64_at(buf, 16)?;
    if fp != expected_fingerprint {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Q4 cache source fingerprint mismatch",
        ));
    }
    let expected_sum = read_u64_at(buf, 24)?;
    if verify_checksum {
        let actual_sum = fnv1a_64(&buf[header_size..]);
        if actual_sum != expected_sum {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Q4 cache checksum mismatch",
            ));
        }
    }

    // Cap preallocation to prevent OOM from crafted header counts.
    let max_possible = (buf.len().saturating_sub(header_size)) / 36;
    if count > max_possible {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Q4 cache entry count exceeds payload bounds",
        ));
    }
    let mut entries = HashMap::with_capacity(count);
    let mut cursor = header_size;

    for _ in 0..count {
        let name_len = read_u32(buf, &mut cursor)? as usize;
        let name_end = cursor
            .checked_add(name_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Truncated cache entry name")
            })?;
        let name = std::str::from_utf8(&buf[cursor..name_end])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 name"))?
            .to_string();
        cursor = name_end;

        let out_dim = read_u64(buf, &mut cursor)? as usize;
        let in_dim = read_u64(buf, &mut cursor)? as usize;
        let q4_len = read_u64(buf, &mut cursor)? as usize;
        let scales_len = read_u64(buf, &mut cursor)? as usize;

        let q4_offset = cursor;
        cursor = cursor
            .checked_add(q4_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Truncated Q4 payload"))?;

        let scales_offset = cursor;
        cursor = cursor
            .checked_add(scales_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Truncated scales payload")
            })?;

        entries.insert(
            name,
            EntrySpan {
                out_dim,
                in_dim,
                q4_offset,
                q4_len,
                scales_offset,
                scales_len,
            },
        );
    }

    Ok((version, metadata, entries))
}

impl Q4CacheMmap {
    /// Opens `.oktin` cache with lazy mmap (validates header, fingerprint, and entry bounds
    /// without eagerly faulting the entire payload).
    pub fn open(path: &Path, expected_fingerprint: u64) -> io::Result<Self> {
        Self::open_with_options(path, expected_fingerprint, false)
    }

    /// Opens `.oktin` cache and verifies the full-payload FNV-1a checksum (`--verify-cache`).
    pub fn open_verified(path: &Path, expected_fingerprint: u64) -> io::Result<Self> {
        Self::open_with_options(path, expected_fingerprint, true)
    }

    pub fn open_with_options(
        path: &Path,
        expected_fingerprint: u64,
        verify_checksum: bool,
    ) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Cache files are written atomically via temp file + rename and never mutated in place.
        let mmap = unsafe { Mmap::map(&file)? };
        let (version, metadata, entries) =
            parse_q4_cache_bytes_with_options(&mmap[..], expected_fingerprint, verify_checksum)?;
        Ok(Self {
            mmap,
            entries,
            metadata,
            version,
        })
    }

    pub fn metadata(&self) -> Q4CacheMetadata {
        self.metadata
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn get(&self, name: &str) -> Option<(usize, usize, &[u8], &[u8])> {
        let s = self.entries.get(name)?;
        Some((
            s.out_dim,
            s.in_dim,
            &self.mmap[s.q4_offset..s.q4_offset + s.q4_len],
            &self.mmap[s.scales_offset..s.scales_offset + s.scales_len],
        ))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Advises the OS to drop mmap backing pages for a single cached tensor after copy/upload.
    pub fn advise_dont_need(&self, name: &str) {
        if let Some(s) = self.entries.get(name) {
            let end = s.scales_offset.saturating_add(s.scales_len);
            let len = end.saturating_sub(s.q4_offset);
            let _ =
                crate::apply_mmap_advice(&self.mmap, s.q4_offset, len, crate::AdviceHint::DontNeed);
        }
    }

    /// Advises the OS to drop all mmap backing pages for this cache file.
    pub fn evict_all(&self) {
        let _ =
            crate::apply_mmap_advice(&self.mmap, 0, self.mmap.len(), crate::AdviceHint::DontNeed);
    }
}

/// Streaming on-disk `.oktin` v2 cache writer that flushes each quantized tensor straight
/// to a temporary file and atomically renames it on [`Self::finish`].
/// Keeps peak heap usage constant (~4 MiB buffer) instead of buffering an entire model in RAM.
pub struct Q4CacheWriter {
    tmp_path: PathBuf,
    final_path: PathBuf,
    fingerprint: u64,
    metadata: Q4CacheMetadata,
    writer: Option<BufWriter<File>>,
    payload_hash: u64,
    entry_count: u32,
    finished: bool,
}

impl Q4CacheWriter {
    pub fn create(path: &Path, fingerprint: u64, metadata: Q4CacheMetadata) -> io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            #[cfg(unix)]
            {
                use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)?;
                if parent
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("oktin-q4-cache-"))
                {
                    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
                }
            }
            #[cfg(not(unix))]
            fs::create_dir_all(parent)?;
        }
        static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("oktin.{}.{nonce}.tmp", std::process::id()));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        writer.write_all(&[0u8; Q4_CACHE_HEADER_SIZE])?;
        Ok(Self {
            tmp_path,
            final_path: path.to_path_buf(),
            fingerprint,
            metadata,
            writer: Some(writer),
            payload_hash: 0xcbf2_9ce4_8422_2325,
            entry_count: 0,
            finished: false,
        })
    }

    pub fn write_entry(&mut self, e: &Q4CacheEntry<'_>) -> io::Result<()> {
        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| io::Error::other("Q4CacheWriter already closed"))?;
        let name_bytes = e.name.as_bytes();
        let nb_len = (name_bytes.len() as u32).to_le_bytes();
        let out_b = (e.out_dim as u64).to_le_bytes();
        let in_b = (e.in_dim as u64).to_le_bytes();
        let q4_l = (e.q4_data.len() as u64).to_le_bytes();
        let sc_l = (e.scales_bf16.len() as u64).to_le_bytes();

        for chunk in [
            &nb_len[..],
            name_bytes,
            &out_b[..],
            &in_b[..],
            &q4_l[..],
            &sc_l[..],
            e.q4_data,
            e.scales_bf16,
        ] {
            fnv1a_64_update(&mut self.payload_hash, chunk);
            w.write_all(chunk)?;
        }
        self.entry_count = self.entry_count.saturating_add(1);
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<()> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
            drop(w);
        }
        let mut file = fs::OpenOptions::new().write(true).open(&self.tmp_path)?;
        let mut header = [0u8; Q4_CACHE_HEADER_SIZE];
        header[0..8].copy_from_slice(&Q4_CACHE_MAGIC);
        header[8..12].copy_from_slice(&Q4_CACHE_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&self.entry_count.to_le_bytes());
        header[16..24].copy_from_slice(&self.fingerprint.to_le_bytes());
        header[24..32].copy_from_slice(&self.payload_hash.to_le_bytes());
        header[32..34].copy_from_slice(&self.metadata.hadamard_block.to_le_bytes());
        header[34] = u8::from(self.metadata.inverse_folded);
        header[36..38].copy_from_slice(&self.metadata.quant_recipe_version.to_le_bytes());
        header[40..44].copy_from_slice(&self.metadata.kl_mean.to_le_bytes());
        header[44..48].copy_from_slice(&self.metadata.ppl_delta.to_le_bytes());
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&self.tmp_path, &self.final_path)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for Q4CacheWriter {
    fn drop(&mut self) {
        if !self.finished {
            drop(self.writer.take());
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

pub fn save_q4_cache(
    path: &Path,
    fingerprint: u64,
    entries: &[Q4CacheEntry<'_>],
) -> io::Result<()> {
    save_q4_cache_with_metadata(path, fingerprint, entries, Q4CacheMetadata::default())
}

pub fn save_q4_cache_with_metadata(
    path: &Path,
    fingerprint: u64,
    entries: &[Q4CacheEntry<'_>],
    metadata: Q4CacheMetadata,
) -> io::Result<()> {
    let mut writer = Q4CacheWriter::create(path, fingerprint, metadata)?;
    for e in entries {
        writer.write_entry(e)?;
    }
    writer.finish()
}

pub fn default_q4_cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("oktin").join("q4_cache");
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("oktin")
            .join("q4_cache");
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn geteuid() -> u32;
        }
        // SAFETY: POSIX `geteuid()` takes no arguments, has no side effects, and cannot fail.
        let uid = unsafe { geteuid() };
        std::env::temp_dir().join(format!("oktin-q4-cache-{uid}"))
    }
    #[cfg(not(unix))]
    std::env::temp_dir().join("oktin-q4-cache")
}

pub fn clear_q4_cache() -> io::Result<u64> {
    let dir = default_q4_cache_dir();
    if !dir.exists() {
        return Ok(0);
    }
    let mut freed = 0u64;
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            freed += entry.metadata().map(|m| m.len()).unwrap_or(0);
            let _ = fs::remove_file(path);
        }
    }
    Ok(freed)
}

pub fn compute_fingerprint(tag: &str, total_bytes: u64, tensor_count: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_64_update(&mut h, tag.as_bytes());
    fnv1a_64_update(&mut h, &total_bytes.to_le_bytes());
    fnv1a_64_update(&mut h, &tensor_count.to_le_bytes());
    h
}

fn read_u16_at(buf: &[u8], offset: usize) -> io::Result<u16> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_at(buf: &[u8], offset: usize) -> io::Result<u32> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_at(buf: &[u8], offset: usize) -> io::Result<u64> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_u32(buf: &[u8], cursor: &mut usize) -> io::Result<u32> {
    let v = read_u32_at(buf, *cursor)?;
    *cursor += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cursor: &mut usize) -> io::Result<u64> {
    let v = read_u64_at(buf, *cursor)?;
    *cursor += 8;
    Ok(v)
}

#[inline]
fn fnv1a_64_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_64_update(&mut h, bytes);
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_cache_roundtrip_and_corruption_rejection() {
        let dir = std::env::temp_dir().join(format!("oktin_q4_cache_test_{}", std::process::id()));
        let path = dir.join("model.oktin");
        let fp = compute_fingerprint("test-model-v1", 1024, 2);

        let q4_a = vec![0xABu8; 32];
        let sc_a = vec![0x3Cu8; 2];
        let q4_b = vec![0xCDu8; 64];
        let sc_b = vec![0x40u8; 4];

        let entries = vec![
            Q4CacheEntry {
                name: "model.layers.0.self_attn.q_proj.weight",
                out_dim: 1,
                in_dim: 64,
                q4_data: &q4_a,
                scales_bf16: &sc_a,
            },
            Q4CacheEntry {
                name: "model.layers.0.mlp.down_proj.weight",
                out_dim: 2,
                in_dim: 64,
                q4_data: &q4_b,
                scales_bf16: &sc_b,
            },
        ];

        save_q4_cache(&path, fp, &entries).expect("save cache");
        let cache = Q4CacheMmap::open(&path, fp).expect("open cache");
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.version(), Q4_CACHE_VERSION);

        let (od, id, q, s) = cache
            .get("model.layers.0.self_attn.q_proj.weight")
            .expect("entry a");
        assert_eq!((od, id), (1, 64));
        assert_eq!(q, q4_a.as_slice());
        assert_eq!(s, sc_a.as_slice());

        // Fingerprint mismatch rejected
        assert!(Q4CacheMmap::open(&path, fp ^ 1).is_err());

        // Release mmap handle before rewriting the file (required on Windows).
        drop(cache);

        // v2 metadata roundtrip
        let meta = Q4CacheMetadata {
            hadamard_block: 64,
            inverse_folded: true,
            quant_recipe_version: 2,
            kl_mean: 0.0125,
            ppl_delta: 0.08,
        };
        save_q4_cache_with_metadata(&path, fp, &entries, meta).expect("save v2");
        let cache_v2 = Q4CacheMmap::open(&path, fp).expect("open v2");
        assert_eq!(cache_v2.metadata(), meta);
        drop(cache_v2);

        // Backward-read compatibility for v1 header
        let raw_v2 = fs::read(&path).unwrap();
        let payload = &raw_v2[Q4_CACHE_HEADER_SIZE..];
        let mut raw_v1 = Vec::with_capacity(Q4_CACHE_HEADER_SIZE_V1 + payload.len());
        raw_v1.extend_from_slice(&Q4_CACHE_MAGIC);
        raw_v1.extend_from_slice(&Q4_CACHE_VERSION_V1.to_le_bytes());
        raw_v1.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        raw_v1.extend_from_slice(&fp.to_le_bytes());
        raw_v1.extend_from_slice(&fnv1a_64(payload).to_le_bytes());
        raw_v1.extend_from_slice(payload);
        let (ver_v1, meta_v1, parsed_v1) = parse_q4_cache_bytes(&raw_v1, fp).expect("parse v1");
        assert_eq!(ver_v1, Q4_CACHE_VERSION_V1);
        assert_eq!(meta_v1, Q4CacheMetadata::default());
        assert_eq!(parsed_v1.len(), 2);

        // Corruption rejected via FNV-1a checksum when verify_checksum is enabled
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(Q4CacheMmap::open_verified(&path, fp).is_err());
        // Lazy-open still succeeds on valid header/bounds without faulting payload
        assert!(Q4CacheMmap::open(&path, fp).is_ok());

        // Crafted entry count must never OOM/panic
        let mut evil = [0u8; Q4_CACHE_HEADER_SIZE];
        evil[0..8].copy_from_slice(&Q4_CACHE_MAGIC);
        evil[8..12].copy_from_slice(&Q4_CACHE_VERSION.to_le_bytes());
        evil[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        evil[16..24].copy_from_slice(&fp.to_le_bytes());
        evil[24..32].copy_from_slice(&fnv1a_64(&[]).to_le_bytes());
        assert!(parse_q4_cache_bytes(&evil, fp).is_err());

        // Unfinished streaming writer removes its temp file on drop
        let aborted_path = dir.join("aborted.oktin");
        let tmp_path;
        {
            let mut w = Q4CacheWriter::create(&aborted_path, fp, Q4CacheMetadata::default())
                .expect("create streaming writer");
            tmp_path = w.tmp_path.clone();
            w.write_entry(&entries[0]).expect("write streaming entry");
            assert!(tmp_path.exists());
        }
        assert!(!tmp_path.exists());
        assert!(!aborted_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
