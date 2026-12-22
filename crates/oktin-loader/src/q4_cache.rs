//! Persistent on-disk `.oktin` Q4_G64 quantized weight cache with zero-copy mmap reads,
//! versioned header, source fingerprint, and FNV-1a payload checksum.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const Q4_CACHE_MAGIC: [u8; 8] = *b"OKTQ4C01";
pub const Q4_CACHE_VERSION: u32 = 1;
pub const Q4_CACHE_HEADER_SIZE: usize = 32;

#[derive(Debug, Clone)]
pub struct Q4CacheEntry<'a> {
    pub name: &'a str,
    pub out_dim: usize,
    pub in_dim: usize,
    pub q4_data: &'a [u8],
    pub scales_bf16: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
struct EntrySpan {
    out_dim: usize,
    in_dim: usize,
    q4_offset: usize,
    q4_len: usize,
    scales_offset: usize,
    scales_len: usize,
}

pub struct Q4CacheMmap {
    mmap: Mmap,
    entries: HashMap<String, EntrySpan>,
}

impl Q4CacheMmap {
    pub fn open(path: &Path, expected_fingerprint: u64) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Cache files are written atomically via temp file + rename and never mutated in place.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < Q4_CACHE_HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Q4 cache file is truncated",
            ));
        }
        if mmap[0..8] != Q4_CACHE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid Q4 cache magic",
            ));
        }
        let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if version != Q4_CACHE_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported Q4 cache version: {version}"),
            ));
        }
        let count = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let fp = u64::from_le_bytes(mmap[16..24].try_into().unwrap());
        if fp != expected_fingerprint {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Q4 cache source fingerprint mismatch",
            ));
        }
        let expected_sum = u64::from_le_bytes(mmap[24..32].try_into().unwrap());
        let actual_sum = fnv1a_64(&mmap[Q4_CACHE_HEADER_SIZE..]);
        if actual_sum != expected_sum {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Q4 cache checksum mismatch",
            ));
        }

        let mut entries = HashMap::with_capacity(count);
        let mut cursor = Q4_CACHE_HEADER_SIZE;
        let buf = &mmap[..];

        for _ in 0..count {
            let name_len = read_u32(buf, &mut cursor)? as usize;
            if cursor + name_len > buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Truncated cache entry name",
                ));
            }
            let name = std::str::from_utf8(&buf[cursor..cursor + name_len])
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 name"))?
                .to_string();
            cursor += name_len;

            let out_dim = read_u64(buf, &mut cursor)? as usize;
            let in_dim = read_u64(buf, &mut cursor)? as usize;
            let q4_len = read_u64(buf, &mut cursor)? as usize;
            let scales_len = read_u64(buf, &mut cursor)? as usize;

            let q4_offset = cursor;
            cursor = cursor
                .checked_add(q4_len)
                .filter(|&end| end <= buf.len())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Truncated Q4 payload")
                })?;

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

        Ok(Self { mmap, entries })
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
}

pub fn save_q4_cache(
    path: &Path,
    fingerprint: u64,
    entries: &[Q4CacheEntry<'_>],
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension(format!("oktin.{}.tmp", std::process::id()));
    let mut payload_hash: u64 = 0xcbf2_9ce4_8422_2325;

    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        // Reserve header space; overwritten after payload checksum is computed.
        w.write_all(&[0u8; Q4_CACHE_HEADER_SIZE])?;

        for e in entries {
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
                fnv1a_64_update(&mut payload_hash, chunk);
                w.write_all(chunk)?;
            }
        }
        w.flush()?;
    }

    // Patch final header with magic, version, count, fingerprint, checksum
    {
        let mut file = fs::OpenOptions::new().write(true).open(&tmp_path)?;
        let mut header = [0u8; Q4_CACHE_HEADER_SIZE];
        header[0..8].copy_from_slice(&Q4_CACHE_MAGIC);
        header[8..12].copy_from_slice(&Q4_CACHE_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        header[16..24].copy_from_slice(&fingerprint.to_le_bytes());
        header[24..32].copy_from_slice(&payload_hash.to_le_bytes());
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        file.sync_all()?;
    }

    fs::rename(&tmp_path, path)?;
    Ok(())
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

fn read_u32(buf: &[u8], cursor: &mut usize) -> io::Result<u32> {
    if *cursor + 4 > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unexpected EOF reading u32",
        ));
    }
    let v = u32::from_le_bytes(buf[*cursor..*cursor + 4].try_into().unwrap());
    *cursor += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cursor: &mut usize) -> io::Result<u64> {
    if *cursor + 8 > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unexpected EOF reading u64",
        ));
    }
    let v = u64::from_le_bytes(buf[*cursor..*cursor + 8].try_into().unwrap());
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

        // Corruption rejected via FNV-1a checksum
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(Q4CacheMmap::open(&path, fp).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
