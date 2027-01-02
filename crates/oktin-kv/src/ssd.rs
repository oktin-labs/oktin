//! Persistent, block-aligned prefix snapshots for explicitly enabled disk caching.
//!
//! The caller must put every model, profile, tenant/scope, and layout discriminator
//! in `namespace`. Tokens are hashed into filenames, not stored in the format.
//! Payloads are opaque and are not encrypted; use a private cache directory.
//! On Unix the private store is created with mode 0700 and files with mode 0600.
//! On Windows directory ACLs are inherited, so the caller must choose a directory
//! whose ACL restricts access to the intended account.
//!
//! All stores using the same directory share a quota. The last successful `open`
//! sets that quota for all instances. Eviction prefers least-recently-used
//! snapshots, using filesystem timestamps on a best-effort basis; a snapshot
//! may disappear at any time and a failed validation is always a miss.

pub use sha2;

use sha2::{Digest, Sha256};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

const STORE_DIR: &str = "oktin-ssd-v1";
const LOCK_FILE: &str = ".lock";
const MAGIC: &[u8; 8] = b"OKKVSSD1";
const VERSION: u32 = 1;
const HEADER_PREFIX_LEN: usize = 108;
const HEADER_LEN: usize = HEADER_PREFIX_LEN + 32;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
type SnapshotEntry = (SystemTime, PathBuf, u64);

/// A persistent prefix cache sharing its directory quota with all namespaces.
pub struct SsdCache {
    warm: std::sync::Mutex<crate::warm::Warm>,
    dir: PathBuf,
    namespace: [u8; 32],
    block_size: usize,
    block_bytes: usize,
}

impl SsdCache {
    /// Fixed on-disk overhead per snapshot, for quota and admission accounting.
    pub const HEADER_BYTES: u64 = HEADER_LEN as u64;

    /// Opens a private store under `dir` and applies `quota_bytes` globally.
    ///
    /// A namespace must be nonempty and must include all identifiers needed to
    /// make the opaque payload safe to reuse. Both block dimensions and the
    /// quota must be nonzero. Opening also removes abandoned temporary files.
    pub fn open(
        dir: &Path,
        namespace: &[u8],
        block_size: usize,
        block_bytes: usize,
        quota_bytes: u64,
    ) -> io::Result<Self> {
        validate_options(namespace, block_size, block_bytes, quota_bytes)?;
        // The user-selected parent can be an existing shared cache directory;
        // the actual store below it must be private.
        fs::create_dir_all(dir)?;
        let store_dir = dir.join(STORE_DIR);
        private_dir(&store_dir)?;
        let mut hasher = Sha256::new();
        hasher.update(b"oktin-ssd-namespace-v1\0");
        hasher.update(namespace);
        let cache = Self {
            warm: Default::default(),
            dir: store_dir,
            namespace: hasher.finalize().into(),
            block_size,
            block_bytes,
        };
        cache.initialize(quota_bytes)?;
        Ok(cache)
    }

    fn warm(&self) -> std::sync::MutexGuard<'_, crate::warm::Warm> {
        self.warm.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_ram_budget(&mut self, bytes: usize) {
        self.trim_ram();
        self.warm().budget = bytes;
    }

    pub fn ram_bytes(&self) -> usize {
        self.warm().used
    }

    pub fn trim_ram(&self) -> usize {
        let mut warm = self.warm();
        let budget = warm.budget;
        let freed = std::mem::take(&mut *warm).used;
        warm.budget = budget;
        freed
    }

    fn initialize(&self, quota: u64) -> io::Result<()> {
        let mut lock = self.lock()?;
        self.clean_temps()?;
        self.evict_to(quota)?;
        write_quota(&mut lock, quota)
    }

    /// Loads the longest valid saved block-aligned prefix of `tokens`.
    ///
    /// Files are looked up directly by streaming SHA-256 prefix keys; no
    /// directory scan is performed for each block. Malformed files are misses.
    pub fn load(&self, tokens: &[u32]) -> Option<(usize, Vec<u8>)> {
        let mut lock = self.lock().ok()?;
        let quota = read_quota(&mut lock).ok()?;
        let available = quota.checked_sub(HEADER_LEN as u64)?;
        let max_blocks = usize::try_from(available / self.block_bytes as u64)
            .unwrap_or(usize::MAX)
            .min(tokens.len() / self.block_size);
        let keys = self.prefix_keys(tokens, max_blocks)?;
        let mut attempted = vec![false; max_blocks];
        for n in (1..=max_blocks).rev() {
            if !attempted[n - 1]
                && let Some(data) = self.chain(&keys[..n], &mut attempted, quota)
            {
                return Some((n * self.block_size, data));
            }
        }
        None
    }

    // A segment is keyed by the full prefix, including all ancestors.
    // Checked payload length determines its only possible predecessor.
    // Failed segments are never retried during the same locked lookup.
    fn chain(&self, keys: &[[u8; 32]], attempted: &mut [bool], quota: u64) -> Option<Vec<u8>> {
        let mut n = keys.len();
        let mut result = Vec::new();
        while n > 0 {
            if std::mem::replace(&mut attempted[n - 1], true) {
                return None;
            }
            let part = self.segment(&keys[n - 1], n * self.block_size, quota)?;
            let end = n.checked_mul(self.block_bytes)?;
            if part.len() == end && result.is_empty() {
                return Some(part);
            }
            if result.is_empty() {
                result.try_reserve_exact(end).ok()?;
                result.resize(end, 0);
            }
            let start = end.checked_sub(part.len())?;
            result[start..end].copy_from_slice(&part);
            n = start / self.block_bytes;
        }
        Some(result)
    }

    fn segment(&self, key: &[u8; 32], count: usize, quota: u64) -> Option<Vec<u8>> {
        if let Some(data) = self.warm().get(key) {
            return Some(data);
        }
        let data = self.read_snapshot(key, count, quota)?;
        self.warm().remember(*key, &data);
        Some(data)
    }

    /// Saves one complete snapshot. Tokens and payload must represent exactly
    /// the same nonempty, block-aligned prefix.
    pub fn save(&self, tokens: &[u32], payload: &[u8]) -> io::Result<()> {
        self.append(tokens, 0, payload)
    }

    /// Store the newly computed blocks after an existing aligned prefix.
    /// A missing or evicted ancestor invalidates only the dependent suffix.
    pub fn append(&self, tokens: &[u32], start: usize, payload: &[u8]) -> io::Result<()> {
        if start >= tokens.len() || !start.is_multiple_of(self.block_size) {
            return Err(invalid_input("invalid incremental prefix boundary"));
        }
        let total = self.snapshot_size(&tokens[start..], payload.len())?;
        let key = self.prefix_key(tokens);
        let mut lock = self.lock()?;
        let quota = read_quota(&mut lock)?;
        if total > quota {
            return Err(invalid_input("snapshot exceeds the shared quota"));
        }
        self.clean_temps()?;
        self.evict_to(quota - total)?;
        self.persist_snapshot(&key, tokens.len(), payload)?;
        self.warm().remember(key, payload);
        Ok(())
    }

    fn snapshot_size(&self, tokens: &[u32], payload_len: usize) -> io::Result<u64> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.block_size) {
            return Err(invalid_input(
                "tokens must contain complete nonempty blocks",
            ));
        }
        let expected = (tokens.len() / self.block_size)
            .checked_mul(self.block_bytes)
            .ok_or_else(|| invalid_input("payload size overflow"))?;
        if payload_len != expected {
            return Err(invalid_input("payload does not match token blocks"));
        }
        let payload_len =
            u64::try_from(payload_len).map_err(|_| invalid_input("payload too large"))?;
        (HEADER_LEN as u64)
            .checked_add(payload_len)
            .ok_or_else(|| invalid_input("snapshot size overflow"))
    }

    fn persist_snapshot(&self, key: &[u8; 32], count: usize, payload: &[u8]) -> io::Result<()> {
        let (temp_path, mut file) = self.temp_file()?;
        let result = (|| {
            let header = self.header(key, count, payload.len());
            let mut checksum = Sha256::new();
            checksum.update(header);
            checksum.update(payload);
            file.write_all(&header)?;
            file.write_all(&checksum.finalize())?;
            file.write_all(payload)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp_path, self.snapshot_path(key))?;
            sync_directory(&self.dir)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp_path);
        }
        result
    }

    fn prefix_key(&self, tokens: &[u32]) -> [u8; 32] {
        let mut hasher = self.prefix_hasher();
        for token in tokens {
            hasher.update(token.to_le_bytes());
        }
        hasher.finalize().into()
    }

    fn prefix_keys(&self, tokens: &[u32], max_blocks: usize) -> Option<Vec<[u8; 32]>> {
        let mut keys = Vec::new();
        keys.try_reserve_exact(max_blocks).ok()?;
        let mut hasher = self.prefix_hasher();
        for chunk in tokens.chunks_exact(self.block_size).take(max_blocks) {
            for token in chunk {
                hasher.update(token.to_le_bytes());
            }
            keys.push(hasher.clone().finalize().into());
        }
        Some(keys)
    }

    fn prefix_hasher(&self) -> Sha256 {
        let mut hasher = Sha256::new();
        hasher.update(b"oktin-ssd-prefix-v1\0");
        hasher.update(self.namespace);
        hasher.update((self.block_size as u64).to_le_bytes());
        hasher.update((self.block_bytes as u64).to_le_bytes());
        hasher
    }

    fn header(&self, key: &[u8; 32], count: usize, payload_len: usize) -> [u8; HEADER_PREFIX_LEN] {
        let mut header = [0; HEADER_PREFIX_LEN];
        header[0..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[12..44].copy_from_slice(&self.namespace);
        header[44..76].copy_from_slice(key);
        header[76..84].copy_from_slice(&(self.block_size as u64).to_le_bytes());
        header[84..92].copy_from_slice(&(self.block_bytes as u64).to_le_bytes());
        header[92..100].copy_from_slice(&(count as u64).to_le_bytes());
        header[100..108].copy_from_slice(&(payload_len as u64).to_le_bytes());
        header
    }

    fn read_snapshot(&self, key: &[u8; 32], count: usize, quota: u64) -> Option<Vec<u8>> {
        let total = fs::symlink_metadata(self.snapshot_path(key)).ok()?.len();
        let payload_len = usize::try_from(total.checked_sub(HEADER_LEN as u64)?).ok()?;
        if total > quota
            || payload_len == 0
            || !payload_len.is_multiple_of(self.block_bytes)
            || payload_len / self.block_bytes > count / self.block_size
        {
            return None;
        }
        let mut file = self.open_snapshot(key, total)?;
        self.read_payload(&mut file, key, count, payload_len)
    }

    fn open_snapshot(&self, key: &[u8; 32], total: u64) -> Option<File> {
        let path = self.snapshot_path(key);
        let metadata = fs::symlink_metadata(&path).ok()?;
        if !metadata.file_type().is_file() || metadata.len() != total {
            return None;
        }
        let mut options = OpenOptions::new();
        options.read(true);
        // SetFileTime requires a handle with FILE_WRITE_ATTRIBUTES on Windows.
        #[cfg(windows)]
        options.write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW);
        }
        options.open(path).ok()
    }

    fn read_payload(
        &self,
        file: &mut File,
        key: &[u8; 32],
        count: usize,
        payload_len: usize,
    ) -> Option<Vec<u8>> {
        let mut header = [0; HEADER_LEN];
        file.read_exact(&mut header).ok()?;
        if header[..HEADER_PREFIX_LEN] != self.header(key, count, payload_len) {
            return None;
        }
        let mut payload = Vec::new();
        payload.try_reserve_exact(payload_len).ok()?;
        payload.resize(payload_len, 0);
        file.read_exact(&mut payload).ok()?;
        let mut checksum = Sha256::new();
        checksum.update(&header[..HEADER_PREFIX_LEN]);
        checksum.update(&payload);
        if checksum.finalize().as_slice() != &header[HEADER_PREFIX_LEN..] {
            return None;
        }
        // Timestamp updates can fail on read-only filesystems or restrictive ACLs.
        // Cache correctness never depends on the quality of the eviction order.
        let _ = file.set_modified(SystemTime::now());
        Some(payload)
    }

    fn snapshot_path(&self, key: &[u8; 32]) -> PathBuf {
        let mut name = String::with_capacity(67);
        for byte in key {
            use std::fmt::Write as _;
            let _ = write!(name, "{byte:02x}");
        }
        name.push_str(".kv");
        self.dir.join(name)
    }

    fn lock(&self) -> io::Result<File> {
        let file = private_file(&self.dir.join(LOCK_FILE), false)?;
        file.lock()?;
        Ok(file)
    }

    fn temp_file(&self) -> io::Result<(PathBuf, File)> {
        loop {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = self
                .dir
                .join(format!("temp-{}-{id}.kv.tmp", std::process::id()));
            match private_file(&path, true) {
                Ok(file) => return Ok((path, file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn clean_temps(&self) -> io::Result<()> {
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("temp-") && name.ends_with(".kv.tmp") {
                match fs::remove_file(entry.path()) {
                    Ok(()) => (),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    fn evict_to(&self, target: u64) -> io::Result<()> {
        let (mut entries, mut total) = self.snapshot_entries()?;
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, path, size) in entries {
            if total <= target {
                break;
            }
            fs::remove_file(path)?;
            total = total.saturating_sub(size);
        }
        Ok(())
    }

    fn snapshot_entries(&self) -> io::Result<(Vec<SnapshotEntry>, u64)> {
        let mut entries = Vec::new();
        let mut total = 0u64;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if !entry.file_name().to_string_lossy().ends_with(".kv") {
                continue;
            }
            let metadata = fs::symlink_metadata(entry.path())?;
            if !metadata.file_type().is_file() {
                continue;
            }
            total = total.saturating_add(metadata.len());
            entries.push((
                metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                entry.path(),
                metadata.len(),
            ));
        }
        Ok((entries, total))
    }
}

fn validate_options(
    namespace: &[u8],
    block_size: usize,
    block_bytes: usize,
    quota: u64,
) -> io::Result<()> {
    if namespace.is_empty() || block_size == 0 || block_bytes == 0 || quota == 0 {
        return Err(invalid_input(
            "empty namespace or zero cache dimension/quota",
        ));
    }
    let _ = u64::try_from(block_size).map_err(|_| invalid_input("block size too large"))?;
    let _ = u64::try_from(block_bytes).map_err(|_| invalid_input("block bytes too large"))?;
    Ok(())
}

fn invalid_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn private_dir(path: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_dir() {
        return Err(invalid_input(
            "cache path must be a directory, not a symlink",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache directory must be private",
            ));
        }
    }
    Ok(())
}

fn private_file(path: &Path, create_new: bool) -> io::Result<File> {
    reject_nonfile(path)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    if create_new {
        options.create_new(true);
    } else {
        options.create(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(path)?;
    validate_private_file(&file)?;
    Ok(file)
}

fn reject_nonfile(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.file_type().is_file() => {
            Err(invalid_input("cache file must be a regular file"))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn validate_private_file(file: &File) -> io::Result<()> {
    let metadata = file.metadata()?;
    if !metadata.file_type().is_file() {
        return Err(invalid_input("cache file must be a regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache file must be private",
            ));
        }
    }
    Ok(())
}

fn write_quota(file: &mut File, quota: u64) -> io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    file.set_len(0)?;
    file.write_all(MAGIC)?;
    file.write_all(&quota.to_le_bytes())?;
    file.sync_all()
}

fn read_quota(file: &mut File) -> io::Result<u64> {
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = [0; 16];
    file.read_exact(&mut bytes)?;
    if &bytes[..8] != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid cache quota record",
        ));
    }
    let quota = u64::from_le_bytes(bytes[8..].try_into().expect("fixed quota slice"));
    if quota == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid cache quota",
        ));
    }
    Ok(quota)
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> io::Result<()> {
    Ok(())
}
