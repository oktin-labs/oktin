use oktin_kv::ssd::SsdCache;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("oktin-ssd-{}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn cache_files(&self) -> Vec<PathBuf> {
        fs::read_dir(self.0.join("oktin-ssd-v1"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "kv"))
            .collect()
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn open(dir: &TestDir, namespace: &[u8], quota: u64) -> SsdCache {
    SsdCache::open(dir.path(), namespace, 2, 256, quota).unwrap()
}

#[test]
fn survives_reopen_and_finds_longest_exact_aligned_prefix() {
    let dir = TestDir::new();
    let tokens = [1, 2, 3, 4, 5, 6];
    let short = vec![10; 256];
    let long = vec![20; 512];
    {
        let cache = open(&dir, b"model/profile/scope", 10_000);
        cache.save(&tokens[..2], &short).unwrap();
        cache.save(&tokens[..4], &long).unwrap();
    }
    let cache = open(&dir, b"model/profile/scope", 10_000);
    assert_eq!(cache.load(&tokens), Some((4, long)));
    assert_eq!(cache.load(&[1, 2, 3, 9]), Some((2, short)));
    assert_eq!(cache.load(&[1]), None);
    assert_eq!(cache.load(&[9, 2, 3, 4]), None);
    assert_eq!(open(&dir, b"another scope", 10_000).load(&tokens), None);
    assert_eq!(
        SsdCache::open(dir.path(), b"model/profile/scope", 1, 256, 10_000)
            .unwrap()
            .load(&tokens),
        None
    );
}

#[test]
fn rejects_invalid_parameters_and_mismatched_snapshots() {
    let dir = TestDir::new();
    assert!(SsdCache::open(dir.path(), b"", 2, 256, 10_000).is_err());
    assert!(SsdCache::open(dir.path(), b"scope", 0, 256, 10_000).is_err());
    assert!(SsdCache::open(dir.path(), b"scope", 2, 0, 10_000).is_err());
    assert!(SsdCache::open(dir.path(), b"scope", 2, 256, 0).is_err());
    let cache = open(&dir, b"../scope/../../outside", 10_000);
    assert!(cache.save(&[], &[]).is_err());
    assert!(cache.save(&[1], &[0; 256]).is_err());
    assert!(cache.save(&[1, 2], &[0; 255]).is_err());
    cache.save(&[1, 2], &[7; 256]).unwrap();
    assert_eq!(cache.load(&[1, 2]), Some((2, vec![7; 256])));
    assert_eq!(dir.cache_files().len(), 1);
}

#[test]
fn corrupt_or_truncated_entries_are_misses_with_shorter_prefix_fallback() {
    let dir = TestDir::new();
    let cache = open(&dir, b"scope", 10_000);
    cache.save(&[1, 2], &[3; 256]).unwrap();
    cache.save(&[1, 2, 3, 4], &[4; 512]).unwrap();
    let long_path = dir
        .cache_files()
        .into_iter()
        .max_by_key(|p| fs::metadata(p).unwrap().len())
        .unwrap();
    let mut bytes = fs::read(&long_path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x80;
    fs::write(&long_path, &bytes).unwrap();
    assert_eq!(cache.load(&[1, 2, 3, 4]), Some((2, vec![3; 256])));
    bytes.truncate(20);
    fs::write(&long_path, &bytes).unwrap();
    assert_eq!(cache.load(&[1, 2, 3, 4]), Some((2, vec![3; 256])));
}

#[test]
fn quota_applies_across_namespaces_and_reopen_can_shrink_it() {
    let dir = TestDir::new();
    let first = open(&dir, b"first", 10_000);
    let second = open(&dir, b"second", 10_000);
    first.save(&[1, 2], &[1; 256]).unwrap();
    second.save(&[3, 4], &[2; 256]).unwrap();
    let entry_size = fs::metadata(&dir.cache_files()[0]).unwrap().len();
    let third = open(&dir, b"third", entry_size);
    third.save(&[5, 6], &[3; 256]).unwrap();
    assert_eq!(third.load(&[5, 6]), Some((2, vec![3; 256])));
    assert_eq!(first.load(&[1, 2]), None);
    assert_eq!(second.load(&[3, 4]), None);
    assert!(
        dir.cache_files()
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum::<u64>()
            <= entry_size
    );
}

#[test]
fn parallel_writers_obey_the_shared_quota() {
    let dir = TestDir::new();
    let a = open(&dir, b"a", 430);
    let b = open(&dir, b"b", 430);
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..10 {
                a.save(&[1, 2], &[1; 256]).unwrap();
            }
        });
        s.spawn(|| {
            for _ in 0..10 {
                b.save(&[3, 4], &[2; 256]).unwrap();
            }
        });
    });
    assert!(
        dir.cache_files()
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum::<u64>()
            <= 430
    );
}

#[test]
#[ignore = "started by the cross-process quota test"]
fn subprocess_writer() {
    let path = PathBuf::from(std::env::var_os("OKTIN_SSD_TEST_DIR").unwrap());
    let id = std::env::var("OKTIN_SSD_TEST_WRITER").unwrap();
    let cache = SsdCache::open(&path, id.as_bytes(), 2, 256, 430).unwrap();
    for _ in 0..15 {
        cache.save(&[1, 2], &[id.as_bytes()[0]; 256]).unwrap();
    }
}

#[test]
fn separate_processes_share_the_quota_lock() {
    let dir = TestDir::new();
    let executable = std::env::current_exe().unwrap();
    let mut children = Vec::new();
    for id in ["a", "b"] {
        children.push(
            std::process::Command::new(&executable)
                .args(["--ignored", "--exact", "subprocess_writer"])
                .env("OKTIN_SSD_TEST_DIR", dir.path())
                .env("OKTIN_SSD_TEST_WRITER", id)
                .spawn()
                .unwrap(),
        );
    }
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    assert!(
        dir.cache_files()
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum::<u64>()
            <= 430
    );
    assert_eq!(dir.cache_files().len(), 1);
}

#[test]
fn successful_reads_refresh_eviction_order() {
    let dir = TestDir::new();
    let a = open(&dir, b"a", 10_000);
    let b = open(&dir, b"b", 10_000);
    a.save(&[1, 2], &[1; 256]).unwrap();
    let a_path = dir.cache_files().pop().unwrap();
    b.save(&[3, 4], &[2; 256]).unwrap();
    let b_path = dir
        .cache_files()
        .into_iter()
        .find(|p| p != &a_path)
        .unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&a_path)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(5))
        .unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&b_path)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(10))
        .unwrap();
    assert_eq!(a.load(&[1, 2]), Some((2, vec![1; 256])));
    let size = fs::metadata(&a_path).unwrap().len();
    let c = open(&dir, b"c", 2 * size);
    c.save(&[5, 6], &[3; 256]).unwrap();
    assert!(a.load(&[1, 2]).is_some());
    assert_eq!(b.load(&[3, 4]), None);
    assert!(c.load(&[5, 6]).is_some());
}

#[test]
fn snapshots_hide_tokens_and_namespace_and_clean_abandoned_temps() {
    let dir = TestDir::new();
    let tokens = [0x1234_5678, 0x9abc_def0];
    {
        let cache = open(&dir, b"private-namespace-marker", 10_000);
        cache.save(&tokens, &[0; 256]).unwrap();
    }
    let bytes = fs::read(&dir.cache_files()[0]).unwrap();
    let raw: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    assert!(!bytes.windows(raw.len()).any(|window| window == raw));
    assert!(
        !bytes
            .windows(b"private-namespace-marker".len())
            .any(|window| window == b"private-namespace-marker")
    );
    let abandoned = dir.path().join("oktin-ssd-v1/temp-abandoned.kv.tmp");
    fs::write(&abandoned, [3; 256]).unwrap();
    let cache = open(&dir, b"private-namespace-marker", 10_000);
    assert!(!abandoned.exists());
    assert_eq!(cache.load(&tokens), Some((2, vec![0; 256])));
}

#[test]
fn previous_handles_follow_the_latest_shared_quota() {
    let dir = TestDir::new();
    let old = open(&dir, b"old", 10_000);
    old.save(&[1, 2], &[1; 256]).unwrap();
    let size = fs::metadata(&dir.cache_files()[0]).unwrap().len();
    let recent = open(&dir, b"recent", size);
    recent.save(&[3, 4], &[2; 256]).unwrap();
    old.save(&[5, 6], &[3; 256]).unwrap();
    assert_eq!(old.load(&[5, 6]), Some((2, vec![3; 256])));
    assert_eq!(recent.load(&[3, 4]), None);
    assert!(
        dir.cache_files()
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum::<u64>()
            <= size
    );
    assert!(old.save(&[1, 2, 3, 4], &[0; 512]).is_err());
}

#[cfg(unix)]
#[test]
fn files_are_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TestDir::new();
    let cache = open(&dir, b"scope", 10_000);
    cache.save(&[1, 2], &[9; 256]).unwrap();
    assert_eq!(
        fs::metadata(dir.path().join("oktin-ssd-v1"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    for path in dir.cache_files() {
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}

#[cfg(unix)]
#[test]
fn symlinks_cannot_redirect_the_store_or_lock_file() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = TestDir::new();
    let outside = TestDir::new();
    let store = dir.path().join("oktin-ssd-v1");
    fs::set_permissions(outside.path(), fs::Permissions::from_mode(0o700)).unwrap();
    symlink(outside.path(), &store).unwrap();
    assert!(SsdCache::open(dir.path(), b"scope", 2, 256, 10_000).is_err());
    fs::remove_file(&store).unwrap();
    fs::create_dir(&store).unwrap();
    fs::set_permissions(&store, fs::Permissions::from_mode(0o700)).unwrap();
    let target = outside.path().join("do-not-touch");
    fs::write(&target, b"unmodified").unwrap();
    symlink(&target, store.join(".lock")).unwrap();
    assert!(SsdCache::open(dir.path(), b"scope", 2, 256, 10_000).is_err());
    assert_eq!(fs::read(&target).unwrap(), b"unmodified");
}

#[test]
fn warm_hits_promote_evict_and_trim_without_losing_disk_entries() {
    let dir = TestDir::new();
    let mut store = open(&dir, b"private", 65536);
    store.set_ram_budget(512);
    for id in 1..=2 {
        store.save(&[id, id], &[id as u8; 256]).unwrap();
    }
    assert_eq!(store.ram_bytes(), 512);
    store.load(&[1, 1]).unwrap();
    store.save(&[3, 3], &[3; 256]).unwrap();
    assert_eq!(store.ram_bytes(), 512);
    assert_eq!(store.trim_ram(), 512);
    assert_eq!(store.ram_bytes(), 0);
    assert_eq!(store.load(&[2, 2]).unwrap().1, vec![2; 256]);
    assert_eq!(store.ram_bytes(), 256);
    for f in dir.cache_files() {
        fs::remove_file(f).unwrap();
    }
    assert_eq!(store.load(&[2, 2]).unwrap().1, vec![2; 256]);
    store.set_ram_budget(0);
    assert!(store.load(&[2, 2]).is_none());
}

#[test]
fn incremental_chain_keeps_one_copy_and_falls_back_on_missing_parent() {
    let dir = TestDir::new();
    let cache = open(&dir, b"series", 10000);
    cache.save(&[1, 2], &[1; 256]).unwrap();
    let first = dir.cache_files()[0].clone();
    cache.append(&[1, 2, 3, 4], 2, &[2; 256]).unwrap();
    let second = dir.cache_files().into_iter().find(|f| f != &first).unwrap();
    cache.append(&[1, 2, 3, 4, 5, 6], 4, &[3; 256]).unwrap();
    cache.append(&[1, 2, 3, 4, 7, 8], 4, &[4; 256]).unwrap();
    let files = dir.cache_files();
    assert_eq!(files.len(), 4);
    assert!(
        files
            .iter()
            .all(|p| fs::metadata(p).unwrap().len() == 256 + SsdCache::HEADER_BYTES)
    );
    let cache = open(&dir, b"series", 10000);
    let load = || cache.load(&[1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(load(), (6, [[1; 256], [2; 256], [3; 256]].concat()));
    assert_eq!(cache.load(&[1, 2, 3, 4, 7, 8]).unwrap().1[512], 4);
    assert!(cache.append(&[1, 2], 1, &[1; 256]).is_err());
    fs::remove_file(second).unwrap();
    assert_eq!(load(), (2, vec![1; 256]));
    fs::remove_file(first).unwrap();
    assert!(cache.load(&[1, 2, 3, 4, 5, 6]).is_none());
}
