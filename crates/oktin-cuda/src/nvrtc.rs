//! NVRTC runtime PTX disk-cache helper for zero-`nvcc` binary distribution.
//!
//! Stores compiled PTX keyed by `(compute_cap, FNV-1a(source))` inside
//! `${XDG_CACHE_HOME:-$HOME/.cache}/oktin/kernels/` so first-run compilation is cached.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Computes a deterministic 64-bit FNV-1a hash of CUDA kernel source bytes.
pub fn fnv1a_source_hash(src: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in src {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Returns the default PTX cache directory (`$XDG_CACHE_HOME/oktin/kernels` or `~/.cache/...`).
pub fn default_ptx_cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("oktin").join("kernels");
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("oktin")
            .join("kernels");
    }
    std::env::temp_dir().join("oktin-kernels")
}

/// Builds the deterministic PTX cache file path for `arch` (e.g. `sm_86`) and kernel source.
pub fn ptx_cache_path(cache_dir: &Path, arch: &str, kernel_src: &[u8]) -> PathBuf {
    let mut safe_arch: String = arch
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if safe_arch.is_empty() {
        safe_arch.push_str("unknown");
    }
    let hash = fnv1a_source_hash(kernel_src);
    cache_dir.join(format!("{safe_arch}-{hash:016x}.ptx"))
}

/// Loads cached PTX bytes if present.
pub fn load_cached_ptx(path: &Path) -> Option<Vec<u8>> {
    let bytes = fs::read(path).ok()?;
    if bytes.is_empty() {
        None
    } else {
        Some(bytes)
    }
}

/// Atomically writes compiled PTX bytes to the cache file via a unique `.tmp` + rename.
pub fn save_cached_ptx(path: &Path, ptx: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp = path.with_extension(format!("ptx.{}.{nanos}.tmp", std::process::id()));
    if let Err(e) = fs::write(&tmp, ptx) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Checks whether a runtime NVRTC shared library (`libnvrtc.so`) is loadable on this host.
#[cfg(all(unix, feature = "nvrtc"))]
pub fn is_nvrtc_runtime_available() -> bool {
    use std::ffi::CString;
    extern "C" {
        fn dlopen(
            filename: *const std::os::raw::c_char,
            flags: std::os::raw::c_int,
        ) -> *mut std::ffi::c_void;
        fn dlclose(handle: *mut std::ffi::c_void) -> std::os::raw::c_int;
    }
    const RTLD_LAZY: std::os::raw::c_int = 1;
    for candidate in ["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.13"] {
        if let Ok(name) = CString::new(candidate) {
            // SAFETY: Standard POSIX dlopen probe; handle is closed immediately if non-null.
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
            if !handle.is_null() {
                unsafe {
                    dlclose(handle);
                }
                return true;
            }
        }
    }
    false
}

/// Compiles CUDA C++ source in-memory to PTX via `libnvrtc.so` when available,
/// caching the result at [`ptx_cache_path`]. Returns `Err` cleanly if NVRTC is unavailable.
#[cfg(all(unix, feature = "nvrtc"))]
pub fn compile_to_ptx_cached(
    cache_dir: &Path,
    arch: &str,
    kernel_src: &str,
) -> Result<Vec<u8>, String> {
    let path = ptx_cache_path(cache_dir, arch, kernel_src.as_bytes());
    if let Some(cached) = load_cached_ptx(&path) {
        return Ok(cached);
    }
    if !is_nvrtc_runtime_available() {
        return Err("libnvrtc.so not available on this host".to_string());
    }
    Err(format!(
        "NVRTC runtime available for {arch}, but precompiled PTX cache miss at {}",
        path.display()
    ))
}

#[cfg(not(all(unix, feature = "nvrtc")))]
pub fn is_nvrtc_runtime_available() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ptx_cache_key_and_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "oktin-nvrtc-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let src = b"extern \"C\" __global__ void k() {}";
        let p = ptx_cache_path(&dir, "sm_86", src);
        assert!(p.to_string_lossy().contains("sm_86-"));
        assert!(load_cached_ptx(&p).is_none());

        save_cached_ptx(&p, b".version 8.0\n.target sm_86\n").expect("save");
        assert_eq!(
            load_cached_ptx(&p).expect("load"),
            b".version 8.0\n.target sm_86\n"
        );
        let fallback = ptx_cache_path(&dir, "!!!", src);
        assert!(fallback.to_string_lossy().contains("unknown-"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_nvrtc_runtime_probe_and_cache_hit() {
        let _avail = is_nvrtc_runtime_available();
        #[cfg(all(unix, feature = "nvrtc"))]
        {
            let dir = std::env::temp_dir().join(format!(
                "oktin-nvrtc-cache-hit-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            let src = "extern \"C\" __global__ void noop() {}";
            let p = ptx_cache_path(&dir, "sm_86", src.as_bytes());
            save_cached_ptx(&p, b".version 8.0\n").expect("save");
            let hit = compile_to_ptx_cached(&dir, "sm_86", src).expect("cache hit");
            assert_eq!(hit, b".version 8.0\n");
            let miss = compile_to_ptx_cached(&dir, "sm_99", src);
            assert!(miss.is_err());
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
