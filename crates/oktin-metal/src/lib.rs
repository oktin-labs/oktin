//! Optional Apple Silicon Metal GPU backend (Unified Memory) for Oktin.
//!
//! Compile on macOS with `--features metal`. Zero extra crates are added to `Cargo.lock`;
//! the Objective-C bridge compiles directly against `-framework Metal -framework Foundation`.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalError {
    NotCompiledWithMetal,
    UnsupportedPlatform,
    NoDeviceFound,
    KernelError(i32),
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithMetal => {
                write!(
                    f,
                    "Oktin was built without '--features metal'. Rebuild on macOS with: cargo build --release -p oktin-daemon --features metal"
                )
            }
            Self::UnsupportedPlatform => {
                write!(f, "Apple Metal backend is only available on macOS")
            }
            Self::NoDeviceFound => write!(f, "no Apple Metal GPU device detected"),
            Self::KernelError(rc) => write!(f, "Metal runtime/kernel error code {rc}"),
        }
    }
}

impl std::error::Error for MetalError {}

pub fn is_compiled() -> bool {
    cfg!(all(feature = "metal", target_os = "macos"))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod ffi {
    use std::ffi::c_char;
    extern "C" {
        pub fn oktin_metal_init(msl_source: *const c_char) -> i32;
        pub fn oktin_metal_available() -> i32;
        pub fn oktin_metal_recommended_working_set_bytes() -> u64;
        pub fn oktin_metal_q4_g64_gemv(
            weight_q4: *const u8,
            scales: *const f32,
            x: *const f32,
            out_y: *mut f32,
            out_dim: u32,
            in_dim: u32,
        ) -> i32;
        pub fn oktin_metal_rmsnorm_f32(
            x: *const f32,
            w: *const f32,
            out_y: *mut f32,
            hidden: u32,
            eps: f32,
        ) -> i32;
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub const MSL_SOURCE: &str = concat!(include_str!("../../../backends/metal/q4_gemv.metal"), "\0");

pub fn init() -> Result<(), MetalError> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let rc = unsafe { ffi::oktin_metal_init(MSL_SOURCE.as_ptr() as *const std::ffi::c_char) };
        if rc != 0 {
            return Err(MetalError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        Err(if cfg!(target_os = "macos") {
            MetalError::NotCompiledWithMetal
        } else {
            MetalError::UnsupportedPlatform
        })
    }
}

pub fn available() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        unsafe { ffi::oktin_metal_available() != 0 }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        false
    }
}

pub fn recommended_working_set_bytes() -> u64 {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        unsafe { ffi::oktin_metal_recommended_working_set_bytes() }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        0
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn q4_g64_gemv(
    packed: &[u8],
    scales: &[f32],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, MetalError> {
    init()?;
    let mut out = vec![0.0f32; out_dim];
    let rc = unsafe {
        ffi::oktin_metal_q4_g64_gemv(
            packed.as_ptr(),
            scales.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            out_dim as u32,
            in_dim as u32,
        )
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, MetalError> {
    init()?;
    let n = x.len().min(w.len());
    let mut out = vec![0.0f32; n];
    let rc = unsafe {
        ffi::oktin_metal_rmsnorm_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), n as u32, eps)
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out)
}

/// Resident Q4_G64 weight wrapper for Apple Silicon Unified Memory decode.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalResidentWeight {
    packed: Vec<u8>,
    scales: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalResidentWeight {
    pub fn upload(packed: Vec<u8>, scales: Vec<f32>, out_dim: usize, in_dim: usize) -> Self {
        Self {
            packed,
            scales,
            out_dim,
            in_dim,
        }
    }

    pub fn gemv(&self, x: &[f32]) -> Result<Vec<f32>, MetalError> {
        q4_g64_gemv(&self.packed, &self.scales, x, self.out_dim, self.in_dim)
    }
}

/// Returns honest compile/runtime status for `--device metal` diagnostics.
pub fn backend_status_report() -> String {
    if !cfg!(target_os = "macos") {
        return "Metal: unavailable on this OS (macOS Apple Silicon only)".to_string();
    }
    if !is_compiled() {
        return "Metal: not compiled (rebuild with --features metal on macOS)".to_string();
    }
    if available() {
        format!(
            "Metal: compiled and available ({} MiB recommended working set)",
            recommended_working_set_bytes() / (1024 * 1024)
        )
    } else {
        "Metal: compiled, no Metal GPU device detected".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_feature_gate_honest_reporting() {
        if !is_compiled() {
            assert!(!available());
            assert!(init().is_err());
        }
    }
}
