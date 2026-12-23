//! Optional AMD ROCm / HIP GPU backend for Oktin (CDNA MI300X & RDNA).
//!
//! Compile with `--features rocm` on a ROCm-equipped host. When compiled without `rocm`,
//! methods return [`RocmError::NotCompiledWithRocm`] with zero external dependencies.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RocmError {
    NotCompiledWithRocm,
    NoDeviceFound,
    KernelError(i32),
    LoadError(String),
}

impl fmt::Display for RocmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithRocm => {
                write!(
                    f,
                    "Oktin was built without '--features rocm'. Rebuild on a ROCm host with: cargo build --release -p oktin-daemon --features rocm"
                )
            }
            Self::NoDeviceFound => write!(f, "no AMD ROCm/HIP GPU device detected"),
            Self::KernelError(rc) => write!(f, "HIP runtime/kernel error code {rc}"),
            Self::LoadError(msg) => write!(f, "ROCm load error: {msg}"),
        }
    }
}

impl std::error::Error for RocmError {}

pub fn is_compiled() -> bool {
    cfg!(feature = "rocm")
}

#[cfg(feature = "rocm")]
mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub fn oktin_hip_device_count() -> i32;
        pub fn oktin_hip_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        pub fn oktin_hip_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn oktin_hip_free(dev_ptr: *mut c_void) -> i32;
        pub fn oktin_hip_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn oktin_hip_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn oktin_hip_synchronize() -> i32;
        pub fn oktin_hip_q4_g64_gemv(
            d_weight_q4: *const u8,
            d_scales: *const f32,
            d_x: *const f32,
            d_out_y: *mut f32,
            out_dim: i32,
            in_dim: i32,
        ) -> i32;
        pub fn oktin_hip_rmsnorm(
            d_x: *const f32,
            d_w: *const f32,
            d_out_y: *mut f32,
            hidden: i32,
            eps: f32,
        ) -> i32;
    }
}

pub fn device_count() -> usize {
    #[cfg(feature = "rocm")]
    {
        // SAFETY: side-effect-free HIP runtime query.
        unsafe { ffi::oktin_hip_device_count().max(0) as usize }
    }
    #[cfg(not(feature = "rocm"))]
    {
        0
    }
}

pub fn mem_info() -> Result<(usize, usize), RocmError> {
    #[cfg(feature = "rocm")]
    {
        let mut free = 0usize;
        let mut total = 0usize;
        let rc = unsafe { ffi::oktin_hip_mem_info(&mut free, &mut total) };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        Ok((free, total))
    }
    #[cfg(not(feature = "rocm"))]
    {
        Err(RocmError::NotCompiledWithRocm)
    }
}

/// RAII device buffer allocated via `hipMalloc` and freed via `hipFree` on drop.
#[cfg(feature = "rocm")]
pub struct HipBuf {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
}

#[cfg(feature = "rocm")]
unsafe impl Send for HipBuf {}
#[cfg(feature = "rocm")]
unsafe impl Sync for HipBuf {}

#[cfg(feature = "rocm")]
impl HipBuf {
    pub fn alloc(bytes: usize) -> Result<Self, RocmError> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { ffi::oktin_hip_malloc(&mut ptr, bytes.max(4)) };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        Ok(Self { ptr, bytes })
    }

    pub fn upload_bytes(data: &[u8]) -> Result<Self, RocmError> {
        let buf = Self::alloc(data.len())?;
        let rc = unsafe {
            ffi::oktin_hip_memcpy_h2d(
                buf.ptr,
                data.as_ptr() as *const std::ffi::c_void,
                data.len(),
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        Ok(buf)
    }

    pub fn download_f32(&self, out: &mut [f32]) -> Result<(), RocmError> {
        let rc = unsafe {
            ffi::oktin_hip_memcpy_d2h(
                out.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr,
                std::mem::size_of_val(out),
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        Ok(())
    }

    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(feature = "rocm")]
impl Drop for HipBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::oktin_hip_free(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "rocm")]
pub fn q4_g64_gemv(
    packed: &[u8],
    scales: &[f32],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, RocmError> {
    let d_w = HipBuf::upload_bytes(packed)?;
    let d_s = HipBuf::upload_bytes(unsafe {
        std::slice::from_raw_parts(scales.as_ptr() as *const u8, std::mem::size_of_val(scales))
    })?;
    let d_x = HipBuf::upload_bytes(unsafe {
        std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
    })?;
    let d_y = HipBuf::alloc(out_dim * 4)?;
    let rc = unsafe {
        ffi::oktin_hip_q4_g64_gemv(
            d_w.as_ptr() as *const u8,
            d_s.as_ptr() as *const f32,
            d_x.as_ptr() as *const f32,
            d_y.as_ptr() as *mut f32,
            out_dim as i32,
            in_dim as i32,
        )
    };
    if rc != 0 {
        return Err(RocmError::KernelError(rc));
    }
    let sync = unsafe { ffi::oktin_hip_synchronize() };
    if sync != 0 {
        return Err(RocmError::KernelError(sync));
    }
    let mut out = vec![0.0f32; out_dim];
    d_y.download_f32(&mut out)?;
    Ok(out)
}

#[cfg(feature = "rocm")]
pub fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, RocmError> {
    let n = x.len().min(w.len());
    let d_x = HipBuf::upload_bytes(unsafe {
        std::slice::from_raw_parts(x.as_ptr() as *const u8, n * 4)
    })?;
    let d_w = HipBuf::upload_bytes(unsafe {
        std::slice::from_raw_parts(w.as_ptr() as *const u8, n * 4)
    })?;
    let d_y = HipBuf::alloc(n * 4)?;
    let rc = unsafe {
        ffi::oktin_hip_rmsnorm(
            d_x.as_ptr() as *const f32,
            d_w.as_ptr() as *const f32,
            d_y.as_ptr() as *mut f32,
            n as i32,
            eps,
        )
    };
    if rc != 0 {
        return Err(RocmError::KernelError(rc));
    }
    let sync = unsafe { ffi::oktin_hip_synchronize() };
    if sync != 0 {
        return Err(RocmError::KernelError(sync));
    }
    let mut out = vec![0.0f32; n];
    d_y.download_f32(&mut out)?;
    Ok(out)
}

/// Persistent Q4_G64 weight matrix kept resident across decode steps in HIP VRAM.
#[cfg(feature = "rocm")]
pub struct RocmResidentWeight {
    pub d_packed: HipBuf,
    pub d_scales: HipBuf,
    pub out_dim: usize,
    pub in_dim: usize,
}

#[cfg(feature = "rocm")]
impl RocmResidentWeight {
    pub fn upload(
        packed: &[u8],
        scales: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, RocmError> {
        let d_packed = HipBuf::upload_bytes(packed)?;
        let d_scales = HipBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(scales.as_ptr() as *const u8, std::mem::size_of_val(scales))
        })?;
        Ok(Self {
            d_packed,
            d_scales,
            out_dim,
            in_dim,
        })
    }

    pub fn gemv(&self, x: &[f32]) -> Result<Vec<f32>, RocmError> {
        let d_x = HipBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
        })?;
        let d_y = HipBuf::alloc(self.out_dim * 4)?;
        let rc = unsafe {
            ffi::oktin_hip_q4_g64_gemv(
                self.d_packed.as_ptr() as *const u8,
                self.d_scales.as_ptr() as *const f32,
                d_x.as_ptr() as *const f32,
                d_y.as_ptr() as *mut f32,
                self.out_dim as i32,
                self.in_dim as i32,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        let sync = unsafe { ffi::oktin_hip_synchronize() };
        if sync != 0 {
            return Err(RocmError::KernelError(sync));
        }
        let mut out = vec![0.0f32; self.out_dim];
        d_y.download_f32(&mut out)?;
        Ok(out)
    }
}

/// Returns honest compile/runtime status for `--device rocm` diagnostics.
pub fn backend_status_report() -> String {
    if !is_compiled() {
        return "ROCm/HIP: not compiled (rebuild with --features rocm on an AMD host)".to_string();
    }
    let count = device_count();
    if count == 0 {
        "ROCm/HIP: compiled, no AMD GPU detected".to_string()
    } else {
        format!("ROCm/HIP: compiled, {count} AMD GPU device(s) detected")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rocm_feature_gate_honest_reporting() {
        if !is_compiled() {
            assert_eq!(device_count(), 0);
            assert_eq!(mem_info().unwrap_err(), RocmError::NotCompiledWithRocm);
        }
    }
}
