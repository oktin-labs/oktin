//! Zero-NCCL Multi-GPU pipeline transfer primitive.
//!
//! Uses `cudaMemcpyPeerAsync` + event synchronization when peer-to-peer (P2P) access is available
//! between consecutive GPUs (`cudaDeviceCanAccessPeer == 1` and `OKTIN_DISABLE_P2P != "1"`),
//! falling back cleanly to a pre-allocated pinned host staging buffer on consumer motherboards
//! without P2P/NVLink.

#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

/// Inter-GPU hidden-state bridge between stage `src_dev` and stage `dst_dev`.
#[cfg(feature = "cuda")]
pub struct InterGpuBridge {
    pub src_dev: i32,
    pub dst_dev: i32,
    pub use_p2p: bool,
    event: *mut c_void,
    pinned_host: *mut c_void,
    pinned_bytes: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for InterGpuBridge {}
#[cfg(feature = "cuda")]
unsafe impl Sync for InterGpuBridge {}

#[cfg(feature = "cuda")]
impl InterGpuBridge {
    /// Probes P2P capability between `src_dev` and `dst_dev` and allocates either a CUDA event
    /// (P2P path) or a pinned host staging buffer (`max_transfer_bytes`) for fallback transfers.
    pub fn new(src_dev: i32, dst_dev: i32, max_transfer_bytes: usize) -> Result<Self, CudaError> {
        let disable_p2p = std::env::var("OKTIN_DISABLE_P2P").as_deref() == Ok("1");
        let mut can_access: i32 = 0;
        let use_p2p = if !disable_p2p && src_dev != dst_dev {
            let rc = unsafe { oktin_cuda_can_access_peer(src_dev, dst_dev, &mut can_access) };
            rc == 0 && can_access != 0
        } else {
            false
        };

        let mut event: *mut c_void = std::ptr::null_mut();
        let mut pinned_host: *mut c_void = std::ptr::null_mut();
        let mut pinned_bytes: usize = 0;

        if use_p2p {
            let mut prev: i32 = 0;
            let _ = unsafe { oktin_cuda_get_device(&mut prev) };
            let _ = unsafe { oktin_cuda_set_device(src_dev) };
            let _ = unsafe { oktin_cuda_enable_peer_access(dst_dev) };
            let rc = unsafe { oktin_cuda_event_create(&mut event) };
            let _ = unsafe { oktin_cuda_set_device(prev) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        } else {
            let bytes = max_transfer_bytes.max(4096);
            let rc = unsafe { oktin_cuda_malloc_host(&mut pinned_host, bytes) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            pinned_bytes = bytes;
        }

        Ok(Self {
            src_dev,
            dst_dev,
            use_p2p,
            event,
            pinned_host,
            pinned_bytes,
        })
    }

    /// Transfers `bytes` of hidden-state activations from `(src_ptr, src_dev, src_stream)`
    /// to `(dst_ptr, dst_dev, dst_stream)`.
    ///
    /// # Safety
    /// Both pointers must be valid device allocations on their respective devices with at least
    /// `bytes` capacity.
    pub unsafe fn transfer_hidden(
        &self,
        src_ptr: *const c_void,
        src_stream: *mut c_void,
        dst_ptr: *mut c_void,
        dst_stream: *mut c_void,
        bytes: usize,
    ) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        if self.use_p2p {
            let rc = unsafe { oktin_cuda_event_record(self.event, src_stream) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            let rc = unsafe { oktin_cuda_stream_wait_event(dst_stream, self.event) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            let rc = unsafe {
                oktin_cuda_memcpy_peer_async(
                    dst_ptr,
                    self.dst_dev,
                    src_ptr,
                    self.src_dev,
                    bytes,
                    dst_stream,
                )
            };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            Ok(())
        } else {
            if bytes > self.pinned_bytes {
                return Err(CudaError::KernelError(-2));
            }
            let mut prev: i32 = 0;
            let _ = unsafe { oktin_cuda_get_device(&mut prev) };
            let _ = unsafe { oktin_cuda_set_device(self.src_dev) };
            let rc = unsafe { oktin_cuda_memcpy_d2h(self.pinned_host, src_ptr, bytes) };
            if rc != 0 {
                let _ = unsafe { oktin_cuda_set_device(prev) };
                return Err(CudaError::KernelError(rc));
            }
            let _ = unsafe { oktin_cuda_set_device(self.dst_dev) };
            let rc = unsafe { oktin_cuda_memcpy_h2d(dst_ptr, self.pinned_host, bytes) };
            let _ = unsafe { oktin_cuda_set_device(prev) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            Ok(())
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for InterGpuBridge {
    fn drop(&mut self) {
        if !self.event.is_null() {
            let mut prev: i32 = 0;
            let _ = unsafe { oktin_cuda_get_device(&mut prev) };
            let _ = unsafe { oktin_cuda_set_device(self.src_dev) };
            let _ = unsafe { oktin_cuda_event_destroy(self.event) };
            let _ = unsafe { oktin_cuda_set_device(prev) };
            self.event = std::ptr::null_mut();
        }
        if !self.pinned_host.is_null() {
            let _ = unsafe { oktin_cuda_free_host(self.pinned_host) };
            self.pinned_host = std::ptr::null_mut();
        }
    }
}

/// Queries `(free_bytes, total_bytes)` VRAM for a specific CUDA device ID.
#[cfg(feature = "cuda")]
pub fn cuda_mem_info_device(device_id: i32) -> Result<(usize, usize), CudaError> {
    let mut free_b: usize = 0;
    let mut total_b: usize = 0;
    let rc = unsafe { oktin_cuda_mem_info_device(device_id, &mut free_b, &mut total_b) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok((free_b, total_b))
}

/// Queries `(name, major, minor)` compute capability for a specific CUDA device ID.
#[cfg(feature = "cuda")]
pub fn cuda_device_props(device_id: i32) -> Result<(String, i32, i32), CudaError> {
    let mut name_buf = [0u8; 256];
    let mut major: i32 = 0;
    let mut minor: i32 = 0;
    let rc = unsafe {
        oktin_cuda_device_props(
            device_id,
            name_buf.as_mut_ptr(),
            name_buf.len(),
            &mut major,
            &mut minor,
        )
    };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    let len = name_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_buf.len());
    let name = String::from_utf8_lossy(&name_buf[..len]).into_owned();
    Ok((name, major, minor))
}

/// Launches the Gemma 2/3 `GeGLU` (`gelu_tanh(gate) * up`) kernel on device pointers.
///
/// # Safety
/// Device pointers must be valid allocations of at least `n` floats.
#[cfg(feature = "cuda")]
pub unsafe fn geglu_tanh_mul_device(
    d_gate: *const f32,
    d_up: *const f32,
    d_out: *mut f32,
    n: i32,
) -> Result<(), CudaError> {
    let rc = unsafe { oktin_geglu_tanh_mul(d_gate, d_up, d_out, n) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Scales a device float buffer in-place by `scale`.
///
/// # Safety
/// `d_x` must be a valid device allocation of at least `n` floats.
#[cfg(feature = "cuda")]
pub unsafe fn scale_inplace_f32_device(d_x: *mut f32, scale: f32, n: i32) -> Result<(), CudaError> {
    let rc = unsafe { oktin_scale_inplace_f32(d_x, scale, n) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}

/// Applies Gemma 2 logit softcapping (`cap * tanh(x / cap)`) in-place on device logits.
///
/// # Safety
/// `d_logits` must be a valid device allocation of at least `n` floats.
#[cfg(feature = "cuda")]
pub unsafe fn logit_softcap_f32_device(
    d_logits: *mut f32,
    cap: f32,
    n: i32,
) -> Result<(), CudaError> {
    let rc = unsafe { oktin_logit_softcap_f32(d_logits, cap, n) };
    if rc != 0 {
        return Err(CudaError::KernelError(rc));
    }
    Ok(())
}
