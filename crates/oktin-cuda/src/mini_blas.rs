//! Clean-room CUDA Mini-LLM-BLAS dispatch (zero cuBLAS).
//!
//! Dispatches batched matrix multiplications `out[M, N] = x[M, K] * w[N, K]^T` across
//! three execution regimes tuned for NVIDIA Turing/Ampere+ (`sm_75+`):
//! - `DecodeGemv` (`M <= 1`): warp-per-row GEMV (`oktin_*_gemv_fast`).
//! - `SmallBatchSmem` (`2 <= M <= 64`): shared-memory weight-reusing tile (`BM=16, BN=32, BK=64`).
//! - `PrefillTiled` (`M > 64`): double-buffered tiled GEMM (`BM=64, BN=64, BK=32`, 32 KB smem).

/// Execution regime selected by batch size `M`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlasRegime {
    DecodeGemv,
    SmallBatchSmem,
    PrefillTiled,
}

/// Selects the optimal Mini-LLM-BLAS regime for token batch size `m`.
#[inline]
pub fn select_regime(m: usize) -> BlasRegime {
    match m {
        0 | 1 => BlasRegime::DecodeGemv,
        2..=64 => BlasRegime::SmallBatchSmem,
        _ => BlasRegime::PrefillTiled,
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::{BlasRegime, select_regime};
    use crate::CudaError;
    use crate::resident::DeviceBuf;
    use std::ffi::c_void;

    unsafe extern "C" {
        fn oktin_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn oktin_cuda_synchronize() -> i32;

        fn oktin_bf16_gemv_matmul(
            d_weight_bf16: *const c_void,
            d_x: *const f32,
            d_out: *mut f32,
            batch: i32,
            out_dim: i32,
            in_dim: i32,
        ) -> i32;

        fn oktin_q4_gemv_fast(
            d_weight_q4: *const u8,
            d_scales_bf16: *const c_void,
            d_x: *const f32,
            d_out: *mut f32,
            out_dim: i32,
            in_dim: i32,
        ) -> i32;

        fn oktin_mini_blas_bf16_prefill_gemm(
            w_bf16: *const c_void,
            x: *const f32,
            out: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn oktin_mini_blas_q4_dp4a_prefill(
            w_q4: *const u8,
            w_scales_bf16: *const c_void,
            x_pairs: *const c_void,
            x_scales: *const f32,
            x_bias: *const f32,
            out: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    #[inline]
    fn check_rc(rc: i32) -> Result<(), CudaError> {
        if rc == 0 {
            Ok(())
        } else {
            Err(CudaError::KernelError(rc))
        }
    }

    #[inline]
    fn checked_i32(v: usize) -> Result<i32, CudaError> {
        i32::try_from(v).map_err(|_| CudaError::KernelError(1))
    }

    /// Launches the regime-selected BF16 GEMM on device pointers.
    ///
    /// # Safety
    /// Device pointers must reference valid allocations sized for `w[n, k]`, `x[m, k]`, and `out[m, n]`.
    /// Launches the regime-selected BF16 GEMM on device pointers (default stream).
    pub unsafe fn bf16_gemm_device(
        d_weight_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> i32 {
        // SAFETY: Caller guarantees device pointers match `[n, k]`, `[m, k]`, and `[m, n]`.
        unsafe {
            bf16_gemm_device_on_stream(d_weight_bf16, d_x, d_out, m, n, k, std::ptr::null_mut())
        }
    }

    /// Launches the regime-selected BF16 GEMM on an explicit CUDA stream.
    ///
    /// # Safety
    /// Device pointers must reference valid allocations sized for `w[n, k]`, `x[m, k]`, and
    /// `out[m, n]`, and `stream` must stay valid for the duration of the launch.
    pub unsafe fn bf16_gemm_device_on_stream(
        d_weight_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> i32 {
        if m == 0 || n == 0 || k == 0 {
            return 0;
        }
        let (Ok(mi), Ok(ni), Ok(ki)) = (checked_i32(m), checked_i32(n), checked_i32(k)) else {
            return 1;
        };
        // SAFETY: Caller guarantees device pointers are valid for `w[n, k]`, `x[m, k]`, and `out[m, n]`.
        unsafe {
            match select_regime(m) {
                BlasRegime::DecodeGemv | BlasRegime::SmallBatchSmem => {
                    oktin_bf16_gemv_matmul(d_weight_bf16, d_x, d_out, mi, ni, ki)
                }
                BlasRegime::PrefillTiled => {
                    oktin_mini_blas_bf16_prefill_gemm(d_weight_bf16, d_x, d_out, mi, ni, ki, stream)
                }
            }
        }
    }

    /// Launches the regime-selected Q4_G64 GEMM on device pointers.
    ///
    /// `d_scales_bf16` must store BF16 group scales (`[n, k / 64]`), matching `oktin_kernels.cu`.
    /// For pre-quantized Q8 activations and `M >= 32`, prefer [`q4_dp4a_prefill_device`].
    ///
    /// # Safety
    /// Device pointers must reference valid allocations sized for `w_q4[n, k/2]`,
    /// `scales[n, k/64]`, `x[m, k]`, and `out[m, n]`, with `k % 64 == 0`.
    pub unsafe fn q4_gemm_device(
        d_weight_q4: *const u8,
        d_scales_bf16: *const c_void,
        d_x: *const f32,
        d_out: *mut f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> i32 {
        if m == 0 || n == 0 || k == 0 {
            return 0;
        }
        if !k.is_multiple_of(64) {
            return 1;
        }
        let (Ok(ni), Ok(ki)) = (checked_i32(n), checked_i32(k)) else {
            return 1;
        };
        // SAFETY: Caller guarantees device pointers are valid for `w_q4[n, k/2]`, `scales[n, k/64]`, `x[m, k]`, and `out[m, n]`, with `k % 64 == 0`.
        unsafe {
            for row in 0..m {
                let rc = oktin_q4_gemv_fast(
                    d_weight_q4,
                    d_scales_bf16,
                    d_x.add(row * k),
                    d_out.add(row * n),
                    ni,
                    ki,
                );
                if rc != 0 {
                    return rc;
                }
            }
            0
        }
    }

    /// Device-pointer arguments for [`q4_dp4a_prefill_device`].
    pub struct Q4Dp4aPrefillArgs {
        pub d_weight_q4: *const u8,
        pub d_scales_bf16: *const c_void,
        pub d_x_pairs: *const c_void,
        pub d_x_scales: *const f32,
        pub d_x_bias: *const f32,
        pub d_out: *mut f32,
        pub m: usize,
        pub n: usize,
        pub k: usize,
        pub stream: *mut c_void,
    }

    /// Launches the SMEM-tiled INT8 `__dp4a` Q4_G64 prefill GEMM on `args.stream`.
    ///
    /// # Safety
    /// Device pointers must reference valid allocations sized for `w_q4[n, k/2]`,
    /// `w_scales_bf16[n, k/64]`, `x_pairs[m, k/8]`, `x_scales[m, k/64]`, `x_bias[m, k/64]`,
    /// and `out[m, n]`, with `k % 64 == 0`. `stream` must be null (default stream) or a valid
    /// CUDA stream handle.
    pub unsafe fn q4_dp4a_prefill_device(args: Q4Dp4aPrefillArgs) -> i32 {
        let Q4Dp4aPrefillArgs {
            d_weight_q4,
            d_scales_bf16,
            d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            m,
            n,
            k,
            stream,
        } = args;
        if m == 0 || n == 0 || k == 0 {
            return 0;
        }
        if !k.is_multiple_of(64) {
            return 1;
        }
        let (Ok(mi), Ok(ni), Ok(ki)) = (checked_i32(m), checked_i32(n), checked_i32(k)) else {
            return 1;
        };
        // SAFETY: Caller guarantees device pointers and `stream` are valid for the given
        // dimensions with `k % 64 == 0`.
        unsafe {
            oktin_mini_blas_q4_dp4a_prefill(
                d_weight_q4,
                d_scales_bf16,
                d_x_pairs,
                d_x_scales,
                d_x_bias,
                d_out,
                mi,
                ni,
                ki,
                stream,
            )
        }
    }

    /// Safe host wrapper for BF16 Mini-LLM-BLAS GEMM (`out[m, n] = x[m, k] * w[n, k]^T`).
    pub fn bf16_gemm(
        weight_bf16: &[u16],
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let w_need = n.checked_mul(k).ok_or(CudaError::KernelError(1))?;
        let x_need = m.checked_mul(k).ok_or(CudaError::KernelError(1))?;
        let out_len = m.checked_mul(n).ok_or(CudaError::KernelError(1))?;
        if weight_bf16.len() < w_need || x.len() < x_need {
            return Err(CudaError::KernelError(1));
        }
        if out_len == 0 || k == 0 {
            return Ok(vec![0.0f32; out_len]);
        }

        let w_bytes_len = w_need.checked_mul(2).ok_or(CudaError::KernelError(1))?;
        let x_bytes_len = x_need.checked_mul(4).ok_or(CudaError::KernelError(1))?;
        let out_bytes_len = out_len.checked_mul(4).ok_or(CudaError::KernelError(1))?;
        let w_bytes =
            // SAFETY: `weight_bf16.len() >= w_need` verified and `w_bytes_len == w_need * 2` fits in `u8` bytes.
            unsafe { std::slice::from_raw_parts(weight_bf16.as_ptr() as *const u8, w_bytes_len) };
        // SAFETY: `x.len() >= x_need` verified and `x_bytes_len == x_need * 4` fits in `u8` bytes.
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x_bytes_len) };
        let d_w = DeviceBuf::upload_bytes(w_bytes)?;
        let d_x = DeviceBuf::upload_bytes(x_bytes)?;
        let d_out = DeviceBuf::alloc(out_bytes_len)?;

        // SAFETY: `d_w`, `d_x`, and `d_out` are freshly allocated device buffers sized for `w[n, k]`, `x[m, k]`, and `out[m, n]`.
        let rc = unsafe {
            bf16_gemm_device(d_w.as_ptr(), d_x.as_f32_ptr(), d_out.as_f32_ptr(), m, n, k)
        };
        check_rc(rc)?;
        // SAFETY: FFI call takes no pointers and synchronizes the active CUDA device/stream.
        check_rc(unsafe { oktin_cuda_synchronize() })?;

        let mut out = vec![0.0f32; out_len];
        // SAFETY: `out` has `out_bytes_len` writable host bytes and `d_out` holds `out_bytes_len` valid device bytes.
        check_rc(unsafe {
            oktin_cuda_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                d_out.as_ptr(),
                out_bytes_len,
            )
        })?;
        Ok(out)
    }

    /// Safe host wrapper for Q4_G64 Mini-LLM-BLAS GEMM (`out[m, n] = x[m, k] * w[n, k]^T`).
    pub fn q4_gemm(
        weight_q4: &[u8],
        scales_bf16: &[u16],
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, CudaError> {
        if !k.is_multiple_of(64) {
            return Err(CudaError::KernelError(1));
        }
        let w_need = n.checked_mul(k / 2).ok_or(CudaError::KernelError(1))?;
        let s_need = n.checked_mul(k / 64).ok_or(CudaError::KernelError(1))?;
        let x_need = m.checked_mul(k).ok_or(CudaError::KernelError(1))?;
        let out_len = m.checked_mul(n).ok_or(CudaError::KernelError(1))?;
        if weight_q4.len() < w_need || scales_bf16.len() < s_need || x.len() < x_need {
            return Err(CudaError::KernelError(1));
        }
        if out_len == 0 || k == 0 {
            return Ok(vec![0.0f32; out_len]);
        }

        let s_bytes_len = s_need.checked_mul(2).ok_or(CudaError::KernelError(1))?;
        let x_bytes_len = x_need.checked_mul(4).ok_or(CudaError::KernelError(1))?;
        let out_bytes_len = out_len.checked_mul(4).ok_or(CudaError::KernelError(1))?;
        let s_bytes =
            // SAFETY: `scales_bf16.len() >= s_need` verified and `s_bytes_len == s_need * 2` fits in `u8` bytes.
            unsafe { std::slice::from_raw_parts(scales_bf16.as_ptr() as *const u8, s_bytes_len) };
        // SAFETY: `x.len() >= x_need` verified and `x_bytes_len == x_need * 4` fits in `u8` bytes.
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x_bytes_len) };
        let d_w = DeviceBuf::upload_bytes(&weight_q4[..w_need])?;
        let d_s = DeviceBuf::upload_bytes(s_bytes)?;
        let d_x = DeviceBuf::upload_bytes(x_bytes)?;
        let d_out = DeviceBuf::alloc(out_bytes_len)?;

        // SAFETY: `d_w`, `d_s`, `d_x`, and `d_out` are freshly allocated device buffers matching `w_q4`, `scales`, `x`, and `out` with `k % 64 == 0`.
        let rc = unsafe {
            q4_gemm_device(
                d_w.as_ptr() as *const u8,
                d_s.as_ptr(),
                d_x.as_f32_ptr(),
                d_out.as_f32_ptr(),
                m,
                n,
                k,
            )
        };
        check_rc(rc)?;
        // SAFETY: FFI call takes no pointers and synchronizes the active CUDA device/stream.
        check_rc(unsafe { oktin_cuda_synchronize() })?;

        let mut out = vec![0.0f32; out_len];
        // SAFETY: `out` has `out_len * 4` writable host bytes and `d_out` holds `out_bytes_len == out_len * 4` valid device bytes.
        check_rc(unsafe {
            oktin_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, d_out.as_ptr(), out_len * 4)
        })?;
        Ok(out)
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    Q4Dp4aPrefillArgs, bf16_gemm, bf16_gemm_device, bf16_gemm_device_on_stream,
    q4_dp4a_prefill_device, q4_gemm, q4_gemm_device,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_regime_boundaries() {
        assert_eq!(select_regime(0), BlasRegime::DecodeGemv);
        assert_eq!(select_regime(1), BlasRegime::DecodeGemv);
        assert_eq!(select_regime(2), BlasRegime::SmallBatchSmem);
        assert_eq!(select_regime(16), BlasRegime::SmallBatchSmem);
        assert_eq!(select_regime(64), BlasRegime::SmallBatchSmem);
        assert_eq!(select_regime(65), BlasRegime::PrefillTiled);
        assert_eq!(select_regime(128), BlasRegime::PrefillTiled);
        assert_eq!(select_regime(1024), BlasRegime::PrefillTiled);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_mini_blas_bf16_and_q4_parity() {
        use crate::resident::f32_to_bf16_bits;

        let bf16_to_f32 = |bits: u16| -> f32 { f32::from_bits((bits as u32) << 16) };
        let make_data = |len: usize, mut seed: u64| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed as u32) as f32) / (u32::MAX as f32);
                v.push((u - 0.5) * 0.5);
            }
            v
        };

        let n = 128usize;
        let k = 256usize;
        let w_f32 = make_data(n * k, 0xDEAD_BEEF_1234_5678);
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let w_bf16_ref: Vec<f32> = w_bf16.iter().map(|&b| bf16_to_f32(b)).collect();

        // Build Q4_G64 weights matching oktin_kernels.cu exactly.
        let groups_per_row = k / 64;
        let mut w_q4 = vec![0u8; n * (k / 2)];
        let mut w_scales_bf16 = vec![0u16; n * groups_per_row];
        let mut w_q4_ref = vec![0.0f32; n * k];
        for row in 0..n {
            for g in 0..groups_per_row {
                let base = row * k + g * 64;
                let mut max_abs = 0.0f32;
                for i in 0..64 {
                    max_abs = max_abs.max(w_bf16_ref[base + i].abs());
                }
                let scale_raw = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                let s_bits = f32_to_bf16_bits(scale_raw);
                let s_eff = bf16_to_f32(s_bits).max(1e-30);
                w_scales_bf16[row * groups_per_row + g] = s_bits;
                let inv_s = 1.0 / s_eff;
                for pair in 0..32 {
                    let v0 = w_bf16_ref[base + pair * 2];
                    let v1 = w_bf16_ref[base + pair * 2 + 1];
                    let q0 = (v0 * inv_s).round().clamp(-8.0, 7.0) as i32;
                    let q1 = (v1 * inv_s).round().clamp(-8.0, 7.0) as i32;
                    w_q4[row * (k / 2) + g * 32 + pair] =
                        (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
                    w_q4_ref[base + pair * 2] = (q0 as f32) * s_eff;
                    w_q4_ref[base + pair * 2 + 1] = (q1 as f32) * s_eff;
                }
            }
        }

        let m_values = [1usize, 4, 16, 32, 64, 128];
        for &m in &m_values {
            let x = make_data(m * k, 0xCAFE_BABE_0000_0000 ^ (m as u64));

            // BF16 GPU vs CPU FP32 reference
            let bf16_gpu = bf16_gemm(&w_bf16, &x, m, n, k).expect("bf16_gemm failed");
            let mut max_err_bf16 = 0.0f32;
            for row in 0..m {
                for col in 0..n {
                    let mut ref_acc = 0.0f32;
                    for i in 0..k {
                        ref_acc += x[row * k + i] * w_bf16_ref[col * k + i];
                    }
                    let err = (bf16_gpu[row * n + col] - ref_acc).abs();
                    if err > max_err_bf16 {
                        max_err_bf16 = err;
                    }
                }
            }

            // Q4_G64 GPU vs CPU FP32 reference (dequantized Q4 weights)
            let q4_gpu = q4_gemm(&w_q4, &w_scales_bf16, &x, m, n, k).expect("q4_gemm failed");
            let mut max_err_q4 = 0.0f32;
            for row in 0..m {
                for col in 0..n {
                    let mut ref_acc = 0.0f32;
                    for i in 0..k {
                        ref_acc += x[row * k + i] * w_q4_ref[col * k + i];
                    }
                    let err = (q4_gpu[row * n + col] - ref_acc).abs();
                    if err > max_err_q4 {
                        max_err_q4 = err;
                    }
                }
            }

            eprintln!(
                "mini_blas parity M={m:>3} ({:?}): bf16_max_abs_err={max_err_bf16:.3e}, q4_max_abs_err={max_err_q4:.3e}",
                select_regime(m)
            );
            assert!(
                max_err_bf16 <= 1e-4,
                "BF16 parity failed for M={m}: {max_err_bf16} > 1e-4"
            );
            assert!(
                max_err_q4 <= 1e-2,
                "Q4_G64 parity failed for M={m}: {max_err_q4} > 1e-2"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_mini_blas_q4_dp4a_prefill_parity() {
        use crate::resident::{DeviceBuf, DeviceWeight, f32_to_bf16_bits};
        use std::ffi::c_void;

        unsafe extern "C" {
            fn oktin_cuda_synchronize() -> i32;
            fn oktin_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
            fn oktin_quantize_q8_g64_batch(
                d_x: *const f32,
                d_out_pairs: *mut c_void,
                d_out_scales: *mut f32,
                d_out_bias: *mut f32,
                batch_m: i32,
                n: i32,
            ) -> i32;
            fn oktin_q4_gemm_dp4a_prefill(
                d_weight_q4: *const u8,
                d_scales_bf16: *const c_void,
                d_x_pairs: *const c_void,
                d_x_scales: *const f32,
                d_x_bias: *const f32,
                d_out: *mut f32,
                batch_m: i32,
                out_dim: i32,
                in_dim: i32,
            ) -> i32;
        }

        let bf16_to_f32 = |bits: u16| -> f32 { f32::from_bits((bits as u32) << 16) };
        let make_data = |len: usize, mut seed: u64| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed as u32) as f32) / (u32::MAX as f32);
                v.push((u - 0.5) * 0.5);
            }
            v
        };

        let n = 192usize;
        let k = 256usize;
        let w_f32 = make_data(n * k, 0xABCD_1234_5678_EF01);
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let w_bf16_ref: Vec<f32> = w_bf16.iter().map(|&b| bf16_to_f32(b)).collect();

        let groups_per_row = k / 64;
        let mut w_q4 = vec![0u8; n * (k / 2)];
        let mut w_scales_bf16 = vec![0u16; n * groups_per_row];
        let mut w_q4_ref = vec![0.0f32; n * k];
        for row in 0..n {
            for g in 0..groups_per_row {
                let base = row * k + g * 64;
                let mut max_abs = 0.0f32;
                for i in 0..64 {
                    max_abs = max_abs.max(w_bf16_ref[base + i].abs());
                }
                let scale_raw = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                let s_bits = f32_to_bf16_bits(scale_raw);
                let s_eff = bf16_to_f32(s_bits).max(1e-30);
                w_scales_bf16[row * groups_per_row + g] = s_bits;
                let inv_s = 1.0 / s_eff;
                for pair in 0..32 {
                    let v0 = w_bf16_ref[base + pair * 2];
                    let v1 = w_bf16_ref[base + pair * 2 + 1];
                    let q0 = (v0 * inv_s).round().clamp(-8.0, 7.0) as i32;
                    let q1 = (v1 * inv_s).round().clamp(-8.0, 7.0) as i32;
                    w_q4[row * (k / 2) + g * 32 + pair] =
                        (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
                    w_q4_ref[base + pair * 2] = (q0 as f32) * s_eff;
                    w_q4_ref[base + pair * 2 + 1] = (q1 as f32) * s_eff;
                }
            }
        }
        let w_scales_bytes = unsafe {
            std::slice::from_raw_parts(w_scales_bf16.as_ptr() as *const u8, w_scales_bf16.len() * 2)
        };
        let dw_q4 = DeviceWeight::upload_q4_raw(&w_q4, w_scales_bytes).expect("upload_q4_raw");
        let (d_w_q4_ptr, d_w_s_ptr) = dw_q4.q4_ptrs().expect("q4_ptrs");

        for &m in &[16usize, 32, 64, 128, 256] {
            let x = make_data(m * k, 0xF00D_CAFE_0000_0000 ^ (m as u64));
            let x_bytes =
                unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
            let d_x = DeviceBuf::upload_bytes(x_bytes).expect("alloc d_x");
            let d_x_pairs = DeviceBuf::alloc(m * (k / 8) * 8).expect("alloc d_x_pairs");
            let d_x_scales = DeviceBuf::alloc(m * (k / 64) * 4).expect("alloc d_x_scales");
            let d_x_bias = DeviceBuf::alloc(m * (k / 64) * 4).expect("alloc d_x_bias");
            let d_out_ref = DeviceBuf::alloc(m * n * 4).expect("alloc d_out_ref");
            let d_out_new = DeviceBuf::alloc(m * n * 4).expect("alloc d_out_new");

            assert_eq!(
                unsafe {
                    oktin_quantize_q8_g64_batch(
                        d_x.as_f32_ptr(),
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        m as i32,
                        k as i32,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    oktin_q4_gemm_dp4a_prefill(
                        d_w_q4_ptr,
                        d_w_s_ptr,
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        d_out_ref.as_f32_ptr(),
                        m as i32,
                        n as i32,
                        k as i32,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    q4_dp4a_prefill_device(Q4Dp4aPrefillArgs {
                        d_weight_q4: d_w_q4_ptr,
                        d_scales_bf16: d_w_s_ptr,
                        d_x_pairs: d_x_pairs.as_ptr(),
                        d_x_scales: d_x_scales.as_f32_ptr(),
                        d_x_bias: d_x_bias.as_f32_ptr(),
                        d_out: d_out_new.as_f32_ptr(),
                        m,
                        n,
                        k,
                        stream: std::ptr::null_mut(),
                    })
                },
                0
            );
            assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);

            let mut out_ref = vec![0.0f32; m * n];
            let mut out_new = vec![0.0f32; m * n];
            assert_eq!(
                unsafe {
                    oktin_cuda_memcpy_d2h(
                        out_ref.as_mut_ptr() as *mut c_void,
                        d_out_ref.as_ptr(),
                        m * n * 4,
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    oktin_cuda_memcpy_d2h(
                        out_new.as_mut_ptr() as *mut c_void,
                        d_out_new.as_ptr(),
                        m * n * 4,
                    )
                },
                0
            );

            let mut max_err_vs_old = 0.0f32;
            let mut max_err_vs_fp32 = 0.0f32;
            for row in 0..m {
                for col in 0..n {
                    let v_new = out_new[row * n + col];
                    let v_old = out_ref[row * n + col];
                    let e_old = (v_new - v_old).abs();
                    if e_old > max_err_vs_old {
                        max_err_vs_old = e_old;
                    }
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += x[row * k + i] * w_q4_ref[col * k + i];
                    }
                    let e_fp32 = (v_new - acc).abs();
                    if e_fp32 > max_err_vs_fp32 {
                        max_err_vs_fp32 = e_fp32;
                    }
                }
            }
            eprintln!(
                "q4_dp4a_prefill parity M={m:>3}: vs_old_dp4a={max_err_vs_old:.3e}, vs_fp32_ref={max_err_vs_fp32:.3e}"
            );
            assert!(
                max_err_vs_old <= 1e-4,
                "q4_dp4a_prefill vs old DP4A failed for M={m}: {max_err_vs_old} > 1e-4"
            );
            assert!(
                max_err_vs_fp32 <= 1e-2,
                "q4_dp4a_prefill vs FP32 ref failed for M={m}: {max_err_vs_fp32} > 1e-2"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn test_mini_blas_ab_bench_rtx3050() {
        use crate::resident::{DeviceBuf, DeviceWeight, GemmBatchDp4aArgs, f32_to_bf16_bits};
        use std::ffi::c_void;
        use std::time::Instant;

        unsafe extern "C" {
            fn oktin_cuda_synchronize() -> i32;
            fn oktin_bf16_gemv_matmul(
                d_weight_bf16: *const c_void,
                d_x: *const f32,
                d_out: *mut f32,
                batch: i32,
                out_dim: i32,
                in_dim: i32,
            ) -> i32;
            fn oktin_quantize_q8_g64_batch(
                d_x: *const f32,
                d_out_pairs: *mut c_void,
                d_out_scales: *mut f32,
                d_out_bias: *mut f32,
                batch_m: i32,
                n: i32,
            ) -> i32;
        }

        let bf16_to_f32 = |bits: u16| -> f32 { f32::from_bits((bits as u32) << 16) };
        let make_data = |len: usize, mut seed: u64| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed as u32) as f32) / (u32::MAX as f32);
                v.push((u - 0.5) * 0.5);
            }
            v
        };

        let shapes: &[(&str, usize, usize)] = &[
            ("Qwen2.5-1.5B attn", 1536, 1536),
            ("Qwen2.5-1.5B FFN", 8960, 1536),
            ("Qwen2.5-3B attn", 2048, 2048),
        ];
        let m_values = [1usize, 4, 16, 32, 64, 128, 256];
        let warmup = 3usize;
        let iters = 10usize;

        eprintln!(
            "\n=== RTX 3050 A/B Micro-Benchmark: Existing Kernels vs mini_blas (warmup={warmup}, iters={iters}) ==="
        );
        eprintln!(
            "{:<18} {:<6} {:>4} {:>10} {:>10} {:>10} {:>10} {:>9}",
            "Shape", "Dtype", "M", "old_ms", "new_ms", "old_TF/s", "new_TF/s", "old/new"
        );
        eprintln!("{}", "-".repeat(86));

        for &(label, n, k) in shapes {
            // Allocate weight buffers once per shape.
            let w_f32 = make_data(
                n * k,
                0x1234_5678_9ABC_DEF0 ^ ((n as u64) << 16) ^ (k as u64),
            );
            let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            let w_bf16_bytes = unsafe {
                std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
            };
            let d_w_bf16 = DeviceBuf::upload_bytes(w_bf16_bytes).expect("alloc d_w_bf16");

            // Build Q4_G64 weight matching oktin_kernels.cu.
            let groups_per_row = k / 64;
            let mut w_q4 = vec![0u8; n * (k / 2)];
            let mut w_scales_bf16 = vec![0u16; n * groups_per_row];
            for row in 0..n {
                for g in 0..groups_per_row {
                    let base = row * k + g * 64;
                    let mut max_abs = 0.0f32;
                    for i in 0..64 {
                        max_abs = max_abs.max(bf16_to_f32(w_bf16[base + i]).abs());
                    }
                    let scale_raw = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                    let s_bits = f32_to_bf16_bits(scale_raw);
                    let s_eff = bf16_to_f32(s_bits).max(1e-30);
                    w_scales_bf16[row * groups_per_row + g] = s_bits;
                    let inv_s = 1.0 / s_eff;
                    for pair in 0..32 {
                        let v0 = bf16_to_f32(w_bf16[base + pair * 2]);
                        let v1 = bf16_to_f32(w_bf16[base + pair * 2 + 1]);
                        let q0 = (v0 * inv_s).round().clamp(-8.0, 7.0) as i32;
                        let q1 = (v1 * inv_s).round().clamp(-8.0, 7.0) as i32;
                        w_q4[row * (k / 2) + g * 32 + pair] =
                            (((q0 + 8) as u8) & 0x0F) | ((((q1 + 8) as u8) & 0x0F) << 4);
                    }
                }
            }
            let w_scales_bytes = unsafe {
                std::slice::from_raw_parts(
                    w_scales_bf16.as_ptr() as *const u8,
                    w_scales_bf16.len() * 2,
                )
            };
            let dw_q4 =
                DeviceWeight::upload_q4_raw(&w_q4, w_scales_bytes).expect("upload_q4_raw failed");
            let (d_w_q4_ptr, d_w_s_ptr) = dw_q4.q4_ptrs().expect("q4_ptrs");

            let max_m = *m_values.last().unwrap();
            let x_host = make_data(max_m * k, 0xCAFE_BABE_DEAD_BEEF ^ (k as u64));
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 4)
            };
            let d_x = DeviceBuf::upload_bytes(x_bytes).expect("alloc d_x");
            let d_out = DeviceBuf::alloc(max_m * n * 4).expect("alloc d_out");
            let d_x_pairs = DeviceBuf::alloc(max_m * (k / 8) * 8).expect("alloc d_x_pairs");
            let d_x_scales = DeviceBuf::alloc(max_m * (k / 64) * 4).expect("alloc d_x_scales");
            let d_x_bias = DeviceBuf::alloc(max_m * (k / 64) * 4).expect("alloc d_x_bias");

            // BF16 sweep
            for &m in &m_values {
                let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

                for _ in 0..warmup {
                    let rc = unsafe {
                        oktin_bf16_gemv_matmul(
                            d_w_bf16.as_ptr(),
                            d_x.as_f32_ptr(),
                            d_out.as_f32_ptr(),
                            m as i32,
                            n as i32,
                            k as i32,
                        )
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let t0 = Instant::now();
                for _ in 0..iters {
                    let rc = unsafe {
                        oktin_bf16_gemv_matmul(
                            d_w_bf16.as_ptr(),
                            d_x.as_f32_ptr(),
                            d_out.as_f32_ptr(),
                            m as i32,
                            n as i32,
                            k as i32,
                        )
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

                for _ in 0..warmup {
                    let rc = unsafe {
                        bf16_gemm_device(
                            d_w_bf16.as_ptr(),
                            d_x.as_f32_ptr(),
                            d_out.as_f32_ptr(),
                            m,
                            n,
                            k,
                        )
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let t1 = Instant::now();
                for _ in 0..iters {
                    let rc = unsafe {
                        bf16_gemm_device(
                            d_w_bf16.as_ptr(),
                            d_x.as_f32_ptr(),
                            d_out.as_f32_ptr(),
                            m,
                            n,
                            k,
                        )
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

                let old_tf = flops / (old_ms * 1e9);
                let new_tf = flops / (new_ms * 1e9);
                let ratio = old_ms / new_ms;
                eprintln!(
                    "{label:<18} {:<6} {m:>4} {old_ms:>10.4} {new_ms:>10.4} {old_tf:>10.3} {new_tf:>10.3} {ratio:>8.2}x",
                    "BF16"
                );
            }

            // Q4_G64 sweep (pre-quantize Q8 activations once per M)
            for &m in &m_values {
                let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
                let rc_q = unsafe {
                    oktin_quantize_q8_g64_batch(
                        d_x.as_f32_ptr(),
                        d_x_pairs.as_ptr(),
                        d_x_scales.as_f32_ptr(),
                        d_x_bias.as_f32_ptr(),
                        m as i32,
                        k as i32,
                    )
                };
                assert_eq!(rc_q, 0);
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);

                for _ in 0..warmup {
                    let rc = unsafe {
                        dw_q4.gemm_batch_dp4a(GemmBatchDp4aArgs {
                            d_x: d_x.as_f32_ptr(),
                            d_x_pairs: d_x_pairs.as_ptr(),
                            d_x_scales: d_x_scales.as_f32_ptr(),
                            d_x_bias: d_x_bias.as_f32_ptr(),
                            d_out: d_out.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: n as i32,
                            in_dim: k as i32,
                        })
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let t0 = Instant::now();
                for _ in 0..iters {
                    let rc = unsafe {
                        dw_q4.gemm_batch_dp4a(GemmBatchDp4aArgs {
                            d_x: d_x.as_f32_ptr(),
                            d_x_pairs: d_x_pairs.as_ptr(),
                            d_x_scales: d_x_scales.as_f32_ptr(),
                            d_x_bias: d_x_bias.as_f32_ptr(),
                            d_out: d_out.as_f32_ptr(),
                            batch_m: m as i32,
                            out_dim: n as i32,
                            in_dim: k as i32,
                        })
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

                for _ in 0..warmup {
                    let rc = unsafe {
                        q4_gemm_device(
                            d_w_q4_ptr,
                            d_w_s_ptr,
                            d_x.as_f32_ptr(),
                            d_out.as_f32_ptr(),
                            m,
                            n,
                            k,
                        )
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let t1 = Instant::now();
                for _ in 0..iters {
                    let rc = unsafe {
                        q4_gemm_device(
                            d_w_q4_ptr,
                            d_w_s_ptr,
                            d_x.as_f32_ptr(),
                            d_out.as_f32_ptr(),
                            m,
                            n,
                            k,
                        )
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

                let old_tf = flops / (old_ms * 1e9);
                let new_tf = flops / (new_ms * 1e9);
                let ratio = old_ms / new_ms;
                eprintln!(
                    "{label:<18} {:<6} {m:>4} {old_ms:>10.4} {new_ms:>10.4} {old_tf:>10.3} {new_tf:>10.3} {ratio:>8.2}x",
                    "Q4_G64"
                );

                // Compare oktin_q4_gemm_dp4a_prefill (old_ms) vs oktin_mini_blas_q4_dp4a_prefill (new_dp4a_ms)
                for _ in 0..warmup {
                    let rc = unsafe {
                        q4_dp4a_prefill_device(Q4Dp4aPrefillArgs {
                            d_weight_q4: d_w_q4_ptr,
                            d_scales_bf16: d_w_s_ptr,
                            d_x_pairs: d_x_pairs.as_ptr(),
                            d_x_scales: d_x_scales.as_f32_ptr(),
                            d_x_bias: d_x_bias.as_f32_ptr(),
                            d_out: d_out.as_f32_ptr(),
                            m,
                            n,
                            k,
                            stream: std::ptr::null_mut(),
                        })
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let t2 = Instant::now();
                for _ in 0..iters {
                    let rc = unsafe {
                        q4_dp4a_prefill_device(Q4Dp4aPrefillArgs {
                            d_weight_q4: d_w_q4_ptr,
                            d_scales_bf16: d_w_s_ptr,
                            d_x_pairs: d_x_pairs.as_ptr(),
                            d_x_scales: d_x_scales.as_f32_ptr(),
                            d_x_bias: d_x_bias.as_f32_ptr(),
                            d_out: d_out.as_f32_ptr(),
                            m,
                            n,
                            k,
                            stream: std::ptr::null_mut(),
                        })
                    };
                    assert_eq!(rc, 0);
                }
                assert_eq!(unsafe { oktin_cuda_synchronize() }, 0);
                let dp4a_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let dp4a_tf = flops / (dp4a_ms * 1e9);
                let dp4a_ratio = old_ms / dp4a_ms;
                eprintln!(
                    "{label:<18} {:<6} {m:>4} {old_ms:>10.4} {dp4a_ms:>10.4} {old_tf:>10.3} {dp4a_tf:>10.3} {dp4a_ratio:>8.2}x",
                    "Q4DP4A"
                );
            }
        }
    }
}
