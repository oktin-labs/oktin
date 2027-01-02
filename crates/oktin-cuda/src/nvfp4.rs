//! Qwen4 MoE routed experts. The router and shared expert run separately.

use crate::CudaError;
#[cfg(feature = "cuda")]
use crate::resident::DeviceBuf;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

const MAX_EXPERTS: usize = 4096;
const INVALID_VALUE: CudaError = CudaError::KernelError(1); // cudaErrorInvalidValue

/// One layer's hidden width and per-expert intermediate width.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    hidden: usize,
    intermediate: usize,
}

impl Shape {
    /// Both widths must be multiples of 16 in 16..=32768, so a projection
    /// has at most 2^30 elements even on a 32-bit host.
    pub fn new(hidden: usize, intermediate: usize) -> Result<Self, CudaError> {
        for width in [hidden, intermediate] {
            if !(16..=32768).contains(&width) || !width.is_multiple_of(16) {
                return Err(INVALID_VALUE);
            }
        }
        Ok(Self {
            hidden,
            intermediate,
        })
    }

    pub fn weight_bytes(self) -> usize {
        self.hidden * self.intermediate / 2
    }

    pub fn scale_bytes(self) -> usize {
        self.hidden * self.intermediate / 16
    }
}

/// Non-owning device pointers for one row-major ModelOpt projection.
/// Weights are E2M1 [out, in / 2], low nibble first. Each 16 inputs share
/// one E4M3FN scale, multiplied by this matrix's FP32 `weight_scale_2`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    weight: *const u8,
    scales: *const u8,
    scale2: f32,
    // Layer-wide ModelOpt activation range. Zero keeps weight-only decode.
    pub(crate) input_scale: f32,
}

impl Matrix {
    /// Validate the two byte spans without dereferencing their device pointers.
    pub fn new(
        shape: Shape,
        weight: *const u8,
        weight_bytes: usize,
        scales: *const u8,
        scale_bytes: usize,
        scale2: f32,
    ) -> Result<Self, CudaError> {
        if weight.is_null()
            || !weight.addr().is_multiple_of(8)
            || scales.is_null()
            || weight_bytes != shape.weight_bytes()
            || scale_bytes != shape.scale_bytes()
            || !scale2.is_finite()
            || scale2 <= 0.0
        {
            return Err(INVALID_VALUE);
        }
        Ok(Self {
            weight,
            scales,
            scale2,
            input_scale: 0.,
        })
    }
}

/// Gate and up are `[intermediate, hidden]`. Down is `[hidden, intermediate]`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Expert {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

/// Upload the descriptor table once, retaining the underlying weights separately.
#[cfg(feature = "cuda")]
pub fn upload_experts(experts: &[Expert]) -> Result<DeviceBuf, CudaError> {
    const {
        assert!(size_of::<Expert>() == 72);
    }
    if !(1..=MAX_EXPERTS).contains(&experts.len()) {
        return Err(INVALID_VALUE);
    }
    // SAFETY: Both repr(C) types have only initialized fields and no implicit
    // padding. The synchronous copy borrows the table only during this call.
    let bytes = unsafe {
        std::slice::from_raw_parts(experts.as_ptr().cast(), std::mem::size_of_val(experts))
    };
    DeviceBuf::upload_bytes(bytes)
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn oktin_nvfp4_moe_decode(
        experts: *const c_void,
        count: i32,
        x: *const f32,
        ids: *const i32,
        weights: *const f32,
        scratch: *mut f32,
        out: *mut f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        intermediate: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Validated launch dimensions and buffer sizes for a single batch.
#[derive(Clone, Copy, Debug)]
pub struct DecodeShape {
    #[cfg(feature = "cuda")]
    shape: Shape,
    experts: usize,
    tokens: usize,
    topk: usize,
    activation_bytes: usize,
    scratch_bytes: usize,
}

impl DecodeShape {
    /// Up to 4096 experts, 65535 tokens and 32 routes per token including masks.
    pub fn new(
        shape: Shape,
        experts: usize,
        tokens: usize,
        topk: usize,
    ) -> Result<Self, CudaError> {
        if !(1..=MAX_EXPERTS).contains(&experts)
            || !(1..=65535).contains(&tokens)
            || !(1..=32).contains(&topk)
        {
            return Err(INVALID_VALUE);
        }
        // The table and route buffers fit in 32 bits. Wider tensors may not.
        let token_bytes = tokens * size_of::<f32>();
        Ok(Self {
            #[cfg(feature = "cuda")]
            shape,
            experts,
            tokens,
            topk,
            activation_bytes: token_bytes.checked_mul(shape.hidden).ok_or(INVALID_VALUE)?,
            scratch_bytes: (token_bytes * topk)
                .checked_mul(shape.intermediate)
                .ok_or(INVALID_VALUE)?,
        })
    }

    /// Bytes for the resident table of packed expert descriptors.
    pub fn table_bytes(self) -> usize {
        self.experts * size_of::<Expert>()
    }

    /// Bytes for each FP32 input or output buffer.
    pub fn activation_bytes(self) -> usize {
        self.activation_bytes
    }

    /// Bytes for each of the i32 expert ID and FP32 routing weight buffers.
    pub fn route_bytes(self) -> usize {
        self.tokens * self.topk * size_of::<f32>()
    }

    pub fn scratch_bytes(self) -> usize {
        self.scratch_bytes
    }

    #[cfg(any(test, feature = "cuda"))]
    fn check_sizes(self, sizes: [usize; 6]) -> Result<(), CudaError> {
        let required = [
            self.table_bytes(),
            self.activation_bytes(),
            self.route_bytes(),
            self.route_bytes(),
            self.scratch_bytes(),
            self.activation_bytes(),
        ];
        if sizes
            .into_iter()
            .zip(required)
            .any(|(have, need)| have < need)
        {
            return Err(INVALID_VALUE);
        }
        Ok(())
    }

    /// Enqueue routed SiLU(gate) * up and weighted down projection without allocating.
    /// Input/output are FP32 `[tokens, hidden]`, IDs and weights are `[tokens, topk]`.
    /// IDs outside `0..experts` are masked. Scratch is FP32 `[tokens, topk, intermediate]`.
    ///
    /// # Safety
    /// Use a valid stream (null for default) on the current device. The expert
    /// table must contain descriptors for this device and this exact shape,
    /// with live, correctly oriented weights and scales. The table stores no
    /// dimensions, so byte counts cannot detect a mismatched shape.
    /// Keep buffers alive and avoid conflicting accesses until the stream
    /// completes, even after a launch error.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        self,
        experts: &DeviceBuf,
        x: &DeviceBuf,
        ids: &DeviceBuf,
        weights: &DeviceBuf,
        scratch: &mut DeviceBuf,
        out: &mut DeviceBuf,
        stream: *mut c_void,
    ) -> Result<(), CudaError> {
        let buffers = [experts, x, ids, weights, &*scratch, &*out];
        self.check_sizes(buffers.map(DeviceBuf::bytes))?;
        if buffers.iter().any(|b| b.device_id() != experts.device_id()) {
            return Err(INVALID_VALUE);
        }
        // SAFETY: Sizes and launch bounds checked above. The caller guarantees
        // stream validity, device residency and lifetimes through completion.
        let rc = unsafe {
            oktin_nvfp4_moe_decode(
                experts.as_ptr().cast(),
                self.experts as i32,
                x.as_f32_ptr(),
                ids.as_ptr().cast(),
                weights.as_f32_ptr(),
                scratch.as_f32_ptr(),
                out.as_f32_ptr(),
                self.tokens as i32,
                self.topk as i32,
                self.shape.hidden as i32,
                self.shape.intermediate as i32,
                stream,
            )
        };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    fn base() -> Shape {
        Shape::new(2048, 512).unwrap()
    }

    #[test]
    fn projections_use_the_exact_group_count_including_warp_tails() {
        let p = std::ptr::dangling::<u64>().cast::<u8>();
        for (h, i) in [
            (16, 16),
            (2048, 512),
            (4096, 1024),
            (2064, 528),
            (32768, 32768),
        ] {
            let shape = Shape::new(h, i).unwrap();
            let (w, s) = (h * i / 2, h * i / 16);
            assert_eq!((shape.weight_bytes(), shape.scale_bytes()), (w, s));
            assert!(Matrix::new(shape, p, w, p, s, 1.0).is_ok());
            assert!(Matrix::new(shape, p, w + 1, p, s, 1.0).is_err());
            assert!(Matrix::new(shape, p, w, p, s + 1, 1.0).is_err());
            let batch = DecodeShape::new(shape, 512, 3, 12).unwrap();
            assert_eq!(batch.activation_bytes(), 3 * h * 4);
            assert_eq!(batch.scratch_bytes(), 3 * 12 * i * 4);
        }
    }

    #[test]
    fn both_widths_require_full_nvfp4_groups() {
        for bad in [0, 1, 15, 17, 511, 32784, usize::MAX] {
            assert!(Shape::new(bad, 512).is_err());
            assert!(Shape::new(2048, bad).is_err());
        }
    }

    #[test]
    fn large_batches_must_fit_the_host_address_space() {
        for (h, i) in [(32768, 16), (16, 32768)] {
            let shape = Shape::new(h, i).unwrap();
            let batch = DecodeShape::new(shape, 4096, 65535, 32);
            if usize::BITS == 32 {
                assert!(batch.is_err());
            } else {
                let batch = batch.unwrap();
                assert_eq!(batch.activation_bytes() as u64, 65535 * h as u64 * 4);
                assert_eq!(batch.scratch_bytes() as u64, 65535 * 32 * i as u64 * 4);
            }
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn expert_matches_cuda_layout_and_keeps_three_global_scales() {
        assert_eq!(size_of::<Matrix>(), 24);
        assert_eq!(offset_of!(Matrix, scales), 8);
        assert_eq!(offset_of!(Matrix, scale2), 16);
        assert_eq!(size_of::<Expert>(), 72);
        assert_eq!(offset_of!(Expert, up), 24);
        assert_eq!(offset_of!(Expert, down), 48);
        let w = [0u64; 1];
        let matrix = |s| {
            Matrix::new(
                base(),
                w.as_ptr().cast(),
                524288,
                w.as_ptr().cast(),
                65536,
                s,
            )
            .unwrap()
        };
        let e = Expert {
            gate: matrix(0.5),
            up: matrix(2.0),
            down: matrix(0.25),
        };
        assert_eq!(
            [e.gate.input_scale, e.up.input_scale, e.down.input_scale],
            [0.; 3]
        );
        assert_eq!(
            [e.gate.scale2, e.up.scale2, e.down.scale2],
            [0.5, 2.0, 0.25]
        );
    }

    #[test]
    fn rejects_bad_matrix_metadata_before_upload() {
        let p = std::ptr::dangling::<u64>().cast::<u8>();
        for s in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            assert!(Matrix::new(base(), p, 524288, p, 65536, s).is_err());
        }
        let matrix = |w, s| Matrix::new(base(), w, 524288, s, 65536, 1.0);
        assert!(Matrix::new(base(), p, 524287, p, 65536, 1.0).is_err());
        assert!(Matrix::new(base(), p, 524288, p, 65535, 1.0).is_err());
        assert!(matrix(p.wrapping_add(1), p).is_err());
        assert!(matrix(p.wrapping_add(4), p).is_err());
        assert!(matrix(p, std::ptr::null()).is_err());
        assert!(matrix(std::ptr::null(), p).is_err());
    }

    #[test]
    fn validates_grid_bounds_before_size_arithmetic() {
        for (experts, tokens, topk) in [
            (0, 1, 1),
            (4097, 1, 1),
            (1, 0, 1),
            (1, 65536, 1),
            (1, 1, 0),
            (1, 1, 33),
            (1, usize::MAX, 8),
        ] {
            assert!(DecodeShape::new(base(), experts, tokens, topk).is_err());
        }
        let shape = DecodeShape::new(base(), 256, 65535, 8).unwrap();
        assert_eq!(shape.scratch_bytes(), 65535 * 8 * 512 * 4);
        assert!(DecodeShape::new(base(), 4096, 1, 32).is_ok());
        assert!(DecodeShape::new(base(), 1, 1, 1).is_ok());
    }

    #[test]
    fn masked_routes_still_reserve_slots() {
        let shape = DecodeShape::new(base(), 1, 3, 32).unwrap();
        assert_eq!(shape.table_bytes(), size_of::<Expert>());
        assert_eq!(shape.route_bytes(), 3 * 32 * 4);
        assert_eq!(shape.scratch_bytes(), 3 * 32 * 512 * 4);
    }

    #[test]
    fn each_decode_buffer_must_cover_the_batch() {
        let shape = DecodeShape::new(base(), 4, 2, 3).unwrap();
        let required = [4 * size_of::<Expert>(), 16384, 24, 24, 12288, 16384];
        assert!(shape.check_sizes(required).is_ok());
        assert!(shape.check_sizes(required.map(|n| n + 4)).is_ok());
        for i in 0..required.len() {
            let mut short = required;
            short[i] -= 1;
            assert!(shape.check_sizes(short).is_err());
        }
    }
}
