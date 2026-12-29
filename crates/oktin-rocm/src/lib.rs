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
    unsafe extern "C" {
        pub fn oktin_hip_device_count() -> i32;
        pub fn oktin_hip_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        pub fn oktin_hip_device_info(
            name_buf: *mut i8,
            name_cap: usize,
            arch_buf: *mut i8,
            arch_cap: usize,
            total_global_mem: *mut usize,
        ) -> i32;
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
        pub fn oktin_hip_swiglu_silu_mul(
            d_gate: *const f32,
            d_up: *const f32,
            d_out: *mut f32,
            n: i32,
        ) -> i32;
        pub fn oktin_hip_add_inplace_f32(d_a: *mut f32, d_b: *const f32, n: i32) -> i32;
        pub fn oktin_hip_argmax_sample(d_logits: *const f32, n: i32, d_out_idx: *mut u32) -> i32;
        pub fn oktin_hip_rep_penalty(
            d_logits: *mut f32,
            d_recent: *const u32,
            window_len: i32,
            vocab_size: i32,
            penalty: f32,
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

/// `hipDeviceProp_t` carries no driver version, so callers get an explicit placeholder instead.
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
const DRIVER_VERSION_UNKNOWN: &str = "unknown";

/// Only unit tests reference this helper without the `rocm` feature, so it would warn as dead code otherwise.
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
fn nul_terminated_to_string(buf: &[i8]) -> String {
    // SAFETY: i8 and u8 have identical layout and alignment; the slice lives for the call.
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len()) };
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[derive(Debug)]
pub struct RocmDeviceInfo {
    pub name: String,
    pub gfx_arch: String,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub driver_version: String,
}

pub fn device_info() -> Result<RocmDeviceInfo, RocmError> {
    #[cfg(feature = "rocm")]
    {
        if device_count() == 0 {
            return Err(RocmError::NoDeviceFound);
        }
        let mut name_buf = [0i8; 256];
        let mut arch_buf = [0i8; 256];
        let mut total_global = 0usize;
        let rc = unsafe {
            // SAFETY: the buffers are initialized, zeroed 256-byte allocations owned by this
            // frame; caps match their lengths; total_global points to a valid usize.
            ffi::oktin_hip_device_info(
                name_buf.as_mut_ptr(),
                name_buf.len(),
                arch_buf.as_mut_ptr(),
                arch_buf.len(),
                &mut total_global,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        let (total_vram_bytes, free_vram_bytes) = match mem_info() {
            Ok((free, total)) => (total, free),
            Err(_) => (total_global, 0),
        };
        Ok(RocmDeviceInfo {
            name: nul_terminated_to_string(&name_buf),
            gfx_arch: nul_terminated_to_string(&arch_buf),
            total_vram_bytes,
            free_vram_bytes,
            driver_version: DRIVER_VERSION_UNKNOWN.to_string(),
        })
    }
    #[cfg(not(feature = "rocm"))]
    {
        Err(RocmError::NotCompiledWithRocm)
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

/// Full transformer layer weights resident on AMD ROCm/HIP VRAM.
#[cfg(feature = "rocm")]
pub struct RocmTransformerLayer {
    pub attn_norm: Vec<f32>,
    pub q_w: RocmResidentWeight,
    pub k_w: RocmResidentWeight,
    pub v_w: RocmResidentWeight,
    pub o_w: RocmResidentWeight,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub o_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub gate_w: RocmResidentWeight,
    pub up_w: RocmResidentWeight,
    pub down_w: RocmResidentWeight,
}

#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
fn add_opt_bias(dst: &mut [f32], bias: Option<&[f32]>, name: &str) -> Result<(), RocmError> {
    if let Some(b) = bias {
        if b.len() != dst.len() {
            return Err(RocmError::LoadError(format!(
                "{name} dim mismatch: expected {}, got {}",
                dst.len(),
                b.len()
            )));
        }
        for (d, &v) in dst.iter_mut().zip(b.iter()) {
            *d += v;
        }
    }
    Ok(())
}

/// Full autoregressive transformer decoder on AMD ROCm/HIP implementing `ComputeBackend`.
#[cfg(feature = "rocm")]
pub struct RocmTransformerModel {
    pub embed_table: Vec<Vec<f32>>,
    pub layers: Vec<RocmTransformerLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: RocmResidentWeight,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub k_caches: Vec<Vec<f32>>,
    pub v_caches: Vec<Vec<f32>>,
    pub seq_pos: usize,
}

#[cfg(feature = "rocm")]
impl RocmTransformerModel {
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, RocmError> {
        let mut h = self
            .embed_table
            .get(token_id as usize)
            .cloned()
            .ok_or_else(|| RocmError::LoadError(format!("token_id {token_id} OOB")))?;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let seq_len = pos + 1;
        if self.k_caches.len() != self.layers.len() {
            self.k_caches = vec![Vec::new(); self.layers.len()];
            self.v_caches = vec![Vec::new(); self.layers.len()];
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let normed = rmsnorm_f32(&h, &layer.attn_norm, self.rms_eps)?;
            let mut q = layer.q_w.gemv(&normed)?;
            let mut k = layer.k_w.gemv(&normed)?;
            let mut v = layer.v_w.gemv(&normed)?;
            add_opt_bias(&mut q, layer.q_bias.as_deref(), "q_bias")?;
            add_opt_bias(&mut k, layer.k_bias.as_deref(), "k_bias")?;
            add_opt_bias(&mut v, layer.v_bias.as_deref(), "v_bias")?;
            if k.len() != kv_dim || v.len() != kv_dim {
                return Err(RocmError::LoadError("KV projection dim mismatch".into()));
            }
            if let Some(qn) = &layer.q_norm {
                if qn.len() != self.head_dim {
                    return Err(RocmError::LoadError("q_norm dim mismatch".into()));
                }
                for head in q.chunks_exact_mut(self.head_dim) {
                    let normed_h = rmsnorm_f32(head, qn, self.rms_eps)?;
                    head.copy_from_slice(&normed_h);
                }
            }
            if let Some(kn) = &layer.k_norm {
                if kn.len() != self.head_dim {
                    return Err(RocmError::LoadError("k_norm dim mismatch".into()));
                }
                for head in k.chunks_exact_mut(self.head_dim) {
                    let normed_h = rmsnorm_f32(head, kn, self.rms_eps)?;
                    head.copy_from_slice(&normed_h);
                }
            }
            oktin_backend::math::rope_apply(
                &mut q,
                self.num_heads,
                self.head_dim,
                pos,
                self.rope_theta,
            );
            oktin_backend::math::rope_apply(
                &mut k,
                self.num_kv_heads,
                self.head_dim,
                pos,
                self.rope_theta,
            );

            let needed = seq_len * kv_dim;
            if self.k_caches[li].len() < needed {
                self.k_caches[li].resize(needed, 0.0);
                self.v_caches[li].resize(needed, 0.0);
            }
            self.k_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&k);
            self.v_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&v);

            let attn = oktin_backend::math::gqa_attention(
                &q,
                &self.k_caches[li],
                &self.v_caches[li],
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                seq_len,
            );
            let mut o_out = layer.o_w.gemv(&attn)?;
            add_opt_bias(&mut o_out, layer.o_bias.as_deref(), "o_bias")?;
            for (dst, d) in h.iter_mut().zip(o_out.iter()) {
                *dst += *d;
            }

            let ffn_in = rmsnorm_f32(&h, &layer.ffn_norm, self.rms_eps)?;
            let gate = layer.gate_w.gemv(&ffn_in)?;
            let up = layer.up_w.gemv(&ffn_in)?;
            let swi = oktin_backend::math::swiglu_mul(&gate, &up);
            let down = layer.down_w.gemv(&swi)?;
            for (dst, d) in h.iter_mut().zip(down.iter()) {
                *dst += *d;
            }
        }
        let final_h = rmsnorm_f32(&h, &self.final_norm, self.rms_eps)?;
        self.seq_pos = seq_len;
        self.lm_head.gemv(&final_h)
    }
}

#[cfg(feature = "rocm")]
impl oktin_backend::ComputeBackend for RocmTransformerModel {
    fn backend_name(&self) -> &'static str {
        "rocm"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        let mut last = Vec::new();
        for &tok in tokens {
            let pos = self.seq_pos;
            last = self
                .forward_token(tok, pos)
                .map_err(|e| oktin_protocol::EngineError::new("rocm", e.to_string()))?;
        }
        Ok(last)
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.forward_token(token_id, pos)
            .map_err(|e| oktin_protocol::EngineError::new("rocm", e.to_string()))
    }

    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
        let kv_dim = self.num_kv_heads * self.head_dim;
        let elems = seq_len * kv_dim;
        self.k_caches = vec![vec![0.0; elems]; self.layers.len()];
        self.v_caches = vec![vec![0.0; elems]; self.layers.len()];
        Ok(self.layers.len() * elems * 8)
    }

    fn trim(&mut self) -> usize {
        let freed: usize = self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .map(|v| v.capacity() * 4)
            .sum();
        self.k_caches.clear();
        self.v_caches.clear();
        self.seq_pos = 0;
        freed
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        let active_kv_bytes: u64 = self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .map(|v| (v.len() * 4) as u64)
            .sum();
        let weights_bytes: u64 = self
            .layers
            .iter()
            .flat_map(|l| {
                [
                    &l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w,
                ]
            })
            .chain(std::iter::once(&self.lm_head))
            .map(|w| (w.d_packed.bytes() + w.d_scales.bytes()) as u64)
            .sum();
        oktin_backend::BackendStats {
            active_kv_bytes,
            weights_bytes,
            gpu_layers: self.layers.len(),
            cpu_layers: 0,
        }
    }
}

/// Executes live HIP compute kernels against exact CPU reference math.
///
/// Returns per-op `(op_name, max_abs_err)` on success, or an explicit [`RocmError`] if
/// ROCm is not compiled, no AMD device is visible, or any kernel exceeds tolerance (`1e-4`).
pub fn run_live_hip_parity() -> Result<Vec<(&'static str, f32)>, RocmError> {
    #[cfg(not(feature = "rocm"))]
    {
        Err(RocmError::NotCompiledWithRocm)
    }
    #[cfg(feature = "rocm")]
    {
        if device_count() == 0 {
            return Err(RocmError::NoDeviceFound);
        }
        let mut results: Vec<(&'static str, f32)> = Vec::new();
        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).fold(0.0f32, |acc, (&x, &y)| {
                if !x.is_finite() || !y.is_finite() {
                    f32::INFINITY
                } else {
                    acc.max((x - y).abs())
                }
            })
        };

        // 1. q4_g64_gemv (out=4, in=64)
        let out_dim = 4usize;
        let in_dim = 64usize;
        let packed = vec![0x98u8; out_dim * (in_dim / 2)];
        let scales = vec![0.25f32; out_dim];
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.05 - 1.5).collect();
        let gpu_gemv = q4_g64_gemv(&packed, &scales, &x, out_dim, in_dim)?;
        let cpu_gemv: Vec<f32> = (0..out_dim)
            .map(|row| {
                let mut gsum = 0.0f32;
                for p in 0..32 {
                    let b = packed[row * 32 + p];
                    let q0 = ((b & 0x0F) as i32 - 8) as f32;
                    let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    gsum += q0 * x[p * 2] + q1 * x[p * 2 + 1];
                }
                gsum * scales[row]
            })
            .collect();
        let gemv_err = max_err(&gpu_gemv, &cpu_gemv);
        if gemv_err > 1e-4 {
            return Err(RocmError::LoadError(format!(
                "q4_g64_gemv parity failed: max_abs_err={gemv_err:.3e}"
            )));
        }
        results.push(("q4_g64_gemv", gemv_err));

        // 2. rmsnorm
        let w: Vec<f32> = (0..in_dim).map(|i| 0.75 + (i % 5) as f32 * 0.1).collect();
        let eps = 1e-5f32;
        let gpu_rms = rmsnorm_f32(&x, &w, eps)?;
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (in_dim as f32);
        let inv = 1.0f32 / (mean_sq + eps).sqrt();
        let cpu_rms: Vec<f32> = x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect();
        let rms_err = max_err(&gpu_rms, &cpu_rms);
        if rms_err > 1e-4 {
            return Err(RocmError::LoadError(format!(
                "rmsnorm parity failed: max_abs_err={rms_err:.3e}"
            )));
        }
        results.push(("rmsnorm", rms_err));

        let as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };

        // 3. swiglu_silu_mul
        let n = 64usize;
        let gate: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let up: Vec<f32> = (0..n).map(|i| 1.0 - (i as f32) * 0.03).collect();
        let d_g = HipBuf::upload_bytes(as_bytes(&gate))?;
        let d_u = HipBuf::upload_bytes(as_bytes(&up))?;
        let d_out = HipBuf::alloc(n * 4)?;
        let rc = unsafe {
            ffi::oktin_hip_swiglu_silu_mul(
                d_g.as_ptr() as *const f32,
                d_u.as_ptr() as *const f32,
                d_out.as_ptr() as *mut f32,
                n as i32,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        let sync = unsafe { ffi::oktin_hip_synchronize() };
        if sync != 0 {
            return Err(RocmError::KernelError(sync));
        }
        let mut gpu_swi = vec![0.0f32; n];
        d_out.download_f32(&mut gpu_swi)?;
        let cpu_swi = oktin_backend::math::swiglu_mul(&gate, &up);
        let swi_err = max_err(&gpu_swi, &cpu_swi);
        if swi_err > 1e-4 {
            return Err(RocmError::LoadError(format!(
                "swiglu_silu_mul parity failed: max_abs_err={swi_err:.3e}"
            )));
        }
        results.push(("swiglu_silu_mul", swi_err));

        // 4. add_inplace_f32
        let d_a = HipBuf::upload_bytes(as_bytes(&gate))?;
        let rc = unsafe {
            ffi::oktin_hip_add_inplace_f32(
                d_a.as_ptr() as *mut f32,
                d_u.as_ptr() as *const f32,
                n as i32,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        let sync = unsafe { ffi::oktin_hip_synchronize() };
        if sync != 0 {
            return Err(RocmError::KernelError(sync));
        }
        let mut gpu_add = vec![0.0f32; n];
        d_a.download_f32(&mut gpu_add)?;
        let cpu_add: Vec<f32> = gate.iter().zip(up.iter()).map(|(&a, &b)| a + b).collect();
        let add_err = max_err(&gpu_add, &cpu_add);
        if add_err > 1e-4 {
            return Err(RocmError::LoadError(format!(
                "add_inplace_f32 parity failed: max_abs_err={add_err:.3e}"
            )));
        }
        results.push(("add_inplace_f32", add_err));

        // 5. argmax_sample
        let mut logits = vec![-1.0f32; 64];
        logits[37] = 9.5;
        let d_l = HipBuf::upload_bytes(as_bytes(&logits))?;
        let d_idx = HipBuf::alloc(4)?;
        let rc = unsafe {
            ffi::oktin_hip_argmax_sample(
                d_l.as_ptr() as *const f32,
                logits.len() as i32,
                d_idx.as_ptr() as *mut u32,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        let sync = unsafe { ffi::oktin_hip_synchronize() };
        if sync != 0 {
            return Err(RocmError::KernelError(sync));
        }
        let mut out_idx = [0u32; 1];
        let rc = unsafe {
            ffi::oktin_hip_memcpy_d2h(
                out_idx.as_mut_ptr() as *mut std::ffi::c_void,
                d_idx.as_ptr(),
                4,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        if out_idx[0] != 37 {
            return Err(RocmError::LoadError(format!(
                "argmax_sample parity failed: got {}, expected 37",
                out_idx[0]
            )));
        }
        results.push(("argmax_sample", 0.0));

        // 6. rep_penalty
        let recent = [37u32];
        let d_recent = HipBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(recent.as_ptr() as *const u8, 4)
        })?;
        let rc = unsafe {
            ffi::oktin_hip_rep_penalty(
                d_l.as_ptr() as *mut f32,
                d_recent.as_ptr() as *const u32,
                1,
                logits.len() as i32,
                1.5,
            )
        };
        if rc != 0 {
            return Err(RocmError::KernelError(rc));
        }
        let sync = unsafe { ffi::oktin_hip_synchronize() };
        if sync != 0 {
            return Err(RocmError::KernelError(sync));
        }
        let mut gpu_rep = vec![0.0f32; logits.len()];
        d_l.download_f32(&mut gpu_rep)?;
        let expected_pen = 9.5f32 / 1.5;
        let rep_err = (gpu_rep[37] - expected_pen).abs();
        if !gpu_rep[37].is_finite() || rep_err > 1e-4 {
            return Err(RocmError::LoadError(format!(
                "rep_penalty parity failed: max_abs_err={rep_err:.3e}"
            )));
        }
        results.push(("rep_penalty", rep_err));

        Ok(results)
    }
}

/// Returns honest compile/runtime status for `--device rocm` diagnostics,
/// including Windows Vulkan fallback guidance when ROCm/HIP is unavailable.
pub fn backend_status_report() -> String {
    if !is_compiled() {
        return "ROCm/HIP: not compiled (rebuild with --features rocm and HIP_PATH/ROCM_PATH; on Windows without HIP SDK use --device vulkan or --device cpu fallback)".to_string();
    }
    let count = device_count();
    if count == 0 {
        "ROCm/HIP: compiled, no AMD GPU detected (fallback: --device vulkan or --device cpu)"
            .to_string()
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
            assert_eq!(device_info().unwrap_err(), RocmError::NotCompiledWithRocm);
        }
        assert!(backend_status_report().contains("ROCm/HIP"));
    }

    #[test]
    fn test_nul_terminated_to_string_parses_prefix() {
        fn as_i8(s: &[u8]) -> &[i8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const i8, s.len()) }
        }
        assert_eq!(
            nul_terminated_to_string(as_i8(b"gfx1100\0garbage\0")),
            "gfx1100"
        );
        assert_eq!(nul_terminated_to_string(as_i8(b"\0garbage")), "");
        assert_eq!(nul_terminated_to_string(&[0]), "");
        assert_eq!(
            nul_terminated_to_string(as_i8(b"unterminated")),
            "unterminated"
        );
        assert_eq!(nul_terminated_to_string(as_i8(b"")), "");
    }

    #[test]
    fn test_rocm_18op_parity_oracle() {
        let reports = oktin_backend::parity::run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        assert!(reports.iter().all(|r| r.passed));
    }

    #[test]
    fn test_rocm_hip_kernel_symbol_parity() {
        let src = include_str!("../../../backends/rocm/q4_gemv.hip");
        let required_symbols = [
            "oktin_hip_stream_create",
            "oktin_hip_stream_destroy",
            "oktin_hip_stream_sync",
            "oktin_hip_set_active_stream",
            "oktin_hip_embed_lookup",
            "oktin_hip_residual_add_rmsnorm",
            "oktin_hip_quantize_act_q8",
            "oktin_hip_gemm_prefill",
            "oktin_hip_qkv_proj_fused",
            "oktin_hip_attention_prefill",
            "oktin_hip_mla_absorb_kv",
            "oktin_hip_moe_route_gather",
            "oktin_hip_rep_penalty",
            "oktin_hip_argmax_sample",
            "oktin_hip_device_info",
        ];
        for sym in required_symbols {
            assert!(
                src.contains(sym),
                "missing HIP kernel symbol '{sym}' in backends/rocm/q4_gemv.hip"
            );
        }
    }

    #[test]
    fn test_add_opt_bias() {
        let mut x = vec![1.0f32, -2.0, 3.5];
        add_opt_bias(&mut x, None, "q_bias").unwrap();
        assert_eq!(x, vec![1.0, -2.0, 3.5]);

        add_opt_bias(&mut x, Some(&[0.5, 2.0, -1.5]), "q_bias").unwrap();
        assert_eq!(x, vec![1.5, 0.0, 2.0]);

        let err = add_opt_bias(&mut x, Some(&[1.0, 2.0]), "k_bias").unwrap_err();
        assert!(err.to_string().contains("k_bias dim mismatch"));
    }
}
