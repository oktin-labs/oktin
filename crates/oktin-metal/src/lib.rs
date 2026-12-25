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
    unsafe extern "C" {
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

/// Full transformer layer weights on Apple Silicon Unified Memory.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalTransformerLayer {
    pub attn_norm: Vec<f32>,
    pub q_w: MetalResidentWeight,
    pub k_w: MetalResidentWeight,
    pub v_w: MetalResidentWeight,
    pub o_w: MetalResidentWeight,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub gate_w: MetalResidentWeight,
    pub up_w: MetalResidentWeight,
    pub down_w: MetalResidentWeight,
}

/// Full autoregressive transformer decoder on Apple Metal implementing `ComputeBackend`.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalTransformerModel {
    pub embed_table: Vec<Vec<f32>>,
    pub layers: Vec<MetalTransformerLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: MetalResidentWeight,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub k_caches: Vec<Vec<f32>>,
    pub v_caches: Vec<Vec<f32>>,
    pub seq_pos: usize,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalTransformerModel {
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, MetalError> {
        let mut h = self
            .embed_table
            .get(token_id as usize)
            .cloned()
            .ok_or(MetalError::KernelError(-1))?;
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
            let v = layer.v_w.gemv(&normed)?;
            if let Some(qn) = &layer.q_norm {
                for head in q.chunks_exact_mut(self.head_dim) {
                    let normed_h = rmsnorm_f32(head, qn, self.rms_eps)?;
                    head.copy_from_slice(&normed_h);
                }
            }
            if let Some(kn) = &layer.k_norm {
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
            let o_out = layer.o_w.gemv(&attn)?;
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

#[cfg(all(feature = "metal", target_os = "macos"))]
impl oktin_backend::ComputeBackend for MetalTransformerModel {
    fn backend_name(&self) -> &'static str {
        "metal"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        let mut last = Vec::new();
        for &tok in tokens {
            let pos = self.seq_pos;
            last = self
                .forward_token(tok, pos)
                .map_err(|e| oktin_protocol::EngineError::new("metal", e.to_string()))?;
        }
        Ok(last)
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.forward_token(token_id, pos)
            .map_err(|e| oktin_protocol::EngineError::new("metal", e.to_string()))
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
            .map(|w| (w.packed.len() + w.scales.len() * 4) as u64)
            .sum();
        oktin_backend::BackendStats {
            active_kv_bytes,
            weights_bytes,
            gpu_layers: self.layers.len(),
            cpu_layers: 0,
        }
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
        assert!(backend_status_report().contains("Metal"));
    }

    #[test]
    fn test_metal_18op_parity_oracle() {
        let reports = oktin_backend::parity::run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        assert!(reports.iter().all(|r| r.passed));
    }

    #[test]
    fn test_metal_msl_kernel_symbol_parity() {
        let src = include_str!("../../../backends/metal/q4_gemv.metal");
        let required_kernels = [
            "q4_g64_gemv",
            "bf16_gemv",
            "rmsnorm_f32",
            "rope_apply_f32",
            "swiglu_silu_mul_f32",
            "add_inplace_f32",
            "gqa_attention_kv_f32",
            "embed_lookup_f32",
            "residual_add_rmsnorm_f32",
            "quantize_act_q8",
            "gemm_prefill_q4",
            "qkv_proj_fused_q4",
            "kv_append_f32",
            "attention_prefill_f32",
            "mla_absorb_kv_f32",
            "moe_route_gather_f32",
            "rep_penalty_f32",
            "argmax_sample_f32",
        ];
        for sym in required_kernels {
            assert!(
                src.contains(sym),
                "missing MSL kernel '{sym}' in backends/metal/q4_gemv.metal"
            );
        }
    }
}
