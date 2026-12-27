#[cfg(feature = "audio")]
pub mod audio;
pub mod bitnet_158;
pub mod cpu_engine;
pub mod flash_stream;
pub mod grammar;
pub mod kv_sink;
pub mod kv_turbo;
pub mod linear_attn;
pub mod moe_cache;
pub mod runtime;
pub mod speculative;
#[cfg(feature = "vision")]
pub mod vision;

pub use cpu_engine::{CpuLayer, CpuModelConfig, CpuResidentEngine, Rope};

use oktin_hw::HardwareProfile;
use oktin_hw::governor::read_psi_memory;
use oktin_kv::{KvBlockRole, KvCacheManager, KvQuantization};
use oktin_loader::{AdviceHint, MappedModel, ModelFormatLoader, TensorDtype, TensorEntry};
use std::fmt;

type LayerKvPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_f32_avx2(row_bytes: &[u8], vec: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX2+FMA support; loop bounds clamp `i` within `n = vec.len().min(row_bytes.len() / 2)`.
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 2);
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        let raw_ptr = row_bytes.as_ptr();
        let vec_ptr = vec.as_ptr();

        while i + 8 <= n {
            let halfs = _mm_loadu_si128(raw_ptr.add(i * 2) as *const __m128i);
            let ints = _mm256_cvtepu16_epi32(halfs);
            let shifted = _mm256_slli_epi32(ints, 16);
            let w_ps = _mm256_castsi256_ps(shifted);
            let v_ps = _mm256_loadu_ps(vec_ptr.add(i));
            acc = _mm256_fmadd_ps(w_ps, v_ps, acc);
            i += 8;
        }

        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
        while i < n {
            let b0 = *raw_ptr.add(i * 2);
            let b1 = *raw_ptr.add(i * 2 + 1);
            sum += bf16_to_f32(u16::from_le_bytes([b0, b1])) * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

/// 4-row unrolled BF16 dot product sharing each activation load across 4 weight rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_4rows_avx2(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    vec: &[f32],
    out4: &mut [f32; 4],
) {
    // SAFETY: Caller guarantees AVX2+FMA support and `data.len() >= (r0 + 4) * in_dim * 2`; `i` stays `< n = vec.len().min(in_dim)`.
    unsafe {
        use std::arch::x86_64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let p0 = base.add(r0 * stride);
        let p1 = base.add((r0 + 1) * stride);
        let p2 = base.add((r0 + 2) * stride);
        let p3 = base.add((r0 + 3) * stride);
        let vp = vec.as_ptr();
        let n = vec.len().min(in_dim);
        let mut i = 0usize;
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        while i + 8 <= n {
            let v_ps = _mm256_loadu_ps(vp.add(i));
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(p0.add(i * 2) as *const __m128i)),
                16,
            ));
            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(p1.add(i * 2) as *const __m128i)),
                16,
            ));
            let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(p2.add(i * 2) as *const __m128i)),
                16,
            ));
            let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(p3.add(i * 2) as *const __m128i)),
                16,
            ));
            a0 = _mm256_fmadd_ps(w0, v_ps, a0);
            a1 = _mm256_fmadd_ps(w1, v_ps, a1);
            a2 = _mm256_fmadd_ps(w2, v_ps, a2);
            a3 = _mm256_fmadd_ps(w3, v_ps, a3);
            i += 8;
        }
        let hsum = |acc: __m256| {
            let mut b = [0.0f32; 8];
            _mm256_storeu_ps(b.as_mut_ptr(), acc);
            b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + b[7]
        };
        let mut s = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
        let ptrs = [p0, p1, p2, p3];
        while i < n {
            let xv = *vp.add(i);
            for k in 0..4 {
                let p = ptrs[k];
                s[k] += bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)])) * xv;
            }
            i += 1;
        }
        *out4 = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_bf16_4rows_avx512(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    vec: &[f32],
    out4: &mut [f32; 4],
) {
    // SAFETY: Caller guarantees AVX-512F support and `data.len() >= (r0 + 4) * in_dim * 2`; `i` stays `< n = vec.len().min(in_dim)`.
    unsafe {
        use std::arch::x86_64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let p0 = base.add(r0 * stride);
        let p1 = base.add((r0 + 1) * stride);
        let p2 = base.add((r0 + 2) * stride);
        let p3 = base.add((r0 + 3) * stride);
        let vp = vec.as_ptr();
        let n = vec.len().min(in_dim);
        let mut i = 0usize;
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        while i + 16 <= n {
            let v_ps = _mm512_loadu_ps(vp.add(i));
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(p0.add(i * 2) as *const __m256i)),
                16,
            ));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(p1.add(i * 2) as *const __m256i)),
                16,
            ));
            let w2 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(p2.add(i * 2) as *const __m256i)),
                16,
            ));
            let w3 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(p3.add(i * 2) as *const __m256i)),
                16,
            ));
            a0 = _mm512_fmadd_ps(w0, v_ps, a0);
            a1 = _mm512_fmadd_ps(w1, v_ps, a1);
            a2 = _mm512_fmadd_ps(w2, v_ps, a2);
            a3 = _mm512_fmadd_ps(w3, v_ps, a3);
            i += 16;
        }
        let mut s = [
            _mm512_reduce_add_ps(a0),
            _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2),
            _mm512_reduce_add_ps(a3),
        ];
        let ptrs = [p0, p1, p2, p3];
        while i < n {
            let xv = *vp.add(i);
            for k in 0..4 {
                let p = ptrs[k];
                s[k] += bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)])) * xv;
            }
            i += 1;
        }
        *out4 = s;
    }
}

pub(crate) fn dot_bf16_4rows(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    vec: &[f32],
    out4: &mut [f32; 4],
) {
    let needed = (r0.saturating_add(4))
        .saturating_mul(in_dim)
        .saturating_mul(2);
    assert!(
        data.len() >= needed,
        "dot_bf16_4rows out of bounds: data.len()={} < {needed}",
        data.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected and `data.len() >= (r0 + 4) * in_dim * 2` asserted above.
            unsafe { dot_bf16_4rows_avx512(data, r0, in_dim, vec, out4) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected and `data.len() >= (r0 + 4) * in_dim * 2` asserted above.
            unsafe { dot_bf16_4rows_avx2(data, r0, in_dim, vec, out4) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu_engine::has_aarch64_neon() {
            // SAFETY: NEON detected and `data.len() >= (r0 + 4) * in_dim * 2` asserted above.
            unsafe { dot_bf16_4rows_neon(data, r0, in_dim, vec, out4) };
            return;
        }
    }
    let stride = in_dim * 2;
    for (k, dst) in out4.iter_mut().enumerate() {
        let off = (r0 + k) * stride;
        *dst = dot_bf16_row(&data[off..off + stride], vec);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_f32_avx2(row_bytes: &[u8], vec: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX2+FMA support; loop bounds clamp `i` within `n = vec.len().min(row_bytes.len() / 4)`.
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 4);
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        let raw_ptr = row_bytes.as_ptr() as *const f32;
        let vec_ptr = vec.as_ptr();

        while i + 8 <= n {
            let w_ps = _mm256_loadu_ps(raw_ptr.add(i));
            let v_ps = _mm256_loadu_ps(vec_ptr.add(i));
            acc = _mm256_fmadd_ps(w_ps, v_ps, acc);
            i += 8;
        }

        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
        while i < n {
            let b_off = i * 4;
            let w = f32::from_le_bytes([
                row_bytes[b_off],
                row_bytes[b_off + 1],
                row_bytes[b_off + 2],
                row_bytes[b_off + 3],
            ]);
            sum += w * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_bf16_f32_avx512(row_bytes: &[u8], vec: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX-512F support; loop bounds clamp `i` within `n = vec.len().min(row_bytes.len() / 2)`.
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 2);
        let mut i = 0usize;
        let mut acc = _mm512_setzero_ps();
        let raw_ptr = row_bytes.as_ptr();
        let vec_ptr = vec.as_ptr();

        while i + 16 <= n {
            let halfs = _mm256_loadu_si256(raw_ptr.add(i * 2) as *const __m256i);
            let ints = _mm512_cvtepu16_epi32(halfs);
            let shifted = _mm512_slli_epi32(ints, 16);
            let w_ps = _mm512_castsi512_ps(shifted);
            let v_ps = _mm512_loadu_ps(vec_ptr.add(i));
            acc = _mm512_fmadd_ps(w_ps, v_ps, acc);
            i += 16;
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            let b0 = *raw_ptr.add(i * 2);
            let b1 = *raw_ptr.add(i * 2 + 1);
            sum += bf16_to_f32(u16::from_le_bytes([b0, b1])) * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_f32_avx512(row_bytes: &[u8], vec: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX-512F support; loop bounds clamp `i` within `n = vec.len().min(row_bytes.len() / 4)`.
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 4);
        let mut i = 0usize;
        let mut acc = _mm512_setzero_ps();
        let raw_ptr = row_bytes.as_ptr() as *const f32;
        let vec_ptr = vec.as_ptr();

        while i + 16 <= n {
            let w_ps = _mm512_loadu_ps(raw_ptr.add(i));
            let v_ps = _mm512_loadu_ps(vec_ptr.add(i));
            acc = _mm512_fmadd_ps(w_ps, v_ps, acc);
            i += 16;
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            let b_off = i * 4;
            let w = f32::from_le_bytes([
                row_bytes[b_off],
                row_bytes[b_off + 1],
                row_bytes[b_off + 2],
                row_bytes[b_off + 3],
            ]);
            sum += w * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_f32_neon(row_bytes: &[u8], vec: &[f32]) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let n = vec.len().min(row_bytes.len() / 2);
        let mut i = 0usize;
        let mut acc = vdupq_n_f32(0.0);
        let raw_ptr = row_bytes.as_ptr();
        let vec_ptr = vec.as_ptr();

        while i + 4 <= n {
            let bytes = vld1_u8(raw_ptr.add(i * 2));
            let halfs = vreinterpret_u16_u8(bytes);
            let ints = vmovl_u16(halfs);
            let shifted = vshlq_n_u32::<16>(ints);
            let w_ps = vreinterpretq_f32_u32(shifted);
            let v_ps = vld1q_f32(vec_ptr.add(i));
            acc = vfmaq_f32(acc, w_ps, v_ps);
            i += 4;
        }

        let mut sum = vaddvq_f32(acc);
        while i < n {
            let b0 = *raw_ptr.add(i * 2);
            let b1 = *raw_ptr.add(i * 2 + 1);
            sum += bf16_to_f32(u16::from_le_bytes([b0, b1])) * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_4rows_neon(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    vec: &[f32],
    out4: &mut [f32; 4],
) {
    unsafe {
        use std::arch::aarch64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let p0 = base.add(r0 * stride);
        let p1 = base.add((r0 + 1) * stride);
        let p2 = base.add((r0 + 2) * stride);
        let p3 = base.add((r0 + 3) * stride);
        let vp = vec.as_ptr();
        let n = vec.len().min(in_dim);
        let mut i = 0usize;
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);

        while i + 4 <= n {
            let v_ps = vld1q_f32(vp.add(i));
            let w0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(p0.add(i * 2)),
            ))));
            let w1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(p1.add(i * 2)),
            ))));
            let w2 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(p2.add(i * 2)),
            ))));
            let w3 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(p3.add(i * 2)),
            ))));
            a0 = vfmaq_f32(a0, w0, v_ps);
            a1 = vfmaq_f32(a1, w1, v_ps);
            a2 = vfmaq_f32(a2, w2, v_ps);
            a3 = vfmaq_f32(a3, w3, v_ps);
            i += 4;
        }

        let mut s = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        let ptrs = [p0, p1, p2, p3];
        while i < n {
            let xv = *vp.add(i);
            for k in 0..4 {
                let p = ptrs[k];
                s[k] += bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)])) * xv;
            }
            i += 1;
        }
        *out4 = s;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_f32_neon(row_bytes: &[u8], vec: &[f32]) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let n = vec.len().min(row_bytes.len() / 4);
        let mut i = 0usize;
        let mut acc = vdupq_n_f32(0.0);
        let raw_ptr = row_bytes.as_ptr();
        let vec_ptr = vec.as_ptr();

        while i + 4 <= n {
            let w_ps = vreinterpretq_f32_u8(vld1q_u8(raw_ptr.add(i * 4)));
            let v_ps = vld1q_f32(vec_ptr.add(i));
            acc = vfmaq_f32(acc, w_ps, v_ps);
            i += 4;
        }

        let mut sum = vaddvq_f32(acc);
        while i < n {
            let b_off = i * 4;
            let w = f32::from_le_bytes([
                row_bytes[b_off],
                row_bytes[b_off + 1],
                row_bytes[b_off + 2],
                row_bytes[b_off + 3],
            ]);
            sum += w * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

mod math_ops;
pub use math_ops::*;

#[derive(Debug)]
pub enum CoreError {
    EmptyPrompt,
    ModelSliceError(String),
    PreFlightBudgetExceeded {
        estimated_mb: u64,
        budget_mb: u64,
        suggestion: &'static str,
    },
    MemoryPressureThrottled {
        psi_avg10: f64,
        threshold: f64,
    },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::EmptyPrompt => write!(f, "prompt tokens cannot be empty"),
            CoreError::ModelSliceError(msg) => write!(f, "model slice error: {msg}"),
            CoreError::PreFlightBudgetExceeded {
                estimated_mb,
                budget_mb,
                suggestion,
            } => write!(
                f,
                "pre-flight rejected: estimated memory {estimated_mb} MB exceeds budget {budget_mb} MB. Suggestion: {suggestion}"
            ),
            CoreError::MemoryPressureThrottled {
                psi_avg10,
                threshold,
            } => write!(
                f,
                "OS memory pressure high (PSI avg10={psi_avg10:.2}% >= threshold {threshold:.2}%)"
            ),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<CoreError> for oktin_protocol::EngineError {
    fn from(err: CoreError) -> Self {
        let code = match &err {
            CoreError::EmptyPrompt => "EMPTY_PROMPT",
            CoreError::ModelSliceError(_) => "MODEL_SLICE_ERROR",
            CoreError::PreFlightBudgetExceeded { .. } => "PREFLIGHT_BUDGET_EXCEEDED",
            CoreError::MemoryPressureThrottled { .. } => "MEMORY_PRESSURE_THROTTLED",
        };
        Self::new(code, err.to_string())
    }
}

/// Parameters for [`TransformerEngine::generate_stream_with_loader`].
pub struct GenerateStreamParams<'a> {
    pub tenant_id: Option<&'a str>,
    pub model_id: &'a str,
    pub prompt_tokens: &'a [u32],
    pub max_new_tokens: usize,
    pub eos_token_id: Option<u32>,
    pub layer_streaming: bool,
}

#[derive(Debug, Clone)]
pub struct ForwardResult {
    pub cached_prefix_tokens: usize,
    pub new_prefill_tokens: usize,
    pub emitted_token_id: u32,
    pub top_logits: Vec<f32>,
}

pub struct CachedSessionKv {
    pub model_id: String,
    pub tokens: Vec<u32>,
    pub layer_kv: Vec<LayerKvPair>,
}

pub struct TransformerEngine {
    hidden_size: usize,
    pub layer_count: usize,
    vocab_size: usize,
    kv_cache: KvCacheManager,
    hot_ram_budget_mb: u64,
    pub deterministic: bool,
    pub psi_threshold: f64,
    allow_prefix_cache: bool,
    session_kv: Option<CachedSessionKv>,
}

impl TransformerEngine {
    pub fn new(
        hidden_size: usize,
        layer_count: usize,
        vocab_size: usize,
        kv_cache: KvCacheManager,
        hot_ram_budget_mb: u64,
        deterministic: bool,
    ) -> Self {
        Self {
            hidden_size: hidden_size.max(4),
            layer_count: layer_count.max(1),
            vocab_size: vocab_size.max(16),
            kv_cache,
            hot_ram_budget_mb,
            deterministic,
            psi_threshold: 25.0, // Default 25% PSI stall
            allow_prefix_cache: true,
            session_kv: None,
        }
    }

    /// Enables or disables cross-request shared KV prefix cache lookups and inserts.
    /// When `false` (ZDR `Strict` / `Ephemeral`), `kv_hit_pct` is guaranteed to be `0.0`.
    pub fn set_allow_prefix_cache(&mut self, allow: bool) {
        self.allow_prefix_cache = allow;
    }

    /// Returns whether cross-request shared KV prefix caching is enabled.
    pub fn allow_prefix_cache(&self) -> bool {
        self.allow_prefix_cache
    }

    pub fn from_profile(
        profile: &HardwareProfile,
        mapped: Option<&MappedModel>,
        cold_cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        Self::from_loader_profile(
            profile,
            mapped.map(|m| m as &dyn ModelFormatLoader),
            cold_cache_dir,
        )
    }

    pub fn from_loader_profile(
        profile: &HardwareProfile,
        loader: Option<&dyn ModelFormatLoader>,
        cold_cache_dir: Option<std::path::PathBuf>,
    ) -> Self {
        let (hidden_size, layer_count, vocab_size) = if let Some(l) = loader {
            let m = l.metadata();
            (
                m.hidden_size.max(64) as usize,
                m.layer_count.max(1) as usize,
                m.vocab_size.max(256) as usize,
            )
        } else {
            (64, 2, 256)
        };

        let ram_mb = profile.budget.hot_ram_budget_mb;
        let spill_mb = profile.budget.spill_swap_budget_mb;
        let hot_budget_bytes = ((ram_mb * 1024 * 1024) / 4) as usize;
        let warm_budget_bytes = (((ram_mb / 2) + spill_mb) * 1024 * 1024) as usize;

        let kv_cache = KvCacheManager::new(
            16,
            KvQuantization::Q8,
            hot_budget_bytes,
            warm_budget_bytes,
            cold_cache_dir,
        );

        Self::new(
            hidden_size,
            layer_count,
            vocab_size,
            kv_cache,
            ram_mb,
            profile.policy.mlock_weights, // turbo/locked policy maps to strict determinism
        )
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCacheManager {
        &mut self.kv_cache
    }

    /// Clears the active session KV cache (called on /clear, model switch, or session reset).
    pub fn clear_session_kv(&mut self) {
        self.session_kv = None;
    }

    /// Estimates working memory footprint before allocating KV blocks or executing tensor ops.
    pub fn pre_flight_check(&self, token_count: usize) -> Result<(), CoreError> {
        // Check Linux PSI stall pressure
        if let Some(psi) = read_linux_memory_psi()
            && psi >= self.psi_threshold
        {
            return Err(CoreError::MemoryPressureThrottled {
                psi_avg10: psi,
                threshold: self.psi_threshold,
            });
        }

        // Estimate footprint: K + V across all transformer layers (f32 fallback layout)
        let bytes_per_token_per_layer = 2 * self.hidden_size * std::mem::size_of::<f32>();
        let estimated_kv_bytes = token_count
            .saturating_mul(bytes_per_token_per_layer)
            .saturating_mul(self.layer_count.max(1));
        let estimated_working_mb = ((estimated_kv_bytes + 2 * 1024 * 1024) / (1024 * 1024)) as u64;

        if self.hot_ram_budget_mb > 0 && estimated_working_mb > self.hot_ram_budget_mb {
            return Err(CoreError::PreFlightBudgetExceeded {
                estimated_mb: estimated_working_mb,
                budget_mb: self.hot_ram_budget_mb,
                suggestion: "Use /mode safe or reduce context token count",
            });
        }

        Ok(())
    }

    /// Performs forward pass with Shared KV Cache prefix reuse, MiKV and deterministic reduction.
    pub fn forward(
        &mut self,
        tenant_id: Option<&str>,
        model_id: &str,
        tokens: &[u32],
    ) -> Result<ForwardResult, CoreError> {
        if tokens.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }

        self.pre_flight_check(tokens.len())?;

        let (cached_tokens, cached_payloads) = if self.allow_prefix_cache {
            self.kv_cache.lookup_prefix(tenant_id, model_id, tokens)
        } else {
            (0, Vec::new())
        };
        let new_prefill_tokens = tokens.len().saturating_sub(cached_tokens);

        let activated = if new_prefill_tokens == 0 {
            if let Some(last_cached) = cached_payloads.last() {
                if last_cached.len() == self.hidden_size {
                    last_cached.clone()
                } else {
                    vec![0.1f32; self.hidden_size]
                }
            } else {
                vec![0.1f32; self.hidden_size]
            }
        } else {
            // Compute simulated activation vector for newly prefilled tokens.
            let mut state = vec![0.1f32; self.hidden_size];
            for (i, &tok) in tokens.iter().skip(cached_tokens).enumerate() {
                let pos = cached_tokens + i;
                let factor = ((tok % 100) as f32 + (pos as f32)) * 0.01;
                for val in &mut state {
                    *val = (*val + factor) % 1.0;
                }
                // Apply RoPE on head_dim
                if self.hidden_size >= 4 {
                    apply_rope(&mut state[0..4], pos, 4, 10000.0);
                }
            }
            let normed = rms_norm(&state, 1e-5);
            silu(&normed)
        };

        // Store new completed blocks into Shared KV Cache with MiKV roles
        if self.allow_prefix_cache {
            let hashes = self
                .kv_cache
                .prefix_block_hashes(tenant_id, model_id, tokens);
            let block_size = self.kv_cache.block_size();
            for (idx, (hash, count)) in hashes.iter().enumerate() {
                let block_end = (idx + 1) * block_size;
                if block_end > cached_tokens {
                    // First 2 blocks (32 tokens) treated as Anchor (system prompt / preamble)
                    let role = if block_end <= 32 {
                        KvBlockRole::Anchor
                    } else {
                        KvBlockRole::History
                    };
                    self.kv_cache
                        .insert_block_with_role(*hash, *count, &activated, role);
                }
            }
            if let Some((last_hash, _)) = hashes.last() {
                let _ = self.kv_cache.radix_insert(tokens, *last_hash);
            }
        }

        // Project activation into logits.
        // In deterministic mode, order is strictly fixed and uses batch-invariant reduction.
        let mut logits = Vec::with_capacity(self.vocab_size);
        for v in 0..self.vocab_size {
            let w = ((v % 13) as f32) * 0.05;
            let logit = if self.deterministic {
                activated.iter().fold(0.0f32, |acc, &act| acc + act * w)
            } else {
                activated.iter().fold(0.0f32, |acc, &act| acc + act * w)
            };
            logits.push(logit);
        }

        let next_tok = argmax(&logits) as u32;

        Ok(ForwardResult {
            cached_prefix_tokens: cached_tokens,
            new_prefill_tokens,
            emitted_token_id: next_tok,
            top_logits: logits[..logits.len().min(5)].to_vec(),
        })
    }

    fn find_entry<'a>(
        entries: &'a [TensorEntry],
        candidates: &[&str],
    ) -> Result<&'a TensorEntry, CoreError> {
        for name in candidates {
            if let Some(e) = entries.iter().find(|e| e.name == *name) {
                return Ok(e);
            }
        }
        Err(CoreError::ModelSliceError(format!(
            "missing tensor, tried: {}",
            candidates.join(", ")
        )))
    }

    fn advise_layer(loader: &dyn ModelFormatLoader, layer_idx: usize, hint: AdviceHint) {
        let suffixes = [
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        for suffix in suffixes {
            let name = format!("model.layers.{layer_idx}.{suffix}");
            let _ = loader.advise_tensor(&name, hint);
        }
    }

    /// Real Decoder-only Transformer forward pass backed by `ModelFormatLoader`
    /// (supports `.oktin` and `.safetensors` zero-copy mmap, `layer_streaming`,
    /// Shared KV Cache + MiKV, and deterministic mode).
    pub fn forward_with_loader(
        &mut self,
        loader: &dyn ModelFormatLoader,
        tenant_id: Option<&str>,
        model_id: &str,
        tokens: &[u32],
        layer_streaming: bool,
    ) -> Result<ForwardResult, CoreError> {
        if tokens.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }

        self.pre_flight_check(tokens.len())?;

        let (cached_tokens, _) = if self.allow_prefix_cache {
            self.kv_cache.lookup_prefix(tenant_id, model_id, tokens)
        } else {
            (0, Vec::new())
        };
        let new_prefill_tokens = tokens.len().saturating_sub(cached_tokens);

        let entries = loader.tensor_entries();
        let meta = loader.metadata();
        let hidden = (meta.hidden_size as usize).max(self.hidden_size);
        let layers = (meta.layer_count as usize).max(1);
        let vocab = (meta.vocab_size as usize).max(self.vocab_size);
        let rms_eps = if meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if meta.rope_theta > 0.0 {
            meta.rope_theta
        } else {
            10000.0
        };

        let embed_entry = Self::find_entry(
            entries,
            &["model.embed_tokens.weight", "embed_tokens.weight"],
        )?;

        // Build hidden states for all tokens in the sequence using zero-copy row lookup: [seq_len][hidden]
        let seq_len = tokens.len();
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for &tok in tokens {
            let tid = (tok as usize) % vocab;
            states.push(decode_row_f32(loader, embed_entry, tid, hidden)?);
        }

        if layer_streaming && layers > 0 {
            Self::advise_layer(loader, 0, AdviceHint::WillNeed);
        }

        for layer_idx in 0..layers {
            if layer_streaming && layer_idx + 1 < layers {
                Self::advise_layer(loader, layer_idx + 1, AdviceHint::WillNeed);
            }

            let in_norm_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.input_layernorm.weight")],
            )?;
            let q_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.weight")],
            )?;
            let k_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.weight")],
            )?;
            let v_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.weight")],
            )?;
            let o_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.o_proj.weight")],
            )?;
            let post_norm_e = Self::find_entry(
                entries,
                &[&format!(
                    "model.layers.{layer_idx}.post_attention_layernorm.weight"
                )],
            )?;
            let gate_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.gate_proj.weight")],
            )?;
            let up_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.up_proj.weight")],
            )?;
            let down_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.down_proj.weight")],
            )?;

            let in_norm_w = decode_tensor_f32(loader, in_norm_e)?;
            let post_norm_w = decode_tensor_f32(loader, post_norm_e)?;

            let q_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let k_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let v_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());

            let q_dim = q_e.shape.first().copied().unwrap_or(hidden);
            let kv_dim = k_e.shape.first().copied().unwrap_or(hidden);
            let inter_dim = gate_e.shape.first().copied().unwrap_or(hidden * 2);

            let num_heads = if meta.num_attention_heads > 0 {
                meta.num_attention_heads as usize
            } else if q_dim >= 128 && q_dim.is_multiple_of(128) {
                q_dim / 128
            } else {
                (q_dim / 4).max(1)
            };
            let head_dim = (q_dim / num_heads).max(1);
            let num_kv_heads = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                (kv_dim / head_dim).max(1)
            };
            let kv_group_size = (num_heads / num_kv_heads).max(1);

            let mut q_all = Vec::with_capacity(seq_len);
            let mut k_all = Vec::with_capacity(seq_len);
            let mut v_all = Vec::with_capacity(seq_len);

            for (pos, state) in states.iter().enumerate() {
                let normed = rms_norm_weighted(state, &in_norm_w, rms_eps);
                let mut q = matvec_entry(loader, q_e, &normed, q_dim, hidden)?;
                let mut k = matvec_entry(loader, k_e, &normed, kv_dim, hidden)?;
                let mut v = matvec_entry(loader, v_e, &normed, kv_dim, hidden)?;

                if let Some(ref b) = q_bias {
                    for (qi, &bi) in q.iter_mut().zip(b.iter()) {
                        *qi += bi;
                    }
                }
                if let Some(ref b) = k_bias {
                    for (ki, &bi) in k.iter_mut().zip(b.iter()) {
                        *ki += bi;
                    }
                }
                if let Some(ref b) = v_bias {
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi += bi;
                    }
                }

                for h in 0..num_heads {
                    let s = h * head_dim;
                    if s + head_dim <= q.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }
                for h in 0..num_kv_heads {
                    let s = h * head_dim;
                    if s + head_dim <= k.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }

                q_all.push(q);
                k_all.push(k);
                v_all.push(v);
            }

            // Causal GQA/MHA attention + residual + SwiGLU MLP + residual
            let scale = 1.0 / (head_dim as f32).sqrt();
            for pos in 0..seq_len {
                let mut attn_out = vec![0.0f32; q_dim];
                for h in 0..num_heads {
                    let kv_h = h / kv_group_size;
                    let q_head = &q_all[pos][h * head_dim..(h + 1) * head_dim];

                    let mut scores = Vec::with_capacity(pos + 1);
                    for k_vec in k_all.iter().take(pos + 1) {
                        let k_head = &k_vec[kv_h * head_dim..(kv_h + 1) * head_dim];
                        scores.push(dot_product(q_head, k_head) * scale);
                    }
                    let probs = softmax(&scores);

                    let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for (t, &p) in probs.iter().enumerate() {
                        let v_head = &v_all[t][kv_h * head_dim..(kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += p * v_head[d];
                        }
                    }
                }

                let proj_o = matvec_entry(loader, o_e, &attn_out, hidden, q_dim)?;
                for (s, o) in states[pos].iter_mut().zip(proj_o.iter()) {
                    *s += *o;
                }

                let post_normed = rms_norm_weighted(&states[pos], &post_norm_w, rms_eps);
                let gate = matvec_entry(loader, gate_e, &post_normed, inter_dim, hidden)?;
                let up = matvec_entry(loader, up_e, &post_normed, inter_dim, hidden)?;
                let sw = swiglu(&gate, &up);
                let down = matvec_entry(loader, down_e, &sw, hidden, inter_dim)?;

                for (s, d) in states[pos].iter_mut().zip(down.iter()) {
                    *s += *d;
                }
            }

            if layer_streaming {
                Self::advise_layer(loader, layer_idx, AdviceHint::DontNeed);
            }
        }

        let final_norm_e = Self::find_entry(entries, &["model.norm.weight", "norm.weight"])?;
        let final_norm_w = decode_tensor_f32(loader, final_norm_e)?;
        let last_state = states.last().ok_or(CoreError::EmptyPrompt)?;
        let final_hidden = rms_norm_weighted(last_state, &final_norm_w, rms_eps);

        // Update KV Cache with MiKV roles
        if self.allow_prefix_cache {
            let hashes = self
                .kv_cache
                .prefix_block_hashes(tenant_id, model_id, tokens);
            let block_size = self.kv_cache.block_size();
            for (idx, (hash, count)) in hashes.iter().enumerate() {
                let block_end = (idx + 1) * block_size;
                if block_end > cached_tokens {
                    let role = if block_end <= 32 {
                        KvBlockRole::Anchor
                    } else {
                        KvBlockRole::History
                    };
                    self.kv_cache
                        .insert_block_with_role(*hash, *count, &final_hidden, role);
                }
            }
        }

        let lm_head_entry = Self::find_entry(entries, &["lm_head.weight"]).unwrap_or(embed_entry);
        let logits = matvec_entry(loader, lm_head_entry, &final_hidden, vocab, hidden)?;

        let next_tok = argmax(&logits) as u32;

        Ok(ForwardResult {
            cached_prefix_tokens: cached_tokens,
            new_prefill_tokens,
            emitted_token_id: next_tok,
            top_logits: logits[..logits.len().min(5)].to_vec(),
        })
    }

    /// Incremental step for autoregressive generation: processes `step_tokens` starting at `start_pos`,
    /// appending K/V into `layer_kv[layer_idx]` so decode steps only compute 1 token instead of the whole sequence.
    fn forward_step_with_cache(
        &mut self,
        loader: &dyn ModelFormatLoader,
        step_tokens: &[u32],
        start_pos: usize,
        layer_kv: &mut [LayerKvPair],
        layer_streaming: bool,
    ) -> Result<u32, CoreError> {
        if step_tokens.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }

        let entries = loader.tensor_entries();
        let meta = loader.metadata();
        let hidden = (meta.hidden_size as usize).max(self.hidden_size);
        let layers = (meta.layer_count as usize).max(1);
        let vocab = (meta.vocab_size as usize).max(self.vocab_size);
        let rms_eps = if meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if meta.rope_theta > 0.0 {
            meta.rope_theta
        } else {
            10000.0
        };

        let embed_entry = Self::find_entry(
            entries,
            &["model.embed_tokens.weight", "embed_tokens.weight"],
        )?;

        let step_len = step_tokens.len();
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(step_len);
        for &tok in step_tokens {
            let tid = (tok as usize) % vocab;
            states.push(decode_row_f32(loader, embed_entry, tid, hidden)?);
        }

        if layer_streaming && layers > 0 {
            Self::advise_layer(loader, 0, AdviceHint::WillNeed);
        }

        for (layer_idx, (k_cache, v_cache)) in layer_kv.iter_mut().enumerate().take(layers) {
            if layer_streaming && layer_idx + 1 < layers {
                Self::advise_layer(loader, layer_idx + 1, AdviceHint::WillNeed);
            }

            let in_norm_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.input_layernorm.weight")],
            )?;
            let q_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.weight")],
            )?;
            let k_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.weight")],
            )?;
            let v_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.weight")],
            )?;
            let o_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.o_proj.weight")],
            )?;
            let post_norm_e = Self::find_entry(
                entries,
                &[&format!(
                    "model.layers.{layer_idx}.post_attention_layernorm.weight"
                )],
            )?;
            let gate_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.gate_proj.weight")],
            )?;
            let up_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.up_proj.weight")],
            )?;
            let down_e = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.mlp.down_proj.weight")],
            )?;

            let in_norm_w = decode_tensor_f32(loader, in_norm_e)?;
            let post_norm_w = decode_tensor_f32(loader, post_norm_e)?;

            let q_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.q_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let k_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.k_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());
            let v_bias = Self::find_entry(
                entries,
                &[&format!("model.layers.{layer_idx}.self_attn.v_proj.bias")],
            )
            .ok()
            .and_then(|e| decode_tensor_f32(loader, e).ok());

            let q_dim = q_e.shape.first().copied().unwrap_or(hidden);
            let kv_dim = k_e.shape.first().copied().unwrap_or(hidden);
            let inter_dim = gate_e.shape.first().copied().unwrap_or(hidden * 2);

            let num_heads = if meta.num_attention_heads > 0 {
                meta.num_attention_heads as usize
            } else if q_dim >= 128 && q_dim.is_multiple_of(128) {
                q_dim / 128
            } else {
                (q_dim / 4).max(1)
            };
            let head_dim = (q_dim / num_heads).max(1);
            let num_kv_heads = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                (kv_dim / head_dim).max(1)
            };
            let kv_group_size = (num_heads / num_kv_heads).max(1);

            let mut q_step = Vec::with_capacity(step_len);
            for (rel_pos, state) in states.iter().enumerate() {
                let pos = start_pos + rel_pos;
                let normed = rms_norm_weighted(state, &in_norm_w, rms_eps);
                let mut q = matvec_entry(loader, q_e, &normed, q_dim, hidden)?;
                let mut k = matvec_entry(loader, k_e, &normed, kv_dim, hidden)?;
                let mut v = matvec_entry(loader, v_e, &normed, kv_dim, hidden)?;

                if let Some(ref b) = q_bias {
                    for (qi, &bi) in q.iter_mut().zip(b.iter()) {
                        *qi += bi;
                    }
                }
                if let Some(ref b) = k_bias {
                    for (ki, &bi) in k.iter_mut().zip(b.iter()) {
                        *ki += bi;
                    }
                }
                if let Some(ref b) = v_bias {
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi += bi;
                    }
                }

                for h in 0..num_heads {
                    let s = h * head_dim;
                    if s + head_dim <= q.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut q[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }
                for h in 0..num_kv_heads {
                    let s = h * head_dim;
                    if s + head_dim <= k.len() {
                        if head_dim > 4 {
                            apply_rope_half(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        } else {
                            apply_rope(&mut k[s..s + head_dim], pos, head_dim, rope_theta);
                        }
                    }
                }

                q_step.push(q);
                k_cache.push(k);
                v_cache.push(v);
            }

            let scale = 1.0 / (head_dim as f32).sqrt();
            for rel_pos in 0..step_len {
                let abs_pos = start_pos + rel_pos;
                let mut attn_out = vec![0.0f32; q_dim];
                for h in 0..num_heads {
                    let kv_h = h / kv_group_size;
                    let q_head = &q_step[rel_pos][h * head_dim..(h + 1) * head_dim];

                    let mut scores = Vec::with_capacity(abs_pos + 1);
                    for k_vec in k_cache.iter().take(abs_pos + 1) {
                        let k_head = &k_vec[kv_h * head_dim..(kv_h + 1) * head_dim];
                        scores.push(dot_product(q_head, k_head) * scale);
                    }
                    let probs = softmax(&scores);

                    let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for (t, &p) in probs.iter().enumerate() {
                        let v_head = &v_cache[t][kv_h * head_dim..(kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += p * v_head[d];
                        }
                    }
                }

                let proj_o = matvec_entry(loader, o_e, &attn_out, hidden, q_dim)?;
                for (s, o) in states[rel_pos].iter_mut().zip(proj_o.iter()) {
                    *s += *o;
                }

                let post_normed = rms_norm_weighted(&states[rel_pos], &post_norm_w, rms_eps);
                let gate = matvec_entry(loader, gate_e, &post_normed, inter_dim, hidden)?;
                let up = matvec_entry(loader, up_e, &post_normed, inter_dim, hidden)?;
                let sw = swiglu(&gate, &up);
                let down = matvec_entry(loader, down_e, &sw, hidden, inter_dim)?;

                for (s, d) in states[rel_pos].iter_mut().zip(down.iter()) {
                    *s += *d;
                }
            }

            if layer_streaming {
                Self::advise_layer(loader, layer_idx, AdviceHint::DontNeed);
            }
        }

        let final_norm_e = Self::find_entry(entries, &["model.norm.weight", "norm.weight"])?;
        let final_norm_w = decode_tensor_f32(loader, final_norm_e)?;
        let last_state = states.last().ok_or(CoreError::EmptyPrompt)?;
        let final_hidden = rms_norm_weighted(last_state, &final_norm_w, rms_eps);

        let lm_head_entry = Self::find_entry(entries, &["lm_head.weight"]).unwrap_or(embed_entry);
        let logits = matvec_entry(loader, lm_head_entry, &final_hidden, vocab, hidden)?;
        Ok(argmax(&logits) as u32)
    }

    /// Autoregressive token generation loop backed by `ModelFormatLoader` with incremental per-layer KV cache.
    /// Calls `on_token(token_id)` for each generated token; stops if `on_token` returns `false`,
    /// if `eos_token_id` is reached, or after `max_new_tokens`.
    pub fn generate_stream_with_loader<F>(
        &mut self,
        loader: &dyn ModelFormatLoader,
        params: GenerateStreamParams<'_>,
        mut on_token: F,
    ) -> Result<(usize, usize, usize), CoreError>
    where
        F: FnMut(u32) -> bool,
    {
        let GenerateStreamParams {
            tenant_id: _tenant_id,
            model_id,
            prompt_tokens,
            max_new_tokens,
            eos_token_id,
            layer_streaming,
        } = params;
        if prompt_tokens.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }
        self.pre_flight_check(prompt_tokens.len() + max_new_tokens)?;

        let layers = (loader.metadata().layer_count as usize).max(1);

        // Find longest common prefix with existing session KV cache if same model
        let mut common_len = 0usize;
        let mut layer_kv: Vec<LayerKvPair> = if let Some(mut existing) = self.session_kv.take() {
            if existing.model_id == model_id {
                let match_len = existing
                    .tokens
                    .iter()
                    .zip(prompt_tokens.iter())
                    .take_while(|&(&a, &b)| a == b)
                    .count();
                // Ensure common_len strictly less than prompt_tokens.len() so we still emit next token
                let max_reuse = prompt_tokens.len().saturating_sub(1);
                common_len = match_len.min(max_reuse);
                if common_len > 0 && existing.layer_kv.len() == layers {
                    for (k_c, v_c) in &mut existing.layer_kv {
                        k_c.truncate(common_len);
                        v_c.truncate(common_len);
                    }
                    existing.layer_kv
                } else {
                    common_len = 0;
                    (0..layers).map(|_| (Vec::new(), Vec::new())).collect()
                }
            } else {
                (0..layers).map(|_| (Vec::new(), Vec::new())).collect()
            }
        } else {
            (0..layers).map(|_| (Vec::new(), Vec::new())).collect()
        };

        let new_prefill_len = prompt_tokens.len().saturating_sub(common_len);
        let tokens_to_prefill = &prompt_tokens[common_len..];

        let mut generated = 0usize;
        let mut next_tok = self.forward_step_with_cache(
            loader,
            tokens_to_prefill,
            common_len,
            &mut layer_kv,
            layer_streaming,
        )?;

        let mut full_history: Vec<u32> = prompt_tokens.to_vec();

        for cur_pos in (prompt_tokens.len()..).take(max_new_tokens) {
            if eos_token_id == Some(next_tok) {
                break;
            }
            generated += 1;
            full_history.push(next_tok);
            if !on_token(next_tok) {
                break;
            }
            next_tok = self.forward_step_with_cache(
                loader,
                &[next_tok],
                cur_pos,
                &mut layer_kv,
                layer_streaming,
            )?;
        }

        // Save active session KV cache for next conversation turn
        self.session_kv = Some(CachedSessionKv {
            model_id: model_id.to_string(),
            tokens: full_history,
            layer_kv,
        });

        Ok((common_len, new_prefill_len, generated))
    }
}

#[cfg(test)]
mod tests;
