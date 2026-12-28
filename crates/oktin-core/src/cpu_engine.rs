//! Resident CPU inference engine (`Q4_G64` or BF16 weights held in RAM).
//!
//! Shared by two execution modes:
//! - **CPU-only** (`oktin up --device cpu --quant q4`): every layer, the embedding table and the
//!   LM head run here through [`CpuResidentEngine`].
//! - **Hybrid CPU+GPU** (`--device hybrid`): the CUDA engine runs the first N layers in VRAM and
//!   hands the hidden state to [`forward_layers`] for the overflow layers kept in RAM.
//!
//! Performance design (found by profiling the earlier hybrid path, see
//! `docs/benchmarks/bottleneck-analysis-v0.1.md`):
//! - one persistent work-stealing pool (no `std::thread` spawn per matrix-vector product);
//! - explicit AVX2/FMA `Q4_G64` dot kernel over a de-interleaved activation vector;
//! - batched prefill: every weight row is read from RAM once per prompt chunk, not once per token;
//! - flat, pre-reserved KV cache per layer and a pre-computed RoPE frequency table.

use oktin_loader::{AdviceHint, ModelFormatLoader};
use oktin_quant::quant::{Q4_GROUP_SIZE, Q4Matrix, dot_q4_g64_row};
use oktin_quant::quant_ladder::{LadderMatrix, QuantTier};
use rayon::prelude::*;
use std::sync::OnceLock;

mod cpu_pool;
pub(crate) use cpu_pool::*;
pub use cpu_pool::{SamplingConfig, cpu_threads, f32_to_bf16_bits, sample_logits};

pub struct PreparedInput {
    pub x: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    even: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    odd: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_eo: Vec<i8>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_scales: Vec<f32>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_bias: Vec<f32>,
}

impl PreparedInput {
    /// Lightweight wrapper for BF16/Ladder weights: skips even/odd split & Q8 quantization.
    #[inline]
    pub fn new_plain(x: Vec<f32>) -> Self {
        Self {
            x,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            even: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            odd: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            q8_eo: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            q8_scales: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            q8_bias: Vec::new(),
        }
    }

    #[inline]
    pub fn new_for(x: Vec<f32>, need_q4_prep: bool) -> Self {
        if need_q4_prep {
            Self::new(x)
        } else {
            Self::new_plain(x)
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn new(x: Vec<f32>) -> Self {
        Self { x }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn new(x: Vec<f32>) -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_q8 = has_avx512_vnni();
        #[cfg(target_arch = "aarch64")]
        let use_q8 = has_aarch64_dotprod();

        #[cfg(target_arch = "x86_64")]
        let use_eo = !use_q8 && (has_avx512f() || has_avx2_fma());
        #[cfg(target_arch = "aarch64")]
        let use_eo = !use_q8 && has_aarch64_neon();

        let (even, odd) = if use_eo {
            let half = x.len() / 2;
            let mut even = Vec::with_capacity(half);
            let mut odd = Vec::with_capacity(half);
            for pair in x.as_chunks::<2>().0 {
                even.push(pair[0]);
                odd.push(pair[1]);
            }
            (even, odd)
        } else {
            (Vec::new(), Vec::new())
        };

        let (q8_eo, q8_scales, q8_bias) = if use_q8 {
            let n_groups = x.len() / Q4_GROUP_SIZE;
            let mut q8_eo = vec![0i8; n_groups * Q4_GROUP_SIZE];
            let mut q8_scales = vec![0.0f32; n_groups];
            let mut q8_bias = vec![0.0f32; n_groups];
            for g in 0..n_groups {
                let base = g * Q4_GROUP_SIZE;
                let mut max_abs = 0.0f32;
                for &v in &x[base..base + Q4_GROUP_SIZE] {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let scale = max_abs * (1.0 / 127.0);
                let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
                let mut sum_q = 0i32;
                let dst = &mut q8_eo[base..base + Q4_GROUP_SIZE];
                for k in 0..32 {
                    let qe = (x[base + 2 * k] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    let qo = (x[base + 2 * k + 1] * inv_scale)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                    dst[k] = qe;
                    dst[32 + k] = qo;
                    sum_q += (qe as i32) + (qo as i32);
                }
                q8_scales[g] = scale;
                q8_bias[g] = -8.0 * (sum_q as f32) * scale;
            }
            (q8_eo, q8_scales, q8_bias)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Self {
            x,
            even,
            odd,
            q8_eo,
            q8_scales,
            q8_bias,
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512_vnni() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    })
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512f() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"))
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn has_aarch64_dotprod() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn has_aarch64_neon() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon"))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_g64_aarch64_dotprod(
    packed: &[u8],
    scales: &[f32],
    q8_eo: &[i8],
    q8_scales: &[f32],
) -> f32 {
    unsafe {
        use std::arch::aarch64::{
            vaddvq_s32, vandq_u8, vdotq_s32, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8,
            vld1q_u8, vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut total = 0.0f32;
        for (g, (&sw, &sx)) in scales.iter().zip(q8_scales.iter()).enumerate() {
            if sx == 0.0 {
                continue;
            }
            let p_base = g * 32;
            let q_base = g * Q4_GROUP_SIZE;
            let p0 = vld1q_u8(packed.as_ptr().add(p_base));
            let p1 = vld1q_u8(packed.as_ptr().add(p_base + 16));
            let e0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), bias);
            let e1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), bias);
            let o0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0)), bias);
            let o1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1)), bias);
            let x_ptr = q8_eo.as_ptr().add(q_base);
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, e0, vld1q_s8(x_ptr));
            acc = vdotq_s32(acc, e1, vld1q_s8(x_ptr.add(16)));
            acc = vdotq_s32(acc, o0, vld1q_s8(x_ptr.add(32)));
            acc = vdotq_s32(acc, o1, vld1q_s8(x_ptr.add(48)));
            total += (vaddvq_s32(acc) as f32) * (sw * sx);
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q4_g64_aarch64_neon(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
    unsafe {
        use std::arch::aarch64::{
            vaddvq_f32, vandq_u8, vcvtq_f32_u32, vdupq_n_f32, vdupq_n_u8, vfmaq_f32, vget_high_u8,
            vget_high_u16, vget_low_u8, vget_low_u16, vld1q_f32, vld1q_u8, vmovl_u8, vmovl_u16,
            vshrq_n_u8, vsubq_f32,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_f32(8.0);
        let mut total = 0.0f32;
        for (g, &scale) in scales.iter().enumerate() {
            let p_base = g * 32;
            let f_base = g * 32;
            let mut acc = vdupq_n_f32(0.0);
            for half in 0..2 {
                let p = vld1q_u8(packed.as_ptr().add(p_base + half * 16));
                let lo_u8 = vandq_u8(p, mask_lo);
                let hi_u8 = vshrq_n_u8::<4>(p);
                let e_ptr = even.as_ptr().add(f_base + half * 16);
                let o_ptr = odd.as_ptr().add(f_base + half * 16);

                let lo0_16 = vmovl_u8(vget_low_u8(lo_u8));
                let lo1_16 = vmovl_u8(vget_high_u8(lo_u8));
                let hi0_16 = vmovl_u8(vget_low_u8(hi_u8));
                let hi1_16 = vmovl_u8(vget_high_u8(hi_u8));

                let e0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0_16))), bias);
                let e1 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo0_16))), bias);
                let e2 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1_16))), bias);
                let e3 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo1_16))), bias);

                let o0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0_16))), bias);
                let o1 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi0_16))), bias);
                let o2 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1_16))), bias);
                let o3 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi1_16))), bias);

                acc = vfmaq_f32(acc, e0, vld1q_f32(e_ptr));
                acc = vfmaq_f32(acc, e1, vld1q_f32(e_ptr.add(4)));
                acc = vfmaq_f32(acc, e2, vld1q_f32(e_ptr.add(8)));
                acc = vfmaq_f32(acc, e3, vld1q_f32(e_ptr.add(12)));

                acc = vfmaq_f32(acc, o0, vld1q_f32(o_ptr));
                acc = vfmaq_f32(acc, o1, vld1q_f32(o_ptr.add(4)));
                acc = vfmaq_f32(acc, o2, vld1q_f32(o_ptr.add(8)));
                acc = vfmaq_f32(acc, o3, vld1q_f32(o_ptr.add(12)));
            }
            total += vaddvq_f32(acc) * scale;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_g64_vnni(
    packed: &[u8],
    scales: &[f32],
    q8_eo: &[i8],
    q8_scales: &[f32],
    q8_bias: &[f32],
) -> f32 {
    // SAFETY: Caller guarantees AVX-512 VNNI support and slice lengths matching `scales.len()` groups of 64 elements.
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let mut acc = _mm512_setzero_ps();
        let mut bias_acc = 0.0f32;
        let p = packed.as_ptr();
        let x = q8_eo.as_ptr();
        for g in 0..scales.len() {
            let p256 = _mm256_loadu_si256(p.add(g * 32) as *const __m256i);
            let lo = _mm256_and_si256(p256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(p256, 4), mask0f);
            let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let x64 = _mm512_loadu_si512(x.add(g * 64) as *const __m512i);
            let dot16 = _mm512_dpbusd_epi32(zero, w64, x64);
            let sw = *scales.get_unchecked(g);
            let xs = *q8_scales.get_unchecked(g);
            let xb = *q8_bias.get_unchecked(g);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot16), _mm512_set1_ps(sw * xs), acc);
            bias_acc += sw * xb;
        }
        _mm512_reduce_add_ps(acc) + bias_acc
    }
}

/// Processes 4 output rows simultaneously in AVX-512 VNNI so `x64` is loaded once per 4 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_g64_vnni_4rows(m: &Q4Matrix, r0: usize, x: &PreparedInput, out4: &mut [f32; 4]) {
    // SAFETY: Caller guarantees AVX-512 VNNI support, `r0 + 3 < m.out_dim`, and `x` prepared for `m.in_dim`.
    unsafe {
        use std::arch::x86_64::*;
        let ppr = m.in_dim / 2;
        let gpr = m.in_dim / Q4_GROUP_SIZE;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();

        let p0 = m.packed.as_ptr().add(r0 * ppr);
        let p1 = p0.add(ppr);
        let p2 = p1.add(ppr);
        let p3 = p2.add(ppr);
        let s0 = m.scales.as_ptr().add(r0 * gpr);
        let s1 = s0.add(gpr);
        let s2 = s1.add(gpr);
        let s3 = s2.add(gpr);
        let xp = x.q8_eo.as_ptr();

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;

        for g in 0..gpr {
            let x64 = _mm512_loadu_si512(xp.add(g * 64) as *const __m512i);
            let xs = *x.q8_scales.get_unchecked(g);
            let xb = *x.q8_bias.get_unchecked(g);
            let goff = g * 32;

            macro_rules! step_row {
                ($pp:expr, $sp:expr, $acc:expr, $bacc:expr) => {{
                    let pv = _mm256_loadu_si256($pp.add(goff) as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let d16 = _mm512_dpbusd_epi32(zero, w64, x64);
                    let sw = *$sp.add(g);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), _mm512_set1_ps(sw * xs), $acc);
                    $bacc += sw * xb;
                }};
            }
            step_row!(p0, s0, a0, b0);
            step_row!(p1, s1, a1, b1);
            step_row!(p2, s2, a2, b2);
            step_row!(p3, s3, a3, b3);
        }

        out4[0] = _mm512_reduce_add_ps(a0) + b0;
        out4[1] = _mm512_reduce_add_ps(a1) + b1;
        out4[2] = _mm512_reduce_add_ps(a2) + b2;
        out4[3] = _mm512_reduce_add_ps(a3) + b3;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q4_g64_avx512(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX-512F support and slice lengths matching `scales.len()` groups of 64 elements.
    unsafe {
        use std::arch::x86_64::*;
        debug_assert!(packed.len() >= scales.len() * 32);
        debug_assert!(even.len() >= scales.len() * 32 && odd.len() >= scales.len() * 32);
        let mask = _mm512_set1_epi32(0x0F);
        let eight = _mm512_set1_ps(8.0);
        let mut acc = _mm512_setzero_ps();
        let p = packed.as_ptr();
        let e = even.as_ptr();
        let o = odd.as_ptr();
        for (g, &scale) in scales.iter().enumerate() {
            let mut gacc = _mm512_setzero_ps();
            let base = g * 32;
            for k in 0..2 {
                let off = base + k * 16;
                let bytes = _mm_loadu_si128(p.add(off) as *const __m128i);
                let b32 = _mm512_cvtepu8_epi32(bytes);
                let lo = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(b32, mask)), eight);
                let hi = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(b32, 4)), eight);
                gacc = _mm512_fmadd_ps(lo, _mm512_loadu_ps(e.add(off)), gacc);
                gacc = _mm512_fmadd_ps(hi, _mm512_loadu_ps(o.add(off)), gacc);
            }
            acc = _mm512_fmadd_ps(gacc, _mm512_set1_ps(scale), acc);
        }
        _mm512_reduce_add_ps(acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_g64_avx2(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX2+FMA support and slice lengths matching `scales.len()` groups of 64 elements.
    unsafe {
        use std::arch::x86_64::*;
        debug_assert!(packed.len() >= scales.len() * 32);
        debug_assert!(even.len() >= scales.len() * 32 && odd.len() >= scales.len() * 32);
        let mask = _mm256_set1_epi32(0x0F);
        let eight = _mm256_set1_ps(8.0);
        let mut acc = _mm256_setzero_ps();
        let p = packed.as_ptr();
        let e = even.as_ptr();
        let o = odd.as_ptr();
        for (g, &scale) in scales.iter().enumerate() {
            let mut gacc = _mm256_setzero_ps();
            let base = g * 32;
            for k in 0..4 {
                let off = base + k * 8;
                let bytes = _mm_loadl_epi64(p.add(off) as *const __m128i);
                let b32 = _mm256_cvtepu8_epi32(bytes);
                let lo = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b32, mask)), eight);
                let hi = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b32, 4)), eight);
                gacc = _mm256_fmadd_ps(lo, _mm256_loadu_ps(e.add(off)), gacc);
                gacc = _mm256_fmadd_ps(hi, _mm256_loadu_ps(o.add(off)), gacc);
            }
            acc = _mm256_fmadd_ps(gacc, _mm256_set1_ps(scale), acc);
        }
        let hi128 = _mm256_extractf128_ps(acc, 1);
        let lo128 = _mm256_castps256_ps128(acc);
        let s = _mm_add_ps(hi128, lo128);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s)
    }
}

/// Quantization policy for host-resident CPU inference weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuQuantPolicy {
    Bf16,
    Fixed(QuantTier),
    /// Mixed-precision sensitivity-aware policy using `QuantTier::for_tensor`.
    Auto(QuantTier),
}

impl CpuQuantPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "bf16" | "f16" | "fp16" | "none" => Some(Self::Bf16),
            "auto" => Some(Self::Auto(QuantTier::Q4G64)),
            other => QuantTier::parse(other).map(Self::Fixed),
        }
    }

    pub fn resolve_tensor(self, name: &str, total_layers: usize) -> Option<QuantTier> {
        match self {
            Self::Bf16 => None,
            Self::Fixed(tier) => Some(tier),
            Self::Auto(bulk) => Some(QuantTier::for_tensor(name, bulk, total_layers)),
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Bf16 => "BF16".to_string(),
            Self::Fixed(tier) => tier.as_str().to_string(),
            Self::Auto(bulk) => format!("auto ({} bulk + protected Q6/Q8)", bulk.as_str()),
        }
    }
}

/// Host-resident weight matrix `[out_dim, in_dim]`.
pub enum HostWeight {
    Bf16 {
        data: Vec<u8>,
        out_dim: usize,
        in_dim: usize,
    },
    Q4(Q4Matrix),
    Ladder(LadderMatrix),
    /// Native BitNet b1.58 ternary weights (`{-1, 0, +1}`, 2 bits/weight + per-row absmean scale).
    Ternary158 {
        packed: Vec<u8>,
        scales: Vec<f32>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl HostWeight {
    /// Builds a host weight from raw BF16 bytes, quantizing to `Q4_G64` when requested and possible.
    pub fn from_bf16(raw: &[u8], out_dim: usize, in_dim: usize, use_q4: bool) -> Self {
        let tier = if use_q4 { Some(QuantTier::Q4G64) } else { None };
        Self::from_bf16_with_tier(raw, out_dim, in_dim, tier)
            .expect("invalid or truncated BF16 weight")
    }

    /// Builds a host weight using an explicit `.oktin` ladder tier (or BF16 when `None`).
    /// Keeps `Q4_G64` on `Q4Matrix` so AVX-512 VNNI / AVX2 / NEON fast paths stay untouched.
    pub fn from_bf16_with_tier(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
        tier: Option<QuantTier>,
    ) -> Result<Self, String> {
        let need = out_dim
            .checked_mul(in_dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| format!("BF16 weight size overflow ({out_dim}x{in_dim})"))?;
        if raw.len() < need {
            return Err(format!(
                "BF16 weight truncated: got {} bytes, need {need} ({out_dim}x{in_dim})",
                raw.len()
            ));
        }
        let raw = &raw[..need];
        match tier {
            Some(QuantTier::Q4G64) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = Q4Matrix::from_bf16_bytes(raw, out_dim, in_dim) {
                    return Ok(Self::Q4(m));
                }
            }
            Some(t) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = LadderMatrix::from_bf16_bytes(t, raw, out_dim, in_dim) {
                    return Ok(Self::Ladder(m));
                }
            }
            _ => {}
        }
        Ok(Self::Bf16 {
            data: raw.to_vec(),
            out_dim,
            in_dim,
        })
    }

    /// Converts this weight matrix into native BitNet b1.58 ternary format (`{-1, 0, +1}`)
    /// with per-row absmean scaling (`gamma = mean(|W|)`).
    pub fn to_ternary_158(&self) -> Self {
        if matches!(self, Self::Ternary158 { .. }) {
            return match self {
                Self::Ternary158 {
                    packed,
                    scales,
                    out_dim,
                    in_dim,
                } => Self::Ternary158 {
                    packed: packed.clone(),
                    scales: scales.clone(),
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                },
                _ => unreachable!(),
            };
        }
        let od = self.out_dim();
        let id = self.in_dim();
        let row_bytes = id.div_ceil(4);
        let mut packed = Vec::with_capacity(od * row_bytes);
        let mut scales = Vec::with_capacity(od);
        for r in 0..od {
            let row = self.row_f32(r);
            let mean_abs = if id == 0 {
                0.0
            } else {
                row.iter().map(|v| v.abs()).sum::<f32>() / id as f32
            };
            let scale = if mean_abs > 0.0 && mean_abs.is_finite() {
                mean_abs
            } else {
                1.0
            };
            let inv = 1.0 / scale;
            let mut cur = 0u8;
            for (c, &v) in row.iter().enumerate() {
                let code = if v.is_finite() {
                    match (v * inv).round().clamp(-1.0, 1.0) as i8 {
                        1 => 1u8,
                        -1 => 2u8,
                        _ => 0u8,
                    }
                } else {
                    0u8
                };
                cur |= code << ((c % 4) * 2);
                if c % 4 == 3 || c + 1 == id {
                    packed.push(cur);
                    cur = 0;
                }
            }
            scales.push(if mean_abs > 0.0 && mean_abs.is_finite() {
                scale
            } else {
                0.0
            });
        }
        Self::Ternary158 {
            packed,
            scales,
            out_dim: od,
            in_dim: id,
        }
    }

    #[inline]
    pub fn needs_q4_prep(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    pub fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } => *out_dim,
            Self::Q4(m) => m.out_dim,
            Self::Ladder(m) => m.out_dim,
            Self::Ternary158 { out_dim, .. } => *out_dim,
        }
    }

    pub fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. } => *in_dim,
            Self::Q4(m) => m.in_dim,
            Self::Ladder(m) => m.in_dim,
            Self::Ternary158 { in_dim, .. } => *in_dim,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len(),
            Self::Q4(m) => m.memory_bytes(),
            Self::Ladder(m) => m.memory_bytes(),
            Self::Ternary158 { packed, scales, .. } => packed.len() + scales.len() * 4,
        }
    }

    #[inline]
    fn dot_row(&self, r: usize, x: &PreparedInput) -> f32 {
        match self {
            Self::Q4(m) => {
                let ppr = m.in_dim / 2;
                let gpr = m.in_dim / Q4_GROUP_SIZE;
                let packed = &m.packed[r * ppr..(r + 1) * ppr];
                let scales = &m.scales[r * gpr..(r + 1) * gpr];
                #[cfg(target_arch = "x86_64")]
                if x.x.len() >= m.in_dim {
                    if has_avx512_vnni()
                        && x.q8_eo.len() >= m.in_dim
                        && x.q8_scales.len() >= gpr
                        && x.q8_bias.len() >= gpr
                    {
                        // SAFETY: AVX-512 VNNI availability and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_vnni(packed, scales, &x.q8_eo, &x.q8_scales, &x.q8_bias)
                        };
                    }
                    if has_avx512f() && x.even.len() >= ppr && x.odd.len() >= ppr {
                        // SAFETY: AVX-512F availability and slice lengths verified.
                        return unsafe { dot_q4_g64_avx512(packed, scales, &x.even, &x.odd) };
                    }
                    if has_avx2_fma() && x.even.len() >= ppr && x.odd.len() >= ppr {
                        // SAFETY: AVX2+FMA availability and slice lengths verified.
                        return unsafe { dot_q4_g64_avx2(packed, scales, &x.even, &x.odd) };
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if x.x.len() >= m.in_dim {
                    if has_aarch64_dotprod()
                        && x.q8_eo.len() >= gpr * Q4_GROUP_SIZE
                        && x.q8_scales.len() >= gpr
                    {
                        // SAFETY: ARM64 dotprod availability and slice lengths verified.
                        return unsafe {
                            dot_q4_g64_aarch64_dotprod(packed, scales, &x.q8_eo, &x.q8_scales)
                        };
                    }
                    if has_aarch64_neon() && x.even.len() >= ppr && x.odd.len() >= ppr {
                        // SAFETY: ARM64 NEON availability and slice lengths verified.
                        return unsafe { dot_q4_g64_aarch64_neon(packed, scales, &x.even, &x.odd) };
                    }
                }
                dot_q4_g64_row(packed, scales, &x.x)
            }
            Self::Ladder(m) => m.dot_row(r, &x.x),
            Self::Bf16 { data, in_dim, .. } => {
                crate::dot_bf16_row(&data[r * in_dim * 2..(r + 1) * in_dim * 2], &x.x)
            }
            Self::Ternary158 {
                packed,
                scales,
                in_dim,
                ..
            } => {
                let sc = scales[r];
                if sc == 0.0 {
                    return 0.0;
                }
                let row_bytes = in_dim.div_ceil(4);
                let row = &packed[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0.0f32;
                for (c, &xv) in x.x.iter().take(*in_dim).enumerate() {
                    match (row[c / 4] >> ((c % 4) * 2)) & 0x03 {
                        1 => acc += xv,
                        2 => acc -= xv,
                        _ => {}
                    }
                }
                acc * sc
            }
        }
    }

    #[inline]
    fn dot_chunk_1(&self, r0: usize, x: &PreparedInput, chunk: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if let Self::Q4(m) = self
            && has_avx512_vnni()
            && x.q8_eo.len() >= m.in_dim
            && x.q8_scales.len() >= m.in_dim / Q4_GROUP_SIZE
            && x.q8_bias.len() >= m.in_dim / Q4_GROUP_SIZE
        {
            let mut i = 0usize;
            let n = chunk.len();
            while i + 4 <= n && r0 + i + 3 < m.out_dim {
                let mut tmp = [0.0f32; 4];
                // SAFETY: AVX-512 VNNI verified; `r0 + i + 3 < m.out_dim` because `chunk` is within `out_dim`.
                unsafe { dot_q4_g64_vnni_4rows(m, r0 + i, x, &mut tmp) };
                chunk[i..i + 4].copy_from_slice(&tmp);
                i += 4;
            }
            while i < n {
                chunk[i] = self.dot_row(r0 + i, x);
                i += 1;
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if let Self::Bf16 { data, in_dim, .. } = self {
            let mut i = 0usize;
            let n = chunk.len();
            while i + 4 <= n {
                let mut tmp = [0.0f32; 4];
                crate::dot_bf16_4rows(data, r0 + i, *in_dim, &x.x, &mut tmp);
                chunk[i..i + 4].copy_from_slice(&tmp);
                i += 4;
            }
            while i < n {
                chunk[i] = self.dot_row(r0 + i, x);
                i += 1;
            }
            return;
        }
        for (i, dst) in chunk.iter_mut().enumerate() {
            *dst = self.dot_row(r0 + i, x);
        }
    }

    /// Dequantizes one row (used for embedding lookups).
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        match self {
            Self::Q4(m) => {
                let ppr = m.in_dim / 2;
                let gpr = m.in_dim / Q4_GROUP_SIZE;
                let packed = &m.packed[r * ppr..(r + 1) * ppr];
                let scales = &m.scales[r * gpr..(r + 1) * gpr];
                let mut out = Vec::with_capacity(m.in_dim);
                for (g, &s) in scales.iter().enumerate() {
                    for &b in &packed[g * 32..(g + 1) * 32] {
                        out.push(((b & 0x0F) as i32 - 8) as f32 * s);
                        out.push((((b >> 4) & 0x0F) as i32 - 8) as f32 * s);
                    }
                }
                out
            }
            Self::Ladder(m) => {
                let mut out = vec![0.0f32; m.in_dim];
                m.dequant_row(r, &mut out);
                out
            }
            Self::Bf16 { data, in_dim, .. } => data[r * in_dim * 2..(r + 1) * in_dim * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            Self::Ternary158 {
                packed,
                scales,
                in_dim,
                ..
            } => {
                let row_bytes = in_dim.div_ceil(4);
                let row = &packed[r * row_bytes..(r + 1) * row_bytes];
                let sc = scales[r];
                (0..*in_dim)
                    .map(|c| match (row[c / 4] >> ((c % 4) * 2)) & 0x03 {
                        1 => sc,
                        2 => -sc,
                        _ => 0.0,
                    })
                    .collect()
            }
        }
    }

    /// Computes `out[t * out_dim + r] = W[r] · xs[t]` for every token `t`.
    ///
    /// Each weight row is streamed from RAM once and applied to all tokens while it sits in L1,
    /// which turns the prefill from `T` full weight sweeps into one.
    pub fn matmul(&self, xs: &[PreparedInput], out: &mut [f32]) {
        let t = xs.len();
        let od = self.out_dim();
        debug_assert_eq!(out.len(), t * od);
        let threads = cpu_threads().max(1);
        let rows_per_task = (od / (threads * 4)).max(MIN_ROWS_PER_TASK);

        if t == 1 {
            let x = &xs[0];
            run_in_cpu_pool(|| {
                out.par_chunks_mut(rows_per_task)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r0 = ci * rows_per_task;
                        self.dot_chunk_1(r0, x, chunk);
                    });
            });
            return;
        }

        // Row-major-by-row scratch `[out_dim, t]`, then transpose into `[t, out_dim]`.
        let mut tmp = vec![0.0f32; od * t];
        run_in_cpu_pool(|| {
            tmp.par_chunks_mut(rows_per_task * t)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    let rows_in_chunk = chunk.len() / t;
                    let mut i = 0usize;
                    #[cfg(target_arch = "x86_64")]
                    if let Self::Q4(m) = self
                        && has_avx512_vnni()
                    {
                        let gpr = m.in_dim / Q4_GROUP_SIZE;
                        let all_prep_ok = xs.iter().all(|x| {
                            x.q8_eo.len() >= m.in_dim
                                && x.q8_scales.len() >= gpr
                                && x.q8_bias.len() >= gpr
                        });
                        if all_prep_ok {
                            while i + 4 <= rows_in_chunk {
                                for (j, x) in xs.iter().enumerate() {
                                    let mut tmp4 = [0.0f32; 4];
                                    // SAFETY: AVX-512 VNNI verified; `r0 + i + 3 < m.out_dim`;
                                    // Q8 input buffer lengths checked above.
                                    unsafe { dot_q4_g64_vnni_4rows(m, r0 + i, x, &mut tmp4) };
                                    for (k, &v) in tmp4.iter().enumerate() {
                                        chunk[(i + k) * t + j] = v;
                                    }
                                }
                                i += 4;
                            }
                        }
                    }
                    while i < rows_in_chunk {
                        let row_out = &mut chunk[i * t..(i + 1) * t];
                        for (dst, x) in row_out.iter_mut().zip(xs.iter()) {
                            *dst = self.dot_row(r0 + i, x);
                        }
                        i += 1;
                    }
                });
        });
        for r in 0..od {
            for j in 0..t {
                out[j * od + r] = tmp[r * t + j];
            }
        }
    }
}

#[inline]
pub(crate) fn gelu_tanh(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * g * (1.0 + (SQRT_2_OVER_PI * (g + 0.044_715 * g * g * g)).tanh())
}

#[inline]
pub(crate) fn layernorm_inplace(x: &mut [f32], gamma: &[f32], beta: Option<&[f32]>, eps: f32) {
    let n = x.len().max(1) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps.max(1e-12)).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        let g = gamma.get(i).copied().unwrap_or(1.0);
        let b = beta.and_then(|bb| bb.get(i).copied()).unwrap_or(0.0);
        *v = (*v - mean) * inv * g + b;
    }
}

#[inline]
pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

/// Model dimensions shared by every CPU layer.
#[derive(Debug, Clone)]
pub struct CpuModelConfig {
    pub hidden: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub inter_dim: usize,
    pub vocab: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
    pub rmsnorm_unit_offset: bool,
    pub scale_embeddings: bool,
    pub use_gelu_tanh: bool,
    pub query_pre_attn_scalar: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub is_moe: bool,
    pub is_causal: bool,
    pub is_encoder_post_ln: bool,
}

impl CpuModelConfig {
    /// Detects the per-layer tensor prefix across decoder and encoder SafeTensors layouts.
    pub(crate) fn detect_layer_prefix(entries: &[oktin_loader::TensorEntry]) -> &'static str {
        for cand in [
            "model.layers.",
            "encoder.layer.",
            "roberta.encoder.layer.",
            "bert.encoder.layer.",
            "layers.",
        ] {
            if entries.iter().any(|e| e.name.starts_with(cand)) {
                return cand;
            }
        }
        "model.layers."
    }

    /// Derives the model dimensions from SafeTensors / `.oktin` metadata and tensor shapes.
    /// Supports unfused Llama/Qwen2/Qwen3, fused Phi-3/4 (`qkv_proj`/`gate_up_proj`),
    /// Gemma 2/3, sparse MoE (Mixtral / Qwen2-MoE / Qwen3-MoE), and post-LN encoders
    /// (BERT / RoBERTa / XLM-RoBERTa / BGE-M3 / NomicBERT).
    pub fn from_loader(loader: &dyn ModelFormatLoader, max_seq: usize) -> Result<Self, String> {
        let meta = loader.metadata();
        let entries = loader.tensor_entries();
        let layer_prefix = Self::detect_layer_prefix(entries);
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let is_encoder_post_ln =
            arch_desc.arch.is_encoder_only() || layer_prefix.contains("encoder.layer.");
        let is_causal = if is_encoder_post_ln {
            false
        } else {
            meta.is_causal
        };
        let shape0_opt = |name: &str| -> Option<usize> {
            entries
                .iter()
                .find(|e| e.name == name)
                .and_then(|e| e.shape.first().copied())
        };
        let hidden = meta.hidden_size as usize;
        let num_heads_raw = meta.num_attention_heads as usize;
        let num_kv_heads_raw = meta.num_key_value_heads as usize;
        let (q_dim, kv_dim, num_heads, num_kv_heads, head_dim) = if let (Some(qd), Some(kvd)) = (
            shape0_opt(&format!("{layer_prefix}0.self_attn.q_proj.weight")),
            shape0_opt(&format!("{layer_prefix}0.self_attn.k_proj.weight")),
        ) {
            let nh = if num_heads_raw > 0 {
                num_heads_raw
            } else {
                (qd / 128).max(1)
            };
            let hd = meta.head_dim.unwrap_or((qd / nh).max(1));
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                (kvd / hd).max(1)
            };
            (qd, kvd, nh, nkv, hd)
        } else if let (Some(qd), Some(kvd)) = (
            shape0_opt(&format!("{layer_prefix}0.attention.self.query.weight")),
            shape0_opt(&format!("{layer_prefix}0.attention.self.key.weight")),
        ) {
            let nh = if num_heads_raw > 0 {
                num_heads_raw
            } else {
                (qd / 64).max(1)
            };
            let hd = meta.head_dim.unwrap_or((qd / nh).max(1));
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                (kvd / hd).max(1)
            };
            (qd, kvd, nh, nkv, hd)
        } else if let Some(qkv_rows) =
            shape0_opt(&format!("{layer_prefix}0.self_attn.qkv_proj.weight"))
        {
            let nh = if num_heads_raw > 0 {
                num_heads_raw
            } else {
                return Err("missing num_attention_heads for fused qkv_proj".to_string());
            };
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh).max(1));
            let qd = nh * hd;
            let kvd = nkv * hd;
            if qkv_rows != qd + 2 * kvd {
                return Err(format!(
                    "fused qkv_proj row mismatch: got {qkv_rows}, expected {} ({qd}+2*{kvd})",
                    qd + 2 * kvd
                ));
            }
            (qd, kvd, nh, nkv, hd)
        } else if entries
            .iter()
            .any(|e| e.name == format!("{layer_prefix}0.linear_attn.in_proj_qkv.weight"))
        {
            let q_entry = entries.iter().find(|e| {
                e.name.starts_with(layer_prefix) && e.name.ends_with(".self_attn.q_proj.weight")
            });
            let k_entry = entries.iter().find(|e| {
                e.name.starts_with(layer_prefix) && e.name.ends_with(".self_attn.k_proj.weight")
            });
            let nh = num_heads_raw.max(1);
            let nkv = if num_kv_heads_raw > 0 {
                num_kv_heads_raw
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh).max(1));
            let qd = q_entry
                .and_then(|e| e.shape.first().copied())
                .unwrap_or(nh * hd);
            let kvd = k_entry
                .and_then(|e| e.shape.first().copied())
                .unwrap_or(nkv * hd);
            (qd, kvd, nh, nkv, hd)
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.self_attn.q_proj.weight (or qkv_proj.weight)"
            ));
        };
        let (inter_dim, is_moe) = if let Some(id) =
            shape0_opt(&format!("{layer_prefix}0.mlp.gate_proj.weight"))
        {
            (id, false)
        } else if let Some(id) = shape0_opt(&format!("{layer_prefix}0.intermediate.dense.weight")) {
            (id, false)
        } else if let Some(gu) = shape0_opt(&format!("{layer_prefix}0.mlp.gate_up_proj.weight")) {
            if !gu.is_multiple_of(2) {
                return Err(format!("fused gate_up_proj has odd row count: {gu}"));
            }
            (gu / 2, false)
        } else if let Some(id) = shape0_opt(&format!(
            "{layer_prefix}0.block_sparse_moe.experts.0.w1.weight"
        )) {
            (id, true)
        } else if let Some(id) =
            shape0_opt(&format!("{layer_prefix}0.mlp.experts.0.gate_proj.weight"))
        {
            (id, true)
        } else {
            return Err(format!(
                "missing tensor: {layer_prefix}0.mlp.gate_proj.weight (or gate_up_proj / experts)"
            ));
        };
        let use_gelu_tanh = arch_desc.activation == oktin_loader::arch::ActivationKind::GeluTanh
            || meta
                .hidden_act
                .as_deref()
                .is_some_and(|a| a.to_ascii_lowercase().contains("gelu"));
        let prf = meta.partial_rotary_factor;
        let rotary_dim = if prf > 0.0 && prf < 1.0 {
            (((head_dim as f32 * prf) as usize) & !1).clamp(2, head_dim)
        } else {
            head_dim
        };
        Ok(Self {
            hidden,
            q_dim,
            kv_dim,
            inter_dim,
            vocab: meta.vocab_size as usize,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rms_eps: if meta.rms_norm_eps > 0.0 {
                meta.rms_norm_eps
            } else {
                1e-6
            },
            rope_theta: if meta.rope_theta > 0.0 {
                meta.rope_theta
            } else {
                arch_desc.default_rope_theta
            },
            max_seq,
            rmsnorm_unit_offset: arch_desc.rmsnorm_unit_offset,
            scale_embeddings: arch_desc.scale_embeddings,
            use_gelu_tanh,
            query_pre_attn_scalar: meta.query_pre_attn_scalar,
            attn_logit_softcapping: meta.attn_logit_softcapping,
            final_logit_softcapping: meta.final_logit_softcapping,
            is_moe: is_moe || arch_desc.is_moe,
            is_causal,
            is_encoder_post_ln,
        })
    }
}

/// Pre-computed rotate-half RoPE frequencies (avoids `powf` per element per token).
/// Supports partial rotary embeddings (`rotary_dim < head_dim`, e.g. Phi-4-mini `0.75 * 128 = 96`).
pub struct Rope {
    inv_freq: Vec<f32>,
    head_dim: usize,
    rotary_dim: usize,
}

impl Rope {
    pub fn new(head_dim: usize, theta: f32) -> Self {
        Self::new_partial(head_dim, head_dim, theta)
    }

    pub fn new_partial(head_dim: usize, rotary_dim: usize, theta: f32) -> Self {
        let r_dim = (rotary_dim.min(head_dim) & !1).max(2).min(head_dim);
        let half = r_dim / 2;
        let inv_freq = (0..half)
            .map(|i| 1.0 / theta.powf((2.0 * i as f32) / r_dim as f32))
            .collect();
        Self {
            inv_freq,
            head_dim,
            rotary_dim: r_dim,
        }
    }

    fn apply(&self, heads: &mut [f32], pos: usize) {
        let half = self.rotary_dim / 2;
        if half <= 128 {
            let mut sc = [(0.0f32, 1.0f32); 128];
            for (i, &f) in self.inv_freq.iter().take(half).enumerate() {
                sc[i] = (pos as f32 * f).sin_cos();
            }
            for head in heads.chunks_exact_mut(self.head_dim) {
                for (i, &(s, c)) in sc[..half].iter().enumerate() {
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * c - x1 * s;
                    head[i + half] = x1 * c + x0 * s;
                }
            }
            return;
        }
        let sc: Vec<(f32, f32)> = self
            .inv_freq
            .iter()
            .map(|f| (pos as f32 * f).sin_cos())
            .collect();
        for head in heads.chunks_exact_mut(self.head_dim) {
            for (i, &(s, c)) in sc.iter().enumerate() {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

pub(crate) fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len().max(1) as f64);
    let inv = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
}

pub(crate) fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len().max(1) as f64);
    let inv = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    for (a, &b) in x.iter_mut().zip(w) {
        *a = *a * inv * b;
    }
}

pub(crate) fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

/// One sparse MoE expert FFN triplet (`gate`/`w1`, `up`/`w3`, `down`/`w2`).
pub struct CpuMoeExpert {
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub down_w: HostWeight,
}

/// Sparse MoE router + experts block (Mixtral / Qwen2-MoE / Qwen3-MoE).
pub struct CpuMoeBlock {
    pub router: Vec<f32>,
    pub num_experts: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub experts: Vec<CpuMoeExpert>,
}

impl CpuMoeBlock {
    pub fn memory_bytes(&self) -> usize {
        self.router.len() * 4
            + self
                .experts
                .iter()
                .map(|e| e.gate_w.memory_bytes() + e.up_w.memory_bytes() + e.down_w.memory_bytes())
                .sum::<usize>()
    }

    /// Executes sparse top-k MoE routing for one token (`x.len() == hidden`) and returns `[hidden]`.
    pub fn forward_token(&self, x: &[f32], use_gelu_tanh: bool) -> (Vec<f32>, Vec<(usize, f32)>) {
        let mut logits = vec![0.0f32; self.num_experts];
        for (e_idx, logit) in logits.iter_mut().enumerate() {
            let row = &self.router[e_idx * self.hidden..(e_idx + 1) * self.hidden];
            *logit = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, (l - max_l).exp()))
            .collect();
        let sum_all: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= sum_all;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let k = self.top_k.min(self.num_experts).max(1);
        probs.truncate(k);
        if self.norm_topk_prob {
            let sum_k: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
            for (_, p) in &mut probs {
                *p /= sum_k;
            }
        }
        let mut out = vec![0.0f32; self.hidden];
        let x_prep = PreparedInput::new(x.to_vec());
        for &(expert_id, weight) in &probs {
            let ex = &self.experts[expert_id];
            let id = ex.gate_w.out_dim();
            let mut gate = vec![0.0f32; id];
            let mut up = vec![0.0f32; id];
            ex.gate_w.matmul(std::slice::from_ref(&x_prep), &mut gate);
            ex.up_w.matmul(std::slice::from_ref(&x_prep), &mut up);
            let act_vec: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| {
                    let a = if use_gelu_tanh {
                        gelu_tanh(g)
                    } else {
                        g / (1.0 + (-g).exp())
                    };
                    a * u
                })
                .collect();
            let act_prep = PreparedInput::new_for(act_vec, ex.down_w.needs_q4_prep());
            let mut e_out = vec![0.0f32; self.hidden];
            ex.down_w.matmul(&[act_prep], &mut e_out);
            for (o, &v) in out.iter_mut().zip(&e_out) {
                *o += weight * v;
            }
        }
        (out, probs)
    }
}

/// CPU Gated DeltaNet (`Qwen3.5` / SSM) linear-attention layer with constant `O(1)` state.
pub struct CpuLinearAttn {
    pub in_proj_qkv: HostWeight,
    pub in_proj_a: Option<HostWeight>,
    pub in_proj_b: Option<HostWeight>,
    pub conv1d_w: Vec<f32>,
    pub conv1d_b: Option<Vec<f32>>,
    pub out_proj: HostWeight,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub state: crate::linear_attn::GatedDeltaNetState,
    pub snapshot: Option<crate::linear_attn::GatedDeltaNetState>,
}

impl CpuLinearAttn {
    pub fn memory_bytes(&self) -> usize {
        self.in_proj_qkv.memory_bytes()
            + self.in_proj_a.as_ref().map_or(0, HostWeight::memory_bytes)
            + self.in_proj_b.as_ref().map_or(0, HostWeight::memory_bytes)
            + self.out_proj.memory_bytes()
            + (self.conv1d_w.len()
                + self.conv1d_b.as_ref().map_or(0, Vec::len)
                + self.a_log.len()
                + self.dt_bias.len())
                * 4
            + self.state.memory_bytes()
            + self
                .snapshot
                .as_ref()
                .map_or(0, crate::linear_attn::GatedDeltaNetState::memory_bytes)
    }

    pub fn save_snapshot(&mut self) {
        self.snapshot = Some(self.state.clone());
    }

    pub fn restore_snapshot(&mut self) -> bool {
        if let Some(ref snap) = self.snapshot {
            self.state = snap.clone();
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        self.state.clear();
        if let Some(ref mut snap) = self.snapshot {
            snap.clear();
        }
        self.snapshot = None;
    }

    pub fn forward_tokens_residual(
        &mut self,
        normed: &[f32],
        hidden: &mut [f32],
        t: usize,
        hidden_dim: usize,
        zdr_strict: bool,
    ) {
        let cfg = self.state.cfg;
        let qkv_dim = cfg.qkv_dim();
        let conv_dim = cfg.conv_dim();
        let nh = cfg.num_heads;
        let mut qkv = vec![0.0f32; conv_dim];
        let mut conv_out = vec![0.0f32; conv_dim];
        let mut attn_out = vec![0.0f32; qkv_dim];
        let mut proj = vec![0.0f32; hidden_dim];
        let mut a_raw = vec![0.0f32; nh];
        let mut b_raw = vec![0.0f32; nh];
        let need_qkv_prep = self.in_proj_qkv.needs_q4_prep();
        let need_a_prep = self
            .in_proj_a
            .as_ref()
            .is_some_and(HostWeight::needs_q4_prep);
        let need_b_prep = self
            .in_proj_b
            .as_ref()
            .is_some_and(HostWeight::needs_q4_prep);
        let need_o_prep = self.out_proj.needs_q4_prep();
        for j in 0..t {
            let n_row = &normed[j * hidden_dim..(j + 1) * hidden_dim];
            let inp = [PreparedInput::new_for(n_row.to_vec(), need_qkv_prep)];
            self.in_proj_qkv.matmul(&inp, &mut qkv);
            if let Some(ref wa) = self.in_proj_a {
                if need_a_prep == need_qkv_prep {
                    wa.matmul(&inp, &mut a_raw);
                } else {
                    let a_inp = [PreparedInput::new_for(n_row.to_vec(), need_a_prep)];
                    wa.matmul(&a_inp, &mut a_raw);
                }
            }
            if let Some(ref wb) = self.in_proj_b {
                if need_b_prep == need_qkv_prep {
                    wb.matmul(&inp, &mut b_raw);
                } else {
                    let b_inp = [PreparedInput::new_for(n_row.to_vec(), need_b_prep)];
                    wb.matmul(&b_inp, &mut b_raw);
                }
            }
            crate::linear_attn::causal_conv1d_silu_step(
                &qkv,
                &mut self.state.conv_state,
                &self.conv1d_w,
                self.conv1d_b.as_deref(),
                conv_dim,
                cfg.conv_kernel,
                &mut conv_out,
            );
            let q = &conv_out[..qkv_dim];
            let k = &conv_out[qkv_dim..2 * qkv_dim];
            let v = &conv_out[2 * qkv_dim..3 * qkv_dim];
            crate::linear_attn::deltanet_recurrent_step(
                &mut self.state,
                q,
                k,
                v,
                &a_raw,
                &b_raw,
                &self.a_log,
                &self.dt_bias,
                &mut attn_out,
            );
            let o_inp = [PreparedInput::new_for(attn_out.clone(), need_o_prep)];
            self.out_proj.matmul(&o_inp, &mut proj);
            let dst_row = &mut hidden[j * hidden_dim..(j + 1) * hidden_dim];
            for (dst, &pv) in dst_row.iter_mut().zip(&proj) {
                *dst += pv;
            }
        }
        if zdr_strict {
            oktin_protocol::zeroize_f32(&mut qkv);
            oktin_protocol::zeroize_f32(&mut conv_out);
            oktin_protocol::zeroize_f32(&mut attn_out);
            oktin_protocol::zeroize_f32(&mut proj);
            oktin_protocol::zeroize_f32(&mut a_raw);
            oktin_protocol::zeroize_f32(&mut b_raw);
        }
    }
}

/// One transformer decoder or encoder layer resident in RAM, with its own KV cache.
pub struct CpuLayer {
    pub in_norm: Vec<f32>,
    pub in_norm_b: Option<Vec<f32>>,
    pub q_w: HostWeight,
    pub q_b: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_w: HostWeight,
    pub k_b: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_w: HostWeight,
    pub v_b: Option<Vec<f32>>,
    pub o_w: HostWeight,
    pub o_b: Option<Vec<f32>>,
    pub post_norm: Vec<f32>,
    pub post_norm_b: Option<Vec<f32>>,
    pub pre_ffn_norm: Option<Vec<f32>>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub up_b: Option<Vec<f32>>,
    pub down_w: HostWeight,
    pub down_b: Option<Vec<f32>>,
    pub has_gate: bool,
    pub moe: Option<CpuMoeBlock>,
    pub linear_attn: Option<CpuLinearAttn>,
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    turbo_seed: u64,
    turbo_n_kv: usize,
    turbo_padded_hd: usize,
    zdr_strict: bool,
    k_turbo: Vec<i8>,
    k_turbo_scale: Vec<f32>,
    v_turbo: Vec<i8>,
    v_turbo_scale: Vec<f32>,
}

impl CpuLayer {
    /// Loads layer `l` from the model, quantizing projections to `Q4_G64` when `use_q4` is set.
    /// The mmap pages of every tensor are released right after the copy so RSS stays bounded.
    pub fn load(loader: &dyn ModelFormatLoader, l: usize, use_q4: bool) -> Result<Self, String> {
        Self::load_with_cache(loader, l, use_q4, None, None)
    }

    /// Loads layer `l` with an optional device-agnostic `.oktin` Q4 cache reader/writer.
    /// On a cache hit for `Q4_G64` weights, the BF16 `.safetensors` pages are never even faulted.
    pub fn load_with_cache(
        loader: &dyn ModelFormatLoader,
        l: usize,
        use_q4: bool,
        q4_cache: Option<&oktin_loader::q4_cache::Q4CacheMmap>,
        cache_writer: Option<&mut oktin_loader::q4_cache::Q4CacheWriter>,
    ) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy_and_cache(
            loader,
            l,
            loader.metadata().layer_count as usize,
            policy,
            q4_cache,
            cache_writer,
        )
    }

    /// Loads layer `l` using a full [`CpuQuantPolicy`] (supports `Q2_I64`–`Q8_G64`, `auto`, `bf16`).
    pub fn load_with_policy(
        loader: &dyn ModelFormatLoader,
        l: usize,
        total_layers: usize,
        policy: CpuQuantPolicy,
    ) -> Result<Self, String> {
        Self::load_with_policy_and_cache(loader, l, total_layers, policy, None, None)
    }

    /// Loads layer `l` with a full [`CpuQuantPolicy`] and optional `.oktin` Q4 cache reader/writer.
    pub fn load_with_policy_and_cache(
        loader: &dyn ModelFormatLoader,
        l: usize,
        total_layers: usize,
        policy: CpuQuantPolicy,
        q4_cache: Option<&oktin_loader::q4_cache::Q4CacheMmap>,
        mut cache_writer: Option<&mut oktin_loader::q4_cache::Q4CacheWriter>,
    ) -> Result<Self, String> {
        let meta = loader.metadata();
        let arch_desc =
            oktin_loader::arch::ModelArch::from_model_type(&meta.model_type).descriptor();
        let unit_offset = arch_desc.rmsnorm_unit_offset;
        let entries = loader.tensor_entries();
        let layer_prefix = CpuModelConfig::detect_layer_prefix(entries);
        let layer_base = format!("{layer_prefix}{l}.");
        let read = |name: &str| -> Result<&[u8], String> {
            loader
                .weights_slice(name)
                .map_err(|e| format!("read {name}: {e}"))
        };
        let mut weight = |suffix: &str| -> Result<HostWeight, String> {
            let name = format!("{layer_base}{suffix}");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let tier = policy.resolve_tensor(&name, total_layers);
            if tier == Some(QuantTier::Q4G64)
                && e.shape.len() == 2
                && let Some(cache) = q4_cache
                && let Some((od, id, q4, scales)) = cache.get(&name)
                && od == e.shape[0]
                && id == e.shape[1]
                && let Some(m) = Q4Matrix::from_raw_bf16_scales(q4, scales, od, id)
            {
                cache.advise_dont_need(&name);
                return Ok(HostWeight::Q4(m));
            }
            let bytes = read(&name)?;
            let bf16 = to_bf16_bytes(&name, e.dtype, bytes)?;
            let (out_dim, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => (1, bf16.len() / 2),
            };
            let w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier)?;
            if let (Some(writer), HostWeight::Q4(m)) = (cache_writer.as_deref_mut(), &w) {
                let scales_bf16 = m.scales_to_bf16_bytes();
                let _ = writer.write_entry(&oktin_loader::q4_cache::Q4CacheEntry {
                    name: &name,
                    out_dim: m.out_dim,
                    in_dim: m.in_dim,
                    q4_data: &m.packed,
                    scales_bf16: &scales_bf16,
                });
            }
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            Ok(w)
        };
        let vec_opt = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
            let name = format!("{layer_base}{suffix}");
            if let Some(e) = entries.iter().find(|e| e.name == name) {
                Ok(Some(decode_tensor_to_f32(&name, e.dtype, read(&name)?)?))
            } else {
                Ok(None)
            }
        };
        let norm_opt = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
            let mut v = vec_opt(suffix)?;
            if unit_offset && let Some(ref mut buf) = v {
                for x in buf.iter_mut() {
                    *x += 1.0;
                }
            }
            Ok(v)
        };
        let norm_req = |suffix: &str| -> Result<Vec<f32>, String> {
            norm_opt(suffix)?.ok_or_else(|| format!("missing tensor: {layer_base}{suffix}"))
        };

        // Post-LN encoder path (BERT / RoBERTa / XLM-RoBERTa / BGE-M3).
        if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}attention.self.query.weight"))
        {
            let dummy_gate = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            return Ok(Self {
                in_norm: norm_req("attention.output.LayerNorm.weight")?,
                in_norm_b: vec_opt("attention.output.LayerNorm.bias")?,
                q_w: weight("attention.self.query.weight")?,
                q_b: vec_opt("attention.self.query.bias")?,
                q_norm: None,
                k_w: weight("attention.self.key.weight")?,
                k_b: vec_opt("attention.self.key.bias")?,
                k_norm: None,
                v_w: weight("attention.self.value.weight")?,
                v_b: vec_opt("attention.self.value.bias")?,
                o_w: weight("attention.output.dense.weight")?,
                o_b: vec_opt("attention.output.dense.bias")?,
                post_norm: norm_req("output.LayerNorm.weight")?,
                post_norm_b: vec_opt("output.LayerNorm.bias")?,
                pre_ffn_norm: None,
                post_ffn_norm: None,
                gate_w: dummy_gate,
                up_w: weight("intermediate.dense.weight")?,
                up_b: vec_opt("intermediate.dense.bias")?,
                down_w: weight("output.dense.weight")?,
                down_b: vec_opt("output.dense.bias")?,
                has_gate: false,
                moe: None,
                linear_attn: None,
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                turbo_seed: 0,
                turbo_n_kv: 0,
                turbo_padded_hd: 0,
                zdr_strict: false,
                k_turbo: Vec::new(),
                k_turbo_scale: Vec::new(),
                v_turbo: Vec::new(),
                v_turbo_scale: Vec::new(),
            });
        }

        let has_gdn = entries
            .iter()
            .any(|e| e.name == format!("{layer_base}linear_attn.in_proj_qkv.weight"))
            && entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.conv1d.weight"))
            && entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.out_proj.weight"));
        let linear_attn = if has_gdn {
            let in_proj_qkv = weight("linear_attn.in_proj_qkv.weight")?;
            let out_proj = weight("linear_attn.out_proj.weight")?;
            let c_name = format!("{layer_base}linear_attn.conv1d.weight");
            let c_entry = entries
                .iter()
                .find(|e| e.name == c_name)
                .ok_or_else(|| format!("missing tensor: {c_name}"))?;
            let conv1d_w = decode_tensor_to_f32(&c_name, c_entry.dtype, read(&c_name)?)?;
            let conv1d_b = vec_opt("linear_attn.conv1d.bias")?;
            let conv_dim = in_proj_qkv.out_dim();
            let conv_kernel = c_entry.shape.last().copied().unwrap_or(0);
            if conv_dim < 3 || !conv_dim.is_multiple_of(3) || conv_kernel == 0 {
                return Err(format!(
                    "invalid GDN conv1d dimensions in {c_name}: conv_dim={conv_dim}, kernel={conv_kernel}"
                ));
            }
            let qkv_dim = conv_dim / 3;
            let head_dim = if let Some(hd) = meta.head_dim
                && hd > 0
                && qkv_dim.is_multiple_of(hd)
            {
                hd
            } else if meta.num_attention_heads > 0
                && qkv_dim.is_multiple_of(meta.num_attention_heads as usize)
            {
                qkv_dim / (meta.num_attention_heads as usize)
            } else {
                out_proj.in_dim().min(qkv_dim)
            };
            if head_dim == 0 || !qkv_dim.is_multiple_of(head_dim) {
                return Err(format!(
                    "invalid GDN head dimensions: qkv_dim={qkv_dim}, head_dim={head_dim}"
                ));
            }
            let num_heads = qkv_dim / head_dim;
            let in_proj_a = if entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.in_proj_a.weight"))
            {
                let w = weight("linear_attn.in_proj_a.weight")?;
                if w.out_dim() != num_heads {
                    return Err(format!(
                        "GDN in_proj_a out_dim={} != num_heads={num_heads}",
                        w.out_dim()
                    ));
                }
                Some(w)
            } else {
                None
            };
            let in_proj_b = if entries
                .iter()
                .any(|e| e.name == format!("{layer_base}linear_attn.in_proj_b.weight"))
            {
                let w = weight("linear_attn.in_proj_b.weight")?;
                if w.out_dim() != num_heads {
                    return Err(format!(
                        "GDN in_proj_b out_dim={} != num_heads={num_heads}",
                        w.out_dim()
                    ));
                }
                Some(w)
            } else {
                None
            };
            let conv_w_need = conv_dim
                .checked_mul(conv_kernel)
                .ok_or_else(|| format!("GDN conv1d weight overflow in {c_name}"))?;
            if conv1d_w.len() < conv_w_need {
                return Err(format!("GDN conv1d weight truncated in {c_name}"));
            }
            let a_log = vec_opt("linear_attn.A_log")?.unwrap_or_else(|| vec![0.0; num_heads]);
            let dt_bias = vec_opt("linear_attn.dt_bias")?.unwrap_or_else(|| vec![0.0; num_heads]);
            if a_log.len() < num_heads || dt_bias.len() < num_heads {
                return Err(format!(
                    "GDN A_log/dt_bias shorter than num_heads={num_heads}"
                ));
            }
            Some(CpuLinearAttn {
                in_proj_qkv,
                in_proj_a,
                in_proj_b,
                conv1d_w,
                conv1d_b,
                out_proj,
                a_log,
                dt_bias,
                state: crate::linear_attn::GatedDeltaNetState::new(
                    crate::linear_attn::GatedDeltaNetConfig {
                        num_heads,
                        head_dim,
                        conv_kernel,
                        rms_eps: loader.metadata().rms_norm_eps.max(1e-12),
                    },
                ),
                snapshot: None,
            })
        } else {
            None
        };
        let empty_w = || HostWeight::Bf16 {
            data: Vec::new(),
            out_dim: 0,
            in_dim: 0,
        };
        let (q_w, q_b, k_w, k_b, v_w, v_b) = if has_gdn {
            (empty_w(), None, empty_w(), None, empty_w(), None)
        } else if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}self_attn.q_proj.weight"))
        {
            (
                weight("self_attn.q_proj.weight")?,
                vec_opt("self_attn.q_proj.bias")?,
                weight("self_attn.k_proj.weight")?,
                vec_opt("self_attn.k_proj.bias")?,
                weight("self_attn.v_proj.weight")?,
                vec_opt("self_attn.v_proj.bias")?,
            )
        } else {
            let name = format!("{layer_base}self_attn.qkv_proj.weight");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bf16 = to_bf16_bytes(&name, e.dtype, read(&name)?)?;
            let hidden = meta.hidden_size as usize;
            let nh = meta.num_attention_heads as usize;
            let nkv = if meta.num_key_value_heads > 0 {
                meta.num_key_value_heads as usize
            } else {
                nh
            };
            let hd = meta.head_dim.unwrap_or_else(|| (hidden / nh.max(1)).max(1));
            let qd = nh * hd;
            let kvd = nkv * hd;
            let row_b = hidden
                .checked_mul(2)
                .ok_or_else(|| "hidden*2 overflow".to_string())?;
            let q_end = qd
                .checked_mul(row_b)
                .ok_or_else(|| "qkv q_end overflow".to_string())?;
            let k_end = qd
                .checked_add(kvd)
                .and_then(|s| s.checked_mul(row_b))
                .ok_or_else(|| "qkv k_end overflow".to_string())?;
            let v_end = qd
                .checked_add(kvd.saturating_mul(2))
                .and_then(|s| s.checked_mul(row_b))
                .ok_or_else(|| "qkv v_end overflow".to_string())?;
            if bf16.len() < v_end {
                return Err(format!(
                    "fused qkv_proj {name} too short: got {} bytes, need {v_end}",
                    bf16.len()
                ));
            }
            let q_slice = &bf16[0..q_end];
            let k_slice = &bf16[q_end..k_end];
            let v_slice = &bf16[k_end..v_end];
            let q_t = policy.resolve_tensor(
                &format!("{layer_base}self_attn.q_proj.weight"),
                total_layers,
            );
            let k_t = policy.resolve_tensor(
                &format!("{layer_base}self_attn.k_proj.weight"),
                total_layers,
            );
            let v_t = policy.resolve_tensor(
                &format!("{layer_base}self_attn.v_proj.weight"),
                total_layers,
            );
            let qkv_b = vec_opt("self_attn.qkv_proj.bias")?;
            let (qb, kb, vb) = if let Some(b) = qkv_b {
                let total_b = kvd
                    .checked_mul(2)
                    .and_then(|v| qd.checked_add(v))
                    .ok_or_else(|| "fused qkv_proj.bias size overflow".to_string())?;
                if b.len() < total_b {
                    return Err(format!(
                        "fused qkv_proj.bias too short: got {}, need {total_b}",
                        b.len()
                    ));
                }
                (
                    Some(b[0..qd].to_vec()),
                    Some(b[qd..qd + kvd].to_vec()),
                    Some(b[qd + kvd..total_b].to_vec()),
                )
            } else {
                (None, None, None)
            };
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            (
                HostWeight::from_bf16_with_tier(q_slice, qd, hidden, q_t)?,
                qb,
                HostWeight::from_bf16_with_tier(k_slice, kvd, hidden, k_t)?,
                kb,
                HostWeight::from_bf16_with_tier(v_slice, kvd, hidden, v_t)?,
                vb,
            )
        };

        // Load MLP: Dense (gate/up/down), Phi-3/4 fused (gate_up_proj), or Sparse MoE (Mixtral/Qwen-MoE)
        let mixtral_router = format!("{layer_base}block_sparse_moe.gate.weight");
        let qwen_router = format!("{layer_base}mlp.gate.weight");
        let (gate_w, up_w, down_w, moe) = if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}mlp.gate_proj.weight"))
        {
            (
                weight("mlp.gate_proj.weight")?,
                weight("mlp.up_proj.weight")?,
                weight("mlp.down_proj.weight")?,
                None,
            )
        } else if entries
            .iter()
            .any(|e| e.name == format!("{layer_base}mlp.gate_up_proj.weight"))
        {
            let name = format!("{layer_base}mlp.gate_up_proj.weight");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bf16 = to_bf16_bytes(&name, e.dtype, read(&name)?)?;
            let (total_rows, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => return Err(format!("invalid gate_up_proj shape in {name}")),
            };
            let id = total_rows / 2;
            let mid = id
                .checked_mul(in_dim)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("gate_up_proj size overflow in {name}"))?;
            let total_b = mid
                .checked_mul(2)
                .ok_or_else(|| format!("gate_up_proj total overflow in {name}"))?;
            if bf16.len() < total_b {
                return Err(format!(
                    "fused gate_up_proj {name} too short: got {} bytes, need {total_b}",
                    bf16.len()
                ));
            }
            let gt =
                policy.resolve_tensor(&format!("{layer_base}mlp.gate_proj.weight"), total_layers);
            let ut =
                policy.resolve_tensor(&format!("{layer_base}mlp.up_proj.weight"), total_layers);
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            (
                HostWeight::from_bf16_with_tier(&bf16[..mid], id, in_dim, gt)?,
                HostWeight::from_bf16_with_tier(&bf16[mid..total_b], id, in_dim, ut)?,
                weight("mlp.down_proj.weight")?,
                None,
            )
        } else if let Some((router_name, is_mixtral)) =
            if entries.iter().any(|e| e.name == mixtral_router) {
                Some((mixtral_router, true))
            } else if entries.iter().any(|e| e.name == qwen_router) {
                Some((qwen_router, false))
            } else {
                None
            }
        {
            let re = entries
                .iter()
                .find(|e| e.name == router_name)
                .ok_or_else(|| format!("missing router: {router_name}"))?;
            let router = decode_tensor_to_f32(&router_name, re.dtype, read(&router_name)?)?;
            let num_experts = re.shape.first().copied().unwrap_or(meta.num_experts);
            let hidden = re
                .shape
                .get(1)
                .copied()
                .unwrap_or(meta.hidden_size as usize);
            let top_k = meta.num_experts_per_tok.max(1);
            let mut experts = Vec::with_capacity(num_experts);
            for ei in 0..num_experts {
                let (g_sfx, u_sfx, d_sfx) = if is_mixtral {
                    (
                        format!("block_sparse_moe.experts.{ei}.w1.weight"),
                        format!("block_sparse_moe.experts.{ei}.w3.weight"),
                        format!("block_sparse_moe.experts.{ei}.w2.weight"),
                    )
                } else {
                    (
                        format!("mlp.experts.{ei}.gate_proj.weight"),
                        format!("mlp.experts.{ei}.up_proj.weight"),
                        format!("mlp.experts.{ei}.down_proj.weight"),
                    )
                };
                experts.push(CpuMoeExpert {
                    gate_w: weight(&g_sfx)?,
                    up_w: weight(&u_sfx)?,
                    down_w: weight(&d_sfx)?,
                });
            }
            let dummy = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            let dummy2 = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            let dummy3 = HostWeight::Bf16 {
                data: Vec::new(),
                out_dim: 0,
                in_dim: 0,
            };
            (
                dummy,
                dummy2,
                dummy3,
                Some(CpuMoeBlock {
                    router,
                    num_experts,
                    hidden,
                    top_k,
                    norm_topk_prob: meta.norm_topk_prob,
                    experts,
                }),
            )
        } else {
            return Err(format!("missing MLP tensors in layer {l}"));
        };

        Ok(Self {
            in_norm: norm_req("input_layernorm.weight")?,
            in_norm_b: None,
            q_w,
            q_b,
            q_norm: norm_opt("self_attn.q_norm.weight")?,
            k_w,
            k_b,
            k_norm: norm_opt("self_attn.k_norm.weight")?,
            v_w,
            v_b,
            o_w: if has_gdn {
                empty_w()
            } else {
                weight("self_attn.o_proj.weight")?
            },
            o_b: None,
            post_norm: norm_req("post_attention_layernorm.weight")?,
            post_norm_b: None,
            pre_ffn_norm: norm_opt("pre_feedforward_layernorm.weight")?,
            post_ffn_norm: norm_opt("post_feedforward_layernorm.weight")?,
            gate_w,
            up_w,
            up_b: None,
            down_w,
            down_b: None,
            has_gate: true,
            moe,
            linear_attn,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            turbo_seed: 0,
            turbo_n_kv: 0,
            turbo_padded_hd: 0,
            zdr_strict: false,
            k_turbo: Vec::new(),
            k_turbo_scale: Vec::new(),
            v_turbo: Vec::new(),
            v_turbo_scale: Vec::new(),
        })
    }

    pub fn weights_bytes(&self) -> usize {
        [
            &self.q_w,
            &self.k_w,
            &self.v_w,
            &self.o_w,
            &self.gate_w,
            &self.up_w,
            &self.down_w,
        ]
        .iter()
        .map(|w| w.memory_bytes())
        .sum::<usize>()
            + self.moe.as_ref().map_or(0, CpuMoeBlock::memory_bytes)
            + self
                .linear_attn
                .as_ref()
                .map_or(0, CpuLinearAttn::memory_bytes)
    }

    pub fn set_zdr_strict(&mut self, strict: bool) {
        self.zdr_strict = strict;
    }

    /// Converts all dense projection matrices in this layer to native BitNet b1.58 ternary format.
    pub fn convert_weights_to_ternary_158(&mut self) {
        self.q_w = self.q_w.to_ternary_158();
        self.k_w = self.k_w.to_ternary_158();
        self.v_w = self.v_w.to_ternary_158();
        self.o_w = self.o_w.to_ternary_158();
        self.gate_w = self.gate_w.to_ternary_158();
        self.up_w = self.up_w.to_ternary_158();
        self.down_w = self.down_w.to_ternary_158();
    }

    pub fn set_turbo_kv(&mut self, enabled: bool, layer_idx: usize) {
        let new_seed = if enabled {
            0x517c_c1b7_2722_0a95u64 ^ (layer_idx as u64)
        } else {
            0
        };
        if self.turbo_seed != new_seed {
            self.clear_and_shrink();
            self.turbo_seed = new_seed;
            self.turbo_n_kv = 0;
            self.turbo_padded_hd = 0;
        }
    }

    pub fn kv_cache_bytes(&self) -> usize {
        if self.turbo_seed != 0 {
            self.k_turbo.capacity()
                + self.v_turbo.capacity()
                + (self.k_turbo_scale.capacity() + self.v_turbo_scale.capacity()) * 4
        } else {
            (self.k_cache.capacity() + self.v_cache.capacity()) * 2
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.weights_bytes() + self.kv_cache_bytes()
    }

    /// Drops cached positions `>= len` (longest-common-prefix KV reuse).
    pub fn truncate(&mut self, len: usize, kv_dim: usize) {
        let new_len = len.saturating_mul(kv_dim);
        if self.zdr_strict {
            if new_len < self.k_cache.len() {
                self.k_cache[new_len..].fill(0);
            }
            if new_len < self.v_cache.len() {
                self.v_cache[new_len..].fill(0);
            }
        }
        self.k_cache.truncate(new_len);
        self.v_cache.truncate(new_len);
        if self.turbo_seed != 0 && self.turbo_n_kv > 0 && self.turbo_padded_hd > 0 {
            self.truncate_turbo(len, self.turbo_n_kv, self.turbo_padded_hd);
        }
    }

    pub fn truncate_turbo(&mut self, len: usize, n_kv: usize, padded_hd: usize) {
        let kv_len = len.saturating_mul(n_kv).saturating_mul(padded_hd);
        let sc_len = len.saturating_mul(n_kv);
        if self.zdr_strict {
            if kv_len < self.k_turbo.len() {
                self.k_turbo[kv_len..].fill(0);
            }
            if kv_len < self.v_turbo.len() {
                self.v_turbo[kv_len..].fill(0);
            }
            if sc_len < self.k_turbo_scale.len() {
                self.k_turbo_scale[sc_len..].fill(0.0);
            }
            if sc_len < self.v_turbo_scale.len() {
                self.v_turbo_scale[sc_len..].fill(0.0);
            }
        }
        self.k_turbo.truncate(kv_len);
        self.v_turbo.truncate(kv_len);
        self.k_turbo_scale.truncate(sc_len);
        self.v_turbo_scale.truncate(sc_len);
    }

    pub fn clear(&mut self) {
        if self.zdr_strict {
            self.k_cache.fill(0);
            self.v_cache.fill(0);
            self.k_turbo.fill(0);
            self.v_turbo.fill(0);
            self.k_turbo_scale.fill(0.0);
            self.v_turbo_scale.fill(0.0);
        }
        self.k_cache.clear();
        self.v_cache.clear();
        self.k_turbo.clear();
        self.v_turbo.clear();
        self.k_turbo_scale.clear();
        self.v_turbo_scale.clear();
        if let Some(ref mut gdn) = self.linear_attn {
            gdn.clear();
        }
    }

    pub fn clear_and_shrink(&mut self) {
        self.clear();
        self.k_cache.shrink_to_fit();
        self.v_cache.shrink_to_fit();
        self.k_turbo.shrink_to_fit();
        self.v_turbo.shrink_to_fit();
        self.k_turbo_scale.shrink_to_fit();
        self.v_turbo_scale.shrink_to_fit();
    }

    /// Runs this layer over `hidden = [t, cfg.hidden]` for positions `start_pos..start_pos + t`.
    pub fn forward(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
    ) {
        let mut scratch = CpuDecodeScratch::default();
        self.forward_with_scratch(hidden, start_pos, cfg, rope, &mut scratch);
    }

    /// Runs this layer reusing caller-provided scratch buffers (zero steady-state allocs).
    pub fn forward_with_scratch(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
        scratch: &mut CpuDecodeScratch,
    ) {
        self.forward_with_scratch_moe(hidden, start_pos, cfg, rope, scratch, None);
    }

    /// Runs this layer with optional sparse-MoE activation tracking into [`crate::moe_cache::MoeExpertCache`].
    pub fn forward_with_scratch_moe(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
        scratch: &mut CpuDecodeScratch,
        mut moe_ctx: Option<(
            &mut crate::moe_cache::MoeExpertCache,
            usize,
            oktin_hw::governor::TrimLevel,
        )>,
    ) {
        let h = cfg.hidden;
        let t = hidden.len() / h;
        if let Some(ref mut gdn) = self.linear_attn {
            let mut normed = hidden.to_vec();
            for row in normed.chunks_exact_mut(h) {
                rmsnorm_inplace(row, &self.in_norm, cfg.rms_eps);
            }
            gdn.forward_tokens_residual(&normed, hidden, t, h, self.zdr_strict);
            if self.zdr_strict {
                oktin_protocol::zeroize_f32(&mut normed);
            }
            let mlp_norm = self.pre_ffn_norm.as_deref().unwrap_or(&self.post_norm);
            if let Some(ref moe_block) = self.moe {
                for row in hidden.chunks_exact_mut(h) {
                    let normed_row = rmsnorm(row, mlp_norm, cfg.rms_eps);
                    let (mut e_out, active) =
                        moe_block.forward_token(&normed_row, cfg.use_gelu_tanh);
                    if let Some((ref mut cache, layer_idx, trim_level)) = moe_ctx {
                        for (expert_id, gate_weight) in active {
                            cache.record_activation(layer_idx, expert_id, gate_weight, trim_level);
                        }
                    }
                    if let Some(ref pfn) = self.post_ffn_norm {
                        rmsnorm_inplace(&mut e_out, pfn, cfg.rms_eps);
                    }
                    for (x, p) in row.iter_mut().zip(&e_out) {
                        *x += p;
                    }
                }
                return;
            }
            let need_ffn_prep = self.gate_w.needs_q4_prep() || self.up_w.needs_q4_prep();
            let need_down_prep = self.down_w.needs_q4_prep();
            let id = cfg.inter_dim;
            let post: Vec<PreparedInput> = hidden
                .chunks_exact(h)
                .map(|x| PreparedInput::new_for(rmsnorm(x, mlp_norm, cfg.rms_eps), need_ffn_prep))
                .collect();
            let mut gate = vec![0.0f32; t * id];
            let mut up = vec![0.0f32; t * id];
            self.gate_w.matmul(&post, &mut gate);
            self.up_w.matmul(&post, &mut up);
            let act: Vec<PreparedInput> = gate
                .chunks_exact(id)
                .zip(up.chunks_exact(id))
                .map(|(g, u)| {
                    let v: Vec<f32> = g
                        .iter()
                        .zip(u)
                        .map(|(&gv, &uv)| {
                            let a = if cfg.use_gelu_tanh {
                                gelu_tanh(gv)
                            } else {
                                gv / (1.0 + (-gv).exp())
                            };
                            a * uv
                        })
                        .collect();
                    PreparedInput::new_for(v, need_down_prep)
                })
                .collect();
            let mut out = vec![0.0f32; t * h];
            self.down_w.matmul(&act, &mut out);
            if let Some(ref pfn) = self.post_ffn_norm {
                for row in out.chunks_exact_mut(h) {
                    rmsnorm_inplace(row, pfn, cfg.rms_eps);
                }
            }
            for (x, p) in hidden.iter_mut().zip(&out) {
                *x += p;
            }
            return;
        }
        let (qd, kvd, hd) = (cfg.q_dim, cfg.kv_dim, cfg.head_dim);

        let need_qkv_prep =
            self.q_w.needs_q4_prep() || self.k_w.needs_q4_prep() || self.v_w.needs_q4_prep();
        let normed: Vec<PreparedInput> = hidden
            .chunks_exact(h)
            .map(|x| {
                let v = if cfg.is_encoder_post_ln {
                    x.to_vec()
                } else {
                    rmsnorm(x, &self.in_norm, cfg.rms_eps)
                };
                PreparedInput::new_for(v, need_qkv_prep)
            })
            .collect();
        let mut q = std::mem::take(&mut scratch.q);
        q.resize(t * qd, 0.0);
        let mut k = std::mem::take(&mut scratch.k);
        k.resize(t * kvd, 0.0);
        let mut v = std::mem::take(&mut scratch.v);
        v.resize(t * kvd, 0.0);
        if t == 1 {
            let x = &normed[0];
            let threads = cpu_threads().max(1);
            let rpt_q = (qd / (threads * 4)).max(MIN_ROWS_PER_TASK);
            let rpt_kv = (kvd / (threads * 4)).max(MIN_ROWS_PER_TASK);
            run_in_cpu_pool(|| {
                rayon::join(
                    || {
                        q.par_chunks_mut(rpt_q)
                            .enumerate()
                            .for_each(|(ci, chunk)| self.q_w.dot_chunk_1(ci * rpt_q, x, chunk));
                    },
                    || {
                        rayon::join(
                            || {
                                k.par_chunks_mut(rpt_kv)
                                    .enumerate()
                                    .for_each(|(ci, chunk)| {
                                        self.k_w.dot_chunk_1(ci * rpt_kv, x, chunk);
                                    });
                            },
                            || {
                                v.par_chunks_mut(rpt_kv)
                                    .enumerate()
                                    .for_each(|(ci, chunk)| {
                                        self.v_w.dot_chunk_1(ci * rpt_kv, x, chunk);
                                    });
                            },
                        );
                    },
                );
            });
        } else {
            self.q_w.matmul(&normed, &mut q);
            self.k_w.matmul(&normed, &mut k);
            self.v_w.matmul(&normed, &mut v);
        }

        for (buf, bias, dim) in [
            (&mut q, &self.q_b, qd),
            (&mut k, &self.k_b, kvd),
            (&mut v, &self.v_b, kvd),
        ] {
            if let Some(b) = bias {
                for row in buf.chunks_exact_mut(dim) {
                    for (x, bi) in row.iter_mut().zip(b) {
                        *x += bi;
                    }
                }
            }
        }
        // Optional per-head QK-Norm (Qwen3, Gemma 3) applied before RoPE.
        if let Some(ref qn) = self.q_norm
            && qn.len() == hd
        {
            for head_slice in q.chunks_exact_mut(hd) {
                rmsnorm_inplace(head_slice, qn, cfg.rms_eps);
            }
        }
        if let Some(ref kn) = self.k_norm
            && kn.len() == hd
        {
            for head_slice in k.chunks_exact_mut(hd) {
                rmsnorm_inplace(head_slice, kn, cfg.rms_eps);
            }
        }
        if !cfg.is_encoder_post_ln {
            for j in 0..t {
                rope.apply(&mut q[j * qd..(j + 1) * qd], start_pos + j);
                rope.apply(&mut k[j * kvd..(j + 1) * kvd], start_pos + j);
            }
        }

        let n_kv = cfg.num_kv_heads.max(1);
        let n_h = cfg.num_heads.max(1);
        let padded_hd = hd.next_power_of_two();
        let turbo_seed = self.turbo_seed;
        let scale = 1.0 / cfg.query_pre_attn_scalar.unwrap_or(hd as f32).sqrt();
        let attn_softcap = cfg.attn_logit_softcapping.unwrap_or(0.0);
        let mut attn = std::mem::take(&mut scratch.attn);
        attn.resize(t * qd, 0.0);
        attn.fill(0.0);
        let q_ref = &q;
        if turbo_seed != 0 {
            self.turbo_n_kv = n_kv;
            self.turbo_padded_hd = padded_hd;
            self.append_and_attend_turbo(
                &k,
                &v,
                q_ref,
                &mut attn,
                start_pos,
                t,
                cfg,
                n_h,
                n_kv,
                hd,
                padded_hd,
                scale,
                attn_softcap,
            );
        } else {
            self.truncate(start_pos, kvd);
            if self.k_cache.capacity() == 0 {
                let init_seq = cfg.max_seq.min(256);
                self.k_cache.reserve(init_seq * kvd);
                self.v_cache.reserve(init_seq * kvd);
            }
            self.k_cache
                .extend(k.iter().map(|&val| f32_to_bf16_bits(val)));
            self.v_cache
                .extend(v.iter().map(|&val| f32_to_bf16_bits(val)));

            let (kc, vc) = (&self.k_cache, &self.v_cache);
            run_in_cpu_pool(|| {
                attn.par_chunks_mut(hd)
                    .enumerate()
                    .for_each(|(idx, out_h)| {
                        let j = idx / n_h;
                        let head = idx % n_h;
                        let kv_h = (head * n_kv) / n_h;
                        let seq = if cfg.is_causal {
                            start_pos + j + 1
                        } else {
                            start_pos + t
                        };
                        let qh = &q_ref[j * qd + head * hd..j * qd + (head + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        let mut sum_exp = 0.0f32;
                        for p in 0..seq {
                            let kh = &kc[p * kvd + kv_h * hd..p * kvd + (kv_h + 1) * hd];
                            let vh = &vc[p * kvd + kv_h * hd..p * kvd + (kv_h + 1) * hd];
                            let s = qh
                                .iter()
                                .zip(kh)
                                .map(|(&a, &b)| a * f32::from_bits((b as u32) << 16))
                                .sum::<f32>()
                                * scale;
                            let s = if attn_softcap > 0.0 {
                                softcap(s, attn_softcap)
                            } else {
                                s
                            };
                            if let Some((corr, w)) =
                                online_softmax_step(s, &mut max_s, &mut sum_exp)
                            {
                                for (o, &vb) in out_h.iter_mut().zip(vh) {
                                    *o = *o * corr + w * f32::from_bits((vb as u32) << 16);
                                }
                            }
                        }
                        let inv = 1.0 / sum_exp.max(1e-12);
                        for o in out_h.iter_mut() {
                            *o *= inv;
                        }
                    });
            });
        }

        let need_o_prep = self.o_w.needs_q4_prep();
        let attn_in: Vec<PreparedInput> = attn
            .chunks_exact(qd)
            .map(|a| PreparedInput::new_for(a.to_vec(), need_o_prep))
            .collect();
        let mut proj = std::mem::take(&mut scratch.proj);
        proj.resize(t * h, 0.0);
        self.o_w.matmul(&attn_in, &mut proj);
        if let Some(ref b) = self.o_b {
            for row in proj.chunks_exact_mut(h) {
                for (x, &bi) in row.iter_mut().zip(b) {
                    *x += bi;
                }
            }
        }
        // Gemma 2/3 sandwich norm: normalize attention output with post_attention_layernorm
        // before adding to residual, then use pre_feedforward_layernorm before MLP.
        if self.pre_ffn_norm.is_some() {
            for row in proj.chunks_exact_mut(h) {
                rmsnorm_inplace(row, &self.post_norm, cfg.rms_eps);
            }
        }
        for (x, p) in hidden.iter_mut().zip(&proj) {
            *x += p;
        }
        if cfg.is_encoder_post_ln {
            for row in hidden.chunks_exact_mut(h) {
                layernorm_inplace(row, &self.in_norm, self.in_norm_b.as_deref(), cfg.rms_eps);
            }
            let id = cfg.inter_dim;
            let need_up_prep = self.up_w.needs_q4_prep();
            let need_down_prep = self.down_w.needs_q4_prep();
            let ffn_in: Vec<PreparedInput> = hidden
                .chunks_exact(h)
                .map(|x| PreparedInput::new_for(x.to_vec(), need_up_prep))
                .collect();
            let mut inter = vec![0.0f32; t * id];
            self.up_w.matmul(&ffn_in, &mut inter);
            for row in inter.chunks_exact_mut(id) {
                if let Some(ref b) = self.up_b {
                    for (x, &bi) in row.iter_mut().zip(b) {
                        *x += bi;
                    }
                }
                for x in row.iter_mut() {
                    *x = gelu_tanh(*x);
                }
            }
            let down_in: Vec<PreparedInput> = inter
                .chunks_exact(id)
                .map(|x| PreparedInput::new_for(x.to_vec(), need_down_prep))
                .collect();
            self.down_w.matmul(&down_in, &mut proj);
            if let Some(ref b) = self.down_b {
                for row in proj.chunks_exact_mut(h) {
                    for (x, &bi) in row.iter_mut().zip(b) {
                        *x += bi;
                    }
                }
            }
            for (x, p) in hidden.iter_mut().zip(&proj) {
                *x += p;
            }
            for row in hidden.chunks_exact_mut(h) {
                layernorm_inplace(
                    row,
                    &self.post_norm,
                    self.post_norm_b.as_deref(),
                    cfg.rms_eps,
                );
            }
            scratch.q = q;
            scratch.k = k;
            scratch.v = v;
            scratch.attn = attn;
            scratch.proj = proj;
            return;
        }

        let mlp_norm = self.pre_ffn_norm.as_deref().unwrap_or(&self.post_norm);
        if let Some(ref moe_block) = self.moe {
            for row in hidden.chunks_exact_mut(h) {
                let normed_row = rmsnorm(row, mlp_norm, cfg.rms_eps);
                let (mut e_out, active) = moe_block.forward_token(&normed_row, cfg.use_gelu_tanh);
                if let Some((ref mut cache, layer_idx, trim_level)) = moe_ctx {
                    for (expert_id, gate_weight) in active {
                        cache.record_activation(layer_idx, expert_id, gate_weight, trim_level);
                    }
                }
                if let Some(ref pfn) = self.post_ffn_norm {
                    rmsnorm_inplace(&mut e_out, pfn, cfg.rms_eps);
                }
                for (x, p) in row.iter_mut().zip(&e_out) {
                    *x += p;
                }
            }
            scratch.q = q;
            scratch.k = k;
            scratch.v = v;
            scratch.attn = attn;
            scratch.proj = proj;
            return;
        }

        let need_ffn_prep = self.gate_w.needs_q4_prep() || self.up_w.needs_q4_prep();
        let need_down_prep = self.down_w.needs_q4_prep();
        let post: Vec<PreparedInput> = hidden
            .chunks_exact(h)
            .map(|x| PreparedInput::new_for(rmsnorm(x, mlp_norm, cfg.rms_eps), need_ffn_prep))
            .collect();
        let id = cfg.inter_dim;
        let use_gelu = cfg.use_gelu_tanh;
        let act: Vec<PreparedInput> = if t == 1 {
            let x = &post[0];
            let threads = cpu_threads().max(1);
            let rpt = (id / (threads * 4)).max(MIN_ROWS_PER_TASK);
            let mut fused = std::mem::take(&mut scratch.fused);
            fused.resize(id, 0.0);
            run_in_cpu_pool(|| {
                const TILE: usize = 256;
                fused
                    .par_chunks_mut(rpt)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r0 = ci * rpt;
                        let mut gbuf = [0.0f32; TILE];
                        for (ti, sub) in chunk.chunks_mut(TILE).enumerate() {
                            let off = r0 + ti * TILE;
                            let len = sub.len();
                            self.gate_w.dot_chunk_1(off, x, &mut gbuf[..len]);
                            self.up_w.dot_chunk_1(off, x, sub);
                            for (u, &g) in sub.iter_mut().zip(&gbuf[..len]) {
                                *u *= if use_gelu {
                                    gelu_tanh(g)
                                } else {
                                    g / (1.0 + (-g).exp())
                                };
                            }
                        }
                    });
            });
            vec![PreparedInput::new_for(fused, need_down_prep)]
        } else {
            let mut gate = vec![0.0f32; t * id];
            let mut up = vec![0.0f32; t * id];
            self.gate_w.matmul(&post, &mut gate);
            self.up_w.matmul(&post, &mut up);
            gate.chunks_exact(id)
                .zip(up.chunks_exact(id))
                .map(|(g, u)| {
                    PreparedInput::new_for(
                        g.iter()
                            .zip(u)
                            .map(|(&g, &u)| {
                                let a = if use_gelu {
                                    gelu_tanh(g)
                                } else {
                                    g / (1.0 + (-g).exp())
                                };
                                a * u
                            })
                            .collect(),
                        need_down_prep,
                    )
                })
                .collect()
        };
        self.down_w.matmul(&act, &mut proj);
        if t == 1
            && let Some(first) = act.into_iter().next()
        {
            scratch.fused = first.x;
        }
        if let Some(ref pfn) = self.post_ffn_norm {
            for row in proj.chunks_exact_mut(h) {
                rmsnorm_inplace(row, pfn, cfg.rms_eps);
            }
        }
        for (x, p) in hidden.iter_mut().zip(&proj) {
            *x += p;
        }
        scratch.q = q;
        scratch.k = k;
        scratch.v = v;
        scratch.attn = attn;
        scratch.proj = proj;
    }
}

/// Runs a stack of CPU layers over `hidden = [t, cfg.hidden]` (Hybrid overflow entry point).
/// Object-safe wrapper allowing GPU engines (e.g. `oktin-cuda`) to run hybrid CPU overflow
/// layers via `oktin_backend::HybridCpuOverflow` without depending on `oktin-core`.
pub struct CpuOverflowRunner {
    pub layers: Vec<CpuLayer>,
    pub cfg: CpuModelConfig,
    pub rope: Rope,
    pub scratch: CpuDecodeScratch,
}

impl oktin_backend::HybridCpuOverflow for CpuOverflowRunner {
    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn forward_layers(&mut self, hidden: &mut [f32], pos: usize) {
        forward_layers_with_scratch(
            &mut self.layers,
            hidden,
            pos,
            &self.cfg,
            &self.rope,
            &mut self.scratch,
        );
    }

    fn clear_kv(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
    }

    fn truncate_kv(&mut self, new_len: usize, kv_dim: usize) {
        for l in &mut self.layers {
            l.truncate(new_len, kv_dim);
        }
    }
}

/// Reusable scratch buffers for CPU layer forward passes (eliminates per-layer heap allocs).
#[derive(Default)]
pub struct CpuDecodeScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    fused: Vec<f32>,
}

impl CpuDecodeScratch {
    pub fn memory_bytes(&self) -> usize {
        (self.q.capacity()
            + self.k.capacity()
            + self.v.capacity()
            + self.attn.capacity()
            + self.proj.capacity()
            + self.fused.capacity())
            * 4
    }
}

pub fn forward_layers(
    layers: &mut [CpuLayer],
    hidden: &mut [f32],
    start_pos: usize,
    cfg: &CpuModelConfig,
    rope: &Rope,
) {
    let mut scratch = CpuDecodeScratch::default();
    forward_layers_with_scratch(layers, hidden, start_pos, cfg, rope, &mut scratch);
}

pub fn forward_layers_with_scratch(
    layers: &mut [CpuLayer],
    hidden: &mut [f32],
    start_pos: usize,
    cfg: &CpuModelConfig,
    rope: &Rope,
    scratch: &mut CpuDecodeScratch,
) {
    for layer in layers {
        layer.forward_with_scratch(hidden, start_pos, cfg, rope, scratch);
    }
}

#[cfg(test)]
mod v014_arch_tests {
    use super::*;

    #[test]
    fn test_gelu_tanh_and_softcap() {
        let g = gelu_tanh(0.0);
        assert!(g.abs() < 1e-6);
        let g_pos = gelu_tanh(1.0);
        assert!((g_pos - 0.841_192).abs() < 1e-3, "got {g_pos}");
        let sc = softcap(1000.0, 30.0);
        assert!((sc - 30.0).abs() < 1e-4, "got {sc}");
        assert_eq!(softcap(12.5, 0.0), 12.5);
    }

    #[test]
    fn test_sparse_moe_topk_routing_and_norm() {
        let hidden = 4;
        let inter = 2;
        let zero_bf16 = vec![0u8; hidden * inter * 2];
        let ones_bf16: Vec<u8> = [1.0f32; 8]
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect();
        let down_ones: Vec<u8> = [0.5f32; 8]
            .iter()
            .flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes())
            .collect();
        let make_ex = |w: &[u8], d: &[u8]| CpuMoeExpert {
            gate_w: HostWeight::from_bf16_with_tier(w, inter, hidden, None).expect("gate_w"),
            up_w: HostWeight::from_bf16_with_tier(w, inter, hidden, None).expect("up_w"),
            down_w: HostWeight::from_bf16_with_tier(d, hidden, inter, None).expect("down_w"),
        };
        // Router strongly selects experts 1 and 2 over expert 0
        let router = vec![
            -10.0, 0.0, 0.0, 0.0, // expert 0
            10.0, 0.0, 0.0, 0.0, // expert 1
            9.0, 0.0, 0.0, 0.0, // expert 2
        ];
        let moe = CpuMoeBlock {
            router,
            num_experts: 3,
            hidden,
            top_k: 2,
            norm_topk_prob: true,
            experts: vec![
                make_ex(&zero_bf16, &zero_bf16),
                make_ex(&ones_bf16, &down_ones),
                make_ex(&ones_bf16, &down_ones),
            ],
        };
        let (out, probs) = moe.forward_token(&[1.0, 0.0, 0.0, 0.0], false);
        assert_eq!(probs.len(), 2);
        assert_eq!(probs[0].0, 1);
        assert_eq!(probs[1].0, 2);
        let sum_p: f32 = probs.iter().map(|(_, p)| *p).sum();
        assert!((sum_p - 1.0).abs() < 1e-5);
        assert!(out.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn supports_unprefixed_layers_tensor_names() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};

        struct MockLoader {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockLoader {
            fn format(&self) -> ModelFormat {
                ModelFormat::SafeTensors
            }
            fn metadata(&self) -> &ModelMetadata {
                &self.meta
            }
            fn tensor_entries(&self) -> &[TensorEntry] {
                &self.entries
            }
            fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
                let e = self
                    .entries
                    .iter()
                    .find(|e| e.name == name)
                    .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
                let start = e.data_offset as usize;
                Ok(&self.data[start..start + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }

        let hidden = 8usize;
        let inter = 16usize;
        let kv_dim = 4usize;
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>| {
            let n_elem: usize = shape.iter().product();
            let byte_len = n_elem * 2;
            let offset = data.len() as u64;
            data.resize(data.len() + byte_len, 0u8);
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::BF16,
                shape,
                data_offset: offset,
                byte_len,
                quant_meta: None,
            });
        };
        push("embed_tokens.weight", vec![32, hidden]);
        push("layers.0.input_layernorm.weight", vec![hidden]);
        push("layers.0.self_attn.q_proj.weight", vec![hidden, hidden]);
        push("layers.0.self_attn.k_proj.weight", vec![kv_dim, hidden]);
        push("layers.0.self_attn.v_proj.weight", vec![kv_dim, hidden]);
        push("layers.0.self_attn.o_proj.weight", vec![hidden, hidden]);
        push("layers.0.post_attention_layernorm.weight", vec![hidden]);
        push("layers.0.mlp.gate_proj.weight", vec![inter, hidden]);
        push("layers.0.mlp.up_proj.weight", vec![inter, hidden]);
        push("layers.0.mlp.down_proj.weight", vec![hidden, inter]);
        push("norm.weight", vec![hidden]);

        let loader = MockLoader {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "qwen3".to_string(),
                hidden_size: hidden as u32,
                layer_count: 1,
                vocab_size: 32,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                intermediate_size: inter as u32,
                ..ModelMetadata::default()
            },
            entries,
            data,
        };

        let cfg = CpuModelConfig::from_loader(&loader, 16)
            .expect("unprefixed layers.* config must parse");
        assert_eq!(cfg.hidden, hidden);
        assert_eq!(cfg.q_dim, hidden);
        assert_eq!(cfg.kv_dim, kv_dim);
        assert_eq!(cfg.inter_dim, inter);
        let layer = CpuLayer::load(&loader, 0, false).expect("unprefixed layer 0 must load");
        assert_eq!(layer.in_norm.len(), hidden);
    }

    #[test]
    fn bidirectional_attention_differs_from_causal() {
        let h = 4usize;
        let id = 4usize;
        let make_eye = |dim: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(dim * dim * 2);
            for r in 0..dim {
                for c in 0..dim {
                    let v = if r == c { 1.0f32 } else { 0.0f32 };
                    out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            out
        };
        let eye = make_eye(h);
        let mk_w = || HostWeight::from_bf16_with_tier(&eye, h, h, None).expect("eye");
        let mut layer = CpuLayer {
            in_norm: vec![1.0; h],
            in_norm_b: None,
            q_w: mk_w(),
            q_b: None,
            q_norm: None,
            k_w: mk_w(),
            k_b: None,
            k_norm: None,
            v_w: mk_w(),
            v_b: None,
            o_w: mk_w(),
            o_b: None,
            post_norm: vec![1.0; h],
            post_norm_b: None,
            pre_ffn_norm: None,
            post_ffn_norm: None,
            gate_w: mk_w(),
            up_w: mk_w(),
            up_b: None,
            down_w: mk_w(),
            down_b: None,
            has_gate: true,
            moe: None,
            linear_attn: None,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            turbo_seed: 0,
            turbo_n_kv: 0,
            turbo_padded_hd: 0,
            zdr_strict: false,
            k_turbo: Vec::new(),
            k_turbo_scale: Vec::new(),
            v_turbo: Vec::new(),
            v_turbo_scale: Vec::new(),
        };
        let rope = Rope::new_partial(h, h, 10000.0);
        let base_cfg = CpuModelConfig {
            hidden: h,
            q_dim: h,
            kv_dim: h,
            inter_dim: id,
            vocab: 8,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: h,
            rotary_dim: h,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 16,
            rmsnorm_unit_offset: false,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            is_moe: false,
            is_causal: true,
            is_encoder_post_ln: false,
        };
        let a = vec![1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0];
        let (mut ca, mut cb) = (a.clone(), b.clone());
        layer.forward(&mut ca, 0, &base_cfg, &rope);
        layer.clear();
        layer.forward(&mut cb, 0, &base_cfg, &rope);
        // Causal: token 0 must be invariant to token 1 changes.
        for i in 0..h {
            assert!((ca[i] - cb[i]).abs() < 1e-5);
        }
        let mut bi_cfg = base_cfg;
        bi_cfg.is_causal = false;
        let (mut ba, mut bb) = (a, b);
        layer.clear();
        layer.forward(&mut ba, 0, &bi_cfg, &rope);
        layer.clear();
        layer.forward(&mut bb, 0, &bi_cfg, &rope);
        // Bidirectional: token 0 must depend on token 1.
        let diff: f32 = (0..h).map(|i| (ba[i] - bb[i]).abs()).sum();
        assert!(
            diff > 1e-3,
            "expected bidirectional diff > 1e-3, got {diff}"
        );
    }

    #[test]
    fn test_gdn_constant_state_and_zeroize_clear() {
        let gdn_cfg = crate::linear_attn::GatedDeltaNetConfig {
            num_heads: 1,
            head_dim: 4,
            conv_kernel: 2,
            rms_eps: 1e-5,
        };
        let qkv_w = HostWeight::Bf16 {
            data: vec![0u8; 12 * 4 * 2],
            out_dim: 12,
            in_dim: 4,
        };
        let out_w = HostWeight::Bf16 {
            data: vec![0u8; 4 * 4 * 2],
            out_dim: 4,
            in_dim: 4,
        };
        let mut gdn = CpuLinearAttn {
            in_proj_qkv: qkv_w,
            in_proj_a: None,
            in_proj_b: None,
            conv1d_w: vec![0.1; 12 * 2],
            conv1d_b: None,
            out_proj: out_w,
            a_log: vec![0.0; 1],
            dt_bias: vec![0.0; 1],
            state: crate::linear_attn::GatedDeltaNetState::new(gdn_cfg),
            snapshot: None,
        };
        let b0 = gdn.memory_bytes();
        let normed = vec![1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 1.5, -1.5];
        let mut hidden = normed.clone();
        gdn.forward_tokens_residual(&normed, &mut hidden, 2, 4, true);
        assert_eq!(gdn.memory_bytes(), b0);
        gdn.save_snapshot();
        assert!(gdn.restore_snapshot());
        gdn.clear();
        assert!(gdn.state.state.iter().all(|&v| v == 0.0));
        assert!(gdn.state.conv_state.iter().all(|&v| v == 0.0));
        assert!(gdn.snapshot.is_none());
    }

    #[test]
    fn test_gdn_layer_loads_without_self_attn_and_runs_mlp() {
        use oktin_loader::{LoaderError, ModelFormat, ModelMetadata, TensorDtype, TensorEntry};
        struct MockGdn {
            meta: ModelMetadata,
            entries: Vec<TensorEntry>,
            data: Vec<u8>,
        }
        impl ModelFormatLoader for MockGdn {
            fn format(&self) -> ModelFormat {
                ModelFormat::SafeTensors
            }
            fn metadata(&self) -> &ModelMetadata {
                &self.meta
            }
            fn tensor_entries(&self) -> &[TensorEntry] {
                &self.entries
            }
            fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
                let e = self
                    .entries
                    .iter()
                    .find(|e| e.name == name)
                    .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
                let s = e.data_offset as usize;
                Ok(&self.data[s..s + e.byte_len])
            }
            fn advise_tensor(&self, _name: &str, _hint: AdviceHint) -> Result<(), LoaderError> {
                Ok(())
            }
        }
        let (h, id) = (4usize, 4usize);
        let mut data = Vec::new();
        let mut entries = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            let offset = data.len() as u64;
            for _ in 0..n {
                data.extend_from_slice(&val.to_le_bytes());
            }
            entries.push(TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::F32,
                shape,
                data_offset: offset,
                byte_len: n * 4,
                quant_meta: None,
            });
        };
        push("model.layers.0.input_layernorm.weight", vec![h], 1.0);
        push(
            "model.layers.0.post_attention_layernorm.weight",
            vec![h],
            1.0,
        );
        push(
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            vec![12, h],
            0.1,
        );
        push("model.layers.0.linear_attn.conv1d.weight", vec![12, 2], 0.2);
        push(
            "model.layers.0.linear_attn.out_proj.weight",
            vec![h, 4],
            0.1,
        );
        push("model.layers.0.mlp.gate_proj.weight", vec![id, h], 0.2);
        push("model.layers.0.mlp.up_proj.weight", vec![id, h], 0.2);
        push("model.layers.0.mlp.down_proj.weight", vec![h, id], 0.2);
        let loader = MockGdn {
            meta: ModelMetadata {
                format: ModelFormat::SafeTensors,
                model_type: "qwen3_5".to_string(),
                hidden_size: h as u32,
                layer_count: 1,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                intermediate_size: id as u32,
                rms_norm_eps: 1e-5,
                ..ModelMetadata::default()
            },
            entries,
            data,
        };
        let mut layer = CpuLayer::load(&loader, 0, false).expect("GDN layer without self_attn");
        assert!(layer.linear_attn.is_some());
        let b0 = layer.memory_bytes();
        let cfg = CpuModelConfig::from_loader(&loader, 16).expect("cfg");
        let rope = Rope::new_partial(h, h, 10000.0);
        let orig = vec![1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.0, 1.0];
        let mut hidden = orig.clone();
        layer.forward(&mut hidden, 0, &cfg, &rope);
        assert_eq!(layer.memory_bytes(), b0);
        assert!(hidden.iter().all(|v| v.is_finite()));
        assert!(hidden.iter().zip(&orig).any(|(a, b)| (a - b).abs() > 1e-4));
    }
}

/// Applies one online-softmax step; returns `(old_scale, new_weight)` when `s` is finite.
#[inline(always)]
fn online_softmax_step(s: f32, max_s: &mut f32, sum_exp: &mut f32) -> Option<(f32, f32)> {
    if !s.is_finite() {
        return None;
    }
    if s > *max_s {
        let corr = if max_s.is_finite() {
            (*max_s - s).exp()
        } else {
            0.0
        };
        *sum_exp = *sum_exp * corr + 1.0;
        *max_s = s;
        Some((corr, 1.0))
    } else {
        let w = (s - *max_s).exp();
        *sum_exp += w;
        Some((1.0, w))
    }
}

impl CpuLayer {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn append_and_attend_turbo(
        &mut self,
        k: &[f32],
        v: &[f32],
        q_ref: &[f32],
        attn: &mut [f32],
        start_pos: usize,
        t: usize,
        cfg: &CpuModelConfig,
        n_h: usize,
        n_kv: usize,
        hd: usize,
        padded_hd: usize,
        scale: f32,
        attn_softcap: f32,
    ) {
        let kvd = cfg.kv_dim;
        let qd = cfg.q_dim;
        let turbo_seed = self.turbo_seed;
        self.truncate_turbo(start_pos, n_kv, padded_hd);
        if self.k_turbo.capacity() == 0 {
            let init_seq = cfg.max_seq.min(256);
            self.k_turbo.reserve(init_seq * n_kv * padded_hd);
            self.v_turbo.reserve(init_seq * n_kv * padded_hd);
            self.k_turbo_scale.reserve(init_seq * n_kv);
            self.v_turbo_scale.reserve(init_seq * n_kv);
        }
        let mut stack_rot = [0.0f32; 256];
        let mut heap_rot = if padded_hd > 256 {
            vec![0.0f32; padded_hd]
        } else {
            Vec::new()
        };
        let rot_buf: &mut [f32] = if padded_hd <= 256 {
            &mut stack_rot[..padded_hd]
        } else {
            &mut heap_rot
        };
        for j in 0..t {
            for kv_h in 0..n_kv {
                let k_head = &k[j * kvd + kv_h * hd..j * kvd + (kv_h + 1) * hd];
                crate::kv_turbo::turbo_rotate_into(k_head, turbo_seed, rot_buf);
                let sk = crate::kv_turbo::quantize_rotated_i8_into(rot_buf, &mut self.k_turbo);
                self.k_turbo_scale.push(sk);

                let v_head = &v[j * kvd + kv_h * hd..j * kvd + (kv_h + 1) * hd];
                crate::kv_turbo::turbo_rotate_into(v_head, turbo_seed, rot_buf);
                let sv = crate::kv_turbo::quantize_rotated_i8_into(rot_buf, &mut self.v_turbo);
                self.v_turbo_scale.push(sv);
            }
        }
        if self.zdr_strict {
            oktin_protocol::zeroize_f32(rot_buf);
        }

        let (kt, ks, vt, vs) = (
            &self.k_turbo,
            &self.k_turbo_scale,
            &self.v_turbo,
            &self.v_turbo_scale,
        );
        run_in_cpu_pool(|| {
            attn.par_chunks_mut(hd)
                .enumerate()
                .for_each(|(idx, out_h)| {
                    let j = idx / n_h;
                    let head = idx % n_h;
                    let kv_h = (head * n_kv) / n_h;
                    let seq = if cfg.is_causal {
                        start_pos + j + 1
                    } else {
                        start_pos + t
                    };
                    let qh = &q_ref[j * qd + head * hd..j * qd + (head + 1) * hd];
                    let mut rq_stack = [0.0f32; 256];
                    let mut acc_stack = [0.0f32; 256];
                    let mut scr_stack = [0.0f32; 256];
                    let mut rq_heap;
                    let mut acc_heap;
                    let mut scr_heap;
                    let (rq, acc, scr): (&mut [f32], &mut [f32], &mut [f32]) = if padded_hd <= 256 {
                        (
                            &mut rq_stack[..padded_hd],
                            &mut acc_stack[..padded_hd],
                            &mut scr_stack[..padded_hd],
                        )
                    } else {
                        rq_heap = vec![0.0f32; padded_hd];
                        acc_heap = vec![0.0f32; padded_hd];
                        scr_heap = vec![0.0f32; padded_hd];
                        (&mut rq_heap, &mut acc_heap, &mut scr_heap)
                    };
                    crate::kv_turbo::turbo_rotate_into(qh, turbo_seed, rq);
                    let mut max_s = f32::NEG_INFINITY;
                    let mut sum_exp = 0.0f32;
                    for p in 0..seq {
                        let h_idx = p * n_kv + kv_h;
                        let kh = &kt[h_idx * padded_hd..(h_idx + 1) * padded_hd];
                        let vh = &vt[h_idx * padded_hd..(h_idx + 1) * padded_hd];
                        let s = rq
                            .iter()
                            .zip(kh)
                            .map(|(&a, &b)| a * (b as f32))
                            .sum::<f32>()
                            * ks[h_idx]
                            * scale;
                        let s = if attn_softcap > 0.0 {
                            softcap(s, attn_softcap)
                        } else {
                            s
                        };
                        if let Some((corr, w)) = online_softmax_step(s, &mut max_s, &mut sum_exp) {
                            let ws = w * vs[h_idx];
                            for (o, &vb) in acc.iter_mut().zip(vh) {
                                *o = *o * corr + ws * (vb as f32);
                            }
                        }
                    }
                    let inv = 1.0 / sum_exp.max(1e-12);
                    for o in acc.iter_mut() {
                        *o *= inv;
                    }
                    crate::kv_turbo::turbo_unrotate_into(acc, hd, turbo_seed, scr, out_h);
                    if self.zdr_strict {
                        oktin_protocol::zeroize_f32(rq);
                        oktin_protocol::zeroize_f32(acc);
                        oktin_protocol::zeroize_f32(scr);
                    }
                });
        });
    }
}

/// Applies the same CTRL-style repetition penalty as the CUDA kernel.
pub(crate) fn apply_repetition_penalty(logits: &mut [f32], recent: &[u32], penalty: f32) {
    let mut seen: Vec<u32> = Vec::with_capacity(recent.len());
    for &tok in recent {
        if seen.contains(&tok) {
            continue;
        }
        seen.push(tok);
        if let Some(v) = logits.get_mut(tok as usize) {
            *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
        }
    }
}

mod cpu_resident;
pub use cpu_resident::CpuResidentEngine;
