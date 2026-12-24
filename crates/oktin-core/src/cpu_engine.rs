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

use oktin_loader::{AdviceHint, ModelFormatLoader, TensorDtype};
use oktin_quant::quant::{dot_q4_g64_row, Q4Matrix, Q4_GROUP_SIZE};
use oktin_quant::quant_ladder::{f16_bits_to_f32, LadderMatrix, QuantTier};
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::OnceLock;

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bfloat16` bits.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // Preserve Inf/NaN payload as quiet NaN if non-zero mantissa.
        return if (bits & 0x007F_FFFF) != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn to_bf16_bytes<'a>(
    name: &str,
    dtype: TensorDtype,
    raw: &'a [u8],
) -> Result<Cow<'a, [u8]>, String> {
    match dtype {
        TensorDtype::BF16 => Ok(Cow::Borrowed(raw)),
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len());
            for c in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CPU backend (expected BF16, F16, or F32)"
        )),
    }
}

fn decode_tensor_to_f32(name: &str, dtype: TensorDtype, raw: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd BF16 byte length {}",
                    raw.len()
                ));
            }
            Ok(decode_bf16(raw))
        }
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CPU backend (expected BF16, F16, or F32)"
        )),
    }
}

/// Maximum number of prompt tokens processed together in one batched prefill step.
const PREFILL_CHUNK: usize = 64;
/// Minimum rows handled by one pool task (keeps scheduling overhead below the useful work).
const MIN_ROWS_PER_TASK: usize = 16;
/// Default repetition penalty, identical to the CUDA engine so CPU, GPU and Hybrid agree.
const DEFAULT_REPETITION_PENALTY: f32 = 1.12;
const DEFAULT_REPETITION_WINDOW: usize = 128;

/// Sampling parameters shared by CPU, GPU, and Hybrid engines.
/// When `temperature <= 0.0`, engines use deterministic greedy `argmax` (zero overhead).
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub max_tokens: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: DEFAULT_REPETITION_PENALTY,
            seed: 42,
            max_tokens: 512,
        }
    }
}

/// Deterministic Xorshift64* PRNG returning `u in [0, 1)`.
#[inline]
pub fn next_rand_f32(state: &mut u64) -> f32 {
    let mut x = if *state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *state
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((v >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Samples a token ID from `logits` using greedy argmax (`temperature <= 0.0`)
/// or temperature + top-k + top-p (nucleus) sampling.
pub fn sample_logits(logits: &[f32], cfg: &SamplingConfig, rng_state: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if cfg.temperature <= 0.0 {
        return argmax(logits);
    }
    let inv_t = 1.0 / cfg.temperature.max(1e-5);
    let disable_topk = cfg.top_k == 0 || cfg.top_k >= logits.len();
    let mut top: Vec<(usize, f32)> = if disable_topk {
        let mut all: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &val)| val.is_finite().then_some((i, val)))
            .collect();
        if all.is_empty() {
            return 0;
        }
        all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        all
    } else {
        let k = cfg.top_k.min(logits.len());
        let mut buf: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        let mut min_in_top = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if !val.is_finite() {
                continue;
            }
            if buf.len() < k {
                buf.push((i, val));
                if buf.len() == k {
                    buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    min_in_top = buf[k - 1].1;
                }
            } else if val > min_in_top {
                buf[k - 1] = (i, val);
                let mut j = k - 1;
                while j > 0 && buf[j].1 > buf[j - 1].1 {
                    buf.swap(j, j - 1);
                    j -= 1;
                }
                min_in_top = buf[k - 1].1;
            }
        }
        if buf.is_empty() {
            return 0;
        }
        if buf.len() < k {
            buf.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        }
        buf
    };
    let max_logit = top[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(top.len());
    let mut sum = 0.0f32;
    for (idx, val) in top.drain(..) {
        let p = ((val - max_logit) * inv_t).exp();
        sum += p;
        probs.push((idx, p));
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }
    let cutoff = cfg.top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (_, p) in &probs {
        cum += *p;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let r = next_rand_f32(rng_state) * renorm;
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if r <= acc {
            return idx as u32;
        }
    }
    probs[0].0 as u32
}

/// Returns the number of worker threads used for CPU inference.
///
/// Decode is memory-bandwidth bound, so one thread per *physical* core is the sweet spot;
/// hyper-threads only add contention. Override with `OKTIN_THREADS=<n>`.
pub fn cpu_threads() -> usize {
    cpu_pool().current_num_threads()
}

fn cpu_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("OKTIN_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(physical_cores);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("oktin-cpu-{i}"))
            .build()
            .expect("failed to build Oktin CPU thread pool")
    })
}

fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(target_os = "linux")]
    {
        if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::HashSet::new();
            let mut physical_id = String::new();
            for line in info.lines() {
                if let Some(v) = line.strip_prefix("physical id") {
                    physical_id = v.trim_start_matches([' ', '\t', ':']).to_string();
                } else if let Some(v) = line.strip_prefix("core id") {
                    cores.insert((
                        physical_id.clone(),
                        v.trim_start_matches([' ', '\t', ':']).to_string(),
                    ));
                }
            }
            if !cores.is_empty() {
                return cores.len().min(logical);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.physicalcpu"])
            .output()
        {
            if out.status.success() {
                if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                    if n > 0 {
                        return n.min(logical);
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if logical > 2 {
            return (logical / 2).max(1);
        }
    }
    logical
}

fn has_avx2_fma() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Activation vector prepared once and reused by every matrix that consumes it.
///
/// `Q4_G64` stores weight `2k` in the low nibble and `2k+1` in the high nibble of byte `k`.
/// We pre-quantize `x` into per-64-group INT8 (`q8_eo`: `[32 even i8, 32 odd i8]` per group)
/// for AVX-512 VNNI `_mm512_dpbusd_epi32`, while keeping FP32 `even`/`odd` for AVX2/AVX-512F fallback.
pub struct PreparedInput {
    pub x: Vec<f32>,
    even: Vec<f32>,
    odd: Vec<f32>,
    q8_eo: Vec<i8>,
    q8_scales: Vec<f32>,
    q8_bias: Vec<f32>,
}

impl PreparedInput {
    pub fn new(x: Vec<f32>) -> Self {
        let half = x.len() / 2;
        let mut even = Vec::with_capacity(half);
        let mut odd = Vec::with_capacity(half);
        for pair in x.as_chunks::<2>().0 {
            even.push(pair[0]);
            odd.push(pair[1]);
        }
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

fn has_avx512_vnni() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

fn has_avx512f() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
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

/// Processes 4 output rows simultaneously in AVX-512 VNNI so `x64` is loaded once per 4 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_g64_vnni_4rows(m: &Q4Matrix, r0: usize, x: &PreparedInput, out4: &mut [f32; 4]) {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q4_g64_avx512(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_g64_avx2(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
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
}

impl HostWeight {
    /// Builds a host weight from raw BF16 bytes, quantizing to `Q4_G64` when requested and possible.
    pub fn from_bf16(raw: &[u8], out_dim: usize, in_dim: usize, use_q4: bool) -> Self {
        let tier = if use_q4 { Some(QuantTier::Q4G64) } else { None };
        Self::from_bf16_with_tier(raw, out_dim, in_dim, tier)
    }

    /// Builds a host weight using an explicit `.oktin` ladder tier (or BF16 when `None`).
    /// Keeps `Q4_G64` on `Q4Matrix` so AVX-512 VNNI / AVX2 / NEON fast paths stay untouched.
    pub fn from_bf16_with_tier(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
        tier: Option<QuantTier>,
    ) -> Self {
        match tier {
            Some(QuantTier::Q4G64) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = Q4Matrix::from_bf16_bytes(raw, out_dim, in_dim) {
                    return Self::Q4(m);
                }
            }
            Some(t) if in_dim.is_multiple_of(Q4_GROUP_SIZE) => {
                if let Some(m) = LadderMatrix::from_bf16_bytes(t, raw, out_dim, in_dim) {
                    return Self::Ladder(m);
                }
            }
            _ => {}
        }
        Self::Bf16 {
            data: raw[..out_dim * in_dim * 2].to_vec(),
            out_dim,
            in_dim,
        }
    }

    pub fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } => *out_dim,
            Self::Q4(m) => m.out_dim,
            Self::Ladder(m) => m.out_dim,
        }
    }

    pub fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. } => *in_dim,
            Self::Q4(m) => m.in_dim,
            Self::Ladder(m) => m.in_dim,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len(),
            Self::Q4(m) => m.memory_bytes(),
            Self::Ladder(m) => m.memory_bytes(),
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
                    if has_avx512_vnni() {
                        // SAFETY: AVX-512 VNNI availability checked at runtime; slice lengths match `in_dim`.
                        return unsafe {
                            dot_q4_g64_vnni(packed, scales, &x.q8_eo, &x.q8_scales, &x.q8_bias)
                        };
                    }
                    if has_avx512f() {
                        // SAFETY: AVX-512F availability checked at runtime; slice lengths match `in_dim`.
                        return unsafe { dot_q4_g64_avx512(packed, scales, &x.even, &x.odd) };
                    }
                    if has_avx2_fma() {
                        // SAFETY: AVX2+FMA availability checked at runtime; slice lengths match `in_dim`.
                        return unsafe { dot_q4_g64_avx2(packed, scales, &x.even, &x.odd) };
                    }
                }
                dot_q4_g64_row(packed, scales, &x.x)
            }
            Self::Ladder(m) => m.dot_row(r, &x.x),
            Self::Bf16 { data, in_dim, .. } => {
                crate::dot_bf16_row(&data[r * in_dim * 2..(r + 1) * in_dim * 2], &x.x)
            }
        }
    }

    #[inline]
    fn dot_chunk_1(&self, r0: usize, x: &PreparedInput, chunk: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if let Self::Q4(m) = self {
            if has_avx512_vnni() {
                let mut i = 0usize;
                let n = chunk.len();
                while i + 4 <= n {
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
            cpu_pool().install(|| {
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
        cpu_pool().install(|| {
            tmp.par_chunks_mut(rows_per_task * t)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    for (i, row_out) in chunk.chunks_mut(t).enumerate() {
                        for (dst, x) in row_out.iter_mut().zip(xs.iter()) {
                            *dst = self.dot_row(r0 + i, x);
                        }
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
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
}

impl CpuModelConfig {
    /// Derives the model dimensions from SafeTensors / `.oktin` metadata and tensor shapes.
    pub fn from_loader(loader: &dyn ModelFormatLoader, max_seq: usize) -> Result<Self, String> {
        let meta = loader.metadata();
        let entries = loader.tensor_entries();
        let shape0 = |name: &str| -> Result<usize, String> {
            entries
                .iter()
                .find(|e| e.name == name)
                .and_then(|e| e.shape.first().copied())
                .ok_or_else(|| format!("missing tensor: {name}"))
        };
        let hidden = meta.hidden_size as usize;
        let q_dim = shape0("model.layers.0.self_attn.q_proj.weight")?;
        let kv_dim = shape0("model.layers.0.self_attn.k_proj.weight")?;
        let inter_dim = shape0("model.layers.0.mlp.gate_proj.weight")?;
        let num_heads = if meta.num_attention_heads > 0 {
            meta.num_attention_heads as usize
        } else {
            (q_dim / 128).max(1)
        };
        let head_dim = (q_dim / num_heads).max(1);
        let num_kv_heads = if meta.num_key_value_heads > 0 {
            meta.num_key_value_heads as usize
        } else {
            (kv_dim / head_dim).max(1)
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
            rms_eps: if meta.rms_norm_eps > 0.0 {
                meta.rms_norm_eps
            } else {
                1e-6
            },
            rope_theta: if meta.rope_theta > 0.0 {
                meta.rope_theta
            } else {
                1_000_000.0
            },
            max_seq,
        })
    }
}

/// Pre-computed rotate-half RoPE frequencies (avoids `powf` per element per token).
pub struct Rope {
    inv_freq: Vec<f32>,
    head_dim: usize,
}

impl Rope {
    pub fn new(head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| 1.0 / theta.powf((2.0 * i as f32) / head_dim as f32))
            .collect();
        Self { inv_freq, head_dim }
    }

    fn apply(&self, heads: &mut [f32], pos: usize) {
        let half = self.head_dim / 2;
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

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len().max(1) as f64);
    let inv = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
}

fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

/// One transformer decoder layer resident in RAM, with its own KV cache.
pub struct CpuLayer {
    pub in_norm: Vec<f32>,
    pub q_w: HostWeight,
    pub q_b: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_w: HostWeight,
    pub k_b: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_w: HostWeight,
    pub v_b: Option<Vec<f32>>,
    pub o_w: HostWeight,
    pub post_norm: Vec<f32>,
    pub gate_w: HostWeight,
    pub up_w: HostWeight,
    pub down_w: HostWeight,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

impl CpuLayer {
    /// Loads layer `l` from the model, quantizing projections to `Q4_G64` when `use_q4` is set.
    /// The mmap pages of every tensor are released right after the copy so RSS stays bounded.
    pub fn load(loader: &dyn ModelFormatLoader, l: usize, use_q4: bool) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy(loader, l, loader.metadata().layer_count as usize, policy)
    }

    /// Loads layer `l` using a full [`CpuQuantPolicy`] (supports `Q2_I64`–`Q8_G64`, `auto`, `bf16`).
    pub fn load_with_policy(
        loader: &dyn ModelFormatLoader,
        l: usize,
        total_layers: usize,
        policy: CpuQuantPolicy,
    ) -> Result<Self, String> {
        let entries = loader.tensor_entries();
        let read = |name: &str| -> Result<&[u8], String> {
            loader
                .weights_slice(name)
                .map_err(|e| format!("read {name}: {e}"))
        };
        let weight = |suffix: &str| -> Result<HostWeight, String> {
            let name = format!("model.layers.{l}.{suffix}");
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bytes = read(&name)?;
            let bf16 = to_bf16_bytes(&name, e.dtype, bytes)?;
            let (out_dim, in_dim) = match e.shape.as_slice() {
                [o, i] => (*o, *i),
                _ => (1, bf16.len() / 2),
            };
            let tier = policy.resolve_tensor(&name, total_layers);
            let w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier);
            let _ = loader.advise_tensor(&name, AdviceHint::DontNeed);
            Ok(w)
        };
        let vec_opt = |suffix: &str| -> Result<Option<Vec<f32>>, String> {
            let name = format!("model.layers.{l}.{suffix}");
            if let Some(e) = entries.iter().find(|e| e.name == name) {
                Ok(Some(decode_tensor_to_f32(&name, e.dtype, read(&name)?)?))
            } else {
                Ok(None)
            }
        };
        let vec_req = |suffix: &str| -> Result<Vec<f32>, String> {
            vec_opt(suffix)?.ok_or_else(|| format!("missing tensor: model.layers.{l}.{suffix}"))
        };
        Ok(Self {
            in_norm: vec_req("input_layernorm.weight")?,
            q_w: weight("self_attn.q_proj.weight")?,
            q_b: vec_opt("self_attn.q_proj.bias")?,
            q_norm: vec_opt("self_attn.q_norm.weight")?,
            k_w: weight("self_attn.k_proj.weight")?,
            k_b: vec_opt("self_attn.k_proj.bias")?,
            k_norm: vec_opt("self_attn.k_norm.weight")?,
            v_w: weight("self_attn.v_proj.weight")?,
            v_b: vec_opt("self_attn.v_proj.bias")?,
            o_w: weight("self_attn.o_proj.weight")?,
            post_norm: vec_req("post_attention_layernorm.weight")?,
            gate_w: weight("mlp.gate_proj.weight")?,
            up_w: weight("mlp.up_proj.weight")?,
            down_w: weight("mlp.down_proj.weight")?,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
        })
    }

    pub fn memory_bytes(&self) -> usize {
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
            + (self.k_cache.capacity() + self.v_cache.capacity()) * 4
    }

    /// Drops cached positions `>= len` (longest-common-prefix KV reuse).
    pub fn truncate(&mut self, len: usize, kv_dim: usize) {
        self.k_cache.truncate(len * kv_dim);
        self.v_cache.truncate(len * kv_dim);
    }

    pub fn clear(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
    }

    /// Runs this layer over `hidden = [t, cfg.hidden]` for positions `start_pos..start_pos + t`.
    pub fn forward(
        &mut self,
        hidden: &mut [f32],
        start_pos: usize,
        cfg: &CpuModelConfig,
        rope: &Rope,
    ) {
        let h = cfg.hidden;
        let t = hidden.len() / h;
        let (qd, kvd, hd) = (cfg.q_dim, cfg.kv_dim, cfg.head_dim);

        let normed: Vec<PreparedInput> = hidden
            .chunks_exact(h)
            .map(|x| PreparedInput::new(rmsnorm(x, &self.in_norm, cfg.rms_eps)))
            .collect();
        let mut q = vec![0.0f32; t * qd];
        let mut k = vec![0.0f32; t * kvd];
        let mut v = vec![0.0f32; t * kvd];
        if t == 1 {
            let x = &normed[0];
            let threads = cpu_threads().max(1);
            let rpt_q = (qd / (threads * 4)).max(MIN_ROWS_PER_TASK);
            let rpt_kv = (kvd / (threads * 4)).max(MIN_ROWS_PER_TASK);
            cpu_pool().install(|| {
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
                                        self.k_w.dot_chunk_1(ci * rpt_kv, x, chunk)
                                    });
                            },
                            || {
                                v.par_chunks_mut(rpt_kv)
                                    .enumerate()
                                    .for_each(|(ci, chunk)| {
                                        self.v_w.dot_chunk_1(ci * rpt_kv, x, chunk)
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
        if let Some(ref qn) = self.q_norm {
            if qn.len() == hd {
                for head_slice in q.chunks_exact_mut(hd) {
                    let normed_h = rmsnorm(head_slice, qn, cfg.rms_eps);
                    head_slice.copy_from_slice(&normed_h);
                }
            }
        }
        if let Some(ref kn) = self.k_norm {
            if kn.len() == hd {
                for head_slice in k.chunks_exact_mut(hd) {
                    let normed_h = rmsnorm(head_slice, kn, cfg.rms_eps);
                    head_slice.copy_from_slice(&normed_h);
                }
            }
        }
        for j in 0..t {
            rope.apply(&mut q[j * qd..(j + 1) * qd], start_pos + j);
            rope.apply(&mut k[j * kvd..(j + 1) * kvd], start_pos + j);
        }

        self.truncate(start_pos, kvd);
        if self.k_cache.capacity() == 0 {
            self.k_cache.reserve(cfg.max_seq * kvd);
            self.v_cache.reserve(cfg.max_seq * kvd);
        }
        self.k_cache.extend_from_slice(&k);
        self.v_cache.extend_from_slice(&v);

        // Causal GQA attention, parallel over (token, head).
        let kv_group = (cfg.num_heads / cfg.num_kv_heads.max(1)).max(1);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0.0f32; t * qd];
        let (kc, vc) = (&self.k_cache, &self.v_cache);
        let q_ref = &q;
        cpu_pool().install(|| {
            attn.par_chunks_mut(hd)
                .enumerate()
                .for_each(|(idx, out_h)| {
                    let j = idx / cfg.num_heads;
                    let head = idx % cfg.num_heads;
                    let kv_h = head / kv_group;
                    let seq = start_pos + j + 1;
                    let qh = &q_ref[j * qd + head * hd..j * qd + (head + 1) * hd];
                    let mut scores = Vec::with_capacity(seq);
                    let mut max_s = f32::NEG_INFINITY;
                    for p in 0..seq {
                        let kh = &kc[p * kvd + kv_h * hd..p * kvd + (kv_h + 1) * hd];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum.max(1e-12);
                    for (p, &w) in scores.iter().enumerate() {
                        let vh = &vc[p * kvd + kv_h * hd..p * kvd + (kv_h + 1) * hd];
                        let pw = w * inv;
                        for (o, &vv) in out_h.iter_mut().zip(vh) {
                            *o += pw * vv;
                        }
                    }
                });
        });

        let attn_in: Vec<PreparedInput> = attn
            .chunks_exact(qd)
            .map(|a| PreparedInput::new(a.to_vec()))
            .collect();
        let mut proj = vec![0.0f32; t * h];
        self.o_w.matmul(&attn_in, &mut proj);
        for (x, p) in hidden.iter_mut().zip(&proj) {
            *x += p;
        }

        let post: Vec<PreparedInput> = hidden
            .chunks_exact(h)
            .map(|x| PreparedInput::new(rmsnorm(x, &self.post_norm, cfg.rms_eps)))
            .collect();
        let id = cfg.inter_dim;
        let act: Vec<PreparedInput> = if t == 1 {
            let x = &post[0];
            let threads = cpu_threads().max(1);
            let rpt = (id / (threads * 4)).max(MIN_ROWS_PER_TASK);
            let mut fused = vec![0.0f32; id];
            cpu_pool().install(|| {
                fused
                    .par_chunks_mut(rpt)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r0 = ci * rpt;
                        let mut gbuf = vec![0.0f32; chunk.len()];
                        self.gate_w.dot_chunk_1(r0, x, &mut gbuf);
                        self.up_w.dot_chunk_1(r0, x, chunk);
                        for (u, &g) in chunk.iter_mut().zip(&gbuf) {
                            *u *= g / (1.0 + (-g).exp());
                        }
                    });
            });
            vec![PreparedInput::new(fused)]
        } else {
            let mut gate = vec![0.0f32; t * id];
            let mut up = vec![0.0f32; t * id];
            self.gate_w.matmul(&post, &mut gate);
            self.up_w.matmul(&post, &mut up);
            gate.chunks_exact(id)
                .zip(up.chunks_exact(id))
                .map(|(g, u)| {
                    PreparedInput::new(
                        g.iter()
                            .zip(u)
                            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                            .collect(),
                    )
                })
                .collect()
        };
        self.down_w.matmul(&act, &mut proj);
        for (x, p) in hidden.iter_mut().zip(&proj) {
            *x += p;
        }
    }
}

/// Runs a stack of CPU layers over `hidden = [t, cfg.hidden]` (Hybrid overflow entry point).
pub fn forward_layers(
    layers: &mut [CpuLayer],
    hidden: &mut [f32],
    start_pos: usize,
    cfg: &CpuModelConfig,
    rope: &Rope,
) {
    for layer in layers {
        layer.forward(hidden, start_pos, cfg, rope);
    }
}

/// Applies the same CTRL-style repetition penalty as the CUDA kernel.
fn apply_repetition_penalty(logits: &mut [f32], recent: &[u32], penalty: f32) {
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

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best as u32
}

/// Full CPU-resident decoder: embedding, all layers and LM head live in RAM.
pub struct CpuResidentEngine {
    pub cfg: CpuModelConfig,
    embed: HostWeight,
    final_norm: Vec<f32>,
    lm_head: Option<HostWeight>,
    pub layers: Vec<CpuLayer>,
    rope: Rope,
    cached_tokens: Vec<u32>,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub sampling: SamplingConfig,
    prefill_chunk: usize,
    yield_ms: u64,
    rng_state: u64,
    pub moe_cache: crate::moe_cache::MoeExpertCache,
    pub use_turbo_kv: bool,
    pub is_native_ternary: bool,
    pub cold_stream_plan: Option<crate::flash_stream::NeuronBundlePlan>,
}

impl CpuResidentEngine {
    /// Loads every tensor into RAM (`Q4_G64` when `use_q4`, otherwise BF16).
    pub fn load(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        use_q4: bool,
    ) -> Result<Self, String> {
        let policy = if use_q4 {
            CpuQuantPolicy::Fixed(QuantTier::Q4G64)
        } else {
            CpuQuantPolicy::Bf16
        };
        Self::load_with_policy(loader, max_seq, policy)
    }

    /// Loads every tensor into RAM using a full [`CpuQuantPolicy`] (`Q2_I64`–`Q8_G64`, `auto`, `bf16`).
    pub fn load_with_policy(
        loader: &dyn ModelFormatLoader,
        max_seq: usize,
        policy: CpuQuantPolicy,
    ) -> Result<Self, String> {
        let cfg = CpuModelConfig::from_loader(loader, max_seq)?;
        let entries = loader.tensor_entries();
        let n_layers = loader.metadata().layer_count as usize;
        let is_moe = entries.iter().any(|e| {
            e.name.contains("experts.")
                || e.name.contains("block_sparse_moe")
                || e.name.contains(".mlp.gate.")
        });
        let is_native_ternary = loader
            .metadata()
            .quantization_method
            .as_deref()
            .is_some_and(crate::bitnet_158::is_native_ternary_arch);
        let total_model_bytes: usize = entries
            .iter()
            .map(|e| loader.weights_slice(&e.name).map(|b| b.len()).unwrap_or(0))
            .sum();
        let profile = oktin_hw::profile::OktinDeviceProfile::detect(
            oktin_hw::governor::GovernorMode::Auto,
            None,
        );
        let hot_ram_budget =
            (profile.mem_budget.hot_ram_budget_mb as usize).saturating_mul(1024 * 1024);
        let cold_stream_plan = if hot_ram_budget > 0 && total_model_bytes > hot_ram_budget {
            let (plan, warn) = crate::flash_stream::plan_neuron_bundle_read(
                profile.storage_class,
                profile.page_size,
                profile.fs_sector_size,
                0,
                total_model_bytes.min(512 * 1024),
                None,
            );
            if let Some(msg) = warn {
                eprintln!("[oktin flash_stream] {msg}");
            }
            Some(plan)
        } else {
            None
        };
        let find = |cands: &[&str]| -> Result<String, String> {
            cands
                .iter()
                .find(|c| entries.iter().any(|e| e.name == **c))
                .map(|c| c.to_string())
                .ok_or_else(|| format!("missing tensor: {}", cands.join(", ")))
        };
        let matrix = |name: &str, out_dim: usize, in_dim: usize| -> Result<HostWeight, String> {
            let e = entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| format!("missing tensor: {name}"))?;
            let bytes = loader
                .weights_slice(name)
                .map_err(|err| format!("read {name}: {err}"))?;
            let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
            let tier = policy.resolve_tensor(name, n_layers);
            let w = HostWeight::from_bf16_with_tier(&bf16, out_dim, in_dim, tier);
            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
            Ok(w)
        };

        let embed_name = find(&["model.embed_tokens.weight", "embed_tokens.weight"])?;
        let embed = matrix(&embed_name, cfg.vocab, cfg.hidden)?;
        let norm_name = find(&["model.norm.weight", "norm.weight"])?;
        let norm_entry = entries
            .iter()
            .find(|e| e.name == norm_name)
            .ok_or_else(|| format!("missing tensor: {norm_name}"))?;
        let final_norm = decode_tensor_to_f32(
            &norm_name,
            norm_entry.dtype,
            loader
                .weights_slice(&norm_name)
                .map_err(|e| format!("read {norm_name}: {e}"))?,
        )?;
        let lm_head = if entries.iter().any(|e| e.name == "lm_head.weight") {
            Some(matrix("lm_head.weight", cfg.vocab, cfg.hidden)?)
        } else {
            None
        };
        let layers = (0..n_layers)
            .map(|l| CpuLayer::load_with_policy(loader, l, n_layers, policy))
            .collect::<Result<Vec<_>, _>>()?;
        let rope = Rope::new(cfg.head_dim, cfg.rope_theta);
        Ok(Self {
            cfg,
            embed,
            final_norm,
            lm_head,
            layers,
            rope,
            cached_tokens: Vec::new(),
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            repetition_window: DEFAULT_REPETITION_WINDOW,
            sampling: SamplingConfig::default(),
            prefill_chunk: PREFILL_CHUNK,
            yield_ms: 0,
            rng_state: 42,
            moe_cache: crate::moe_cache::MoeExpertCache::new(is_moe, 8),
            use_turbo_kv: false,
            is_native_ternary,
            cold_stream_plan,
        })
    }

    /// Enables or disables opt-in `Fast-TurboQuant` FWHT KV rotation over `k8v4`.
    pub fn set_turbo_kv(&mut self, enabled: bool) {
        self.use_turbo_kv = enabled;
    }

    /// Compresses a single KV head vector using deterministic per-layer FWHT + Rademacher rotation.
    pub fn turbo_kv_quantize_head(layer_idx: usize, head: &[f32]) -> (Vec<i8>, f32, u64) {
        let seed = 0x517c_c1b7_2722_0a95u64 ^ (layer_idx as u64);
        let rotated = crate::kv_turbo::turbo_rotate(head, seed);
        let (q, scale) = crate::kv_turbo::quantize_rotated_i8(&rotated);
        (q, scale, seed)
    }

    /// Plans a contiguous flash/SSD layer read with explicit `EPERM`/`EINVAL` fallback support.
    pub fn plan_cold_layer_stream(
        storage: oktin_hw::profile::StorageClass,
        page_size: usize,
        sector_size: usize,
        offset: usize,
        payload_bytes: usize,
        simulated_direct_err: Option<&str>,
    ) -> (crate::flash_stream::NeuronBundlePlan, Option<String>) {
        crate::flash_stream::plan_neuron_bundle_read(
            storage,
            page_size,
            sector_size,
            offset,
            payload_bytes,
            simulated_direct_err,
        )
    }

    /// Executes a native BitNet b1.58 ternary matvec strictly gated by checkpoint metadata.
    pub fn run_ternary_matvec_checked(
        arch_name: &str,
        packed: &[u8],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        scale: f32,
    ) -> Result<Vec<f32>, crate::bitnet_158::BitNetError> {
        crate::bitnet_158::matvec_ternary_checked(arch_name, packed, x, out_dim, in_dim, scale)
    }

    pub fn set_governor_hints(&mut self, prefill_chunk: usize, yield_ms: u64) {
        self.prefill_chunk = prefill_chunk.clamp(8, 256);
        self.yield_ms = yield_ms.min(10);
    }

    pub fn memory_bytes(&self) -> usize {
        self.embed.memory_bytes()
            + self.lm_head.as_ref().map_or(0, |w| w.memory_bytes())
            + self.layers.iter().map(|l| l.memory_bytes()).sum::<usize>()
    }

    pub fn clear_kv(&mut self) {
        self.cached_tokens.clear();
        for l in &mut self.layers {
            l.clear();
        }
    }

    pub fn set_sampling(&mut self, cfg: SamplingConfig) {
        self.sampling = cfg;
        self.repetition_penalty = cfg.repeat_penalty;
        self.rng_state = cfg.seed;
    }

    /// Feeds `tokens` at `start_pos..` and returns raw logits for the final token.
    pub fn forward_logits(&mut self, tokens: &[u32], start_pos: usize) -> Vec<f32> {
        let h = self.cfg.hidden;
        let mut hidden = Vec::with_capacity(tokens.len() * h);
        for &tok in tokens {
            hidden.extend(self.embed.row_f32(tok as usize % self.cfg.vocab));
        }
        forward_layers(
            &mut self.layers,
            &mut hidden,
            start_pos,
            &self.cfg,
            &self.rope,
        );
        let last = &hidden[(tokens.len() - 1) * h..];
        let normed = [PreparedInput::new(rmsnorm(
            last,
            &self.final_norm,
            self.cfg.rms_eps,
        ))];
        let mut logits = vec![0.0f32; self.cfg.vocab];
        self.lm_head
            .as_ref()
            .unwrap_or(&self.embed)
            .matmul(&normed, &mut logits);
        logits
    }

    /// Feeds `tokens` at positions `start_pos..` and optionally computes next token logits.
    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize, compute_logits: bool) -> u32 {
        let h = self.cfg.hidden;
        let mut hidden = Vec::with_capacity(tokens.len() * h);
        for &tok in tokens {
            hidden.extend(self.embed.row_f32(tok as usize % self.cfg.vocab));
        }
        forward_layers(
            &mut self.layers,
            &mut hidden,
            start_pos,
            &self.cfg,
            &self.rope,
        );
        if !compute_logits {
            return 0;
        }

        let last = &hidden[(tokens.len() - 1) * h..];
        let normed = [PreparedInput::new(rmsnorm(
            last,
            &self.final_norm,
            self.cfg.rms_eps,
        ))];
        let mut logits = vec![0.0f32; self.cfg.vocab];
        self.lm_head
            .as_ref()
            .unwrap_or(&self.embed)
            .matmul(&normed, &mut logits);
        if self.repetition_penalty > 1.0 {
            let win = self.repetition_window;
            let start = self.cached_tokens.len().saturating_sub(win);
            apply_repetition_penalty(
                &mut logits,
                &self.cached_tokens[start..],
                self.repetition_penalty,
            );
        }
        sample_logits(&logits, &self.sampling, &mut self.rng_state)
    }

    /// Streams greedy tokens with longest-common-prefix KV reuse.
    /// Returns `(reused_prefix_tokens, new_prefill_tokens, generated_tokens)`.
    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        mut on_token: F,
    ) -> (usize, usize, usize)
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return (0, 0, 0);
        }
        let max_seq = self.cfg.max_seq;
        let sink_buf: Vec<u32>;
        let prompt: &[u32] = if prompt_tokens.len() >= max_seq {
            self.clear_kv();
            let keep_recent = max_seq.saturating_sub(128).max(16);
            let mut sink = crate::kv_sink::StreamingKvSink::new(4, keep_recent);
            for (idx, &tok) in prompt_tokens.iter().enumerate() {
                sink.push(tok, idx < 4);
            }
            sink_buf = sink
                .ordered_rope_positions()
                .into_iter()
                .map(|(slot, _)| slot.token_id)
                .collect();
            &sink_buf
        } else {
            prompt_tokens
        };

        let matched = self
            .cached_tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let common = matched.min(prompt.len() - 1);
        self.cached_tokens.truncate(common);
        let kvd = self.cfg.kv_dim;
        for l in &mut self.layers {
            l.truncate(common, kvd);
        }

        let new_prefill = prompt.len() - common;
        let chunk_sz = self.prefill_chunk.max(1);
        let mut next = 0u32;
        let mut pos = common;
        while pos < prompt.len() {
            let end = (pos + chunk_sz).min(prompt.len());
            let is_last_chunk = end == prompt.len();
            self.cached_tokens.extend_from_slice(&prompt[pos..end]);
            next = self.forward_tokens(&prompt[pos..end], pos, is_last_chunk);
            pos = end;
            if !is_last_chunk && self.yield_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(self.yield_ms));
            }
        }

        let mut generated = 0usize;
        for step in 0..max_new_tokens {
            let cur = prompt.len() + step;
            if cur >= max_seq || eos_token_id == Some(next) {
                break;
            }
            generated += 1;
            self.cached_tokens.push(next);
            if !on_token(next) {
                break;
            }
            if step + 1 < max_new_tokens {
                next = self.forward_tokens(&[next], cur, true);
            }
        }
        (common, new_prefill, generated)
    }
}

impl oktin_backend::ComputeBackend for CpuResidentEngine {
    fn backend_name(&self) -> &'static str {
        "cpu"
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        if tokens.is_empty() {
            return Err(oktin_protocol::EngineError::new(
                "empty_prompt",
                "prefill requires at least 1 token",
            ));
        }
        self.clear_kv();
        Ok(self.forward_logits(tokens, 0))
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        Ok(self.forward_logits(&[token_id], pos))
    }

    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
        if seq_len > self.cfg.max_seq {
            return Err(oktin_protocol::EngineError::new(
                "kv_overflow",
                format!(
                    "requested seq_len {seq_len} exceeds max_seq {}",
                    self.cfg.max_seq
                ),
            ));
        }
        let kv_dim = self.cfg.kv_dim;
        Ok(self.layers.len() * seq_len * kv_dim * 4)
    }

    fn trim(&mut self) -> usize {
        let before = self.memory_bytes();
        self.clear_kv();
        before.saturating_sub(self.memory_bytes())
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        oktin_backend::BackendStats {
            active_kv_bytes: (self.layers.len() * self.cached_tokens.len() * self.cfg.kv_dim * 4)
                as u64,
            weights_bytes: self.memory_bytes() as u64,
            gpu_layers: 0,
            cpu_layers: self.layers.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_matrix(out_dim: usize, in_dim: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(out_dim * in_dim * 2);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let val = (((r * 31 + c * 17) % 100) as f32 - 50.0) * 0.02;
                raw.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        raw
    }

    #[test]
    fn simd_q4_matches_scalar_and_batched_matches_single() {
        let (od, id) = (96, 256);
        let raw = bf16_matrix(od, id);
        let w = HostWeight::from_bf16(&raw, od, id, true);
        let xs: Vec<PreparedInput> = (0..3)
            .map(|t| {
                PreparedInput::new((0..id).map(|i| ((i + t * 7) as f32 * 0.03).sin()).collect())
            })
            .collect();

        let mut batched = vec![0.0f32; 3 * od];
        w.matmul(&xs, &mut batched);
        let HostWeight::Q4(m) = &w else {
            panic!("expected Q4 weight")
        };
        for (t, x) in xs.iter().enumerate() {
            let mut single = vec![0.0f32; od];
            w.matmul(std::slice::from_ref(x), &mut single);
            for r in 0..od {
                let scalar = dot_q4_g64_row(
                    &m.packed[r * id / 2..(r + 1) * id / 2],
                    &m.scales[r * id / 64..(r + 1) * id / 64],
                    &x.x,
                );
                assert!(
                    (single[r] - scalar).abs() < 1e-1,
                    "simd vs scalar row {r}: single={} scalar={}",
                    single[r],
                    scalar
                );
                assert!(
                    (batched[t * od + r] - single[r]).abs() < 1e-4,
                    "batched row {r}"
                );
            }
        }
    }

    #[test]
    fn q4_row_dequant_matches_dot() {
        let (od, id) = (4, 128);
        let w = HostWeight::from_bf16(&bf16_matrix(od, id), od, id, true);
        let x = PreparedInput::new((0..id).map(|i| (i as f32 * 0.05).cos()).collect());
        for r in 0..od {
            let row = w.row_f32(r);
            let expect: f32 = row.iter().zip(&x.x).map(|(a, b)| a * b).sum();
            let got = w.dot_row(r, &x);
            assert!(
                (got - expect).abs() < 5e-2,
                "row {r}: got={got} expect={expect}"
            );
        }
    }

    #[test]
    fn repetition_penalty_matches_cuda_semantics() {
        let mut logits = vec![2.0, -2.0, 1.0];
        apply_repetition_penalty(&mut logits, &[0, 1, 0], 2.0);
        assert_eq!(logits, vec![1.0, -4.0, 1.0]);
    }

    #[test]
    fn sampling_greedy_and_stochastic_work() {
        let logits = vec![0.1, 5.0, 4.8, -1.0];
        let mut rng = 12345u64;
        assert_eq!(
            sample_logits(&logits, &SamplingConfig::default(), &mut rng),
            1
        );

        let stochastic = SamplingConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 2,
            repeat_penalty: 1.1,
            seed: 99,
            max_tokens: 512,
        };
        let mut rng2 = stochastic.seed;
        for _ in 0..16 {
            let tok = sample_logits(&logits, &stochastic, &mut rng2);
            assert!(
                tok == 1 || tok == 2,
                "top_k=2 must pick from top 2: got {tok}"
            );
        }

        // top_k == 0 disables top-k truncation (must not cap at 64).
        let mut wide = vec![-100.0f32; 128];
        wide[120] = 10.0;
        let no_topk = SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            ..Default::default()
        };
        assert_eq!(sample_logits(&wide, &no_topk, &mut rng2), 120);

        // NaN logits must be ignored rather than winning argmax/sampling.
        let with_nan = vec![f32::NAN, 1.0, 5.0, f32::NEG_INFINITY];
        assert_eq!(
            sample_logits(&with_nan, &SamplingConfig::default(), &mut rng2),
            2
        );
        assert_eq!(sample_logits(&with_nan, &no_topk, &mut rng2), 2);
    }

    #[test]
    fn test_t07_engine_wiring_helpers() {
        // U1: Fast-TurboQuant KV head compression roundtrip & memory savings
        let head: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.19).sin() * if i == 5 { 6.0 } else { 0.7 })
            .collect();
        let (q, sc, seed) = CpuResidentEngine::turbo_kv_quantize_head(3, &head);
        assert_eq!(q.len(), 128);
        assert!(q.len() < std::mem::size_of_val(head.as_slice()));
        let dq = crate::kv_turbo::dequantize_rotated_i8(&q, sc);
        let rec = crate::kv_turbo::turbo_unrotate(&dq, head.len(), seed);
        let rmse = (head
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / head.len() as f32)
            .sqrt();
        assert!(rmse < 0.05, "turbo KV RMSE too high: {rmse}");

        // U2: Flash streamer EPERM/EINVAL fallback plan
        let (plan, warn) = CpuResidentEngine::plan_cold_layer_stream(
            oktin_hw::profile::StorageClass::Nvme,
            4096,
            512,
            8192,
            128 * 1024,
            Some("EPERM"),
        );
        assert!(warn.is_some());
        assert_eq!(
            plan.strategy,
            oktin_hw::profile::IoStrategy::PosixPreadMadvise
        );
        assert_eq!(plan.bundle_offset % 4096, 0);

        // BitNet b1.58: refuse dense model cleanly, accept native ternary
        let packed = crate::bitnet_158::pack_ternary_2bit(&[1, -1, 0, 1]);
        assert!(CpuResidentEngine::run_ternary_matvec_checked(
            "Qwen2ForCausalLM",
            &packed,
            &[1.0, 2.0, 3.0, 4.0],
            1,
            4,
            1.0,
        )
        .is_err());
        let y = CpuResidentEngine::run_ternary_matvec_checked(
            "BitNetForCausalLM",
            &packed,
            &[1.0, 2.0, 3.0, 4.0],
            1,
            4,
            1.0,
        )
        .expect("native ternary");
        assert!((y[0] - 3.0).abs() < 1e-6);
    }
}
