#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::{Q4_GROUP_SIZE, Q4MatrixView, Q8InputView};

#[cfg(target_arch = "x86_64")]
const Q8_MIN_NORMAL_GROUP: f32 = 1e-36;
#[cfg(target_arch = "x86_64")]
const Q8_MAX_FINITE_GROUP: f32 = 1e35;

/// Returns `(packed_ptr, packed_group_stride, scales_ptr, scale_group_stride)` for row `r`.
///
/// # Safety
/// Caller must ensure `r < m.out_dim`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`, and `m.packed` /
/// `m.scales` have full lengths for `m.out_dim x m.in_dim`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
pub unsafe fn q4_row_ptrs(m: Q4MatrixView<'_>, r: usize) -> (*const u8, usize, *const f32, usize) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(r < m.out_dim);
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    unsafe {
        if m.is_tiled16_row(r) {
            let tile = r >> 4;
            let lane = r & 15;
            (
                m.packed.as_ptr().add(tile * (16 * ppr) + lane * 32),
                512,
                m.scales.as_ptr().add(tile * (16 * gpr) + lane),
                16,
            )
        } else if m.is_tiled_row(r) {
            let tile = r >> 2;
            let lane = r & 3;
            (
                m.packed.as_ptr().add(tile * (4 * ppr) + lane * 32),
                128,
                m.scales.as_ptr().add(tile * (4 * gpr) + lane),
                4,
            )
        } else {
            (
                m.packed.as_ptr().add(r * ppr),
                32,
                m.scales.as_ptr().add(r * gpr),
                1,
            )
        }
    }
}

/// Horizontal sum of 8 `f32` lanes in an AVX2 register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum_avx2_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let s4 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

/// AVX2 vectorized `q8_eo` activation packer (round-to-nearest-even, de-interleaved into 32 even + 32 odd i8).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support and `x.len() >= n_groups * 64`,
/// `q8_eo.len() >= n_groups * 64`, `q8_scales.len() >= n_groups`, `q8_bias.len() >= n_groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn pack_q8_eo_avx2(
    x: &[f32],
    n_groups: usize,
    q8_eo: &mut [i8],
    q8_scales: &mut [f32],
    q8_bias: &mut [f32],
) {
    debug_assert!(x.len() >= n_groups * Q4_GROUP_SIZE);
    debug_assert!(q8_eo.len() >= n_groups * Q4_GROUP_SIZE);
    debug_assert!(q8_scales.len() >= n_groups && q8_bias.len() >= n_groups);
    unsafe {
        use std::arch::x86_64::*;
        let sign_mask = _mm256_set1_ps(-0.0);
        let pos127 = _mm256_set1_epi32(127);
        let neg127 = _mm256_set1_epi32(-127);
        let xp = x.as_ptr();
        let dp = q8_eo.as_mut_ptr();

        for g in 0..n_groups {
            let base = g * Q4_GROUP_SIZE;
            let gp = xp.add(base);
            let mut v = [_mm256_setzero_ps(); 8];
            let mut max_v = _mm256_setzero_ps();
            for (k, slot) in v.iter_mut().enumerate() {
                let vk = _mm256_loadu_ps(gp.add(k * 8));
                *slot = vk;
                let av = _mm256_andnot_ps(sign_mask, vk);
                max_v = _mm256_max_ps(av, max_v);
            }
            let hi128 = _mm256_extractf128_ps(max_v, 1);
            let m4 = _mm_max_ps(_mm256_castps256_ps128(max_v), hi128);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
            let max_abs = _mm_cvtss_f32(m1);

            if !max_abs.is_finite()
                || !(Q8_MIN_NORMAL_GROUP..=Q8_MAX_FINITE_GROUP).contains(&max_abs)
            {
                let out_p = dp.add(base);
                let z = _mm256_setzero_si256();
                _mm256_storeu_si256(out_p as *mut __m256i, z);
                _mm256_storeu_si256(out_p.add(32) as *mut __m256i, z);
                *q8_scales.get_unchecked_mut(g) = 0.0;
                *q8_bias.get_unchecked_mut(g) = 0.0;
                continue;
            }

            let scale = max_abs * (1.0 / 127.0);
            let inv_scale = 127.0 / max_abs;
            let v_inv = _mm256_set1_ps(inv_scale);

            let mut ev_i32 = [_mm256_setzero_si256(); 4];
            let mut od_i32 = [_mm256_setzero_si256(); 4];
            let mut sum_v = _mm256_setzero_si256();

            for k in 0..4 {
                let a = v[k * 2];
                let b = v[k * 2 + 1];
                let e = _mm256_permute4x64_epi64(
                    _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)),
                    0xD8,
                );
                let o = _mm256_permute4x64_epi64(
                    _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD)),
                    0xD8,
                );
                let se = _mm256_mul_ps(_mm256_castsi256_ps(e), v_inv);
                let so = _mm256_mul_ps(_mm256_castsi256_ps(o), v_inv);
                let se_clean = _mm256_and_ps(se, _mm256_cmp_ps(se, se, _CMP_ORD_Q));
                let so_clean = _mm256_and_ps(so, _mm256_cmp_ps(so, so, _CMP_ORD_Q));
                let ie = _mm256_max_epi32(
                    neg127,
                    _mm256_min_epi32(pos127, _mm256_cvtps_epi32(se_clean)),
                );
                let io = _mm256_max_epi32(
                    neg127,
                    _mm256_min_epi32(pos127, _mm256_cvtps_epi32(so_clean)),
                );
                ev_i32[k] = ie;
                od_i32[k] = io;
                sum_v = _mm256_add_epi32(sum_v, _mm256_add_epi32(ie, io));
            }

            let e01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(ev_i32[0], ev_i32[1]), 0xD8);
            let e23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(ev_i32[2], ev_i32[3]), 0xD8);
            let e_bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(e01, e23), 0xD8);

            let o01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(od_i32[0], od_i32[1]), 0xD8);
            let o23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(od_i32[2], od_i32[3]), 0xD8);
            let o_bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(o01, o23), 0xD8);

            let out_p = dp.add(base);
            _mm256_storeu_si256(out_p as *mut __m256i, e_bytes);
            _mm256_storeu_si256(out_p.add(32) as *mut __m256i, o_bytes);

            let s128 = _mm_add_epi32(
                _mm256_castsi256_si128(sum_v),
                _mm256_extracti128_si256(sum_v, 1),
            );
            let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
            let sum_q = _mm_cvtsi128_si32(s32);

            *q8_scales.get_unchecked_mut(g) = scale;
            *q8_bias.get_unchecked_mut(g) = -8.0 * (sum_q as f32) * scale;
        }
    }
}

/// 1-row AVX2 integer `Q4_G64` × `q8_eo` dot product (`vpmaddubsw` + `vpmaddwd`).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `r < m.out_dim`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// `m.packed.len() >= m.out_dim * (m.in_dim / 2)`, `m.scales.len() >= m.out_dim * (m.in_dim / Q4_GROUP_SIZE)`,
/// and `q8_*` slice lengths matching `m.in_dim / Q4_GROUP_SIZE` groups of 64.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_g64_avx2_q8(
    m: Q4MatrixView<'_>,
    r: usize,
    q8_eo: &[i8],
    q8_scales: &[f32],
    q8_bias: &[f32],
) -> f32 {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r < m.out_dim);
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(q8_eo.len() >= m.in_dim);
    debug_assert!(q8_scales.len() >= gpr && q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut bias_acc = 0.0f32;
        let (p, p_stride, s, s_stride) = q4_row_ptrs(m, r);
        let x = q8_eo.as_ptr();
        for g in 0..gpr {
            let p256 = _mm256_loadu_si256(p.add(g * p_stride) as *const __m256i);
            let lo = _mm256_and_si256(p256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(p256, 4), mask0f);
            let xp = x.add(g * 64);
            let xe = _mm256_loadu_si256(xp as *const __m256i);
            let xo = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let pe = _mm256_maddubs_epi16(lo, xe);
            let po = _mm256_maddubs_epi16(hi, xo);
            let d32 = _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones16);
            let sw = *s.add(g * s_stride);
            let xs = *q8_scales.get_unchecked(g);
            let xb = *q8_bias.get_unchecked(g);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(sw * xs), acc);
            bias_acc += sw * xb;
        }
        hsum_avx2_ps(acc) + bias_acc
    }
}

/// Processes 4 output rows simultaneously in AVX2 integer `Q4_G64` × `q8_eo`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// `r0 + 3 < m.out_dim`, `m.packed.len() >= m.out_dim * (m.in_dim / 2)`,
/// `m.scales.len() >= m.out_dim * (m.in_dim / Q4_GROUP_SIZE)`, and `x` prepared with `q8_eo`
/// buffers for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_g64_avx2_4rows(
    m: Q4MatrixView<'_>,
    r0: usize,
    x: Q8InputView<'_>,
    out4: &mut [f32; 4],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r0 + 3 < m.out_dim);
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(x.q8_eo.len() >= m.in_dim);
    debug_assert!(x.q8_scales.len() >= gpr && x.q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let xp = x.q8_eo.as_ptr();

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;

        macro_rules! step_ptr {
            ($pp:expr, $sw:expr, $xe:expr, $xo:expr, $xs:expr, $xb:expr, $acc:expr, $bacc:expr) => {{
                let pv = _mm256_loadu_si256($pp as *const __m256i);
                let lo = _mm256_and_si256(pv, mask0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                let pe = _mm256_maddubs_epi16(lo, $xe);
                let po = _mm256_maddubs_epi16(hi, $xo);
                let d32 = _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones16);
                let sw = $sw;
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(sw * $xs), $acc);
                $bacc += sw * $xb;
            }};
        }

        if m.tiled_4row && (r0 & 3) == 0 && r0 + 3 < (m.out_dim & !3) {
            let tile = r0 >> 2;
            let tp = m.packed.as_ptr().add(tile * (4 * ppr));
            let ts = m.scales.as_ptr().add(tile * (4 * gpr));
            let mut b_vec = _mm_setzero_ps();
            for g in 0..gpr {
                let tpg = tp.add(g * 128);
                if g + 3 < gpr {
                    _mm_prefetch(tpg.add(384) as *const i8, _MM_HINT_NTA);
                    _mm_prefetch(tpg.add(448) as *const i8, _MM_HINT_NTA);
                }
                let tsg = ts.add(g * 4);
                let xgp = xp.add(g * 64);
                let xe = _mm256_loadu_si256(xgp as *const __m256i);
                let xo = _mm256_loadu_si256(xgp.add(32) as *const __m256i);
                let xs = *x.q8_scales.get_unchecked(g);
                let xb = *x.q8_bias.get_unchecked(g);
                b_vec = _mm_fmadd_ps(_mm_loadu_ps(tsg), _mm_set1_ps(xb), b_vec);

                macro_rules! step_acc {
                    ($pp:expr, $sw:expr, $acc:expr) => {{
                        let pv = _mm256_loadu_si256($pp as *const __m256i);
                        let lo = _mm256_and_si256(pv, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                        let pe = _mm256_maddubs_epi16(lo, xe);
                        let po = _mm256_maddubs_epi16(hi, xo);
                        let d32 = _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones16);
                        $acc = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(d32),
                            _mm256_set1_ps($sw * xs),
                            $acc,
                        );
                    }};
                }
                step_acc!(tpg, *tsg, a0);
                step_acc!(tpg.add(32), *tsg.add(1), a1);
                step_acc!(tpg.add(64), *tsg.add(2), a2);
                step_acc!(tpg.add(96), *tsg.add(3), a3);
            }
            let mut b = [0.0f32; 4];
            _mm_storeu_ps(b.as_mut_ptr(), b_vec);
            out4[0] = hsum_avx2_ps(a0) + b[0];
            out4[1] = hsum_avx2_ps(a1) + b[1];
            out4[2] = hsum_avx2_ps(a2) + b[2];
            out4[3] = hsum_avx2_ps(a3) + b[3];
            return;
        } else {
            let (p0, ps0, s0, ss0) = q4_row_ptrs(m, r0);
            let (p1, ps1, s1, ss1) = q4_row_ptrs(m, r0 + 1);
            let (p2, ps2, s2, ss2) = q4_row_ptrs(m, r0 + 2);
            let (p3, ps3, s3, ss3) = q4_row_ptrs(m, r0 + 3);
            for g in 0..gpr {
                let xgp = xp.add(g * 64);
                let xe = _mm256_loadu_si256(xgp as *const __m256i);
                let xo = _mm256_loadu_si256(xgp.add(32) as *const __m256i);
                let xs = *x.q8_scales.get_unchecked(g);
                let xb = *x.q8_bias.get_unchecked(g);

                step_ptr!(p0.add(g * ps0), *s0.add(g * ss0), xe, xo, xs, xb, a0, b0);
                step_ptr!(p1.add(g * ps1), *s1.add(g * ss1), xe, xo, xs, xb, a1, b1);
                step_ptr!(p2.add(g * ps2), *s2.add(g * ss2), xe, xo, xs, xb, a2, b2);
                step_ptr!(p3.add(g * ps3), *s3.add(g * ss3), xe, xo, xs, xb, a3, b3);
            }
        }

        out4[0] = hsum_avx2_ps(a0) + b0;
        out4[1] = hsum_avx2_ps(a1) + b1;
        out4[2] = hsum_avx2_ps(a2) + b2;
        out4[3] = hsum_avx2_ps(a3) + b3;
    }
}

/// Processes 8 output rows (2 adjacent 4-row interleaved tiles) simultaneously in AVX2 integer `Q4_G64` × `q8_eo`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `m.tiled_4row`, `(r0 & 7) == 0`,
/// `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`, `r0 + 7 < (m.out_dim & !3)`,
/// `m.packed.len() >= m.out_dim * (m.in_dim / 2)`,
/// `m.scales.len() >= m.out_dim * (m.in_dim / Q4_GROUP_SIZE)`, and `x` prepared with `q8_eo`
/// buffers for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_g64_avx2_8rows(
    m: Q4MatrixView<'_>,
    r0: usize,
    x: Q8InputView<'_>,
    out8: &mut [f32; 8],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.tiled_4row);
    debug_assert!((r0 & 7) == 0);
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r0 + 7 < (m.out_dim & !3));
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(x.q8_eo.len() >= m.in_dim);
    debug_assert!(x.q8_scales.len() >= gpr && x.q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let xp = x.q8_eo.as_ptr();

        let tile0 = r0 >> 2;
        let tp0 = m.packed.as_ptr().add(tile0 * (4 * ppr));
        let tp1 = tp0.add(4 * ppr);
        let ts0 = m.scales.as_ptr().add(tile0 * (4 * gpr));
        let ts1 = ts0.add(4 * gpr);

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let mut bv0 = _mm_setzero_ps();
        let mut bv1 = _mm_setzero_ps();

        for g in 0..gpr {
            let tpg0 = tp0.add(g * 128);
            let tpg1 = tp1.add(g * 128);
            if g + 3 < gpr {
                _mm_prefetch(tpg0.add(384) as *const i8, _MM_HINT_NTA);
                _mm_prefetch(tpg0.add(448) as *const i8, _MM_HINT_NTA);
                _mm_prefetch(tpg1.add(384) as *const i8, _MM_HINT_NTA);
                _mm_prefetch(tpg1.add(448) as *const i8, _MM_HINT_NTA);
            }
            let tsg0 = ts0.add(g * 4);
            let tsg1 = ts1.add(g * 4);
            let xgp = xp.add(g * 64);
            let xe = _mm256_loadu_si256(xgp as *const __m256i);
            let xo = _mm256_loadu_si256(xgp.add(32) as *const __m256i);
            let xs = *x.q8_scales.get_unchecked(g);
            let xs_v = _mm_set1_ps(xs);
            let xb_v = _mm_set1_ps(*x.q8_bias.get_unchecked(g));
            let s0_v = _mm_loadu_ps(tsg0);
            let s1_v = _mm_loadu_ps(tsg1);
            bv0 = _mm_fmadd_ps(s0_v, xb_v, bv0);
            bv1 = _mm_fmadd_ps(s1_v, xb_v, bv1);
            let mut sw0 = [0.0f32; 4];
            let mut sw1 = [0.0f32; 4];
            _mm_storeu_ps(sw0.as_mut_ptr(), _mm_mul_ps(s0_v, xs_v));
            _mm_storeu_ps(sw1.as_mut_ptr(), _mm_mul_ps(s1_v, xs_v));

            macro_rules! step_acc {
                ($pp:expr, $sw_xs:expr, $acc:expr) => {{
                    let pv = _mm256_loadu_si256($pp as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let pe = _mm256_maddubs_epi16(lo, xe);
                    let po = _mm256_maddubs_epi16(hi, xo);
                    let d32 = _mm256_madd_epi16(_mm256_add_epi16(pe, po), ones16);
                    $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps($sw_xs), $acc);
                }};
            }
            step_acc!(tpg0, sw0[0], a0);
            step_acc!(tpg0.add(32), sw0[1], a1);
            step_acc!(tpg0.add(64), sw0[2], a2);
            step_acc!(tpg0.add(96), sw0[3], a3);
            step_acc!(tpg1, sw1[0], a4);
            step_acc!(tpg1.add(32), sw1[1], a5);
            step_acc!(tpg1.add(64), sw1[2], a6);
            step_acc!(tpg1.add(96), sw1[3], a7);
        }

        let mut b0 = [0.0f32; 4];
        let mut b1 = [0.0f32; 4];
        _mm_storeu_ps(b0.as_mut_ptr(), bv0);
        _mm_storeu_ps(b1.as_mut_ptr(), bv1);
        out8[0] = hsum_avx2_ps(a0) + b0[0];
        out8[1] = hsum_avx2_ps(a1) + b0[1];
        out8[2] = hsum_avx2_ps(a2) + b0[2];
        out8[3] = hsum_avx2_ps(a3) + b0[3];
        out8[4] = hsum_avx2_ps(a4) + b1[0];
        out8[5] = hsum_avx2_ps(a5) + b1[1];
        out8[6] = hsum_avx2_ps(a6) + b1[2];
        out8[7] = hsum_avx2_ps(a7) + b1[3];
    }
}

/// Processes 2 output rows × 2 tokens simultaneously in AVX2 integer `Q4_G64` × `q8_eo`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// `r0 + 1 < m.out_dim`, `m.packed.len() >= m.out_dim * (m.in_dim / 2)`,
/// `m.scales.len() >= m.out_dim * (m.in_dim / Q4_GROUP_SIZE)`, and `x0`/`x1` prepared with
/// `q8_eo.len() >= m.in_dim`, `q8_scales.len() >= gpr`, `q8_bias.len() >= gpr`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_g64_avx2_2x2(
    m: Q4MatrixView<'_>,
    r0: usize,
    x0: Q8InputView<'_>,
    x1: Q8InputView<'_>,
    out: &mut [[f32; 2]; 2],
) {
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    let ppr = m.in_dim / 2;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r0 + 1 < m.out_dim);
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(x0.q8_eo.len() >= m.in_dim && x1.q8_eo.len() >= m.in_dim);
    debug_assert!(x0.q8_scales.len() >= gpr && x1.q8_scales.len() >= gpr);
    debug_assert!(x0.q8_bias.len() >= gpr && x1.q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);

        let (p0, ps0, s0, ss0) = q4_row_ptrs(m, r0);
        let (p1, ps1, s1, ss1) = q4_row_ptrs(m, r0 + 1);
        let xp0 = x0.q8_eo.as_ptr();
        let xp1 = x1.q8_eo.as_ptr();

        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut b_vec = _mm_setzero_ps();

        for g in 0..gpr {
            let xgp0 = xp0.add(g * 64);
            let xgp1 = xp1.add(g * 64);
            let xe0 = _mm256_loadu_si256(xgp0 as *const __m256i);
            let xo0 = _mm256_loadu_si256(xgp0.add(32) as *const __m256i);
            let xe1 = _mm256_loadu_si256(xgp1 as *const __m256i);
            let xo1 = _mm256_loadu_si256(xgp1.add(32) as *const __m256i);
            let xs0 = *x0.q8_scales.get_unchecked(g);
            let xs1 = *x1.q8_scales.get_unchecked(g);
            let xb0 = *x0.q8_bias.get_unchecked(g);
            let xb1 = *x1.q8_bias.get_unchecked(g);
            let sw0 = *s0.add(g * ss0);
            let sw1 = *s1.add(g * ss1);

            macro_rules! step_row {
                ($pp:expr, $sw:expr, $acc0:expr, $acc1:expr) => {{
                    let pv = _mm256_loadu_si256($pp as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let d0 = _mm256_madd_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, xe0),
                            _mm256_maddubs_epi16(hi, xo0),
                        ),
                        ones16,
                    );
                    let d1 = _mm256_madd_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, xe1),
                            _mm256_maddubs_epi16(hi, xo1),
                        ),
                        ones16,
                    );
                    $acc0 =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps($sw * xs0), $acc0);
                    $acc1 =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps($sw * xs1), $acc1);
                }};
            }
            step_row!(p0.add(g * ps0), sw0, a00, a01);
            step_row!(p1.add(g * ps1), sw1, a10, a11);
            b_vec = _mm_fmadd_ps(
                _mm_set_ps(sw1, sw1, sw0, sw0),
                _mm_set_ps(xb1, xb0, xb1, xb0),
                b_vec,
            );
        }

        let mut b = [0.0f32; 4];
        _mm_storeu_ps(b.as_mut_ptr(), b_vec);
        out[0][0] = hsum_avx2_ps(a00) + b[0];
        out[0][1] = hsum_avx2_ps(a01) + b[1];
        out[1][0] = hsum_avx2_ps(a10) + b[2];
        out[1][1] = hsum_avx2_ps(a11) + b[3];
    }
}

/// Processes 4 tiled rows x 2 tokens in AVX2 integer `Q4_G64` x `q8_eo`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `m.tiled_4row`, `(r0 & 3) == 0`,
/// `r0 + 3 < (m.out_dim & !3)`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// valid `m.packed`/`m.scales`, and `x0`/`x1` prepared with `q8_eo` for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_g64_avx2_4x2_tiled(
    m: Q4MatrixView<'_>,
    r0: usize,
    x0: Q8InputView<'_>,
    x1: Q8InputView<'_>,
    out: &mut [[f32; 2]; 4],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.tiled_4row && (r0 & 3) == 0 && r0 + 3 < (m.out_dim & !3));
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let tile = r0 >> 2;
        let tp = m.packed.as_ptr().add(tile * (4 * ppr));
        let ts = m.scales.as_ptr().add(tile * (4 * gpr));
        let xp0 = x0.q8_eo.as_ptr();
        let xp1 = x1.q8_eo.as_ptr();

        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut a20 = _mm256_setzero_ps();
        let mut a21 = _mm256_setzero_ps();
        let mut a30 = _mm256_setzero_ps();
        let mut a31 = _mm256_setzero_ps();
        let mut bv0 = _mm_setzero_ps();
        let mut bv1 = _mm_setzero_ps();

        for g in 0..gpr {
            let tpg = tp.add(g * 128);
            let tsg = ts.add(g * 4);
            let sv = _mm_loadu_ps(tsg);
            let xgp0 = xp0.add(g * 64);
            let xgp1 = xp1.add(g * 64);
            let xe0 = _mm256_loadu_si256(xgp0 as *const __m256i);
            let xo0 = _mm256_loadu_si256(xgp0.add(32) as *const __m256i);
            let xe1 = _mm256_loadu_si256(xgp1 as *const __m256i);
            let xo1 = _mm256_loadu_si256(xgp1.add(32) as *const __m256i);
            let xs0 = *x0.q8_scales.get_unchecked(g);
            let xs1 = *x1.q8_scales.get_unchecked(g);
            bv0 = _mm_fmadd_ps(sv, _mm_set1_ps(*x0.q8_bias.get_unchecked(g)), bv0);
            bv1 = _mm_fmadd_ps(sv, _mm_set1_ps(*x1.q8_bias.get_unchecked(g)), bv1);

            macro_rules! step_row {
                ($pp:expr, $sw:expr, $acc0:expr, $acc1:expr) => {{
                    let pv = _mm256_loadu_si256($pp as *const __m256i);
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let d0 = _mm256_madd_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, xe0),
                            _mm256_maddubs_epi16(hi, xo0),
                        ),
                        ones16,
                    );
                    let d1 = _mm256_madd_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(lo, xe1),
                            _mm256_maddubs_epi16(hi, xo1),
                        ),
                        ones16,
                    );
                    let sw = $sw;
                    $acc0 =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(sw * xs0), $acc0);
                    $acc1 =
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(sw * xs1), $acc1);
                }};
            }
            step_row!(tpg, *tsg, a00, a01);
            step_row!(tpg.add(32), *tsg.add(1), a10, a11);
            step_row!(tpg.add(64), *tsg.add(2), a20, a21);
            step_row!(tpg.add(96), *tsg.add(3), a30, a31);
        }
        let mut b0 = [0.0f32; 4];
        let mut b1 = [0.0f32; 4];
        _mm_storeu_ps(b0.as_mut_ptr(), bv0);
        _mm_storeu_ps(b1.as_mut_ptr(), bv1);
        out[0] = [hsum_avx2_ps(a00) + b0[0], hsum_avx2_ps(a01) + b1[0]];
        out[1] = [hsum_avx2_ps(a10) + b0[1], hsum_avx2_ps(a11) + b1[1]];
        out[2] = [hsum_avx2_ps(a20) + b0[2], hsum_avx2_ps(a21) + b1[2]];
        out[3] = [hsum_avx2_ps(a30) + b0[3], hsum_avx2_ps(a31) + b1[3]];
    }
}

/// Processes 4 output rows × 4 tokens simultaneously in AVX-512 VNNI (`vpdpbusd`).
///
/// # Safety
/// Caller must guarantee AVX-512 VNNI support, `r0 + 3 < m.out_dim`,
/// `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`, valid `m.packed`/`m.scales`, and all 4 inputs
/// prepared with `q8_eo` for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q4_g64_vnni_4x4(
    m: Q4MatrixView<'_>,
    r0: usize,
    xs: [Q8InputView<'_>; 4],
    out: &mut [[f32; 4]; 4],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE) && r0 + 3 < m.out_dim);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        // Independent row locals allow LLVM to promote the entire tile
        // instead of materializing a 1 KiB matrix on each group iteration.
        let mut a0 = [_mm512_setzero_ps(); 4];
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let mut b = [_mm_setzero_ps(); 4];
        let tiled = m.tiled_4row && (r0 & 3) == 0 && r0 + 3 < (m.out_dim & !3);
        let (p0, ps0, s0, ss0) = if tiled {
            let tile = r0 >> 2;
            (
                m.packed.as_ptr().add(tile * (4 * ppr)),
                128usize,
                m.scales.as_ptr().add(tile * (4 * gpr)),
                4usize,
            )
        } else {
            q4_row_ptrs(m, r0)
        };
        let (p1, ps1, s1, ss1) = if tiled {
            (p0.add(32), ps0, s0.add(1), ss0)
        } else {
            q4_row_ptrs(m, r0 + 1)
        };
        let (p2, ps2, s2, ss2) = if tiled {
            (p0.add(64), ps0, s0.add(2), ss0)
        } else {
            q4_row_ptrs(m, r0 + 2)
        };
        let (p3, ps3, s3, ss3) = if tiled {
            (p0.add(96), ps0, s0.add(3), ss0)
        } else {
            q4_row_ptrs(m, r0 + 3)
        };

        for g in 0..gpr {
            if tiled && g + 3 < gpr {
                let np = p0.add((g + 3) * 128);
                _mm_prefetch(np as *const i8, _MM_HINT_NTA);
                _mm_prefetch(np.add(64) as *const i8, _MM_HINT_NTA);
            }
            let x64 = [
                _mm512_loadu_si512(xs[0].q8_eo.as_ptr().add(g * 64) as *const __m512i),
                _mm512_loadu_si512(xs[1].q8_eo.as_ptr().add(g * 64) as *const __m512i),
                _mm512_loadu_si512(xs[2].q8_eo.as_ptr().add(g * 64) as *const __m512i),
                _mm512_loadu_si512(xs[3].q8_eo.as_ptr().add(g * 64) as *const __m512i),
            ];
            let xsc = [
                *xs[0].q8_scales.get_unchecked(g),
                *xs[1].q8_scales.get_unchecked(g),
                *xs[2].q8_scales.get_unchecked(g),
                *xs[3].q8_scales.get_unchecked(g),
            ];
            let xbs = [
                *xs[0].q8_bias.get_unchecked(g),
                *xs[1].q8_bias.get_unchecked(g),
                *xs[2].q8_bias.get_unchecked(g),
                *xs[3].q8_bias.get_unchecked(g),
            ];
            let xsc = _mm_loadu_ps(xsc.as_ptr());
            let bias = _mm_loadu_ps(xbs.as_ptr());
            let r_ptrs = [
                (p0.add(g * ps0), *s0.add(g * ss0)),
                (p1.add(g * ps1), *s1.add(g * ss1)),
                (p2.add(g * ps2), *s2.add(g * ss2)),
                (p3.add(g * ps3), *s3.add(g * ss3)),
            ];
            // Constant indices let LLVM keep the 16 independent accumulators
            // in ZMM registers even in size-optimized release builds.
            macro_rules! row {
                ($r:literal, $acc:ident) => {{
                    let (pp, sw) = r_ptrs[$r];
                    let pv = _mm256_loadu_si256(pp.cast());
                    let lo = _mm256_and_si256(pv, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                    let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    b[$r] = _mm_add_ps(b[$r], _mm_mul_ps(_mm_set1_ps(sw), bias));
                    // Form all four token scales in one multiply. Repeat the
                    // four lanes across quarters before selecting a token.
                    let scales = _mm512_broadcast_f32x4(_mm_mul_ps(_mm_set1_ps(sw), xsc));
                    macro_rules! token {
                        ($j:literal) => {{
                            let d16 = _mm512_dpbusd_epi32(zero, w64, x64[$j]);
                            $acc[$j] = _mm512_fmadd_ps(
                                _mm512_cvtepi32_ps(d16),
                                _mm512_permute_ps::<{ $j * 0x55 }>(scales),
                                $acc[$j],
                            );
                        }};
                    }
                    token!(0);
                    token!(1);
                    token!(2);
                    token!(3);
                }};
            }
            row!(0, a0);
            row!(1, a1);
            row!(2, a2);
            row!(3, a3);
        }
        macro_rules! finish {
            ($r:literal, $acc:ident) => {{
                // Fold lanes at distances 8, 4, 2 and 1 in the same order
                // as reduce_add_ps, placing one token in each 128-bit lane.
                let xy = _mm512_add_ps(
                    _mm512_shuffle_f32x4::<0x44>($acc[0], $acc[1]),
                    _mm512_shuffle_f32x4::<0xee>($acc[0], $acc[1]),
                );
                let zw = _mm512_add_ps(
                    _mm512_shuffle_f32x4::<0x44>($acc[2], $acc[3]),
                    _mm512_shuffle_f32x4::<0xee>($acc[2], $acc[3]),
                );
                let v = _mm512_add_ps(
                    _mm512_shuffle_f32x4::<0x88>(xy, zw),
                    _mm512_shuffle_f32x4::<0xdd>(xy, zw),
                );
                let v = _mm512_add_ps(v, _mm512_permute_ps::<0x4e>(v));
                let v = _mm512_add_ps(v, _mm512_permute_ps::<0xb1>(v));
                let sums = _mm512_castps512_ps128(_mm512_maskz_compress_ps(0x1111, v));
                _mm_storeu_ps(out[$r].as_mut_ptr(), _mm_add_ps(sums, b[$r]));
            }};
        }
        finish!(0, a0);
        finish!(1, a1);
        finish!(2, a2);
        finish!(3, a3);
    }
}

/// 1-row AVX-512 VNNI integer `Q4_G64` × `q8_eo` dot product (`vpdpbusd`).
///
/// # Safety
/// Caller must guarantee AVX-512 VNNI support, `r < m.out_dim`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// `m.packed.len() >= m.out_dim * (m.in_dim / 2)`, `m.scales.len() >= m.out_dim * (m.in_dim / Q4_GROUP_SIZE)`,
/// and `q8_*` slice lengths matching `m.in_dim / Q4_GROUP_SIZE` groups of 64.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q4_g64_vnni(
    m: Q4MatrixView<'_>,
    r: usize,
    q8_eo: &[i8],
    q8_scales: &[f32],
    q8_bias: &[f32],
) -> f32 {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r < m.out_dim);
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(q8_eo.len() >= m.in_dim);
    debug_assert!(q8_scales.len() >= gpr && q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let mut acc = _mm512_setzero_ps();
        let mut bias_acc = 0.0f32;
        let (p, p_stride, s, s_stride) = q4_row_ptrs(m, r);
        let x = q8_eo.as_ptr();
        for g in 0..gpr {
            let p256 = _mm256_loadu_si256(p.add(g * p_stride) as *const __m256i);
            let lo = _mm256_and_si256(p256, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(p256, 4), mask0f);
            let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            let x64 = _mm512_loadu_si512(x.add(g * 64) as *const __m512i);
            let dot16 = _mm512_dpbusd_epi32(zero, w64, x64);
            let sw = *s.add(g * s_stride);
            let xs = *q8_scales.get_unchecked(g);
            let xb = *q8_bias.get_unchecked(g);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot16), _mm512_set1_ps(sw * xs), acc);
            bias_acc += sw * xb;
        }
        _mm512_reduce_add_ps(acc) + bias_acc
    }
}

/// Processes 4 output rows simultaneously in AVX-512 VNNI so `x64` is loaded once per 4 rows.
///
/// # Safety
/// Caller must guarantee AVX-512 VNNI support, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// `r0 + 3 < m.out_dim`, `m.packed.len() >= m.out_dim * (m.in_dim / 2)`,
/// `m.scales.len() >= m.out_dim * (m.in_dim / Q4_GROUP_SIZE)`, and `x` prepared with `q8_eo`
/// buffers for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q4_g64_vnni_4rows(
    m: Q4MatrixView<'_>,
    r0: usize,
    x: Q8InputView<'_>,
    out4: &mut [f32; 4],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r0 + 3 < m.out_dim);
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(x.q8_eo.len() >= m.in_dim);
    debug_assert!(x.q8_scales.len() >= gpr && x.q8_bias.len() >= gpr);
    // SAFETY: Caller guarantees AVX-512 VNNI support, `r0 + 3 < m.out_dim`, and `x` prepared for `m.in_dim`.
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let xp = x.q8_eo.as_ptr();

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut bias = _mm_setzero_ps();

        // Keep group boundaries intact. Each lane carries the scale and
        // zero-point correction for one row, with no cross-row reduction.
        macro_rules! group {
            ($g:expr, $weights:expr, $scales:expr) => {{
                let x64 = _mm512_loadu_si512(xp.add($g * Q4_GROUP_SIZE).cast());
                let sw = $scales;
                let factors = _mm_mul_ps(sw, _mm_set1_ps(*x.q8_scales.get_unchecked($g)));
                let correction = _mm_mul_ps(sw, _mm_set1_ps(*x.q8_bias.get_unchecked($g)));
                bias = _mm_add_ps(bias, correction);
                let weights = $weights;
                macro_rules! row {
                    ($r:literal, $acc:ident) => {{
                        let pv = _mm256_loadu_si256(weights[$r].cast());
                        let lo = _mm256_and_si256(pv, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                        let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                        let dots = _mm512_dpbusd_epi32(zero, w64, x64);
                        // Repeat the selected two-bit lane index four times.
                        let factor = _mm_shuffle_ps::<{ $r * 0x55 }>(factors, factors);
                        $acc = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(dots),
                            _mm512_broadcastss_ps(factor),
                            $acc,
                        );
                    }};
                }
                row!(0, a0);
                row!(1, a1);
                row!(2, a2);
                row!(3, a3);
            }};
        }

        if m.tiled_4row && (r0 & 3) == 0 && r0 + 3 < (m.out_dim & !3) {
            let tile = r0 >> 2;
            let tp = m.packed.as_ptr().add(tile * (4 * ppr));
            let ts = m.scales.as_ptr().add(tile * (4 * gpr));
            for g in 0..gpr {
                let tpg = tp.add(g * 128);
                group!(
                    g,
                    [tpg, tpg.add(32), tpg.add(64), tpg.add(96)],
                    _mm_loadu_ps(ts.add(g * 4))
                );
            }
        } else {
            let (p0, ps0, s0, ss0) = q4_row_ptrs(m, r0);
            let (p1, ps1, s1, ss1) = q4_row_ptrs(m, r0 + 1);
            let (p2, ps2, s2, ss2) = q4_row_ptrs(m, r0 + 2);
            let (p3, ps3, s3, ss3) = q4_row_ptrs(m, r0 + 3);
            for g in 0..gpr {
                group!(
                    g,
                    [
                        p0.add(g * ps0),
                        p1.add(g * ps1),
                        p2.add(g * ps2),
                        p3.add(g * ps3)
                    ],
                    _mm_setr_ps(
                        *s0.add(g * ss0),
                        *s1.add(g * ss1),
                        *s2.add(g * ss2),
                        *s3.add(g * ss3)
                    )
                );
            }
        }
        let sums = _mm_setr_ps(
            _mm512_reduce_add_ps(a0),
            _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2),
            _mm512_reduce_add_ps(a3),
        );
        _mm_storeu_ps(out4.as_mut_ptr(), _mm_add_ps(sums, bias));
    }
}

/// Processes 16 output rows simultaneously in AVX-512 VNNI (`vpdpbusd`).
///
/// # Safety
/// Caller must guarantee AVX-512 VNNI support, `m.tiled_16row`, `(r0 & 15) == 0`,
/// `r0 + 15 < (m.out_dim & !15)`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`,
/// valid `m.packed`/`m.scales` lengths, and `x` prepared with `q8_eo` buffers for `m.in_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q4_16rows_avx512_vnni(
    m: Q4MatrixView<'_>,
    r0: usize,
    x: Q8InputView<'_>,
    out16: &mut [f32; 16],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.tiled_16row && (r0 & 15) == 0 && r0 + 15 < (m.out_dim & !15));
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(x.q8_eo.len() >= m.in_dim);
    debug_assert!(x.q8_scales.len() >= gpr && x.q8_bias.len() >= gpr);
    unsafe {
        use std::arch::x86_64::*;
        let mask0f = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let xp = x.q8_eo.as_ptr();
        let tile = r0 >> 4;
        let tp = m.packed.as_ptr().add(tile * (16 * ppr));
        let ts = m.scales.as_ptr().add(tile * (16 * gpr));

        let mut acc = [_mm512_setzero_ps(); 16];
        let mut bias = [0.0f32; 16];

        for g in 0..gpr {
            let tpg = tp.add(g * 512);
            if g + 1 < gpr {
                let next = tpg.add(512);
                _mm_prefetch(next as *const i8, _MM_HINT_NTA);
                _mm_prefetch(next.add(256) as *const i8, _MM_HINT_NTA);
            }
            let tsg = ts.add(g * 16);
            let x64 = _mm512_loadu_si512(xp.add(g * 64) as *const __m512i);
            let xs = *x.q8_scales.get_unchecked(g);
            let xb = *x.q8_bias.get_unchecked(g);

            for k in 0..16 {
                let pv = _mm256_loadu_si256(tpg.add(k * 32) as *const __m256i);
                let lo = _mm256_and_si256(pv, mask0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(pv, 4), mask0f);
                let w64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                let d16 = _mm512_dpbusd_epi32(zero, w64, x64);
                let sw = *tsg.add(k);
                acc[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), _mm512_set1_ps(sw * xs), acc[k]);
                bias[k] += sw * xb;
            }
        }

        for k in 0..16 {
            out16[k] = _mm512_reduce_add_ps(acc[k]) + bias[k];
        }
    }
}

/// # Safety
/// Caller must guarantee AVX-512F support and slice lengths matching `scales.len()` groups of 64 elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_q4_g64_avx512(packed: &[u8], scales: &[f32], even: &[f32], odd: &[f32]) -> f32 {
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

/// # Safety
/// Caller must guarantee ARM64 NEON + dotprod support and valid buffers for `m.in_dim`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_g64_aarch64_dotprod(
    m: Q4MatrixView<'_>,
    r: usize,
    q8_eo: &[i8],
    q8_scales: &[f32],
) -> f32 {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.in_dim.is_multiple_of(Q4_GROUP_SIZE));
    debug_assert!(r < m.out_dim);
    debug_assert!(m.packed.len() >= m.out_dim * ppr && m.scales.len() >= m.out_dim * gpr);
    debug_assert!(q8_eo.len() >= m.in_dim && q8_scales.len() >= gpr);
    unsafe {
        use std::arch::aarch64::{
            vaddvq_s32, vandq_u8, vdotq_s32, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8,
            vld1q_u8, vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let (p, p_stride, s, s_stride) = q4_row_ptrs(m, r);
        let mut total = 0.0f32;
        for g in 0..gpr {
            let sx = *q8_scales.get_unchecked(g);
            if sx == 0.0 {
                continue;
            }
            let sw = *s.add(g * s_stride);
            let pg = p.add(g * p_stride);
            let q_base = g * Q4_GROUP_SIZE;
            let p0 = vld1q_u8(pg);
            let p1 = vld1q_u8(pg.add(16));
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

/// Computes 4 contiguous output rows for 1 token on ARM64 using NEON `sdot`.
///
/// # Safety
/// Caller must guarantee ARM64 NEON + dotprod support, `m.tiled_4row`, `(r0 & 3) == 0`,
/// `r0 + 3 < (m.out_dim & !3)`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`, valid `m.packed`/`m.scales`,
/// and `x.q8_eo.len() >= m.in_dim` and `x.q8_scales.len() >= m.in_dim / Q4_GROUP_SIZE`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_g64_aarch64_dotprod_4rows_tiled(
    m: Q4MatrixView<'_>,
    r0: usize,
    x: Q8InputView<'_>,
    out: &mut [f32; 4],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.tiled_4row && (r0 & 3) == 0 && r0 + 3 < (m.out_dim & !3));
    unsafe {
        use std::arch::aarch64::{
            vaddvq_f32, vandq_u8, vcvtq_f32_s32, vdotq_s32, vdupq_n_f32, vdupq_n_s8, vdupq_n_s32,
            vdupq_n_u8, vfmaq_f32, vld1q_s8, vld1q_u8, vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let tile = r0 >> 2;
        let tp = m.packed.as_ptr().add(tile * (4 * ppr));
        let ts = m.scales.as_ptr().add(tile * (4 * gpr));
        let xp = x.q8_eo.as_ptr();

        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);

        for g in 0..gpr {
            let sx = *x.q8_scales.get_unchecked(g);
            if sx == 0.0 {
                continue;
            }
            let tpg = tp.add(g * 128);
            let tsg = ts.add(g * 4);
            let xgp = xp.add(g * Q4_GROUP_SIZE);
            let x0 = vld1q_s8(xgp);
            let x1 = vld1q_s8(xgp.add(16));
            let x2 = vld1q_s8(xgp.add(32));
            let x3 = vld1q_s8(xgp.add(48));

            macro_rules! step_row {
                ($pp:expr, $sw:expr, $acc:expr) => {{
                    let p0 = vld1q_u8($pp);
                    let p1 = vld1q_u8($pp.add(16));
                    let e0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), bias);
                    let e1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), bias);
                    let o0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0)), bias);
                    let o1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1)), bias);
                    let mut d = vdupq_n_s32(0);
                    d = vdotq_s32(d, e0, x0);
                    d = vdotq_s32(d, e1, x1);
                    d = vdotq_s32(d, o0, x2);
                    d = vdotq_s32(d, o1, x3);
                    $acc = vfmaq_f32($acc, vcvtq_f32_s32(d), vdupq_n_f32($sw * sx));
                }};
            }
            step_row!(tpg, *tsg, a0);
            step_row!(tpg.add(32), *tsg.add(1), a1);
            step_row!(tpg.add(64), *tsg.add(2), a2);
            step_row!(tpg.add(96), *tsg.add(3), a3);
        }
        out[0] = vaddvq_f32(a0);
        out[1] = vaddvq_f32(a1);
        out[2] = vaddvq_f32(a2);
        out[3] = vaddvq_f32(a3);
    }
}

/// Computes 4 contiguous output rows x 4 tokens on ARM64 using NEON `sdot`.
///
/// # Safety
/// Caller must guarantee ARM64 NEON + dotprod support, `m.tiled_4row`, `(r0 & 3) == 0`,
/// `r0 + 3 < (m.out_dim & !3)`, `m.in_dim.is_multiple_of(Q4_GROUP_SIZE)`, valid `m.packed`/`m.scales`,
/// and all 4 inputs prepared with `q8_eo` and `q8_scales` for `m.in_dim`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_g64_aarch64_dotprod_4x4_tiled(
    m: Q4MatrixView<'_>,
    r0: usize,
    xs: [Q8InputView<'_>; 4],
    out: &mut [[f32; 4]; 4],
) {
    let ppr = m.in_dim / 2;
    let gpr = m.in_dim / Q4_GROUP_SIZE;
    debug_assert!(m.tiled_4row && (r0 & 3) == 0 && r0 + 3 < (m.out_dim & !3));
    unsafe {
        use std::arch::aarch64::{
            vaddvq_f32, vandq_u8, vcvtq_f32_s32, vdotq_s32, vdupq_n_f32, vdupq_n_s8, vdupq_n_s32,
            vdupq_n_u8, vfmaq_f32, vld1q_s8, vld1q_u8, vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
        };
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let tile = r0 >> 2;
        let tp = m.packed.as_ptr().add(tile * (4 * ppr));
        let ts = m.scales.as_ptr().add(tile * (4 * gpr));
        let xp0 = xs[0].q8_eo.as_ptr();
        let xp1 = xs[1].q8_eo.as_ptr();
        let xp2 = xs[2].q8_eo.as_ptr();
        let xp3 = xs[3].q8_eo.as_ptr();

        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a02 = vdupq_n_f32(0.0);
        let mut a03 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a12 = vdupq_n_f32(0.0);
        let mut a13 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a22 = vdupq_n_f32(0.0);
        let mut a23 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut a32 = vdupq_n_f32(0.0);
        let mut a33 = vdupq_n_f32(0.0);

        for g in 0..gpr {
            let tpg = tp.add(g * 128);
            let tsg = ts.add(g * 4);
            let sx0 = *xs[0].q8_scales.get_unchecked(g);
            let sx1 = *xs[1].q8_scales.get_unchecked(g);
            let sx2 = *xs[2].q8_scales.get_unchecked(g);
            let sx3 = *xs[3].q8_scales.get_unchecked(g);
            let g_off = g * Q4_GROUP_SIZE;
            let xg0 = xp0.add(g_off);
            let xg1 = xp1.add(g_off);
            let xg2 = xp2.add(g_off);
            let xg3 = xp3.add(g_off);

            macro_rules! step_row {
                ($pp:expr, $sw:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr) => {{
                    let p0 = vld1q_u8($pp);
                    let p1 = vld1q_u8($pp.add(16));
                    let e0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), bias);
                    let e1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), bias);
                    let o0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p0)), bias);
                    let o1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p1)), bias);
                    let sw = $sw;

                    macro_rules! dot_tok {
                        ($xg:expr, $sx:expr, $acc:expr) => {{
                            if $sx != 0.0 {
                                let mut d = vdupq_n_s32(0);
                                d = vdotq_s32(d, e0, vld1q_s8($xg));
                                d = vdotq_s32(d, e1, vld1q_s8($xg.add(16)));
                                d = vdotq_s32(d, o0, vld1q_s8($xg.add(32)));
                                d = vdotq_s32(d, o1, vld1q_s8($xg.add(48)));
                                $acc = vfmaq_f32($acc, vcvtq_f32_s32(d), vdupq_n_f32(sw * $sx));
                            }
                        }};
                    }
                    dot_tok!(xg0, sx0, $r0);
                    dot_tok!(xg1, sx1, $r1);
                    dot_tok!(xg2, sx2, $r2);
                    dot_tok!(xg3, sx3, $r3);
                }};
            }
            step_row!(tpg, *tsg, a00, a01, a02, a03);
            step_row!(tpg.add(32), *tsg.add(1), a10, a11, a12, a13);
            step_row!(tpg.add(64), *tsg.add(2), a20, a21, a22, a23);
            step_row!(tpg.add(96), *tsg.add(3), a30, a31, a32, a33);
        }

        out[0] = [
            vaddvq_f32(a00),
            vaddvq_f32(a01),
            vaddvq_f32(a02),
            vaddvq_f32(a03),
        ];
        out[1] = [
            vaddvq_f32(a10),
            vaddvq_f32(a11),
            vaddvq_f32(a12),
            vaddvq_f32(a13),
        ];
        out[2] = [
            vaddvq_f32(a20),
            vaddvq_f32(a21),
            vaddvq_f32(a22),
            vaddvq_f32(a23),
        ];
        out[3] = [
            vaddvq_f32(a30),
            vaddvq_f32(a31),
            vaddvq_f32(a32),
            vaddvq_f32(a33),
        ];
    }
}

/// # Safety
/// Caller must guarantee ARM64 NEON support and valid slice lengths.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_g64_aarch64_neon(
    packed: &[u8],
    scales: &[f32],
    even: &[f32],
    odd: &[f32],
) -> f32 {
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
