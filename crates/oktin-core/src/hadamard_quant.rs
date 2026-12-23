//! `QuaRot`-style zero-calibration randomized Hadamard rotation for weight & activation
//! outlier smoothing, plus optional 2-bit `E8P` (`QuIP#`) lattice quantization (`--features quant-e8p`).

use crate::kv_turbo::{fwht_in_place, rademacher_sign};

/// Builds the explicit `n x n` orthogonal randomized Hadamard matrix `H` (`H * H^T = I`).
pub fn build_orthogonal_hadamard_matrix(n: usize, seed: u64) -> Vec<f32> {
    assert!(n.is_power_of_two() && n > 0);
    let mut h = vec![0.0f32; n * n];
    for col in 0..n {
        let mut basis = vec![0.0f32; n];
        basis[col] = rademacher_sign(seed, col);
        fwht_in_place(&mut basis);
        for row in 0..n {
            h[row * n + col] = basis[row];
        }
    }
    h
}

/// Applies block-Hadamard rotation (`block_size` power-of-two, typically 64) to a flat weight row.
/// If `row.len()` is not a multiple of `block_size`, the tail block is kept padded to `block_size`
/// so orthogonality and L2 norm are preserved without truncating rotated energy.
pub fn rotate_weight_row_quarot(row: &[f32], block_size: usize, seed: u64) -> Vec<f32> {
    assert!(block_size.is_power_of_two() && block_size > 0);
    let padded_len = row.len().div_ceil(block_size) * block_size;
    let mut out = Vec::with_capacity(padded_len);
    for (blk_idx, chunk) in row.chunks(block_size).enumerate() {
        let mut buf = vec![0.0f32; block_size];
        for (i, &v) in chunk.iter().enumerate() {
            buf[i] = v * rademacher_sign(seed ^ (blk_idx as u64), i);
        }
        fwht_in_place(&mut buf);
        out.extend_from_slice(&buf);
    }
    out
}

/// Conway-Sloane nearest-point decoder for the 8D `D8` lattice (`sum(z) % 2 == 0`).
#[cfg(feature = "quant-e8p")]
pub fn nearest_d8(v: &[f32; 8]) -> [f32; 8] {
    let mut z = [0.0f32; 8];
    let mut sum: i32 = 0;
    let mut worst_idx = 0usize;
    let mut worst_err = -1.0f32;
    for i in 0..8 {
        let r = v[i].round();
        z[i] = r;
        sum += r as i32;
        let err = (v[i] - r).abs();
        if err > worst_err {
            worst_err = err;
            worst_idx = i;
        }
    }
    if sum.rem_euclid(2) != 0 {
        if v[worst_idx] >= z[worst_idx] {
            z[worst_idx] += 1.0;
        } else {
            z[worst_idx] -= 1.0;
        }
    }
    z
}

/// Conway-Sloane nearest-point decoder for the 8D `E8 = D8 U (D8 + 0.5)` lattice.
#[cfg(feature = "quant-e8p")]
pub fn nearest_e8(v: &[f32; 8]) -> [f32; 8] {
    let d8_0 = nearest_d8(v);
    let shifted: [f32; 8] = std::array::from_fn(|i| v[i] - 0.5);
    let mut d8_1 = nearest_d8(&shifted);
    for slot in &mut d8_1 {
        *slot += 0.5;
    }
    let dist0: f32 = (0..8).map(|i| (v[i] - d8_0[i]).powi(2)).sum();
    let dist1: f32 = (0..8).map(|i| (v[i] - d8_1[i]).powi(2)).sum();
    if dist0 <= dist1 {
        d8_0
    } else {
        d8_1
    }
}

/// Compact 2-bit/weight `E8P` lattice block (8 weights packed into 2 bytes + block scale & coset).
#[cfg(feature = "quant-e8p")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct E8pBlock {
    pub scale: f32,
    pub half_shifted: bool,
    pub packed: [u8; 2],
}

#[cfg(feature = "quant-e8p")]
const E8P_HALF_LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];
#[cfg(feature = "quant-e8p")]
const E8P_INT_LEVELS: [f32; 4] = [-1.0, 0.0, 1.0, 2.0];

/// Quantizes an 8D vector using Hadamard pre-rotation + `E8` coset selection into 2 bits/weight.
#[cfg(feature = "quant-e8p")]
pub fn quantize_e8p_block(v: &[f32; 8], seed: u64) -> E8pBlock {
    let mut rot = *v;
    for (i, slot) in rot.iter_mut().enumerate() {
        *slot *= rademacher_sign(seed, i);
    }
    fwht_in_place(&mut rot);

    let rms = (rot.iter().map(|&x| x * x).sum::<f32>() / 8.0).sqrt();
    let scale = (rms * 1.12).max(1e-8);
    let scaled: [f32; 8] = std::array::from_fn(|i| rot[i] / scale);

    // Search both E8 cosets (D8 integer & D8+0.5 half-integer) clamped to 2-bit codebooks.
    let eval_coset = |levels: &[f32; 4]| -> ([u8; 4], f32) {
        let mut idx = [0u8; 8];
        let mut rec = [0.0f32; 8];
        for i in 0..8 {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (li, &lv) in levels.iter().enumerate() {
                let d = (scaled[i] - lv).abs();
                if d < best_d {
                    best_d = d;
                    best = li;
                }
            }
            idx[i] = best as u8;
            rec[i] = levels[best];
        }
        // Enforce D8 parity constraint by flipping the single coordinate with smallest penalty.
        let parity: i32 = if levels[0] == -1.0 {
            rec.iter().map(|&x| x as i32).sum::<i32>()
        } else {
            rec.iter().map(|&x| (x - 0.5) as i32).sum::<i32>()
        };
        if parity.rem_euclid(2) != 0 {
            let mut best_i = 0usize;
            let mut best_alt = idx[0];
            let mut best_pen = f32::INFINITY;
            for i in 0..8 {
                for alt in 0..4u8 {
                    if alt == idx[i] {
                        continue;
                    }
                    let alt_val = levels[alt as usize];
                    if ((rec[i] - alt_val).abs().round() as i32).rem_euclid(2) == 1 {
                        let pen = (scaled[i] - alt_val).powi(2) - (scaled[i] - rec[i]).powi(2);
                        if pen < best_pen {
                            best_pen = pen;
                            best_i = i;
                            best_alt = alt;
                        }
                    }
                }
            }
            idx[best_i] = best_alt;
            rec[best_i] = levels[best_alt as usize];
        }
        let err: f32 = (0..8).map(|i| (scaled[i] - rec[i]).powi(2)).sum();
        (
            [
                idx[0] | (idx[1] << 2),
                idx[2] | (idx[3] << 2),
                idx[4] | (idx[5] << 2),
                idx[6] | (idx[7] << 2),
            ],
            err,
        )
    };

    let (int_codes, int_err) = eval_coset(&E8P_INT_LEVELS);
    let (half_codes, half_err) = eval_coset(&E8P_HALF_LEVELS);
    let (codes, half_shifted) = if half_err <= int_err {
        (half_codes, true)
    } else {
        (int_codes, false)
    };
    let packed = [
        (codes[0] & 0x0F) | ((codes[1] & 0x0F) << 4),
        (codes[2] & 0x0F) | ((codes[3] & 0x0F) << 4),
    ];
    E8pBlock {
        scale,
        half_shifted,
        packed,
    }
}

/// Dequantizes an `E8pBlock` back to the original 8D vector via inverse Hadamard rotation.
#[cfg(feature = "quant-e8p")]
pub fn dequantize_e8p_block(block: &E8pBlock, seed: u64) -> [f32; 8] {
    let levels = if block.half_shifted {
        &E8P_HALF_LEVELS
    } else {
        &E8P_INT_LEVELS
    };
    let mut buf = [0.0f32; 8];
    for i in 0..8 {
        let byte = block.packed[i / 4];
        let code = (byte >> ((i % 4) * 2)) & 0x03;
        buf[i] = levels[code as usize] * block.scale;
    }
    fwht_in_place(&mut buf);
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot *= rademacher_sign(seed, i);
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quarot_hadamard_orthogonality_and_row_rotation() {
        for n in [16usize, 64] {
            let h = build_orthogonal_hadamard_matrix(n, 0x1234_5678_9abc_def0);
            for i in 0..n {
                for j in 0..n {
                    let mut dot = 0.0f32;
                    for k in 0..n {
                        dot += h[i * n + k] * h[j * n + k];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-4,
                        "H*H^T[{i},{j}]={dot}, expected={expected}"
                    );
                }
            }
        }

        let row: Vec<f32> = (0..128)
            .map(|i| if i == 7 { 12.0 } else { (i as f32) * 0.01 })
            .collect();
        let rot = rotate_weight_row_quarot(&row, 64, 42);
        let peak_before = row.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let peak_after = rot.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak_after < peak_before * 0.4);

        // Unaligned tail must preserve L2 norm (no energy truncation).
        let unaligned: Vec<f32> = (0..75).map(|i| (i as f32 * 0.13).sin()).collect();
        let rot_u = rotate_weight_row_quarot(&unaligned, 64, 99);
        assert_eq!(rot_u.len(), 128);
        let norm_in: f64 = unaligned.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm_out: f64 = rot_u.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((norm_in - norm_out).abs() < 1e-3);
    }

    #[cfg(feature = "quant-e8p")]
    #[test]
    fn test_e8p_lattice_beats_naive_2bit_rtn() {
        // Test both Gaussian-like smooth vector and outlier-heavy vector.
        let cases: [[f32; 8]; 2] = [
            [0.32, -0.78, 0.54, -0.19, 0.91, -0.44, 0.12, -0.63],
            [0.10, -0.15, 0.08, 4.50, -0.12, 0.09, -0.11, 0.07],
        ];
        let seed = 0xE8E8_1234_5678_9ABCu64;

        // Verify Conway-Sloane nearest_e8 idempotency
        for case in &cases {
            let p1 = nearest_e8(case);
            let p2 = nearest_e8(&p1);
            for i in 0..8 {
                assert!((p1[i] - p2[i]).abs() < 1e-5);
            }
        }

        let mut e8_mse_sum = 0.0f32;
        let mut rtn_mse_sum = 0.0f32;
        for (idx, v) in cases.iter().enumerate() {
            let blk = quantize_e8p_block(v, seed ^ idx as u64);
            let rec = dequantize_e8p_block(&blk, seed ^ idx as u64);
            let e8_mse: f32 = (0..8).map(|i| (v[i] - rec[i]).powi(2)).sum::<f32>() / 8.0;

            // Naive symmetric 2-bit RTN baseline (levels {-1, -1/3, +1/3, +1} * max_abs)
            let max_abs = v.iter().fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-8);
            let rtn_mse: f32 = v
                .iter()
                .map(|&x| {
                    let q = ((x / max_abs + 1.0) * 1.5).round().clamp(0.0, 3.0);
                    let dq = (q / 1.5 - 1.0) * max_abs;
                    (x - dq).powi(2)
                })
                .sum::<f32>()
                / 8.0;

            e8_mse_sum += e8_mse;
            rtn_mse_sum += rtn_mse;
        }
        assert!(
            e8_mse_sum < rtn_mse_sum,
            "E8P MSE ({e8_mse_sum:.5}) should beat naive 2-bit RTN MSE ({rtn_mse_sum:.5})"
        );
    }
}
