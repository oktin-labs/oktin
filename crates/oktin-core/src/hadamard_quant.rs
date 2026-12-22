//! `QuaRot`-style zero-calibration randomized Hadamard rotation for weight & activation
//! outlier smoothing, plus optional 2-bit `E8P` lattice placeholder guard.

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
}
