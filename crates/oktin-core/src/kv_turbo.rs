//! `Fast-TurboQuant` online KV rotation (`Rademacher ±1` sign-flip + Fast Walsh-Hadamard
//! Transform) layered over `k8v4`-style quantized KV storage with zero multipliers.

/// Deterministic SplitMix64 PRNG for regenerating Rademacher `±1` signs from a `u64` seed.
#[inline]
pub fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut x =
        seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    if (x & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform (`O(N log N)` add/sub only).
/// `buf.len()` must be a power of two.
pub fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        for chunk in buf.chunks_exact_mut(h * 2) {
            let (left, right) = chunk.split_at_mut(h);
            for i in 0..h {
                let a = left[i];
                let b = right[i];
                left[i] = a + b;
                right[i] = a - b;
            }
        }
        h *= 2;
    }
    let norm = 1.0 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= norm;
    }
}

/// Rotates a head vector of any `head_dim` (pads internally to next power of two when needed).
pub fn turbo_rotate(head: &[f32], seed: u64) -> Vec<f32> {
    if head.is_empty() {
        return Vec::new();
    }
    let padded_len = head.len().next_power_of_two();
    let mut buf = vec![0.0f32; padded_len];
    for (i, &v) in head.iter().enumerate() {
        buf[i] = v * rademacher_sign(seed, i);
    }
    fwht_in_place(&mut buf);
    buf
}

/// Inverse rotation recovering the original `head_dim` vector (exact orthogonal inverse).
pub fn turbo_unrotate(rotated: &[f32], head_dim: usize, seed: u64) -> Vec<f32> {
    if head_dim == 0 || rotated.is_empty() {
        return Vec::new();
    }
    let padded_len = head_dim.next_power_of_two();
    let mut buf = vec![0.0f32; padded_len];
    let copy_n = rotated.len().min(padded_len);
    buf[..copy_n].copy_from_slice(&rotated[..copy_n]);
    fwht_in_place(&mut buf);
    buf.truncate(head_dim);
    for (i, v) in buf.iter_mut().enumerate() {
        *v *= rademacher_sign(seed, i);
    }
    buf
}

/// Quantizes a rotated head vector to symmetric `i8` (`k8` tier) and returns `(q, scale)`.
pub fn quantize_rotated_i8(rotated: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = rotated
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let q = rotated
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v / scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            }
        })
        .collect();
    (q, scale)
}

/// Dequantizes symmetric `i8` back to `f32` before inverse FWHT.
pub fn dequantize_rotated_i8(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&v| (v as f32) * scale).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u1_fast_turboquant_parity_across_head_dims() {
        for head_dim in [64usize, 80, 96, 128, 256] {
            let input: Vec<f32> = (0..head_dim)
                .map(|i| ((i as f32 * 0.37).sin()) * if i == 3 { 8.5 } else { 0.8 })
                .collect();
            let seed = 0x517c_c1b7_2722_0a95u64 ^ (head_dim as u64);
            let rotated = turbo_rotate(&input, seed);
            assert!(rotated.len().is_power_of_two());

            let recovered_exact = turbo_unrotate(&rotated, head_dim, seed);
            let max_exact_err = input
                .iter()
                .zip(recovered_exact.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_exact_err < 1e-4,
                "exact roundtrip failed for head_dim={head_dim}: {max_exact_err}"
            );

            let (q, sc) = quantize_rotated_i8(&rotated);
            let dq = dequantize_rotated_i8(&q, sc);
            let recovered_q = turbo_unrotate(&dq, head_dim, seed);
            let mse = input
                .iter()
                .zip(recovered_q.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / head_dim as f32;
            assert!(
                mse.sqrt() < 0.05,
                "quantized roundtrip RMSE too high for head_dim={head_dim}: {}",
                mse.sqrt()
            );
        }
    }
}
