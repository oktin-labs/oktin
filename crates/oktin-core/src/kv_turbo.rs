//! `Fast-TurboQuant` online KV rotation (`Rademacher ±1` sign-flip + Fast Walsh-Hadamard
//! Transform) layered over `k8v4`-style quantized KV storage with zero multipliers.

pub use oktin_quant::{fwht_in_place, rademacher_sign};

/// Rotates `head` in-place into caller-provided `out` (resized to `head.len().next_power_of_two()`).
pub fn turbo_rotate_into(head: &[f32], seed: u64, out: &mut [f32]) {
    let padded_len = head.len().next_power_of_two();
    let buf = &mut out[..padded_len];
    buf.fill(0.0);
    for (i, &v) in head.iter().enumerate() {
        buf[i] = v * rademacher_sign(seed, i);
    }
    fwht_in_place(buf);
}

/// Rotates a head vector of any `head_dim` (pads internally to next power of two when needed).
pub fn turbo_rotate(head: &[f32], seed: u64) -> Vec<f32> {
    if head.is_empty() {
        return Vec::new();
    }
    let mut buf = vec![0.0f32; head.len().next_power_of_two()];
    turbo_rotate_into(head, seed, &mut buf);
    buf
}

/// Inverse rotation into caller-provided `scratch` (length >= `head_dim.next_power_of_two()`),
/// writing recovered `head_dim` floats into `out`.
pub fn turbo_unrotate_into(
    rotated: &[f32],
    head_dim: usize,
    seed: u64,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    let padded_len = head_dim.next_power_of_two();
    let buf = &mut scratch[..padded_len];
    buf.fill(0.0);
    let copy_n = rotated.len().min(padded_len);
    buf[..copy_n].copy_from_slice(&rotated[..copy_n]);
    fwht_in_place(buf);
    for (i, dst) in out[..head_dim].iter_mut().enumerate() {
        *dst = buf[i] * rademacher_sign(seed, i);
    }
}

/// Inverse rotation recovering the original `head_dim` vector (exact orthogonal inverse).
pub fn turbo_unrotate(rotated: &[f32], head_dim: usize, seed: u64) -> Vec<f32> {
    if head_dim == 0 || rotated.is_empty() {
        return Vec::new();
    }
    let mut scratch = vec![0.0f32; head_dim.next_power_of_two()];
    let mut out = vec![0.0f32; head_dim];
    turbo_unrotate_into(rotated, head_dim, seed, &mut scratch, &mut out);
    out
}

/// Quantizes a rotated head vector into caller-provided `out_q`, returning `scale`.
pub fn quantize_rotated_i8_into(rotated: &[f32], out_q: &mut Vec<i8>) -> f32 {
    let max_abs = rotated
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs < 1e-30 {
        1.0
    } else {
        max_abs / 127.0
    };
    let inv = 1.0 / scale;
    for &v in rotated {
        let q = if v.is_finite() {
            (v * inv).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
        out_q.push(q);
    }
    scale
}

/// Quantizes a rotated head vector to symmetric `i8` (`k8` tier) and returns `(q, scale)`.
pub fn quantize_rotated_i8(rotated: &[f32]) -> (Vec<i8>, f32) {
    let mut q = Vec::with_capacity(rotated.len());
    let scale = quantize_rotated_i8_into(rotated, &mut q);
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
