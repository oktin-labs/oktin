//! Native non-GGUF symmetric group-wise 4-bit quantization (`Q4_G64`, group size = 64).
//!
//! Packing layout (matches `crates/oktin-cuda/kernels/oktin_kernels.cu`):
//! - 2 signed 4-bit weights `q in [-8, 7]` per byte, stored unsigned `u = q + 8`:
//!   `byte = (u0 & 0x0F) | ((u1 & 0x0F) << 4)`.
//! - 1 `f32` scale per group of 64 weights (`scale = max_abs / 7.0`).
//! - Effective size: `0.5625 bytes/weight` (3.55x smaller than BF16).

pub const Q4_GROUP_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    /// `[out_dim, in_dim / 2]`
    pub packed: Vec<u8>,
    /// `[out_dim, in_dim / 64]`
    pub scales: Vec<f32>,
}

#[inline]
fn bf16_bytes_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

impl Q4Matrix {
    /// Quantizes a row-major BF16 weight matrix `[out_dim, in_dim]` into `Q4_G64`.
    pub fn from_bf16_bytes(raw_bf16: &[u8], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(Q4_GROUP_SIZE) || raw_bf16.len() < out_dim * in_dim * 2 {
            return None;
        }
        let groups_per_row = in_dim / Q4_GROUP_SIZE;
        let packed_per_row = in_dim / 2;
        let mut packed = vec![0u8; out_dim * packed_per_row];
        let mut scales = vec![0.0f32; out_dim * groups_per_row];

        for row in 0..out_dim {
            let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
            let row_packed = &mut packed[row * packed_per_row..(row + 1) * packed_per_row];
            let row_scales = &mut scales[row * groups_per_row..(row + 1) * groups_per_row];

            for g in 0..groups_per_row {
                let base = g * Q4_GROUP_SIZE;
                let mut max_abs = 0.0f32;
                for k in 0..Q4_GROUP_SIZE {
                    let b = (base + k) * 2;
                    let vf = bf16_bytes_to_f32(row_bytes[b], row_bytes[b + 1]);
                    let v = if vf.is_finite() { vf.abs() } else { 0.0 };
                    if v > max_abs {
                        max_abs = v;
                    }
                }
                let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                let inv_scale = 1.0 / scale;
                row_scales[g] = scale;

                for pair in 0..(Q4_GROUP_SIZE / 2) {
                    let b0 = (base + pair * 2) * 2;
                    let b1 = (base + pair * 2 + 1) * 2;
                    let v0_raw = bf16_bytes_to_f32(row_bytes[b0], row_bytes[b0 + 1]);
                    let v1_raw = bf16_bytes_to_f32(row_bytes[b1], row_bytes[b1 + 1]);
                    let v0 = if v0_raw.is_finite() { v0_raw } else { 0.0 };
                    let v1 = if v1_raw.is_finite() { v1_raw } else { 0.0 };
                    let q0 = (v0 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
                    let q1 = (v1 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
                    row_packed[g * 32 + pair] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                }
            }
        }

        Some(Self {
            out_dim,
            in_dim,
            packed,
            scales,
        })
    }

    /// Reconstructs a `Q4Matrix` directly from cached `Q4_G64` packed bytes and BF16 scale bytes.
    pub fn from_raw_bf16_scales(
        packed: &[u8],
        scales_bf16: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Self> {
        if !in_dim.is_multiple_of(Q4_GROUP_SIZE) {
            return None;
        }
        let expected_packed = out_dim.checked_mul(in_dim / 2)?;
        let expected_groups = out_dim.checked_mul(in_dim / Q4_GROUP_SIZE)?;
        if packed.len() != expected_packed || scales_bf16.len() != expected_groups.checked_mul(2)? {
            return None;
        }
        let mut scales = Vec::with_capacity(expected_groups);
        for chunk in scales_bf16.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            scales.push(f32::from_bits((bits as u32) << 16));
        }
        Some(Self {
            out_dim,
            in_dim,
            packed: packed.to_vec(),
            scales,
        })
    }

    /// Encodes `f32` group scales into compact BF16 little-endian bytes for `.oktin` cache storage.
    pub fn scales_to_bf16_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.scales.len() * 2);
        for &s in &self.scales {
            let bits = s.to_bits();
            let rounding = 0x7FFF + ((bits >> 16) & 1);
            let bf = (bits.wrapping_add(rounding) >> 16) as u16;
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    }

    /// Computes `out = self @ x` using scalar/auto-vectorized grouped dot product.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        self.matvec_into(x, &mut out);
        out
    }

    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        let packed_per_row = self.in_dim / 2;
        let groups_per_row = self.in_dim / Q4_GROUP_SIZE;

        for (row, dst) in out.iter_mut().enumerate().take(self.out_dim) {
            let row_packed = &self.packed[row * packed_per_row..(row + 1) * packed_per_row];
            let row_scales = &self.scales[row * groups_per_row..(row + 1) * groups_per_row];
            *dst = dot_q4_g64_row(row_packed, row_scales, x);
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

/// Computes the dot product between one `Q4_G64` row and an `f32` activation vector.
#[inline]
pub fn dot_q4_g64_row(packed_row: &[u8], scales_row: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if packed_row.len() >= scales_row.len() * 32 && x.len() >= scales_row.len() * Q4_GROUP_SIZE
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: NEON + dotprod runtime-verified and all slices bounds-checked above.
                return unsafe { dot_q4_g64_row_dotprod(packed_row, scales_row, x) };
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON is runtime-verified and all slices are bounds-checked above.
                return unsafe { dot_q4_g64_row_neon(packed_row, scales_row, x) };
            }
        }
    }
    let mut total = 0.0f32;
    for (g, &scale) in scales_row.iter().enumerate() {
        let p_base = g * 32;
        let x_base = g * Q4_GROUP_SIZE;
        let mut gsum = 0.0f32;
        for pair in 0..32 {
            let byte = packed_row[p_base + pair];
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            gsum += q0 * x[x_base + pair * 2] + q1 * x[x_base + pair * 2 + 1];
        }
        total += gsum * scale;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_g64_row_dotprod(packed_row: &[u8], scales_row: &[f32], x: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8};

    let mut total = 0.0f32;
    let mut w_i8 = [0i8; Q4_GROUP_SIZE];
    let mut x_i8 = [0i8; Q4_GROUP_SIZE];
    for (g, &scale_w) in scales_row.iter().enumerate() {
        let p_base = g * 32;
        let x_base = g * Q4_GROUP_SIZE;
        let mut max_abs = 0.0f32;
        for i in 0..Q4_GROUP_SIZE {
            let a = unsafe { *x.get_unchecked(x_base + i) }.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        let scale_x = max_abs * (1.0 / 127.0);
        let inv_x = 127.0 / max_abs;
        for pair in 0..32 {
            let byte = unsafe { *packed_row.get_unchecked(p_base + pair) };
            w_i8[pair * 2] = (byte & 0x0F) as i8 - 8;
            w_i8[pair * 2 + 1] = ((byte >> 4) & 0x0F) as i8 - 8;
            x_i8[pair * 2] = (unsafe { *x.get_unchecked(x_base + pair * 2) } * inv_x)
                .round()
                .clamp(-127.0, 127.0) as i8;
            x_i8[pair * 2 + 1] = (unsafe { *x.get_unchecked(x_base + pair * 2 + 1) } * inv_x)
                .round()
                .clamp(-127.0, 127.0) as i8;
        }
        let mut acc = vdupq_n_s32(0);
        for chunk in 0..4 {
            let off = chunk * 16;
            let (wv, xv) = unsafe {
                (
                    vld1q_s8(w_i8.as_ptr().add(off)),
                    vld1q_s8(x_i8.as_ptr().add(off)),
                )
            };
            acc = vdotq_s32(acc, wv, xv);
        }
        total += (vaddvq_s32(acc) as f32) * (scale_w * scale_x);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q4_g64_row_neon(packed_row: &[u8], scales_row: &[f32], x: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut total = 0.0f32;
    let mut w_buf = [0.0f32; 4];
    for (g, &scale) in scales_row.iter().enumerate() {
        let p_base = g * 32;
        let x_base = g * Q4_GROUP_SIZE;
        let mut acc = vdupq_n_f32(0.0);
        for chunk in 0..16 {
            let (b0, b1) = unsafe {
                (
                    *packed_row.get_unchecked(p_base + chunk * 2),
                    *packed_row.get_unchecked(p_base + chunk * 2 + 1),
                )
            };
            w_buf[0] = ((b0 & 0x0F) as i32 - 8) as f32;
            w_buf[1] = (((b0 >> 4) & 0x0F) as i32 - 8) as f32;
            w_buf[2] = ((b1 & 0x0F) as i32 - 8) as f32;
            w_buf[3] = (((b1 >> 4) & 0x0F) as i32 - 8) as f32;
            let (wv, xv) = unsafe {
                (
                    vld1q_f32(w_buf.as_ptr()),
                    vld1q_f32(x.as_ptr().add(x_base + chunk * 4)),
                )
            };
            acc = vfmaq_f32(acc, wv, xv);
        }
        total += vaddvq_f32(acc) * scale;
    }
    total
}

/// BitNet-style 1.58-bit ternary (`I2_S`) matrix: 4 weights per byte (`0.25 bytes/weight`,
/// 8x smaller than BF16) with multiply-free add/sub inner loop.
///
/// 2-bit encoding per weight: `0b00 = 0`, `0b01 = +1`, `0b10 = -1`.
#[derive(Debug, Clone)]
pub struct I2SMatrix {
    pub out_dim: usize,
    pub in_dim: usize,
    /// `[out_dim, in_dim / 4]`
    pub packed: Vec<u8>,
    /// One `f32` absmean scale per row (`scale = mean(|W_row|)`).
    pub row_scales: Vec<f32>,
}

impl I2SMatrix {
    /// Quantizes row-major `f32` weights `[out_dim, in_dim]` into ternary `{-1, 0, +1}` (`I2_S`).
    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(4) || weights.len() < out_dim * in_dim {
            return None;
        }
        let packed_per_row = in_dim / 4;
        let mut packed = vec![0u8; out_dim * packed_per_row];
        let mut row_scales = vec![0.0f32; out_dim];

        for row in 0..out_dim {
            let w_row = &weights[row * in_dim..(row + 1) * in_dim];
            let p_row = &mut packed[row * packed_per_row..(row + 1) * packed_per_row];
            let mean_abs = w_row.iter().map(|v| v.abs()).sum::<f32>() / (in_dim.max(1) as f32);
            let scale = if mean_abs > 1e-8 { mean_abs } else { 1.0 };
            row_scales[row] = scale;
            let thresh = 0.5 * scale;

            for blk in 0..packed_per_row {
                let mut byte = 0u8;
                for lane in 0..4 {
                    let v = w_row[blk * 4 + lane];
                    let code: u8 = if v > thresh {
                        1 // +1
                    } else if v < -thresh {
                        2 // -1
                    } else {
                        0 // 0
                    };
                    byte |= code << (lane * 2);
                }
                p_row[blk] = byte;
            }
        }
        Some(Self {
            out_dim,
            in_dim,
            packed,
            row_scales,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let ppr = self.in_dim / 4;
        let mut out = vec![0.0f32; self.out_dim];
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_i2s_row(&self.packed[r * ppr..(r + 1) * ppr], self.row_scales[r], x);
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.row_scales.len() * std::mem::size_of::<f32>()
    }
}

/// Multiply-free ternary dot product (add/sub only, scaled once per row).
#[inline]
pub fn dot_i2s_row(packed_row: &[u8], row_scale: f32, x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, &byte) in packed_row.iter().enumerate() {
        let base = blk * 4;
        for lane in 0..4 {
            match (byte >> (lane * 2)) & 0b11 {
                1 => sum += x[base + lane],
                2 => sum -= x[base + lane],
                _ => {}
            }
        }
    }
    sum * row_scale
}

/// Optional symmetric group-32 4-bit quantization (`Q4_G32`) for higher accuracy on small models.
#[derive(Debug, Clone)]
pub struct Q4G32Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Q4G32Matrix {
    pub const GROUP: usize = 32;

    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(Self::GROUP) || weights.len() != out_dim * in_dim {
            return None;
        }
        let groups = in_dim / Self::GROUP;
        let mut data = Vec::with_capacity(out_dim * (in_dim / 2));
        let mut scales = Vec::with_capacity(out_dim * groups);
        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            for g in 0..groups {
                let grp = &row[g * Self::GROUP..(g + 1) * Self::GROUP];
                let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = max_abs / 7.0;
                let inv = if max_abs > 0.0 { 7.0 / max_abs } else { 0.0 };
                scales.push(scale);
                for pair in grp.as_chunks::<2>().0 {
                    let q0 = ((pair[0] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    let q1 = ((pair[1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    data.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
        Some(Self {
            out_dim,
            in_dim,
            data,
            scales,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let groups = self.in_dim / Self::GROUP;
        let row_bytes = self.in_dim / 2;
        (0..self.out_dim)
            .map(|r| {
                let wb = &self.data[r * row_bytes..(r + 1) * row_bytes];
                let sc = &self.scales[r * groups..(r + 1) * groups];
                let mut total = 0.0f32;
                for (g, &s) in sc.iter().enumerate() {
                    let gb = &wb[g * 16..(g + 1) * 16];
                    let gx = &x[g * Self::GROUP..(g + 1) * Self::GROUP];
                    let mut acc = 0.0f32;
                    for (i, &byte) in gb.iter().enumerate() {
                        let w0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let w1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        acc += w0 * gx[i * 2] + w1 * gx[i * 2 + 1];
                    }
                    total += acc * s;
                }
                total
            })
            .collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }
}

/// Optional symmetric group-32 8-bit quantization (`Q8_0`) for near-lossless CPU/mixed-precision use.
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Q8Matrix {
    pub const GROUP: usize = 32;

    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(Self::GROUP) || weights.len() != out_dim * in_dim {
            return None;
        }
        let groups = in_dim / Self::GROUP;
        let mut data = Vec::with_capacity(out_dim * in_dim);
        let mut scales = Vec::with_capacity(out_dim * groups);
        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            for g in 0..groups {
                let grp = &row[g * Self::GROUP..(g + 1) * Self::GROUP];
                let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = max_abs / 127.0;
                let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
                scales.push(scale);
                for &v in grp {
                    data.push((v * inv).round().clamp(-127.0, 127.0) as i8);
                }
            }
        }
        Some(Self {
            out_dim,
            in_dim,
            data,
            scales,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let groups = self.in_dim / Self::GROUP;
        (0..self.out_dim)
            .map(|r| {
                let wr = &self.data[r * self.in_dim..(r + 1) * self.in_dim];
                let sc = &self.scales[r * groups..(r + 1) * groups];
                let mut total = 0.0f32;
                for (g, &s) in sc.iter().enumerate() {
                    let gw = &wr[g * Self::GROUP..(g + 1) * Self::GROUP];
                    let gx = &x[g * Self::GROUP..(g + 1) * Self::GROUP];
                    let mut acc = 0.0f32;
                    for (&w, &xv) in gw.iter().zip(gx.iter()) {
                        acc += (w as f32) * xv;
                    }
                    total += acc * s;
                }
                total
            })
            .collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_i2s_ternary_add_sub_matvec() {
        // Exact ternary weights {-1, 0, +1} should reconstruct identically
        let out_dim = 2;
        let in_dim = 8;
        let weights = vec![
            1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, // row 0
            -1.0, 0.0, 1.0, -1.0, 1.0, 1.0, 0.0, -1.0, // row 1
        ];
        let x = vec![0.5, 1.0, 2.0, 0.25, -0.5, 3.0, 1.5, -1.0];
        let m = I2SMatrix::from_f32(&weights, out_dim, in_dim).expect("i2s");
        assert!(m.memory_bytes() < weights.len() * 4 / 2);
        let y = m.matvec(&x);
        // Row 0 dot = 0.5 - 1.0 + 0 + 0.25 - (-0.5) + 0 + 1.5 + (-1.0) = 0.75 (scaled by mean_abs=0.75)
        assert!((y[0] - 0.75 * 0.75).abs() < 1e-4);
        assert!((y[1] - (-0.5 + 2.0 - 0.25 - 0.5 + 3.0 + 1.0) * 0.75).abs() < 1e-4);
    }

    #[test]
    fn test_q4_g64_roundtrip_and_matvec_accuracy() {
        let out_dim = 4;
        let in_dim = 128; // 2 groups per row
        let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
        let mut ref_f32 = Vec::with_capacity(out_dim * in_dim);

        for r in 0..out_dim {
            for c in 0..in_dim {
                let val = (((r * 31 + c * 17) % 100) as f32 - 50.0) * 0.02;
                let bf16 = (val.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf16.to_le_bytes());
                ref_f32.push(f32::from_bits((bf16 as u32) << 16));
            }
        }

        let q4 = Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim).expect("quantize q4");
        assert!(q4.memory_bytes() < raw_bf16.len() / 3);

        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.03).sin()).collect();
        let out_q4 = q4.matvec(&x);

        for r in 0..out_dim {
            let expected: f32 = ref_f32[r * in_dim..(r + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(w, v)| w * v)
                .sum();
            let diff = (out_q4[r] - expected).abs();
            assert!(
                diff < 0.25,
                "row {r}: q4={} expected={expected} diff={diff}",
                out_q4[r]
            );
        }
    }

    #[test]
    fn test_q4_g32_and_q8_0_roundtrip_accuracy() {
        let out_dim = 2;
        let in_dim = 128;
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 29 + 7) % 100) as f32 - 50.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.05).cos()).collect();

        let q4_32 = Q4G32Matrix::from_f32(&weights, out_dim, in_dim).expect("q4_g32");
        let q8 = Q8Matrix::from_f32(&weights, out_dim, in_dim).expect("q8_0");
        assert!(q4_32.memory_bytes() < q8.memory_bytes());

        let y4 = q4_32.matvec(&x);
        let y8 = q8.matvec(&x);
        for r in 0..out_dim {
            let expected: f32 = weights[r * in_dim..(r + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(w, v)| w * v)
                .sum();
            assert!((y4[r] - expected).abs() < 0.25);
            assert!((y8[r] - expected).abs() < 0.05);
        }
    }

    #[test]
    fn test_q4_raw_bf16_scales_roundtrip() {
        let out_dim = 3;
        let in_dim = 128;
        let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
        for i in 0..(out_dim * in_dim) {
            let val = (((i * 19 + 3) % 100) as f32 - 50.0) * 0.03;
            let bf16 = (val.to_bits() >> 16) as u16;
            raw_bf16.extend_from_slice(&bf16.to_le_bytes());
        }
        let orig = Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim).expect("orig q4");
        let scales_bf16 = orig.scales_to_bf16_bytes();
        let restored = Q4Matrix::from_raw_bf16_scales(&orig.packed, &scales_bf16, out_dim, in_dim)
            .expect("restore q4");
        assert_eq!(restored.packed, orig.packed);
        assert_eq!(restored.scales.len(), orig.scales.len());
        for (a, b) in restored.scales.iter().zip(orig.scales.iter()) {
            assert!((a - b).abs() <= b.abs() * 0.01 + 1e-6);
        }
        // Reject mismatched lengths
        assert!(
            Q4Matrix::from_raw_bf16_scales(&orig.packed[..10], &scales_bf16, out_dim, in_dim)
                .is_none()
        );
    }
}
