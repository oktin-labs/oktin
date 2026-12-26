use super::*;

#[inline]
pub(crate) fn dot_bf16_row(row_bytes: &[u8], vec: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_bf16_f32_avx512(row_bytes, vec) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_bf16_f32_avx2(row_bytes, vec) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { dot_bf16_f32_neon(row_bytes, vec) };
        }
    }
    let mut sum = 0.0f32;
    for (c, &v) in row_bytes.as_chunks::<2>().0.iter().zip(vec.iter()) {
        sum += bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * v;
    }
    sum
}

#[inline]
pub(crate) fn dot_f32_row(row_bytes: &[u8], vec: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_f32_avx512(row_bytes, vec) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_f32_avx2(row_bytes, vec) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { dot_f32_f32_neon(row_bytes, vec) };
        }
    }
    let mut sum = 0.0f32;
    for (c, &v) in row_bytes.as_chunks::<4>().0.iter().zip(vec.iter()) {
        sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * v;
    }
    sum
}

pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector dimensions must match");
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    let mut sum = 0.0f32;

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        sum += ca[0] * cb[0] + ca[1] * cb[1] + ca[2] * cb[2] + ca[3] * cb[3];
    }
    for (ra, rb) in rem_a.iter().zip(rem_b.iter()) {
        sum += ra * rb;
    }
    sum
}

pub fn matvec(matrix: &[f32], vec: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(matrix.len(), rows * cols, "matrix size mismatch");
    assert_eq!(vec.len(), cols, "vector size mismatch");
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row_slice = &matrix[r * cols..(r + 1) * cols];
        out.push(dot_product(row_slice, vec));
    }
    out
}

pub fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let scale = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|&v| v * scale).collect()
}

pub fn rms_norm_weighted(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "rms_norm weight size mismatch");
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let scale = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * scale * w)
        .collect()
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        return vec![1.0 / (logits.len() as f32); logits.len()];
    }
    let exps: Vec<f32> = logits
        .iter()
        .map(|&v| {
            let e = (v - max_val).exp();
            if e.is_finite() { e } else { 0.0 }
        })
        .collect();
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return vec![1.0 / (logits.len() as f32); logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits & 0x7c00) >> 10) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 0x1f {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
    }
}

pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub(crate) fn decode_tensor_f32(
    loader: &dyn ModelFormatLoader,
    entry: &TensorEntry,
) -> Result<Vec<f32>, CoreError> {
    let raw = loader
        .weights_slice(&entry.name)
        .map_err(|e| CoreError::ModelSliceError(e.to_string()))?;
    match entry.dtype {
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(CoreError::ModelSliceError(format!(
                    "tensor {} F32 byte len {} not divisible by 4",
                    entry.name,
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(CoreError::ModelSliceError(format!(
                    "tensor {} F16 byte len {} not divisible by 2",
                    entry.name,
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(CoreError::ModelSliceError(format!(
                    "tensor {} BF16 byte len {} not divisible by 2",
                    entry.name,
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::Q8_0
        | TensorDtype::Q4_0
        | TensorDtype::Int4Awq
        | TensorDtype::Int4Gptq
        | TensorDtype::MlxQ4 => Err(CoreError::ModelSliceError(format!(
            "tensor '{}' uses raw quantized dtype {:?} without group scales in TransformerEngine fallback; load via resident CPU/CUDA engine",
            entry.name, entry.dtype
        ))),
    }
}

pub(crate) fn decode_row_f32(
    loader: &dyn ModelFormatLoader,
    entry: &TensorEntry,
    row: usize,
    cols: usize,
) -> Result<Vec<f32>, CoreError> {
    let raw = loader
        .weights_slice(&entry.name)
        .map_err(|e| CoreError::ModelSliceError(e.to_string()))?;
    match entry.dtype {
        TensorDtype::F32 => {
            let start = row * cols * 4;
            let end = start + cols * 4;
            if end > raw.len() {
                return Ok(vec![0.0f32; cols]);
            }
            Ok(raw[start..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        TensorDtype::F16 => {
            let start = row * cols * 2;
            let end = start + cols * 2;
            if end > raw.len() {
                return Ok(vec![0.0f32; cols]);
            }
            Ok(raw[start..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        TensorDtype::BF16 => {
            let start = row * cols * 2;
            let end = start + cols * 2;
            if end > raw.len() {
                return Ok(vec![0.0f32; cols]);
            }
            Ok(raw[start..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        _ => {
            let full = decode_tensor_f32(loader, entry)?;
            let start = row * cols;
            let end = start + cols;
            if end <= full.len() {
                Ok(full[start..end].to_vec())
            } else {
                Ok(vec![0.0f32; cols])
            }
        }
    }
}

pub(crate) fn matvec_entry(
    loader: &dyn ModelFormatLoader,
    entry: &TensorEntry,
    vec: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, CoreError> {
    assert_eq!(vec.len(), cols, "vector size mismatch");
    let raw = loader
        .weights_slice(&entry.name)
        .map_err(|e| CoreError::ModelSliceError(e.to_string()))?;

    let chunk_size = rows
        .div_ceil(crate::cpu_engine::cpu_threads().max(1))
        .max(1);
    use rayon::prelude::*;

    match entry.dtype {
        TensorDtype::F32 => {
            let mut out = vec![0.0f32; rows];
            crate::cpu_engine::run_in_cpu_pool(|| {
                out.par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r_offset = ci * chunk_size;
                        for (sub_idx, out_val) in chunk.iter_mut().enumerate() {
                            let r = r_offset + sub_idx;
                            let start = r * cols * 4;
                            let row_bytes = &raw[start..start + cols * 4];
                            *out_val = dot_f32_row(row_bytes, vec);
                        }
                    });
            });
            Ok(out)
        }
        TensorDtype::F16 => {
            let mut out = vec![0.0f32; rows];
            crate::cpu_engine::run_in_cpu_pool(|| {
                out.par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r_offset = ci * chunk_size;
                        for (sub_idx, out_val) in chunk.iter_mut().enumerate() {
                            let r = r_offset + sub_idx;
                            let start = r * cols * 2;
                            let row_bytes = &raw[start..start + cols * 2];
                            let mut sum = 0.0f32;
                            for (c, &v) in row_bytes.as_chunks::<2>().0.iter().zip(vec.iter()) {
                                sum += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * v;
                            }
                            *out_val = sum;
                        }
                    });
            });
            Ok(out)
        }
        TensorDtype::BF16 => {
            let mut out = vec![0.0f32; rows];
            crate::cpu_engine::run_in_cpu_pool(|| {
                out.par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r_offset = ci * chunk_size;
                        for (sub_idx, out_val) in chunk.iter_mut().enumerate() {
                            let r = r_offset + sub_idx;
                            let start = r * cols * 2;
                            let row_bytes = &raw[start..start + cols * 2];
                            *out_val = dot_bf16_row(row_bytes, vec);
                        }
                    });
            });
            Ok(out)
        }
        _ => {
            let w = decode_tensor_f32(loader, entry)?;
            Ok(matvec(&w, vec, rows, cols))
        }
    }
}

pub fn silu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let sigmoid = 1.0 / (1.0 + (-v).exp());
            v * sigmoid
        })
        .collect()
}

pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len(), "gate and up dimensions must match");
    let act = silu(gate);
    act.iter().zip(up.iter()).map(|(&a, &u)| a * u).collect()
}

pub fn apply_rope(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    for i in (0..head_dim).step_by(2) {
        let freq = 1.0 / theta.powf((i as f32) / (head_dim as f32));
        let angle = (pos as f32) * freq;
        let cos = angle.cos();
        let sin = angle.sin();

        let x0 = x[i];
        let x1 = x[i + 1];
        x[i] = x0 * cos - x1 * sin;
        x[i + 1] = x0 * sin + x1 * cos;
    }
}

pub fn apply_rope_half(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf(((2 * i) as f32) / (head_dim as f32));
        let angle = (pos as f32) * freq;
        let cos = angle.cos();
        let sin = angle.sin();

        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * cos - x1 * sin;
        x[i + half] = x0 * sin + x1 * cos;
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() && x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

/// Reads Linux Pressure Stall Information (PSI) for memory via `oktin-hw` governor.
/// Returns avg10 memory pressure stall percentage (0.0 to 100.0).
pub fn read_linux_memory_psi() -> Option<f64> {
    if !std::path::Path::new("/proc/pressure/memory").exists() {
        return None;
    }
    Some(read_psi_memory().some_avg10 as f64)
}
