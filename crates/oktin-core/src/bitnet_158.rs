//! Native `BitNet b1.58` ternary (`{-1, 0, +1}`) weight hook and add/sub matvec kernel,
//! strictly gated to models whose architecture metadata declares native ternary weights.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BitNetError {
    DenseModelNotSupported(String),
    DimensionMismatch,
}

impl std::fmt::Display for BitNetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DenseModelNotSupported(arch) => write!(
                f,
                "BitNet b1.58 kernel refused dense architecture '{arch}' (native ternary metadata required)"
            ),
            Self::DimensionMismatch => write!(f, "BitNet b1.58 matrix dimension mismatch"),
        }
    }
}

impl std::error::Error for BitNetError {}

/// Checks whether architecture metadata explicitly declares native ternary weights.
pub fn is_native_ternary_arch(arch_name: &str) -> bool {
    let lower = arch_name.trim().to_ascii_lowercase();
    lower.contains("bitnet") || lower.contains("b1.58") || lower.contains("ternary")
}

/// Packs 4 ternary weights `{-1, 0, 1}` into 1 byte (2 bits/weight: `0->0, 1->1, -1->2`).
pub fn pack_ternary_2bit(weights: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(weights.len().div_ceil(4));
    for chunk in weights.chunks(4) {
        let mut b = 0u8;
        for (i, &w) in chunk.iter().enumerate() {
            let code = match w.signum() {
                1 => 1u8,
                -1 => 2u8,
                _ => 0u8,
            };
            b |= code << (i * 2);
        }
        out.push(b);
    }
    out
}

/// Executes integer add/sub matrix-vector multiply strictly when `is_native_ternary_arch(arch)` is true.
pub fn matvec_ternary_checked(
    arch_name: &str,
    packed: &[u8],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
    scale: f32,
) -> Result<Vec<f32>, BitNetError> {
    if !is_native_ternary_arch(arch_name) {
        return Err(BitNetError::DenseModelNotSupported(arch_name.to_string()));
    }
    let row_bytes = in_dim.div_ceil(4);
    if x.len() != in_dim || packed.len() < out_dim * row_bytes {
        return Err(BitNetError::DimensionMismatch);
    }
    let mut out = vec![0.0f32; out_dim];
    for (r, out_slot) in out.iter_mut().enumerate() {
        let row = &packed[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (c, &xv) in x.iter().enumerate() {
            let code = (row[c / 4] >> ((c % 4) * 2)) & 0x03;
            match code {
                1 => acc += xv,
                2 => acc -= xv,
                _ => {}
            }
        }
        *out_slot = acc * scale;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitnet_158_strict_guard_and_add_sub_matvec() {
        assert!(!is_native_ternary_arch("Qwen2ForCausalLM"));
        assert!(is_native_ternary_arch("BitNetForCausalLM"));

        let weights = [1i8, -1, 0, 1, -1, 0, 1, -1];
        let packed = pack_ternary_2bit(&weights);
        let x = [2.0f32, 3.0, 5.0, 7.0, 1.0, 2.0, 3.0, 4.0];

        // Dense models must be refused cleanly.
        assert!(matches!(
            matvec_ternary_checked("Qwen2ForCausalLM", &packed, &x, 1, 8, 1.0),
            Err(BitNetError::DenseModelNotSupported(_))
        ));

        let y = matvec_ternary_checked("BitNetForCausalLM", &packed, &x, 1, 8, 0.5).expect("ok");
        // (2 - 3 + 0 + 7 - 1 + 0 + 3 - 4) * 0.5 = 4 * 0.5 = 2.0
        assert!((y[0] - 2.0).abs() < 1e-6);
    }
}
