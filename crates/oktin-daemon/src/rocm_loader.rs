//! Resident AMD ROCm/HIP model loader for `oktin-daemon`.

use oktin_loader::{ModelFormatLoader, ModelMetadata, TensorDtype};
#[cfg(feature = "rocm")]
use oktin_rocm::{
    HipBuf, RocmDecodeScratch, RocmResidentWeight, RocmTransformerLayer, RocmTransformerModel,
};

/// Converts an IEEE-754 binary16 bit pattern to `f32` (handles subnormals, Inf, and NaN).
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as f32 / 1024.0;
    match exp {
        0 => sign * mant * 2.0f32.powi(-14),
        31 => {
            if mant == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + mant) * 2.0f32.powi(exp - 15),
    }
}

#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
fn read_tensor_f32(
    loader: &dyn ModelFormatLoader,
    name: &str,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let entry = loader
        .tensor_entries()
        .iter()
        .find(|e| e.name == name)
        .ok_or_else(|| format!("missing tensor '{name}'"))?;
    let shape = entry.shape.clone();
    let raw = loader
        .weights_slice(name)
        .map_err(|e| format!("read tensor '{name}' failed: {e}"))?;
    let out = match entry.dtype {
        TensorDtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        TensorDtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        TensorDtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        other => {
            return Err(format!(
                "unsupported tensor dtype '{other:?}' for '{name}' on ROCm backend"
            ));
        }
    };
    Ok((out, shape))
}

/// Packs an `f32` row-major `[out_dim, in_dim]` matrix into the exact Q4_G64 layout
/// consumed by `backends/rocm/q4_gemv.hip` (`kernel_q4_g64_gemv_hip`).
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) fn pack_q4_g64_f32(
    data: &[f32],
    out_dim: usize,
    in_dim: usize,
    name: &str,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    if in_dim < 64 || !in_dim.is_multiple_of(64) {
        return Err(format!(
            "tensor '{name}' in_dim={in_dim} must be a non-zero multiple of 64 for ROCm Q4_G64"
        ));
    }
    let expected = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| format!("tensor '{name}' dimensions overflow"))?;
    if data.len() != expected {
        return Err(format!(
            "tensor '{name}' expected {expected} elements, got {}",
            data.len()
        ));
    }
    let groups = in_dim / 64;
    let row_bytes = in_dim / 2;
    let mut packed = vec![0u8; out_dim * row_bytes];
    let mut scales = vec![0.0f32; out_dim * groups];

    for row in 0..out_dim {
        let src = &data[row * in_dim..(row + 1) * in_dim];
        let dst_p = &mut packed[row * row_bytes..(row + 1) * row_bytes];
        let dst_s = &mut scales[row * groups..(row + 1) * groups];
        for g in 0..groups {
            let grp = &src[g * 64..(g + 1) * 64];
            let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 0.0 && max_abs.is_finite() {
                max_abs / 7.0
            } else {
                0.0
            };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            dst_s[g] = scale;
            for p in 0..32 {
                let q0 = (grp[p * 2] * inv).round().clamp(-8.0, 7.0) as i32 + 8;
                let q1 = (grp[p * 2 + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8;
                dst_p[g * 32 + p] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
            }
        }
    }

    Ok((packed, scales))
}

/// Resolves ROCm transformer dimensions and numeric defaults from [`ModelMetadata`].
#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
pub(crate) fn resolve_rocm_dims(
    meta: &ModelMetadata,
    hidden: usize,
) -> (usize, usize, usize, usize, f32, f32) {
    let layer_count = meta.layer_count as usize;
    let num_heads = meta.num_attention_heads.max(1) as usize;
    let num_kv_heads = if meta.num_key_value_heads > 0 {
        meta.num_key_value_heads as usize
    } else {
        num_heads
    };
    let head_dim = meta
        .head_dim
        .filter(|&d| d > 0)
        .unwrap_or_else(|| (hidden / num_heads).max(1));
    let rms_eps = if meta.rms_norm_eps > 0.0 {
        meta.rms_norm_eps
    } else {
        1e-6
    };
    let rope_theta = if meta.rope_theta > 0.0 {
        meta.rope_theta
    } else {
        10_000.0
    };
    (
        layer_count,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_eps,
        rope_theta,
    )
}

#[cfg(feature = "rocm")]
fn quantize_and_upload_q4(
    loader: &dyn ModelFormatLoader,
    name: &str,
) -> Result<RocmResidentWeight, String> {
    let (data, shape) = read_tensor_f32(loader, name)?;
    if shape.len() != 2 {
        return Err(format!(
            "expected 2D tensor for '{name}', got shape {shape:?}"
        ));
    }
    let out_dim = shape[0];
    let in_dim = shape[1];
    let (packed, scales) = pack_q4_g64_f32(&data, out_dim, in_dim, name)?;
    RocmResidentWeight::upload(&packed, &scales, out_dim, in_dim)
        .map_err(|e| format!("ROCm upload failed for '{name}': {e}"))
}

#[cfg_attr(not(feature = "rocm"), allow(dead_code))]
fn load_opt_vec(loader: &dyn ModelFormatLoader, name: &str) -> Result<Option<Vec<f32>>, String> {
    if !loader.tensor_entries().iter().any(|e| e.name == name) {
        return Ok(None);
    }
    Ok(Some(read_tensor_f32(loader, name)?.0))
}

#[cfg(feature = "rocm")]
fn upload_vec_checked(vec: &[f32], expected_len: usize, name: &str) -> Result<HipBuf, String> {
    if vec.len() != expected_len {
        return Err(format!(
            "tensor '{name}' dim mismatch: expected {expected_len}, got {}",
            vec.len()
        ));
    }
    HipBuf::upload_f32(vec).map_err(|e| format!("ROCm upload failed for '{name}': {e}"))
}

#[cfg(feature = "rocm")]
fn upload_opt_vec_checked(
    opt: Option<Vec<f32>>,
    expected_len: usize,
    name: &str,
) -> Result<Option<HipBuf>, String> {
    match opt {
        Some(v) => Ok(Some(upload_vec_checked(&v, expected_len, name)?)),
        None => Ok(None),
    }
}

#[cfg(feature = "rocm")]
pub fn load_rocm_model(loader: &dyn ModelFormatLoader) -> Result<RocmTransformerModel, String> {
    let meta = loader.metadata();
    let layer_prefix = if loader
        .tensor_entries()
        .iter()
        .any(|e| e.name.starts_with("model.layers.0."))
    {
        "model.layers."
    } else {
        "layers."
    };

    let (embed_flat, embed_shape) = read_tensor_f32(loader, "model.embed_tokens.weight")?;
    if embed_shape.len() != 2 || embed_shape[1] == 0 {
        return Err(format!("invalid embed_tokens shape {embed_shape:?}"));
    }
    let hidden = embed_shape[1];
    let embed_table: Vec<Vec<f32>> = embed_flat
        .chunks_exact(hidden)
        .map(|row| row.to_vec())
        .collect();

    let final_norm_vec = read_tensor_f32(loader, "model.norm.weight")?.0;
    let final_norm = upload_vec_checked(&final_norm_vec, hidden, "model.norm.weight")?;
    let lm_head_name = if loader
        .tensor_entries()
        .iter()
        .any(|e| e.name == "lm_head.weight")
    {
        "lm_head.weight"
    } else {
        "model.embed_tokens.weight"
    };
    let lm_head = quantize_and_upload_q4(loader, lm_head_name)?;

    let (layer_count, num_heads, num_kv_heads, head_dim, rms_eps, rope_theta) =
        resolve_rocm_dims(meta, hidden);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    let mut layers = Vec::with_capacity(layer_count);
    let mut max_inter_dim = hidden;
    for i in 0..layer_count {
        let p = format!("{layer_prefix}{i}.");
        let attn_norm_name = format!("{p}input_layernorm.weight");
        let ffn_norm_name = format!("{p}post_attention_layernorm.weight");
        let q_bias_name = format!("{p}self_attn.q_proj.bias");
        let k_bias_name = format!("{p}self_attn.k_proj.bias");
        let v_bias_name = format!("{p}self_attn.v_proj.bias");
        let o_bias_name = format!("{p}self_attn.o_proj.bias");
        let q_norm_name = format!("{p}self_attn.q_norm.weight");
        let k_norm_name = format!("{p}self_attn.k_norm.weight");

        let attn_norm = upload_vec_checked(
            &read_tensor_f32(loader, &attn_norm_name)?.0,
            hidden,
            &attn_norm_name,
        )?;
        let ffn_norm = upload_vec_checked(
            &read_tensor_f32(loader, &ffn_norm_name)?.0,
            hidden,
            &ffn_norm_name,
        )?;
        let q_bias =
            upload_opt_vec_checked(load_opt_vec(loader, &q_bias_name)?, q_dim, &q_bias_name)?;
        let k_bias =
            upload_opt_vec_checked(load_opt_vec(loader, &k_bias_name)?, kv_dim, &k_bias_name)?;
        let v_bias =
            upload_opt_vec_checked(load_opt_vec(loader, &v_bias_name)?, kv_dim, &v_bias_name)?;
        let o_bias =
            upload_opt_vec_checked(load_opt_vec(loader, &o_bias_name)?, hidden, &o_bias_name)?;
        let q_norm =
            upload_opt_vec_checked(load_opt_vec(loader, &q_norm_name)?, head_dim, &q_norm_name)?;
        let k_norm =
            upload_opt_vec_checked(load_opt_vec(loader, &k_norm_name)?, head_dim, &k_norm_name)?;

        let gate_w = quantize_and_upload_q4(loader, &format!("{p}mlp.gate_proj.weight"))?;
        max_inter_dim = max_inter_dim.max(gate_w.out_dim);
        layers.push(RocmTransformerLayer {
            attn_norm,
            q_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.q_proj.weight"))?,
            k_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.k_proj.weight"))?,
            v_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.v_proj.weight"))?,
            o_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.o_proj.weight"))?,
            q_bias,
            k_bias,
            v_bias,
            o_bias,
            q_norm,
            k_norm,
            ffn_norm,
            gate_w,
            up_w: quantize_and_upload_q4(loader, &format!("{p}mlp.up_proj.weight"))?,
            down_w: quantize_and_upload_q4(loader, &format!("{p}mlp.down_proj.weight"))?,
        });
    }

    let scratch = RocmDecodeScratch::alloc(hidden, q_dim, kv_dim, max_inter_dim, lm_head.out_dim)
        .map_err(|e| format!("ROCm scratch alloc failed: {e}"))?;

    Ok(RocmTransformerModel {
        embed_table,
        layers,
        final_norm,
        lm_head,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_eps,
        rope_theta,
        d_k_caches: Vec::new(),
        d_v_caches: Vec::new(),
        kv_cap: 0,
        scratch,
        seq_pos: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use oktin_loader::ModelFormat;

    #[test]
    fn f16_bits_to_f32_handles_normal_subnormal_and_specials() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xBC00), -1.0);
        assert_eq!(f16_bits_to_f32(0x4000), 2.0);
        assert_eq!(f16_bits_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_bits_to_f32(0x7E00).is_nan());
        let min_sub = f16_bits_to_f32(0x0001);
        assert!(min_sub > 0.0 && (min_sub - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn pack_q4_g64_f32_roundtrips_with_kernel_layout() {
        let out_dim = 2usize;
        let in_dim = 64usize;
        let mut data = Vec::with_capacity(out_dim * in_dim);
        for i in 0..(out_dim * in_dim) {
            data.push(((i as f32) % 15.0) - 7.0);
        }
        let (packed, scales) = pack_q4_g64_f32(&data, out_dim, in_dim, "test_w").unwrap();
        assert_eq!(packed.len(), out_dim * (in_dim / 2));
        assert_eq!(scales.len(), out_dim);
        for row in 0..out_dim {
            let sc = scales[row];
            for p in 0..32 {
                let b = packed[row * 32 + p];
                let q0 = ((b & 0x0F) as i32 - 8) as f32 * sc;
                let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32 * sc;
                assert!((q0 - data[row * 64 + p * 2]).abs() <= 0.51);
                assert!((q1 - data[row * 64 + p * 2 + 1]).abs() <= 0.51);
            }
        }
        assert!(pack_q4_g64_f32(&data[..32], 1, 32, "bad_in").is_err());
    }

    #[test]
    fn resolve_rocm_dims_handles_explicit_and_derived_head_dim() {
        let mut meta = ModelMetadata {
            format: ModelFormat::SafeTensors,
            model_type: "qwen2".into(),
            hidden_size: 896,
            layer_count: 24,
            vocab_size: 151_936,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            intermediate_size: 4864,
            head_dim: None,
            tie_word_embeddings: true,
            rms_norm_eps: 0.0,
            rope_theta: 0.0,
            ..ModelMetadata::default()
        };
        let (lc, nh, nkv, hd, eps, theta) = resolve_rocm_dims(&meta, 896);
        assert_eq!((lc, nh, nkv, hd), (24, 14, 2, 64));
        assert!((eps - 1e-6).abs() < 1e-12);
        assert!((theta - 10_000.0).abs() < 1e-4);

        meta.head_dim = Some(128);
        meta.num_key_value_heads = 0;
        let (_, _, nkv2, hd2, _, _) = resolve_rocm_dims(&meta, 896);
        assert_eq!((nkv2, hd2), (14, 128));
    }
}
