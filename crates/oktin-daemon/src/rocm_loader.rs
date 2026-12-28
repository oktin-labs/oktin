//! Resident AMD ROCm/HIP model loader for `oktin-daemon`.

#![cfg(feature = "rocm")]

use oktin_loader::ModelFormatLoader;
use oktin_rocm::{RocmResidentWeight, RocmTransformerLayer, RocmTransformerModel};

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
        .tensor_bytes(name)
        .map_err(|e| format!("read tensor '{name}' failed: {e}"))?;
    let out = match entry.dtype {
        oktin_loader::DType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        oktin_loader::DType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        oktin_loader::DType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| oktin_core::cpu_engine::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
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
    if in_dim < 64 || !in_dim.is_multiple_of(64) {
        return Err(format!(
            "tensor '{name}' in_dim={in_dim} must be a non-zero multiple of 64 for ROCm Q4_G64"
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

    RocmResidentWeight::upload(&packed, &scales, out_dim, in_dim)
        .map_err(|e| format!("ROCm upload failed for '{name}': {e}"))
}

fn load_opt_vec(loader: &dyn ModelFormatLoader, name: &str) -> Result<Option<Vec<f32>>, String> {
    if !loader.tensor_entries().iter().any(|e| e.name == name) {
        return Ok(None);
    }
    Ok(Some(read_tensor_f32(loader, name)?.0))
}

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

    let final_norm = read_tensor_f32(loader, "model.norm.weight")?.0;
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

    let num_heads = meta.num_attention_heads.max(1);
    let num_kv_heads = if meta.num_key_value_heads > 0 {
        meta.num_key_value_heads
    } else {
        num_heads
    };
    let head_dim = if meta.head_dim > 0 {
        meta.head_dim
    } else {
        hidden / num_heads
    };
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

    let mut layers = Vec::with_capacity(meta.layer_count);
    for i in 0..meta.layer_count {
        let p = format!("{layer_prefix}{i}.");
        let attn_norm = read_tensor_f32(loader, &format!("{p}input_layernorm.weight"))?.0;
        let ffn_norm = read_tensor_f32(loader, &format!("{p}post_attention_layernorm.weight"))?.0;
        let q_norm = load_opt_vec(loader, &format!("{p}self_attn.q_norm.weight"))?;
        let k_norm = load_opt_vec(loader, &format!("{p}self_attn.k_norm.weight"))?;
        layers.push(RocmTransformerLayer {
            attn_norm,
            q_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.q_proj.weight"))?,
            k_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.k_proj.weight"))?,
            v_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.v_proj.weight"))?,
            o_w: quantize_and_upload_q4(loader, &format!("{p}self_attn.o_proj.weight"))?,
            q_norm,
            k_norm,
            ffn_norm,
            gate_w: quantize_and_upload_q4(loader, &format!("{p}mlp.gate_proj.weight"))?,
            up_w: quantize_and_upload_q4(loader, &format!("{p}mlp.up_proj.weight"))?,
            down_w: quantize_and_upload_q4(loader, &format!("{p}mlp.down_proj.weight"))?,
        });
    }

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
        k_caches: Vec::new(),
        v_caches: Vec::new(),
        seq_pos: 0,
    })
}
