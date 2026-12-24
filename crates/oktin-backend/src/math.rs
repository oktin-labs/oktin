//! Shared stateless transformer math helpers (RoPE, GQA attention, SwiGLU)
//! for GPU backends (`oktin-vulkan`, `oktin-rocm`, `oktin-metal`).

/// Applies Rotary Position Embedding (RoPE) in-place across `num_heads` heads of dimension `head_dim`.
/// Hoists trig computation outside the head loop (`head_dim/2` calls instead of `num_heads * head_dim/2`)
/// and guards against zero/non-finite dimensions or short buffers.
pub fn rope_apply(buf: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, rope_theta: f32) {
    if num_heads == 0 || head_dim < 2 || rope_theta <= 0.0 || !rope_theta.is_finite() {
        return;
    }
    let half = head_dim / 2;
    let active_heads = num_heads.min(buf.len() / head_dim);
    let inv_hd = 1.0 / (head_dim as f32);
    for i in 0..half {
        let inv_freq = 1.0 / rope_theta.powf((2 * i) as f32 * inv_hd);
        let angle = (pos as f32) * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        for h in 0..active_heads {
            let base = h * head_dim;
            let x0 = buf[base + i];
            let x1 = buf[base + i + half];
            buf[base + i] = x0 * cos_a - x1 * sin_a;
            buf[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Grouped-Query Attention (GQA) over cached K/V sequences up to `seq_len` (inclusive of current token).
/// Guards against zero dimensions and undersized cache buffers to prevent NaN/Inf or panics.
pub fn gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || seq_len == 0 {
        return vec![0.0f32; num_heads * head_dim];
    }
    let kv_dim = num_kv_heads * head_dim;
    let needed_kv = seq_len.saturating_mul(kv_dim);
    if q.len() < num_heads * head_dim || k_cache.len() < needed_kv || v_cache.len() < needed_kv {
        return vec![0.0f32; num_heads * head_dim];
    }
    let group_size = (num_heads / num_kv_heads).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; num_heads * head_dim];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_heads {
        let kvh = h / group_size;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];

        let mut max_score = f32::NEG_INFINITY;
        for (t, slot) in scores.iter_mut().enumerate() {
            let k_off = t * kv_dim + kvh * head_dim;
            let k_head = &k_cache[k_off..k_off + head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += q_head[i] * k_head[i];
            }
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            *slot = s;
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
            1.0 / sum_exp
        } else {
            0.0
        };

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &w) in scores.iter().enumerate() {
            let prob = w * inv_sum;
            let v_off = t * kv_dim + kvh * head_dim;
            let v_head = &v_cache[v_off..v_off + head_dim];
            for i in 0..head_dim {
                out_head[i] += prob * v_head[i];
            }
        }
    }
    out
}

/// SwiGLU activation: `silu(gate) * up`.
pub fn swiglu_mul(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let silu = g / (1.0 + (-g).exp());
            silu * u
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_norm_preserving_and_guards() {
        let mut x = vec![1.0f32, 0.5, -0.25, 0.75, 0.3, -0.6, 0.2, 0.9];
        let orig_norm_sq: f32 = x.iter().map(|v| v * v).sum();
        rope_apply(&mut x, 2, 4, 7, 10000.0);
        let new_norm_sq: f32 = x.iter().map(|v| v * v).sum();
        assert!((orig_norm_sq - new_norm_sq).abs() < 1e-4);

        // Edge guards must not panic or produce NaN
        let mut empty: Vec<f32> = Vec::new();
        rope_apply(&mut empty, 2, 0, 5, 10000.0);
        rope_apply(&mut x, 2, 4, 5, 0.0);
        rope_apply(&mut x, 2, 4, 5, f32::NAN);
        assert!(x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_gqa_attention_edge_guards_and_single_token() {
        assert!(gqa_attention(&[], &[], &[], 0, 0, 0, 0).is_empty());
        assert_eq!(gqa_attention(&[1.0], &[], &[], 1, 1, 1, 1), vec![0.0]);
        let q = vec![0.5, -0.5, 0.25, 0.75];
        let k = vec![0.5, -0.5, 0.25, 0.75];
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let out = gqa_attention(&q, &k, &v, 1, 1, 4, 1);
        for (a, b) in out.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
