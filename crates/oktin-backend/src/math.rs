//! Shared stateless transformer math helpers (RoPE, GQA attention, SwiGLU)
//! for GPU backends (`oktin-vulkan`, `oktin-rocm`, `oktin-metal`).

/// Applies Rotary Position Embedding (RoPE) in-place across `num_heads` heads of dimension `head_dim`.
pub fn rope_apply(buf: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, rope_theta: f32) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let inv_freq = 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * inv_freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = buf[base + i];
            let x1 = buf[base + i + half];
            buf[base + i] = x0 * cos_a - x1 * sin_a;
            buf[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Grouped-Query Attention (GQA) over cached K/V sequences up to `seq_len` (inclusive of current token).
pub fn gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    let kv_dim = num_kv_heads * head_dim;
    let group_size = (num_heads / num_kv_heads).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; num_heads * head_dim];

    for h in 0..num_heads {
        let kvh = h / group_size;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];

        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f32::NEG_INFINITY;
        for t in 0..seq_len {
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
            scores.push(s);
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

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
