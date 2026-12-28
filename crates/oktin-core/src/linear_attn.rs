//! Hybrid Linear Attention / Gated DeltaNet (`Qwen3.5` / SSM) pure-Rust operator kernels.
//!
//! Provides constant-memory \(O(1)\) recurrent state updates per layer:
//! - Causal depthwise 1D convolution (`conv1d`) with SiLU activation.
//! - L2-normalized Q/K gated Delta Rule state transition:
//!   \(S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top\),
//!   \(o_t = S_t q_t\).
//! - ZDR-safe state zeroization via `oktin_protocol::zeroize_f32`.

/// Architectural dimensions for a single Gated DeltaNet / Linear Attention layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaNetConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub rms_eps: f32,
}

impl GatedDeltaNetConfig {
    pub fn qkv_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn conv_dim(&self) -> usize {
        3 * self.qkv_dim()
    }

    pub fn state_elems(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }
}

/// Constant-size recurrent state held per Gated DeltaNet layer (zero growth with context length).
#[derive(Debug, Clone)]
pub struct GatedDeltaNetState {
    pub cfg: GatedDeltaNetConfig,
    /// Depthwise conv ring buffer of shape `[conv_dim, conv_kernel - 1]`.
    pub conv_state: Vec<f32>,
    /// Associative DeltaNet state matrices of shape `[num_heads, head_dim, head_dim]`.
    pub state: Vec<f32>,
}

impl GatedDeltaNetState {
    pub fn new(cfg: GatedDeltaNetConfig) -> Self {
        let hist = cfg.conv_kernel.saturating_sub(1);
        Self {
            conv_state: vec![0.0f32; cfg.conv_dim().saturating_mul(hist)],
            state: vec![0.0f32; cfg.state_elems()],
            cfg,
        }
    }

    /// Bytes occupied by this layer's fixed-size recurrent state.
    pub fn memory_bytes(&self) -> usize {
        (self.conv_state.len() + self.state.len()) * std::mem::size_of::<f32>()
    }

    /// Zeroizes recurrent state & conv buffer (ZDR-safe).
    pub fn clear(&mut self) {
        oktin_protocol::zeroize_f32(&mut self.conv_state);
        oktin_protocol::zeroize_f32(&mut self.state);
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Runs a single token step of causal depthwise 1D convolution followed by SiLU.
///
/// - `input`: `[conv_dim]`
/// - `weight`: `[conv_dim, kernel_size]`
/// - `bias`: optional `[conv_dim]`
/// - `out`: `[conv_dim]`
pub fn causal_conv1d_silu_step(
    input: &[f32],
    conv_state: &mut [f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    conv_dim: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    if kernel_size == 0 || conv_dim == 0 || input.len() < conv_dim || out.len() < conv_dim {
        return;
    }
    let Some(w_need) = conv_dim.checked_mul(kernel_size) else {
        return;
    };
    let hist = kernel_size.saturating_sub(1);
    let Some(st_need) = conv_dim.checked_mul(hist) else {
        return;
    };
    if weight.len() < w_need || conv_state.len() < st_need {
        return;
    }
    for c in 0..conv_dim {
        let w_row = &weight[c * kernel_size..(c + 1) * kernel_size];
        let mut acc = bias.and_then(|b| b.get(c).copied()).unwrap_or(0.0);
        if hist > 0 {
            let st = &mut conv_state[c * hist..(c + 1) * hist];
            for k in 0..hist {
                acc += st[k] * w_row[k];
            }
            for k in 0..(hist - 1) {
                st[k] = st[k + 1];
            }
            st[hist - 1] = input[c];
        }
        acc += input[c] * w_row[hist];
        out[c] = silu(acc);
    }
}

/// L2-normalizes a single head vector with epsilon guard.
#[inline]
fn l2_norm_head(x: &mut [f32]) {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum_sq + 1e-6).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Executes one Gated DeltaNet recurrent token step across all heads.
///
/// - `q`, `k`, `v`: `[num_heads * head_dim]`
/// - `a_raw`, `b_raw`: `[num_heads]` raw gate projections
/// - `a_log`, `dt_bias`: `[num_heads]` learned decay parameters
/// - `out`: `[num_heads * head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn deltanet_recurrent_step(
    state: &mut GatedDeltaNetState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a_raw: &[f32],
    b_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    out: &mut [f32],
) {
    let nh = state.cfg.num_heads;
    let hd = state.cfg.head_dim;
    let qkv = nh.saturating_mul(hd);
    if nh == 0
        || hd == 0
        || q.len() < qkv
        || k.len() < qkv
        || v.len() < qkv
        || out.len() < qkv
        || a_raw.len() < nh
        || b_raw.len() < nh
        || a_log.len() < nh
        || dt_bias.len() < nh
    {
        return;
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let mut q_h = vec![0.0f32; hd];
    let mut k_h = vec![0.0f32; hd];
    let mut sk = vec![0.0f32; hd];

    for h in 0..nh {
        let off = h * hd;
        q_h.copy_from_slice(&q[off..off + hd]);
        k_h.copy_from_slice(&k[off..off + hd]);
        l2_norm_head(&mut q_h);
        l2_norm_head(&mut k_h);
        for qv in &mut q_h {
            *qv *= scale;
        }
        let v_h = &v[off..off + hd];

        let a_exp = a_log[h].exp();
        let sp = softplus(a_raw[h] + dt_bias[h]);
        let g = if a_exp.is_finite() && sp.is_finite() {
            -a_exp * sp
        } else {
            f32::NEG_INFINITY
        };
        let alpha = if g.is_finite() {
            g.exp().clamp(0.0, 1.0)
        } else {
            0.0
        };
        let beta = 1.0 / (1.0 + (-b_raw[h]).exp());
        let beta = if beta.is_finite() { beta } else { 0.0 };

        let mat = &mut state.state[h * hd * hd..(h + 1) * hd * hd];
        // Compute S_{t-1} * k_t
        for (i, sk_i) in sk.iter_mut().enumerate() {
            let row = &mat[i * hd..(i + 1) * hd];
            let mut dot = 0.0f32;
            for j in 0..hd {
                dot += row[j] * k_h[j];
            }
            *sk_i = dot * alpha;
        }

        // Update S_t = alpha * S_{t-1} + beta * (v_t - alpha * S_{t-1} k_t) k_t^T
        // and emit o_t = S_t * q_t.
        let o_h = &mut out[off..off + hd];
        for i in 0..hd {
            let row = &mut mat[i * hd..(i + 1) * hd];
            let delta_i = beta * (v_h[i] - sk[i]);
            let mut o_acc = 0.0f32;
            for j in 0..hd {
                let updated = row[j] * alpha + delta_i * k_h[j];
                row[j] = updated;
                o_acc += updated * q_h[j];
            }
            o_h[i] = o_acc;
        }
    }
}

/// Applies gated RMSNorm per head: `rmsnorm(o_h, w) * silu(z_h)`.
pub fn gated_rmsnorm_inplace(
    out: &mut [f32],
    z: &[f32],
    norm_weight: &[f32],
    head_dim: usize,
    eps: f32,
) {
    if head_dim == 0 {
        return;
    }
    for (o_h, z_h) in out.chunks_exact_mut(head_dim).zip(z.chunks_exact(head_dim)) {
        let mean_sq: f32 = o_h.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for ((ov, &zv), &wv) in o_h.iter_mut().zip(z_h.iter()).zip(norm_weight.iter()) {
            *ov = (*ov * inv * wv) * silu(zv);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deltanet_constant_state_and_zeroize() {
        let cfg = GatedDeltaNetConfig {
            num_heads: 2,
            head_dim: 4,
            conv_kernel: 4,
            rms_eps: 1e-6,
        };
        let mut st = GatedDeltaNetState::new(cfg);
        let init_bytes = st.memory_bytes();
        let q = vec![0.25f32; 8];
        let k = vec![0.5f32; 8];
        let v = vec![1.0f32; 8];
        let a_raw = vec![0.0f32; 2];
        let b_raw = vec![0.5f32; 2];
        let a_log = vec![-1.0f32; 2];
        let dt_bias = vec![0.0f32; 2];
        let mut out = vec![0.0f32; 8];

        for _ in 0..16 {
            deltanet_recurrent_step(
                &mut st, &q, &k, &v, &a_raw, &b_raw, &a_log, &dt_bias, &mut out,
            );
        }
        // State size never grows with sequence length.
        assert_eq!(st.memory_bytes(), init_bytes);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(st.state.iter().any(|&x| x != 0.0));

        st.clear();
        assert!(st.state.iter().all(|&x| x == 0.0));
        assert!(st.conv_state.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_causal_conv1d_silu_step_and_gated_norm() {
        let conv_dim = 2;
        let ksz = 3;
        let mut state = vec![0.0f32; conv_dim * (ksz - 1)];
        let w = vec![1.0f32; conv_dim * ksz];
        let mut out = vec![0.0f32; conv_dim];

        causal_conv1d_silu_step(&[1.0, 2.0], &mut state, &w, None, conv_dim, ksz, &mut out);
        assert!((out[0] - silu(1.0)).abs() < 1e-5);
        assert!((out[1] - silu(2.0)).abs() < 1e-5);

        causal_conv1d_silu_step(&[1.0, 1.0], &mut state, &w, None, conv_dim, ksz, &mut out);
        // sum of [0, 1, 1] = 2 for ch 0; [0, 2, 1] = 3 for ch 1
        assert!((out[0] - silu(2.0)).abs() < 1e-5);
        assert!((out[1] - silu(3.0)).abs() < 1e-5);

        let mut o = vec![1.0f32, -1.0, 2.0, -2.0];
        let z = vec![0.0f32; 4];
        let nw = vec![1.0f32; 2];
        gated_rmsnorm_inplace(&mut o, &z, &nw, 2, 1e-6);
        assert!(o.iter().all(|v| v.is_finite() && *v == 0.0));
    }
}
