//! Pure-Rust zero-dependency Speech/Audio frontend (`--features audio`).
//!
//! Includes RIFF/WAVE PCM16/F32 decoding, mono linear resampling, Hann windowing,
//! in-place Radix-2 Cooley-Tukey FFT, and Log-Mel filterbank extraction (`Whisper`/`Audio-LM`).

use std::f32::consts::PI;

/// Decodes a RIFF/WAVE buffer (PCM 16-bit integer or IEEE 32-bit float) into mono `f32` samples
/// in `[-1.0, 1.0]` along with its sample rate in Hz.
pub fn decode_wav_pcm_f32(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid WAV header".to_string());
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos = pos.checked_add(8).ok_or("WAV offset overflow")?;
        let chunk_end = pos.checked_add(size).ok_or("WAV chunk overflow")?;
        if chunk_end > bytes.len() {
            return Err("truncated WAV chunk".to_string());
        }
        match id {
            b"fmt " if size >= 16 => {
                audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
                sample_rate = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]);
                bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            }
            b"data" => {
                data_slice = Some(&bytes[pos..chunk_end]);
                break;
            }
            _ => {}
        }
        pos = chunk_end
            .checked_add(size & 1)
            .ok_or("WAV padding overflow")?;
    }

    let data = data_slice.ok_or("WAV missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid WAV channels or sample rate".to_string());
    }
    let ch = channels as usize;
    let samples = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 2;
                    let v = i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0;
                    acc += v;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 4;
                    let v = f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    acc += if v.is_finite() { v } else { 0.0 };
                }
                out.push(acc / ch as f32);
            }
            out
        }
        _ => return Err("unsupported WAV format (expected PCM16 or IEEE F32)".to_string()),
    };
    Ok((samples, sample_rate))
}

/// Resamples mono PCM audio from `src_hz` to `dst_hz` using linear interpolation.
pub fn resample_linear(samples: &[f32], src_hz: u32, dst_hz: u32) -> Vec<f32> {
    if samples.is_empty() || src_hz == 0 || dst_hz == 0 || src_hz == dst_hz {
        return samples.to_vec();
    }
    let ratio = (src_hz as f64) / (dst_hz as f64);
    let out_len = ((samples.len() as f64) / ratio)
        .round()
        .clamp(1.0, 64_000_000.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] + (samples[next] - samples[idx]) * frac);
    }
    out
}

/// In-place iterative Radix-2 Cooley-Tukey FFT (`len` must be a power of 2).
pub fn radix2_fft_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    if n <= 1 || !n.is_power_of_two() || im.len() != n {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let (wlen_sin, wlen_cos) = ang.sin_cos();
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let vr = re[start + k + half] * wr - im[start + k + half] * wi;
                let vi = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_re + vr;
                im[start + k] = u_im + vi;
                re[start + k + half] = u_re - vr;
                im[start + k + half] = u_im - vi;
                let next_wr = wr * wlen_cos - wi * wlen_sin;
                wi = wr * wlen_sin + wi * wlen_cos;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Computes a row-major `[n_frames, n_mels]` log-Mel spectrogram from mono PCM audio.
pub fn compute_log_mel_spectrogram(
    samples: &[f32],
    sample_rate: u32,
    n_mels: usize,
    n_fft: usize,
    hop_len: usize,
) -> (Vec<f32>, usize) {
    if samples.len() < n_fft || n_mels == 0 || !n_fft.is_power_of_two() || hop_len == 0 {
        return (Vec::new(), 0);
    }
    let n_bins = n_fft / 2 + 1;
    let window: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n_fft as f32).cos()))
        .collect();
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(sample_rate as f32 * 0.5);
    let mel_pts: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * (i as f32) / (n_mels + 1) as f32))
        .collect();
    let bin_hz = sample_rate as f32 / n_fft as f32;

    let n_frames = (samples.len() - n_fft) / hop_len + 1;
    let mut out = vec![0.0f32; n_frames * n_mels];
    let mut re = vec![0.0f32; n_fft];
    let mut im = vec![0.0f32; n_fft];
    let mut power = vec![0.0f32; n_bins];

    for f in 0..n_frames {
        let start = f * hop_len;
        for i in 0..n_fft {
            re[i] = samples[start + i] * window[i];
            im[i] = 0.0;
        }
        radix2_fft_inplace(&mut re, &mut im);
        for (b, p) in power.iter_mut().enumerate() {
            *p = re[b] * re[b] + im[b] * im[b];
        }
        let dst = &mut out[f * n_mels..(f + 1) * n_mels];
        for m in 0..n_mels {
            let f_lo = mel_pts[m];
            let f_mid = mel_pts[m + 1];
            let f_hi = mel_pts[m + 2];
            let mut acc = 0.0f32;
            for (b, &p) in power.iter().enumerate() {
                let hz = b as f32 * bin_hz;
                if hz >= f_lo && hz <= f_mid && f_mid > f_lo {
                    acc += p * ((hz - f_lo) / (f_mid - f_lo));
                } else if hz > f_mid && hz <= f_hi && f_hi > f_mid {
                    acc += p * ((f_hi - hz) / (f_hi - f_mid));
                }
            }
            dst[m] = acc.max(1e-10).log10();
        }
    }
    (out, n_frames)
}

#[inline]
fn gelu_approx(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0 / PI).sqrt() * (x + 0.044_715 * x * x * x)).tanh())
}

fn linear_proj(x: &[f32], w: &[f32], b: Option<&[f32]>, out_dim: usize, in_dim: usize) -> Vec<f32> {
    if in_dim == 0 || out_dim == 0 || w.len() < out_dim.saturating_mul(in_dim) {
        return Vec::new();
    }
    let mut out = vec![0.0f32; out_dim];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut s = row.iter().zip(x).map(|(&a, &c)| a * c).sum::<f32>();
        if let Some(bias) = b
            && let Some(&bv) = bias.get(r)
        {
            s += bv;
        }
        *dst = s;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv1d_gelu(
    input: &[f32],
    in_frames: usize,
    in_ch: usize,
    w: &[f32],
    b: Option<&[f32]>,
    out_ch: usize,
    ksize: usize,
    stride: usize,
) -> (Vec<f32>, usize) {
    if in_frames == 0 || in_ch == 0 || out_ch == 0 || ksize == 0 || stride == 0 {
        return (Vec::new(), 0);
    }
    let Some(need_in) = in_frames.checked_mul(in_ch) else {
        return (Vec::new(), 0);
    };
    let Some(need_w) = out_ch.checked_mul(in_ch).and_then(|v| v.checked_mul(ksize)) else {
        return (Vec::new(), 0);
    };
    if input.len() < need_in || w.len() < need_w {
        return (Vec::new(), 0);
    }
    let pad = ksize / 2;
    let Some(padded) = pad.checked_mul(2).and_then(|p| in_frames.checked_add(p)) else {
        return (Vec::new(), 0);
    };
    if padded < ksize {
        return (Vec::new(), 0);
    }
    let out_frames = (padded - ksize) / stride + 1;
    let Some(out_len) = out_frames.checked_mul(out_ch) else {
        return (Vec::new(), 0);
    };
    let mut out = vec![0.0f32; out_len];
    for t_out in 0..out_frames {
        for oc in 0..out_ch {
            let mut acc = b.and_then(|bv| bv.get(oc).copied()).unwrap_or(0.0);
            for ic in 0..in_ch {
                let kbase = (oc * in_ch + ic) * ksize;
                for k in 0..ksize {
                    let ti = t_out * stride + k;
                    if ti >= pad && ti - pad < in_frames {
                        acc += input[(ti - pad) * in_ch + ic] * w[kbase + k];
                    }
                }
            }
            out[t_out * out_ch + oc] = gelu_approx(acc);
        }
    }
    (out, out_frames)
}

fn softmax_stable_inplace(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in scores.iter() {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        scores.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for v in scores.iter_mut() {
        if v.is_finite() {
            let e = (*v - max_v).exp();
            let e = if e.is_finite() { e } else { 0.0 };
            *v = e;
            sum += e;
        } else {
            *v = 0.0;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in scores.iter_mut() {
            *v *= inv;
        }
    } else {
        scores.fill(0.0);
    }
}

fn apply_layernorm_checked(
    x: &mut [f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    eps: f32,
) -> Result<(), String> {
    if x.is_empty() {
        return Err("layernorm input must be non-empty".to_string());
    }
    if gamma.len() != x.len() {
        return Err(format!(
            "layernorm weight mismatch: got {}, expected {}",
            gamma.len(),
            x.len()
        ));
    }
    if let Some(b) = beta
        && b.len() != x.len()
    {
        return Err(format!(
            "layernorm bias mismatch: got {}, expected {}",
            b.len(),
            x.len()
        ));
    }
    crate::cpu_engine::layernorm_inplace(x, gamma, beta, eps);
    for v in x.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    Ok(())
}

fn linear_seq_checked(
    x: &[f32],
    seq_len: usize,
    w: &[f32],
    b: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, String> {
    if seq_len == 0 || in_dim == 0 || out_dim == 0 {
        return Err("linear dimensions must be non-zero".to_string());
    }
    let need_x = seq_len
        .checked_mul(in_dim)
        .ok_or_else(|| "linear input size overflow".to_string())?;
    let need_w = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| "linear weight size overflow".to_string())?;
    let out_len = seq_len
        .checked_mul(out_dim)
        .ok_or_else(|| "linear output size overflow".to_string())?;
    if x.len() != need_x {
        return Err(format!(
            "linear input mismatch: got {}, expected {}",
            x.len(),
            need_x
        ));
    }
    if w.len() != need_w {
        return Err(format!(
            "linear weight mismatch: got {}, expected {}",
            w.len(),
            need_w
        ));
    }
    if let Some(bias) = b
        && bias.len() != out_dim
    {
        return Err(format!(
            "linear bias mismatch: got {}, expected {}",
            bias.len(),
            out_dim
        ));
    }
    let mut out = vec![0.0f32; out_len];
    for t in 0..seq_len {
        let row_x = &x[t * in_dim..(t + 1) * in_dim];
        let row_out = &mut out[t * out_dim..(t + 1) * out_dim];
        for (r, dst) in row_out.iter_mut().enumerate() {
            let row_w = &w[r * in_dim..(r + 1) * in_dim];
            let mut s = row_w.iter().zip(row_x).map(|(&a, &c)| a * c).sum::<f32>();
            if let Some(bias) = b {
                s += bias[r];
            }
            *dst = if s.is_finite() { s } else { 0.0 };
        }
    }
    Ok(out)
}

fn validate_norm_params(
    d_model: usize,
    w: &[f32],
    b: Option<&[f32]>,
    name: &str,
) -> Result<(), String> {
    if w.len() != d_model {
        return Err(format!(
            "{name} weight mismatch: got {}, expected {d_model}",
            w.len()
        ));
    }
    if let Some(bv) = b
        && bv.len() != d_model
    {
        return Err(format!(
            "{name} bias mismatch: got {}, expected {d_model}",
            bv.len()
        ));
    }
    Ok(())
}

/// Multi-head attention projections used by Whisper encoder and decoder layers.
#[derive(Debug, Clone)]
pub struct WhisperAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub q_proj_w: Vec<f32>,
    pub q_proj_b: Option<Vec<f32>>,
    pub k_proj_w: Vec<f32>,
    pub k_proj_b: Option<Vec<f32>>,
    pub v_proj_w: Vec<f32>,
    pub v_proj_b: Option<Vec<f32>>,
    pub out_proj_w: Vec<f32>,
    pub out_proj_b: Option<Vec<f32>>,
}

impl WhisperAttention {
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model == 0 || self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            return Err(format!(
                "invalid attention dims: d_model={}, n_heads={}",
                self.d_model, self.n_heads
            ));
        }
        let need_w = self
            .d_model
            .checked_mul(self.d_model)
            .ok_or_else(|| "attention weight size overflow".to_string())?;
        for (name, w, b) in [
            ("q_proj", &self.q_proj_w, &self.q_proj_b),
            ("k_proj", &self.k_proj_w, &self.k_proj_b),
            ("v_proj", &self.v_proj_w, &self.v_proj_b),
            ("out_proj", &self.out_proj_w, &self.out_proj_b),
        ] {
            if w.len() != need_w {
                return Err(format!(
                    "{name}.weight mismatch: got {}, expected {need_w}",
                    w.len()
                ));
            }
            if let Some(bv) = b
                && bv.len() != self.d_model
            {
                return Err(format!(
                    "{name}.bias mismatch: got {}, expected {}",
                    bv.len(),
                    self.d_model
                ));
            }
        }
        Ok(())
    }

    pub fn forward(
        &self,
        q_in: &[f32],
        q_len: usize,
        kv_in: &[f32],
        kv_len: usize,
        causal: bool,
    ) -> Result<Vec<f32>, String> {
        self.validate()?;
        let d = self.d_model;
        let head_dim = d / self.n_heads;
        let q = linear_seq_checked(q_in, q_len, &self.q_proj_w, self.q_proj_b.as_deref(), d, d)?;
        let k = linear_seq_checked(
            kv_in,
            kv_len,
            &self.k_proj_w,
            self.k_proj_b.as_deref(),
            d,
            d,
        )?;
        let v = linear_seq_checked(
            kv_in,
            kv_len,
            &self.v_proj_w,
            self.v_proj_b.as_deref(),
            d,
            d,
        )?;

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut ctx = vec![0.0f32; q_len * d];
        let mut scores = vec![0.0f32; kv_len];

        for h in 0..self.n_heads {
            let h_off = h * head_dim;
            for t in 0..q_len {
                let q_slice = &q[t * d + h_off..t * d + h_off + head_dim];
                for (s, dst) in scores.iter_mut().enumerate() {
                    if causal && s > t {
                        *dst = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_slice = &k[s * d + h_off..s * d + h_off + head_dim];
                    let dot = q_slice
                        .iter()
                        .zip(k_slice)
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * scale;
                    *dst = if dot.is_finite() {
                        dot
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                softmax_stable_inplace(&mut scores);
                let out_slice = &mut ctx[t * d + h_off..t * d + h_off + head_dim];
                for (s, &w) in scores.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let v_slice = &v[s * d + h_off..s * d + h_off + head_dim];
                    for (dst, &vv) in out_slice.iter_mut().zip(v_slice) {
                        *dst += w * vv;
                    }
                }
            }
        }
        linear_seq_checked(
            &ctx,
            q_len,
            &self.out_proj_w,
            self.out_proj_b.as_deref(),
            d,
            d,
        )
    }
}

/// Pre-norm Whisper encoder transformer block:
/// `LayerNorm -> MHA self-attention -> residual -> LayerNorm -> GELU FFN -> residual`.
#[derive(Debug, Clone)]
pub struct WhisperEncoderLayer {
    pub d_model: usize,
    pub ffn_dim: usize,
    pub self_attn_norm_w: Vec<f32>,
    pub self_attn_norm_b: Option<Vec<f32>>,
    pub self_attn: WhisperAttention,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Option<Vec<f32>>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Option<Vec<f32>>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Option<Vec<f32>>,
}

impl WhisperEncoderLayer {
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model == 0 || self.ffn_dim == 0 {
            return Err("encoder layer dimensions must be non-zero".to_string());
        }
        if self.self_attn.d_model != self.d_model {
            return Err("encoder layer self_attn d_model mismatch".to_string());
        }
        validate_norm_params(
            self.d_model,
            &self.self_attn_norm_w,
            self.self_attn_norm_b.as_deref(),
            "encoder.self_attn_layer_norm",
        )?;
        validate_norm_params(
            self.d_model,
            &self.final_norm_w,
            self.final_norm_b.as_deref(),
            "encoder.final_layer_norm",
        )?;
        self.self_attn.validate()?;
        let need_ffn = self
            .d_model
            .checked_mul(self.ffn_dim)
            .ok_or_else(|| "encoder FFN size overflow".to_string())?;
        if self.fc1_w.len() != need_ffn || self.fc2_w.len() != need_ffn {
            return Err("encoder FFN weight shape mismatch".to_string());
        }
        if let Some(ref b) = self.fc1_b
            && b.len() != self.ffn_dim
        {
            return Err("encoder fc1 bias shape mismatch".to_string());
        }
        if let Some(ref b) = self.fc2_b
            && b.len() != self.d_model
        {
            return Err("encoder fc2 bias shape mismatch".to_string());
        }
        Ok(())
    }

    pub fn forward(&self, hidden: &[f32], seq_len: usize) -> Result<Vec<f32>, String> {
        self.validate()?;
        let need = seq_len
            .checked_mul(self.d_model)
            .ok_or_else(|| "encoder hidden size overflow".to_string())?;
        if seq_len == 0 || hidden.len() != need {
            return Err(format!(
                "encoder hidden mismatch: got {}, expected {need}",
                hidden.len()
            ));
        }

        let mut x = hidden.to_vec();
        let mut normed = x.clone();
        for row in normed.chunks_exact_mut(self.d_model) {
            apply_layernorm_checked(
                row,
                &self.self_attn_norm_w,
                self.self_attn_norm_b.as_deref(),
                1e-5,
            )?;
        }
        let attn_out = self
            .self_attn
            .forward(&normed, seq_len, &normed, seq_len, false)?;
        for (dst, &av) in x.iter_mut().zip(&attn_out) {
            *dst = if (*dst + av).is_finite() {
                *dst + av
            } else {
                0.0
            };
        }

        normed.copy_from_slice(&x);
        for row in normed.chunks_exact_mut(self.d_model) {
            apply_layernorm_checked(row, &self.final_norm_w, self.final_norm_b.as_deref(), 1e-5)?;
        }
        let mut ff = linear_seq_checked(
            &normed,
            seq_len,
            &self.fc1_w,
            self.fc1_b.as_deref(),
            self.ffn_dim,
            self.d_model,
        )?;
        for v in &mut ff {
            let g = gelu_approx(*v);
            *v = if g.is_finite() { g } else { 0.0 };
        }
        let ff_out = linear_seq_checked(
            &ff,
            seq_len,
            &self.fc2_w,
            self.fc2_b.as_deref(),
            self.d_model,
            self.ffn_dim,
        )?;
        for (dst, &fv) in x.iter_mut().zip(&ff_out) {
            *dst = if (*dst + fv).is_finite() {
                *dst + fv
            } else {
                0.0
            };
        }
        Ok(x)
    }
}

/// Pre-norm Whisper decoder transformer block:
/// `LayerNorm -> causal MHA self-attention -> residual -> LayerNorm -> cross-attention -> residual -> LayerNorm -> GELU FFN -> residual`.
#[derive(Debug, Clone)]
pub struct WhisperDecoderLayer {
    pub d_model: usize,
    pub ffn_dim: usize,
    pub self_attn_norm_w: Vec<f32>,
    pub self_attn_norm_b: Option<Vec<f32>>,
    pub self_attn: WhisperAttention,
    pub encoder_attn_norm_w: Vec<f32>,
    pub encoder_attn_norm_b: Option<Vec<f32>>,
    pub encoder_attn: WhisperAttention,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Option<Vec<f32>>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Option<Vec<f32>>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Option<Vec<f32>>,
}

impl WhisperDecoderLayer {
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model == 0 || self.ffn_dim == 0 {
            return Err("decoder layer dimensions must be non-zero".to_string());
        }
        if self.self_attn.d_model != self.d_model || self.encoder_attn.d_model != self.d_model {
            return Err("decoder layer attention d_model mismatch".to_string());
        }
        validate_norm_params(
            self.d_model,
            &self.self_attn_norm_w,
            self.self_attn_norm_b.as_deref(),
            "decoder.self_attn_layer_norm",
        )?;
        validate_norm_params(
            self.d_model,
            &self.encoder_attn_norm_w,
            self.encoder_attn_norm_b.as_deref(),
            "decoder.encoder_attn_layer_norm",
        )?;
        validate_norm_params(
            self.d_model,
            &self.final_norm_w,
            self.final_norm_b.as_deref(),
            "decoder.final_layer_norm",
        )?;
        self.self_attn.validate()?;
        self.encoder_attn.validate()?;
        let need_ffn = self
            .d_model
            .checked_mul(self.ffn_dim)
            .ok_or_else(|| "decoder FFN size overflow".to_string())?;
        if self.fc1_w.len() != need_ffn || self.fc2_w.len() != need_ffn {
            return Err("decoder FFN weight shape mismatch".to_string());
        }
        if let Some(ref b) = self.fc1_b
            && b.len() != self.ffn_dim
        {
            return Err("decoder fc1 bias shape mismatch".to_string());
        }
        if let Some(ref b) = self.fc2_b
            && b.len() != self.d_model
        {
            return Err("decoder fc2 bias shape mismatch".to_string());
        }
        Ok(())
    }

    pub fn forward(
        &self,
        hidden: &[f32],
        dec_len: usize,
        encoder_out: &[f32],
        enc_len: usize,
    ) -> Result<Vec<f32>, String> {
        self.validate()?;
        let need_dec = dec_len
            .checked_mul(self.d_model)
            .ok_or_else(|| "decoder hidden size overflow".to_string())?;
        let need_enc = enc_len
            .checked_mul(self.d_model)
            .ok_or_else(|| "encoder context size overflow".to_string())?;
        if dec_len == 0 || hidden.len() != need_dec {
            return Err(format!(
                "decoder hidden mismatch: got {}, expected {need_dec}",
                hidden.len()
            ));
        }
        if enc_len == 0 || encoder_out.len() != need_enc {
            return Err(format!(
                "decoder encoder_out mismatch: got {}, expected {need_enc}",
                encoder_out.len()
            ));
        }

        let mut x = hidden.to_vec();
        let mut normed = x.clone();
        for row in normed.chunks_exact_mut(self.d_model) {
            apply_layernorm_checked(
                row,
                &self.self_attn_norm_w,
                self.self_attn_norm_b.as_deref(),
                1e-5,
            )?;
        }
        let sa_out = self
            .self_attn
            .forward(&normed, dec_len, &normed, dec_len, true)?;
        for (dst, &av) in x.iter_mut().zip(&sa_out) {
            *dst = if (*dst + av).is_finite() {
                *dst + av
            } else {
                0.0
            };
        }

        normed.copy_from_slice(&x);
        for row in normed.chunks_exact_mut(self.d_model) {
            apply_layernorm_checked(
                row,
                &self.encoder_attn_norm_w,
                self.encoder_attn_norm_b.as_deref(),
                1e-5,
            )?;
        }
        let ca_out = self
            .encoder_attn
            .forward(&normed, dec_len, encoder_out, enc_len, false)?;
        for (dst, &cv) in x.iter_mut().zip(&ca_out) {
            *dst = if (*dst + cv).is_finite() {
                *dst + cv
            } else {
                0.0
            };
        }

        normed.copy_from_slice(&x);
        for row in normed.chunks_exact_mut(self.d_model) {
            apply_layernorm_checked(row, &self.final_norm_w, self.final_norm_b.as_deref(), 1e-5)?;
        }
        let mut ff = linear_seq_checked(
            &normed,
            dec_len,
            &self.fc1_w,
            self.fc1_b.as_deref(),
            self.ffn_dim,
            self.d_model,
        )?;
        for v in &mut ff {
            let g = gelu_approx(*v);
            *v = if g.is_finite() { g } else { 0.0 };
        }
        let ff_out = linear_seq_checked(
            &ff,
            dec_len,
            &self.fc2_w,
            self.fc2_b.as_deref(),
            self.d_model,
            self.ffn_dim,
        )?;
        for (dst, &fv) in x.iter_mut().zip(&ff_out) {
            *dst = if (*dst + fv).is_finite() {
                *dst + fv
            } else {
                0.0
            };
        }
        Ok(x)
    }
}

fn infer_whisper_heads(d_model: usize) -> usize {
    if d_model >= 64 && d_model.is_multiple_of(64) {
        d_model / 64
    } else {
        1
    }
}

/// Pure-Rust Whisper encoder-decoder loaded from SafeTensors.
/// Executes the acoustic Conv1d stem, multi-layer encoder self-attention/FFN blocks
/// (when present), multi-layer causal decoder self-attention + cross-attention/FFN blocks
/// (when present), and greedy projection.
pub struct WhisperModel {
    pub d_model: usize,
    pub n_mels: usize,
    pub vocab: usize,
    conv1_w: Vec<f32>,
    conv1_b: Option<Vec<f32>>,
    conv1_k: usize,
    conv2_w: Vec<f32>,
    conv2_b: Option<Vec<f32>>,
    conv2_k: usize,
    enc_pos: Option<Vec<f32>>,
    pub encoder_layers: Vec<WhisperEncoderLayer>,
    enc_norm: Option<(Vec<f32>, Option<Vec<f32>>)>,
    dec_embed: Vec<f32>,
    dec_pos: Option<Vec<f32>>,
    pub decoder_layers: Vec<WhisperDecoderLayer>,
    dec_norm: Option<(Vec<f32>, Option<Vec<f32>>)>,
    proj_out: Option<Vec<f32>>,
    pub bos_token: u32,
    pub eos_token: u32,
}

impl WhisperModel {
    /// Checks whether the loaded model metadata exposes Whisper encoder-decoder tensors.
    pub fn is_whisper_loader(loader: &dyn oktin_loader::ModelFormatLoader) -> bool {
        let entries = loader.tensor_entries();
        entries
            .iter()
            .any(|e| e.name == "model.encoder.conv1.weight" || e.name == "encoder.conv1.weight")
            && entries.iter().any(|e| {
                e.name == "model.decoder.embed_tokens.weight"
                    || e.name == "decoder.embed_tokens.weight"
            })
    }

    /// Loads a pure-Rust [`WhisperModel`] from `loader`.
    pub fn from_loader(loader: &dyn oktin_loader::ModelFormatLoader) -> Result<Self, String> {
        let entries = loader.tensor_entries();
        let find = |cands: &[&str]| -> Option<oktin_loader::TensorEntry> {
            cands
                .iter()
                .find_map(|c| entries.iter().find(|e| e.name == *c).cloned())
        };
        let load_f32 = |e: &oktin_loader::TensorEntry| -> Result<Vec<f32>, String> {
            let bytes = loader
                .weights_slice(&e.name)
                .map_err(|err| format!("read {}: {err}", e.name))?;
            crate::cpu_engine::decode_tensor_to_f32(&e.name, e.dtype, bytes)
        };
        let load_opt =
            |cands: &[&str]| -> Option<Vec<f32>> { find(cands).and_then(|e| load_f32(&e).ok()) };

        let c1e = find(&["model.encoder.conv1.weight", "encoder.conv1.weight"])
            .ok_or_else(|| "missing whisper encoder conv1.weight".to_string())?;
        if c1e.shape.len() != 3 {
            return Err("whisper conv1.weight must be 3D [d_model, n_mels, k]".to_string());
        }
        let (d_model, n_mels, conv1_k) = (c1e.shape[0], c1e.shape[1], c1e.shape[2]);
        if d_model == 0 || n_mels == 0 || conv1_k == 0 {
            return Err("whisper conv1.weight dimensions must be non-zero".to_string());
        }
        let conv1_w = load_f32(&c1e)?;
        let conv1_need = d_model
            .checked_mul(n_mels)
            .and_then(|v| v.checked_mul(conv1_k))
            .ok_or_else(|| "whisper conv1.weight size overflow".to_string())?;
        if conv1_w.len() < conv1_need {
            return Err("whisper conv1.weight buffer truncated".to_string());
        }
        let conv1_b = load_opt(&["model.encoder.conv1.bias", "encoder.conv1.bias"]);

        let c2e = find(&["model.encoder.conv2.weight", "encoder.conv2.weight"])
            .ok_or_else(|| "missing whisper encoder conv2.weight".to_string())?;
        if c2e.shape.len() != 3 || c2e.shape[0] != d_model || c2e.shape[1] != d_model {
            return Err("whisper conv2.weight shape mismatch".to_string());
        }
        let conv2_k = c2e.shape[2];
        if conv2_k == 0 {
            return Err("whisper conv2.weight kernel size must be non-zero".to_string());
        }
        let conv2_w = load_f32(&c2e)?;
        let conv2_need = d_model
            .checked_mul(d_model)
            .and_then(|v| v.checked_mul(conv2_k))
            .ok_or_else(|| "whisper conv2.weight size overflow".to_string())?;
        if conv2_w.len() < conv2_need {
            return Err("whisper conv2.weight buffer truncated".to_string());
        }
        let conv2_b = load_opt(&["model.encoder.conv2.bias", "encoder.conv2.bias"]);

        let dee = find(&[
            "model.decoder.embed_tokens.weight",
            "decoder.embed_tokens.weight",
        ])
        .ok_or_else(|| "missing whisper decoder embed_tokens.weight".to_string())?;
        if dee.shape.len() != 2 || dee.shape[1] != d_model || dee.shape[0] == 0 {
            return Err("whisper decoder embed_tokens.weight shape mismatch".to_string());
        }
        let vocab = dee.shape[0];
        let dec_embed = load_f32(&dee)?;
        let dec_need = vocab
            .checked_mul(d_model)
            .ok_or_else(|| "whisper decoder embed_tokens.weight size overflow".to_string())?;
        if dec_embed.len() < dec_need {
            return Err("whisper decoder embed_tokens.weight buffer truncated".to_string());
        }
        let enc_pos = load_opt(&[
            "model.encoder.embed_positions.weight",
            "encoder.embed_positions.weight",
        ]);
        let dec_pos = load_opt(&[
            "model.decoder.embed_positions.weight",
            "decoder.embed_positions.weight",
        ]);
        let enc_norm = load_opt(&[
            "model.encoder.layer_norm.weight",
            "encoder.layer_norm.weight",
        ])
        .filter(|w| w.len() == d_model)
        .map(|w| {
            let b = load_opt(&["model.encoder.layer_norm.bias", "encoder.layer_norm.bias"])
                .filter(|bv| bv.len() == d_model);
            (w, b)
        });
        let dec_norm = load_opt(&[
            "model.decoder.layer_norm.weight",
            "decoder.layer_norm.weight",
        ])
        .filter(|w| w.len() == d_model)
        .map(|w| {
            let b = load_opt(&["model.decoder.layer_norm.bias", "decoder.layer_norm.bias"])
                .filter(|bv| bv.len() == d_model);
            (w, b)
        });
        let proj_out = load_opt(&["proj_out.weight", "model.decoder.proj_out.weight"]);
        if let Some(ref po) = proj_out
            && po.len() < dec_need
        {
            return Err("whisper proj_out.weight shape mismatch".to_string());
        }

        let load_attn = |prefix: &str, n_heads: usize| -> Result<WhisperAttention, String> {
            let load_pair = |proj: &str| -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
                let c1w = format!("model.{prefix}.{proj}.weight");
                let c2w = format!("{prefix}.{proj}.weight");
                let we = find(&[c1w.as_str(), c2w.as_str()])
                    .ok_or_else(|| format!("missing {prefix}.{proj}.weight"))?;
                if we.shape.len() != 2 || we.shape[0] != d_model || we.shape[1] != d_model {
                    return Err(format!("{prefix}.{proj}.weight shape mismatch"));
                }
                let w = load_f32(&we)?;
                let c1b = format!("model.{prefix}.{proj}.bias");
                let c2b = format!("{prefix}.{proj}.bias");
                let b = find(&[c1b.as_str(), c2b.as_str()])
                    .map(|be| load_f32(&be))
                    .transpose()?;
                Ok((w, b))
            };
            let (q_proj_w, q_proj_b) = load_pair("q_proj")?;
            let (k_proj_w, k_proj_b) = load_pair("k_proj")?;
            let (v_proj_w, v_proj_b) = load_pair("v_proj")?;
            let (out_proj_w, out_proj_b) = load_pair("out_proj")?;
            let attn = WhisperAttention {
                d_model,
                n_heads,
                q_proj_w,
                q_proj_b,
                k_proj_w,
                k_proj_b,
                v_proj_w,
                v_proj_b,
                out_proj_w,
                out_proj_b,
            };
            attn.validate()?;
            Ok(attn)
        };
        let load_norm_pair = |prefix: &str| -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
            let c1w = format!("model.{prefix}.weight");
            let c2w = format!("{prefix}.weight");
            let we = find(&[c1w.as_str(), c2w.as_str()])
                .ok_or_else(|| format!("missing {prefix}.weight"))?;
            let w = load_f32(&we)?;
            let c1b = format!("model.{prefix}.bias");
            let c2b = format!("{prefix}.bias");
            let b = find(&[c1b.as_str(), c2b.as_str()])
                .map(|be| load_f32(&be))
                .transpose()?;
            validate_norm_params(d_model, &w, b.as_deref(), prefix)?;
            Ok((w, b))
        };
        struct FfnWeights {
            ffn_dim: usize,
            fc1_w: Vec<f32>,
            fc1_b: Option<Vec<f32>>,
            fc2_w: Vec<f32>,
            fc2_b: Option<Vec<f32>>,
        }
        let load_ffn = |prefix: &str| -> Result<FfnWeights, String> {
            let c1w = format!("model.{prefix}.fc1.weight");
            let c2w = format!("{prefix}.fc1.weight");
            let fc1e = find(&[c1w.as_str(), c2w.as_str()])
                .ok_or_else(|| format!("missing {prefix}.fc1.weight"))?;
            if fc1e.shape.len() != 2 || fc1e.shape[1] != d_model || fc1e.shape[0] == 0 {
                return Err(format!("{prefix}.fc1.weight shape mismatch"));
            }
            let ffn_dim = fc1e.shape[0];
            let fc1_w = load_f32(&fc1e)?;
            let c1b = format!("model.{prefix}.fc1.bias");
            let c2b = format!("{prefix}.fc1.bias");
            let fc1_b = find(&[c1b.as_str(), c2b.as_str()])
                .map(|be| load_f32(&be))
                .transpose()?;
            let c3w = format!("model.{prefix}.fc2.weight");
            let c4w = format!("{prefix}.fc2.weight");
            let fc2e = find(&[c3w.as_str(), c4w.as_str()])
                .ok_or_else(|| format!("missing {prefix}.fc2.weight"))?;
            if fc2e.shape.len() != 2 || fc2e.shape[0] != d_model || fc2e.shape[1] != ffn_dim {
                return Err(format!("{prefix}.fc2.weight shape mismatch"));
            }
            let fc2_w = load_f32(&fc2e)?;
            let c3b = format!("model.{prefix}.fc2.bias");
            let c4b = format!("{prefix}.fc2.bias");
            let fc2_b = find(&[c3b.as_str(), c4b.as_str()])
                .map(|be| load_f32(&be))
                .transpose()?;
            Ok(FfnWeights {
                ffn_dim,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            })
        };

        let n_heads = infer_whisper_heads(d_model);
        let mut encoder_layers = Vec::new();
        for idx in 0usize.. {
            let pfx = format!("encoder.layers.{idx}");
            let probe1 = format!("model.{pfx}.self_attn.q_proj.weight");
            let probe2 = format!("{pfx}.self_attn.q_proj.weight");
            if find(&[probe1.as_str(), probe2.as_str()]).is_none() {
                break;
            }
            let (self_attn_norm_w, self_attn_norm_b) =
                load_norm_pair(&format!("{pfx}.self_attn_layer_norm"))?;
            let self_attn = load_attn(&format!("{pfx}.self_attn"), n_heads)?;
            let (final_norm_w, final_norm_b) = load_norm_pair(&format!("{pfx}.final_layer_norm"))?;
            let ffn = load_ffn(&pfx)?;
            let layer = WhisperEncoderLayer {
                d_model,
                ffn_dim: ffn.ffn_dim,
                self_attn_norm_w,
                self_attn_norm_b,
                self_attn,
                final_norm_w,
                final_norm_b,
                fc1_w: ffn.fc1_w,
                fc1_b: ffn.fc1_b,
                fc2_w: ffn.fc2_w,
                fc2_b: ffn.fc2_b,
            };
            layer.validate()?;
            encoder_layers.push(layer);
        }

        let mut decoder_layers = Vec::new();
        for idx in 0usize.. {
            let pfx = format!("decoder.layers.{idx}");
            let probe1 = format!("model.{pfx}.self_attn.q_proj.weight");
            let probe2 = format!("{pfx}.self_attn.q_proj.weight");
            if find(&[probe1.as_str(), probe2.as_str()]).is_none() {
                break;
            }
            let (self_attn_norm_w, self_attn_norm_b) =
                load_norm_pair(&format!("{pfx}.self_attn_layer_norm"))?;
            let self_attn = load_attn(&format!("{pfx}.self_attn"), n_heads)?;
            let (encoder_attn_norm_w, encoder_attn_norm_b) =
                load_norm_pair(&format!("{pfx}.encoder_attn_layer_norm"))?;
            let encoder_attn = load_attn(&format!("{pfx}.encoder_attn"), n_heads)?;
            let (final_norm_w, final_norm_b) = load_norm_pair(&format!("{pfx}.final_layer_norm"))?;
            let ffn = load_ffn(&pfx)?;
            let layer = WhisperDecoderLayer {
                d_model,
                ffn_dim: ffn.ffn_dim,
                self_attn_norm_w,
                self_attn_norm_b,
                self_attn,
                encoder_attn_norm_w,
                encoder_attn_norm_b,
                encoder_attn,
                final_norm_w,
                final_norm_b,
                fc1_w: ffn.fc1_w,
                fc1_b: ffn.fc1_b,
                fc2_w: ffn.fc2_w,
                fc2_b: ffn.fc2_b,
            };
            layer.validate()?;
            decoder_layers.push(layer);
        }

        Ok(Self {
            d_model,
            n_mels,
            vocab,
            conv1_w,
            conv1_b,
            conv1_k,
            conv2_w,
            conv2_b,
            conv2_k,
            enc_pos,
            encoder_layers,
            enc_norm,
            dec_embed,
            dec_pos,
            decoder_layers,
            dec_norm,
            proj_out,
            bos_token: loader
                .metadata()
                .bos_token_id
                .unwrap_or(50258)
                .min(vocab.saturating_sub(1) as u32),
            eos_token: loader
                .metadata()
                .eos_token_id
                .unwrap_or(50257)
                .min(vocab.saturating_sub(1) as u32),
        })
    }

    /// Runs full `WAV -> resample(16kHz) -> log-Mel -> Conv1d + encoder layers -> decoder -> greedy tokens`.
    /// Zeroizes transient PCM and mel buffers when `zeroize` is true.
    pub fn transcribe_wav(
        &self,
        wav_bytes: &[u8],
        max_tokens: usize,
        zeroize: bool,
    ) -> Result<Vec<u32>, String> {
        if self.d_model == 0 || self.vocab == 0 || self.n_mels == 0 {
            return Err("invalid whisper model dimensions".to_string());
        }
        if max_tokens == 0 {
            return Ok(Vec::new());
        }
        struct ZeroizeVecOnDrop {
            buf: Vec<f32>,
            zeroize: bool,
        }
        impl std::ops::Deref for ZeroizeVecOnDrop {
            type Target = Vec<f32>;
            fn deref(&self) -> &Self::Target {
                &self.buf
            }
        }
        impl std::ops::DerefMut for ZeroizeVecOnDrop {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.buf
            }
        }
        impl Drop for ZeroizeVecOnDrop {
            fn drop(&mut self) {
                if self.zeroize {
                    oktin_protocol::zeroize_f32(&mut self.buf);
                }
            }
        }
        let (mut pcm, sr) = decode_wav_pcm_f32(wav_bytes)?;
        let mut pcm16 = if sr != 16000 {
            let r = resample_linear(&pcm, sr, 16000);
            if zeroize {
                oktin_protocol::zeroize_f32(&mut pcm);
            }
            r
        } else {
            pcm
        };
        let (mut mel, mel_frames) =
            compute_log_mel_spectrogram(&pcm16, 16000, self.n_mels, 256, 160);
        if zeroize {
            oktin_protocol::zeroize_f32(&mut pcm16);
        }
        if mel_frames == 0 {
            if zeroize {
                oktin_protocol::zeroize_f32(&mut mel);
            }
            return Err("audio too short for log-Mel spectrogram".to_string());
        }
        let (mut h1, f1) = conv1d_gelu(
            &mel,
            mel_frames,
            self.n_mels,
            &self.conv1_w,
            self.conv1_b.as_deref(),
            self.d_model,
            self.conv1_k,
            1,
        );
        if zeroize {
            oktin_protocol::zeroize_f32(&mut mel);
        }
        let (enc_buf, enc_frames) = conv1d_gelu(
            &h1,
            f1,
            self.d_model,
            &self.conv2_w,
            self.conv2_b.as_deref(),
            self.d_model,
            self.conv2_k,
            2,
        );
        if zeroize {
            oktin_protocol::zeroize_f32(&mut h1);
        }
        let mut enc = ZeroizeVecOnDrop {
            buf: enc_buf,
            zeroize,
        };
        if enc_frames == 0 {
            return Err("whisper encoder produced 0 frames".to_string());
        }
        if let Some(ref pos) = self.enc_pos {
            let n = enc.len().min(pos.len());
            for (dst, &pv) in enc[..n].iter_mut().zip(&pos[..n]) {
                *dst += pv;
            }
        }
        for layer in &self.encoder_layers {
            let next = layer.forward(&enc, enc_frames)?;
            if zeroize {
                oktin_protocol::zeroize_f32(&mut enc);
            }
            enc.buf = next;
        }
        if let Some((ref w, ref b)) = self.enc_norm {
            for row in enc.chunks_exact_mut(self.d_model) {
                apply_layernorm_checked(row, w, b.as_deref(), 1e-5)?;
            }
        }

        let head = self.proj_out.as_deref().unwrap_or(&self.dec_embed);
        let mut tokens = Vec::new();
        if !self.decoder_layers.is_empty() {
            let mut history = vec![self.bos_token as usize];
            for step in 0..max_tokens {
                let dec_len = history.len();
                let mut dec_h = ZeroizeVecOnDrop {
                    buf: vec![0.0f32; dec_len * self.d_model],
                    zeroize,
                };
                for (pos_idx, &tok) in history.iter().enumerate() {
                    if tok >= self.vocab {
                        return Err(format!(
                            "whisper token id {tok} out of bounds for vocab {}",
                            self.vocab
                        ));
                    }
                    let ebase = tok * self.d_model;
                    let dst = &mut dec_h[pos_idx * self.d_model..(pos_idx + 1) * self.d_model];
                    dst.copy_from_slice(&self.dec_embed[ebase..ebase + self.d_model]);
                    if let Some(ref pos) = self.dec_pos
                        && let Some(pbase) = pos_idx.checked_mul(self.d_model)
                        && let Some(pend) = pbase.checked_add(self.d_model)
                        && pend <= pos.len()
                    {
                        for (d, &pv) in dst.iter_mut().zip(&pos[pbase..pend]) {
                            *d += pv;
                        }
                    }
                }
                for layer in &self.decoder_layers {
                    let next = layer.forward(&dec_h, dec_len, &enc, enc_frames)?;
                    if zeroize {
                        oktin_protocol::zeroize_f32(&mut dec_h);
                    }
                    dec_h.buf = next;
                }
                let mut h = ZeroizeVecOnDrop {
                    buf: dec_h[(dec_len - 1) * self.d_model..].to_vec(),
                    zeroize,
                };
                drop(dec_h);
                if let Some((ref w, ref b)) = self.dec_norm {
                    apply_layernorm_checked(&mut h, w, b.as_deref(), 1e-5)?;
                }
                let mut logits = linear_proj(&h, head, None, self.vocab, self.d_model);
                let next = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(self.eos_token);
                if zeroize {
                    oktin_protocol::zeroize_f32(&mut logits);
                }
                drop(h);
                if next == self.eos_token && step > 0 {
                    break;
                }
                tokens.push(next);
                history.push(next as usize);
            }
            return Ok(tokens);
        }

        // Stem-only fallback when no decoder transformer layers are loaded.
        let mut ctx = ZeroizeVecOnDrop {
            buf: vec![0.0f32; self.d_model],
            zeroize,
        };
        for row in enc.chunks_exact(self.d_model) {
            for (c, &v) in ctx.iter_mut().zip(row) {
                *c += v;
            }
        }
        let inv_f = 1.0 / enc_frames as f32;
        for c in ctx.iter_mut() {
            *c *= inv_f;
        }
        let mut prev = self.bos_token as usize;
        for step in 0..max_tokens {
            if prev >= self.vocab {
                return Err(format!(
                    "whisper token id {prev} out of bounds for vocab {}",
                    self.vocab
                ));
            }
            let base = prev * self.d_model;
            let mut h = ZeroizeVecOnDrop {
                buf: self.dec_embed[base..base + self.d_model].to_vec(),
                zeroize,
            };
            for (dst, &cv) in h.iter_mut().zip(ctx.iter()) {
                *dst += cv;
            }
            if let Some(ref pos) = self.dec_pos
                && let Some(pbase) = step.checked_mul(self.d_model)
                && let Some(pend) = pbase.checked_add(self.d_model)
                && pend <= pos.len()
            {
                for (dst, &pv) in h.iter_mut().zip(&pos[pbase..pend]) {
                    *dst += pv;
                }
            }
            if let Some((ref w, ref b)) = self.dec_norm {
                apply_layernorm_checked(&mut h, w, b.as_deref(), 1e-5)?;
            }
            let mut logits = linear_proj(&h, head, None, self.vocab, self.d_model);
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(self.eos_token);
            if zeroize {
                oktin_protocol::zeroize_f32(&mut logits);
            }
            drop(h);
            if next == self.eos_token && step > 0 {
                break;
            }
            tokens.push(next);
            prev = next as usize;
        }
        Ok(tokens)
    }
}

#[cfg(all(test, feature = "audio"))]
mod tests {
    use super::*;

    fn make_attn(d_model: usize, n_heads: usize, seed: f32) -> WhisperAttention {
        let m = |off: f32| -> Vec<f32> {
            (0..d_model * d_model)
                .map(|i| (((i as f32 + seed + off) * 0.73).sin()) * 0.35)
                .collect()
        };
        WhisperAttention {
            d_model,
            n_heads,
            q_proj_w: m(0.1),
            q_proj_b: Some(vec![0.01; d_model]),
            k_proj_w: m(1.3),
            k_proj_b: None,
            v_proj_w: m(2.7),
            v_proj_b: Some(vec![-0.02; d_model]),
            out_proj_w: m(4.1),
            out_proj_b: Some(vec![0.0; d_model]),
        }
    }

    fn make_encoder_layer(d_model: usize, n_heads: usize, ffn_dim: usize) -> WhisperEncoderLayer {
        WhisperEncoderLayer {
            d_model,
            ffn_dim,
            self_attn_norm_w: vec![1.0; d_model],
            self_attn_norm_b: Some(vec![0.0; d_model]),
            self_attn: make_attn(d_model, n_heads, 0.5),
            final_norm_w: vec![1.0; d_model],
            final_norm_b: Some(vec![0.0; d_model]),
            fc1_w: (0..ffn_dim * d_model)
                .map(|i| (i as f32 * 0.41).cos() * 0.25)
                .collect(),
            fc1_b: Some(vec![0.05; ffn_dim]),
            fc2_w: (0..d_model * ffn_dim)
                .map(|i| (i as f32 * 0.59).sin() * 0.25)
                .collect(),
            fc2_b: Some(vec![-0.01; d_model]),
        }
    }

    fn make_decoder_layer(d_model: usize, n_heads: usize, ffn_dim: usize) -> WhisperDecoderLayer {
        WhisperDecoderLayer {
            d_model,
            ffn_dim,
            self_attn_norm_w: vec![1.0; d_model],
            self_attn_norm_b: Some(vec![0.0; d_model]),
            self_attn: make_attn(d_model, n_heads, 2.0),
            encoder_attn_norm_w: vec![1.0; d_model],
            encoder_attn_norm_b: Some(vec![0.0; d_model]),
            encoder_attn: make_attn(d_model, n_heads, 5.0),
            final_norm_w: vec![1.0; d_model],
            final_norm_b: Some(vec![0.0; d_model]),
            fc1_w: (0..ffn_dim * d_model)
                .map(|i| (i as f32 * 0.37).sin() * 0.25)
                .collect(),
            fc1_b: Some(vec![0.02; ffn_dim]),
            fc2_w: (0..d_model * ffn_dim)
                .map(|i| (i as f32 * 0.61).cos() * 0.25)
                .collect(),
            fc2_b: Some(vec![0.01; d_model]),
        }
    }

    fn make_test_wav(n_samples: usize) -> Vec<u8> {
        let mut wav = Vec::new();
        let data_len = (n_samples * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..n_samples {
            let s = ((2.0 * PI * 440.0 * i as f32 / 16000.0).sin() * 12000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    #[test]
    fn test_fft_and_log_mel_spectrogram() {
        let n_fft = 256;
        let sr = 16000;
        let samples: Vec<f32> = (0..1024)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let (mel, frames) = compute_log_mel_spectrogram(&samples, sr, 80, n_fft, 128);
        assert!(frames > 0);
        assert_eq!(mel.len(), frames * 80);
        assert!(mel.iter().all(|v| v.is_finite()));

        let resampled = resample_linear(&samples, 16000, 8000);
        assert!((resampled.len() as isize - 512).abs() <= 1);
    }

    #[test]
    fn test_wav_pcm16_decode() {
        let mut wav = Vec::new();
        let data_len = 8u32; // 4 mono i16 samples
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in [0i16, 16384, -16384, 32767] {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let (samples, sr) = decode_wav_pcm_f32(&wav).expect("wav decode");
        assert_eq!(sr, 16000);
        assert_eq!(samples.len(), 4);
        assert!((samples[1] - 0.5).abs() < 1e-3);

        let mut bad_ch = wav.clone();
        bad_ch[22..24].copy_from_slice(&0u16.to_le_bytes());
        assert!(decode_wav_pcm_f32(&bad_ch).is_err());

        let mut bad_sr = wav;
        bad_sr[24..28].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_wav_pcm_f32(&bad_sr).is_err());
    }

    #[test]
    fn test_whisper_model_transcribe_wav_e2e() {
        let wav = make_test_wav(640);
        let wm = WhisperModel {
            d_model: 4,
            n_mels: 8,
            vocab: 6,
            conv1_w: vec![0.05; 4 * 8 * 3],
            conv1_b: Some(vec![0.0; 4]),
            conv1_k: 3,
            conv2_w: vec![0.05; 4 * 4 * 3],
            conv2_b: Some(vec![0.0; 4]),
            conv2_k: 3,
            enc_pos: None,
            encoder_layers: Vec::new(),
            enc_norm: Some((vec![1.0; 4], None)),
            dec_embed: (0..24).map(|i| (i as f32) * 0.05).collect(),
            dec_pos: None,
            decoder_layers: Vec::new(),
            dec_norm: Some((vec![1.0; 4], None)),
            proj_out: None,
            bos_token: 0,
            eos_token: 5,
        };
        let toks = wm.transcribe_wav(&wav, 4, true).expect("transcribe");
        assert!(!toks.is_empty());
        assert!(toks.len() <= 4);
    }

    #[test]
    fn test_whisper_encoder_decoder_layers_e2e_and_causal_mask() {
        let d_model = 4usize;
        let n_heads = 2usize;
        let ffn_dim = 8usize;
        let enc_layer = make_encoder_layer(d_model, n_heads, ffn_dim);
        let dec_layer = make_decoder_layer(d_model, n_heads, ffn_dim);

        let enc_in: Vec<f32> = (0..3 * d_model)
            .map(|i| ((i as f32 + 1.0) * 0.31).sin())
            .collect();
        let enc_out = enc_layer.forward(&enc_in, 3).expect("encoder forward");
        assert_eq!(enc_out.len(), 3 * d_model);
        assert!(enc_out.iter().all(|v| v.is_finite()));
        assert!(enc_out.iter().any(|&v| v.abs() > 1e-4));

        let dec_in_a: Vec<f32> = (0..3 * d_model)
            .map(|i| ((i as f32 + 2.0) * 0.47).cos())
            .collect();
        let mut dec_in_b = dec_in_a.clone();
        // Perturb only token index 2 (future token relative to indices 0 and 1).
        for v in &mut dec_in_b[2 * d_model..] {
            *v += 3.5;
        }

        let dec_out_a = dec_layer
            .forward(&dec_in_a, 3, &enc_out, 3)
            .expect("decoder forward a");
        let dec_out_b = dec_layer
            .forward(&dec_in_b, 3, &enc_out, 3)
            .expect("decoder forward b");
        assert_eq!(dec_out_a.len(), 3 * d_model);
        assert!(dec_out_a.iter().all(|v| v.is_finite()));
        assert!(dec_out_b.iter().all(|v| v.is_finite()));
        assert!(dec_out_a.iter().any(|&v| v.abs() > 1e-4));

        // Causal mask: positions 0 and 1 must be invariant to changes at position 2.
        for i in 0..2 * d_model {
            assert!(
                (dec_out_a[i] - dec_out_b[i]).abs() < 1e-6,
                "causal leak at index {i}: {} vs {}",
                dec_out_a[i],
                dec_out_b[i]
            );
        }
        // Position 2 must reflect its perturbed input.
        assert!(
            dec_out_a[2 * d_model..]
                .iter()
                .zip(&dec_out_b[2 * d_model..])
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "decoder ignored perturbed current token"
        );

        // Full 1-layer WhisperModel E2E forward via transcribe_wav.
        let wav = make_test_wav(640);
        let wm = WhisperModel {
            d_model,
            n_mels: 8,
            vocab: 6,
            conv1_w: vec![0.05; d_model * 8 * 3],
            conv1_b: Some(vec![0.0; d_model]),
            conv1_k: 3,
            conv2_w: vec![0.05; d_model * d_model * 3],
            conv2_b: Some(vec![0.0; d_model]),
            conv2_k: 3,
            enc_pos: None,
            encoder_layers: vec![enc_layer.clone()],
            enc_norm: Some((vec![1.0; d_model], None)),
            dec_embed: (0..6 * d_model).map(|i| (i as f32) * 0.05 - 0.3).collect(),
            dec_pos: None,
            decoder_layers: vec![dec_layer.clone()],
            dec_norm: Some((vec![1.0; d_model], None)),
            proj_out: None,
            bos_token: 0,
            eos_token: 5,
        };
        let toks = wm
            .transcribe_wav(&wav, 4, true)
            .expect("1-layer transcribe");
        assert!(!toks.is_empty());
        assert!(toks.len() <= 4);

        // Malformed dimensions must return Err without panicking.
        assert!(enc_layer.forward(&enc_in[..d_model - 1], 3).is_err());
        assert!(enc_layer.forward(&enc_in, 0).is_err());
        assert!(dec_layer.forward(&dec_in_a, 2, &enc_out, 3).is_err());
        assert!(dec_layer.forward(&dec_in_a, 3, &enc_out, 0).is_err());
    }
}
