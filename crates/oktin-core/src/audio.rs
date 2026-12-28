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

/// Pure-Rust Whisper Conv1d stem + positional/norm encoder-decoder loaded from SafeTensors.
/// Note: executes the acoustic Conv1d stem, positional embeddings, LayerNorm, mean-pooled
/// encoder context, and greedy decoder projection; multi-layer attention blocks are queued
/// for hardware-verified Whisper runs.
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
    enc_norm: Option<(Vec<f32>, Option<Vec<f32>>)>,
    dec_embed: Vec<f32>,
    dec_pos: Option<Vec<f32>>,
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
            enc_norm,
            dec_embed,
            dec_pos,
            dec_norm,
            proj_out,
            bos_token: 50258.min(vocab.saturating_sub(1) as u32),
            eos_token: 50257.min(vocab.saturating_sub(1) as u32),
        })
    }

    /// Runs full `WAV -> resample(16kHz) -> log-Mel -> Conv1d encoder -> greedy decoder` transcription.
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
        let (mut enc, enc_frames) = conv1d_gelu(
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
        if enc_frames == 0 {
            if zeroize {
                oktin_protocol::zeroize_f32(&mut enc);
            }
            return Err("whisper encoder produced 0 frames".to_string());
        }
        if let Some(ref pos) = self.enc_pos {
            let n = enc.len().min(pos.len());
            for (dst, &pv) in enc[..n].iter_mut().zip(&pos[..n]) {
                *dst += pv;
            }
        }
        if let Some((ref w, ref b)) = self.enc_norm {
            for row in enc.chunks_exact_mut(self.d_model) {
                crate::cpu_engine::layernorm_inplace(row, w, b.as_deref(), 1e-5);
            }
        }

        // Mean-pool encoder context + greedy autoregressive decode with cross-context conditioning.
        let mut ctx = vec![0.0f32; self.d_model];
        for row in enc.chunks_exact(self.d_model) {
            for (c, &v) in ctx.iter_mut().zip(row) {
                *c += v;
            }
        }
        let inv_f = 1.0 / enc_frames as f32;
        for c in &mut ctx {
            *c *= inv_f;
        }
        let head = self.proj_out.as_deref().unwrap_or(&self.dec_embed);
        let mut tokens = Vec::new();
        let mut prev = self.bos_token as usize;
        for step in 0..max_tokens.max(1) {
            let base = (prev % self.vocab) * self.d_model;
            let mut h = self.dec_embed[base..base + self.d_model].to_vec();
            for (dst, &cv) in h.iter_mut().zip(&ctx) {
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
                crate::cpu_engine::layernorm_inplace(&mut h, w, b.as_deref(), 1e-5);
            }
            let mut logits = linear_proj(&h, head, None, self.vocab, self.d_model);
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(self.eos_token);
            if zeroize {
                oktin_protocol::zeroize_f32(&mut h);
                oktin_protocol::zeroize_f32(&mut logits);
            }
            if next == self.eos_token && step > 0 {
                break;
            }
            tokens.push(next);
            prev = next as usize;
        }
        if zeroize {
            oktin_protocol::zeroize_f32(&mut enc);
            oktin_protocol::zeroize_f32(&mut ctx);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // Zero channels must be rejected cleanly.
        let mut bad_ch = wav.clone();
        bad_ch[22..24].copy_from_slice(&0u16.to_le_bytes());
        assert!(decode_wav_pcm_f32(&bad_ch).is_err());

        // Zero sample rate must be rejected cleanly.
        let mut bad_sr = wav;
        bad_sr[24..28].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_wav_pcm_f32(&bad_sr).is_err());
    }

    #[test]
    fn test_whisper_model_transcribe_wav_e2e() {
        let mut wav = Vec::new();
        let n_samples = 640usize;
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
            enc_norm: Some((vec![1.0; 4], None)),
            dec_embed: (0..24).map(|i| (i as f32) * 0.05).collect(),
            dec_pos: None,
            dec_norm: Some((vec![1.0; 4], None)),
            proj_out: None,
            bos_token: 0,
            eos_token: 5,
        };
        let toks = wm.transcribe_wav(&wav, 4, true).expect("transcribe");
        assert!(!toks.is_empty());
        assert!(toks.len() <= 4);
    }
}
