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
                    acc += f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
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
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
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
}
