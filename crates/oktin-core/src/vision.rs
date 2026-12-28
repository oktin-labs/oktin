//! Pure-Rust zero-dependency Vision-Language frontend (`--features vision`).
//!
//! Includes Base64 decoding, uncompressed PPM (`P6`) and 24/32-bit BMP image decoding,
//! bilinear resizing, ImageNet/SigLIP normalization, and ViT patchification.

/// Decoded interleaved RGB8 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl RgbImage {
    /// Zeroizes raw pixel bytes for ZDR compliance.
    pub fn zeroize(&mut self) {
        oktin_protocol::zeroize_bytes(&mut self.pixels);
    }
}

const MAX_BASE64_DECODED_BYTES: usize = 16 * 1024 * 1024;

/// Decodes standard Base64 (ignoring ASCII whitespace) with zero intermediate `Vec<u8>` spike
/// and a hard 16 MiB decoded-byte cap.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean = if input.starts_with("data:") {
        input.split_once(',').map(|(_, rest)| rest).unwrap_or(input)
    } else {
        input
    };
    let mut out = Vec::with_capacity(
        (clean.len() / 4)
            .saturating_mul(3)
            .min(MAX_BASE64_DECODED_BYTES),
    );
    let mut q = [0u8; 4];
    let mut qlen = 0usize;
    for b in clean.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => 64,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        q[qlen] = v;
        qlen += 1;
        if qlen == 4 {
            if out.len().saturating_add(3) > MAX_BASE64_DECODED_BYTES {
                return Err("base64 payload exceeds 16 MiB limit".to_string());
            }
            let (a, b) = (q[0] as u32, q[1] as u32);
            out.push(((a << 2) | (b >> 4)) as u8);
            if q[2] != 64 {
                let c = q[2] as u32;
                out.push((((b & 0x0F) << 4) | (c >> 2)) as u8);
                if q[3] != 64 {
                    let d = q[3] as u32;
                    out.push((((c & 0x03) << 6) | d) as u8);
                }
            }
            qlen = 0;
        }
    }
    if qlen >= 2 {
        if out.len().saturating_add(2) > MAX_BASE64_DECODED_BYTES {
            return Err("base64 payload exceeds 16 MiB limit".to_string());
        }
        let (a, b) = (q[0] as u32, q[1] as u32);
        out.push(((a << 2) | (b >> 4)) as u8);
        if qlen >= 3 && q[2] != 64 {
            let c = q[2] as u32;
            out.push((((b & 0x0F) << 4) | (c >> 2)) as u8);
        }
    }
    Ok(out)
}

/// Decodes a PPM (`P6`) or uncompressed 24/32-bit BMP image into [`RgbImage`].
pub fn decode_image_rgb(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.starts_with(b"P6") {
        return decode_ppm(bytes);
    }
    if bytes.starts_with(b"BM") {
        return decode_bmp(bytes);
    }
    Err(
        "unsupported image format (pure-Rust decoder supports P6 PPM and 24/32-bit BMP)"
            .to_string(),
    )
}

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage, String> {
    let mut i = 2usize;
    let mut tokens = Vec::with_capacity(3);
    while tokens.len() < 3 {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if start == i {
            return Err("truncated PPM header".to_string());
        }
        let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| "invalid PPM header UTF-8")?;
        tokens.push(s.parse::<usize>().map_err(|_| "invalid PPM number")?);
    }
    if i >= bytes.len() {
        return Err("missing PPM pixel separator".to_string());
    }
    i += 1; // single whitespace byte after maxval
    let (w, h, maxv) = (tokens[0], tokens[1], tokens[2]);
    if w == 0 || h == 0 || maxv != 255 {
        return Err("unsupported PPM dimensions or maxval".to_string());
    }
    let need = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .ok_or("PPM size overflow")?;
    if bytes.len() - i < need {
        return Err("truncated PPM pixel data".to_string());
    }
    Ok(RgbImage {
        width: w,
        height: h,
        pixels: bytes[i..i + need].to_vec(),
    })
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < 54 {
        return Err("truncated BMP header".to_string());
    }
    let data_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    if data_offset < 54 || data_offset > bytes.len() {
        return Err("invalid BMP data offset".to_string());
    }
    let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
    if width <= 0 || height == 0 || (bpp != 24 && bpp != 32) {
        return Err("unsupported BMP dimensions or bit depth".to_string());
    }
    let w = width as usize;
    let top_down = height < 0;
    let h = height.unsigned_abs() as usize;
    let ch = bpp / 8;
    let raw_row = w.checked_mul(ch).ok_or("BMP row overflow")?;
    let row_bytes = raw_row
        .div_ceil(4)
        .checked_mul(4)
        .ok_or("BMP row overflow")?;
    let pixel_bytes = row_bytes.checked_mul(h).ok_or("BMP size overflow")?;
    let need = data_offset
        .checked_add(pixel_bytes)
        .ok_or("BMP offset overflow")?;
    if bytes.len() < need {
        return Err("truncated BMP pixel data".to_string());
    }
    let out_len = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .ok_or("BMP output size overflow")?;
    let mut pixels = vec![0u8; out_len];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let src_row = &bytes[data_offset + src_y * row_bytes..];
        let dst_row = &mut pixels[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let b = src_row[x * ch];
            let g = src_row[x * ch + 1];
            let r = src_row[x * ch + 2];
            dst_row[x * 3] = r;
            dst_row[x * 3 + 1] = g;
            dst_row[x * 3 + 2] = b;
        }
    }
    Ok(RgbImage {
        width: w,
        height: h,
        pixels,
    })
}

/// Resizes an [`RgbImage`] using bilinear interpolation.
pub fn resize_bilinear(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return RgbImage {
            width: dst_w,
            height: dst_h,
            pixels: vec![0u8; dst_w * dst_h * 3],
        };
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let x_scale = (src.width as f32) / (dst_w as f32);
    let y_scale = (src.height as f32) / (dst_h as f32);
    for y in 0..dst_h {
        let sy = ((y as f32 + 0.5) * y_scale - 0.5).clamp(0.0, (src.height - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src.height - 1);
        let fy = sy - y0 as f32;
        for x in 0..dst_w {
            let sx = ((x as f32 + 0.5) * x_scale - 0.5).clamp(0.0, (src.width - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src.width - 1);
            let fx = sx - x0 as f32;
            for c in 0..3 {
                let p00 = src.pixels[(y0 * src.width + x0) * 3 + c] as f32;
                let p01 = src.pixels[(y0 * src.width + x1) * 3 + c] as f32;
                let p10 = src.pixels[(y1 * src.width + x0) * 3 + c] as f32;
                let p11 = src.pixels[(y1 * src.width + x1) * 3 + c] as f32;
                let top = p00 + (p01 - p00) * fx;
                let bot = p10 + (p11 - p10) * fx;
                out[(y * dst_w + x) * 3 + c] =
                    (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    RgbImage {
        width: dst_w,
        height: dst_h,
        pixels: out,
    }
}

/// Converts an RGB8 image into normalized ViT patches `[num_patches, 3 * patch * patch]`.
pub fn extract_patches(
    img: &RgbImage,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    if patch_size == 0 || img.width < patch_size || img.height < patch_size {
        return (Vec::new(), 0, 0);
    }
    let cols = img.width / patch_size;
    let rows = img.height / patch_size;
    let patch_dim = 3 * patch_size * patch_size;
    let mut out = Vec::with_capacity(rows * cols * patch_dim);
    for pr in 0..rows {
        for pc in 0..cols {
            for c in 0..3 {
                let inv_std = 1.0 / std[c].max(1e-6);
                for dy in 0..patch_size {
                    let y = pr * patch_size + dy;
                    for dx in 0..patch_size {
                        let x = pc * patch_size + dx;
                        let px = img.pixels[(y * img.width + x) * 3 + c] as f32 / 255.0;
                        out.push((px - mean[c]) * inv_std);
                    }
                }
            }
        }
    }
    (out, rows * cols, patch_dim)
}

/// Pure-Rust multimodal visual patch embedding + projector (`model.visual.*` / `vision_tower.*` / `mm_projector.*`).
pub struct VisionProjector {
    pub patch_size: usize,
    pub image_size: usize,
    pub vis_dim: usize,
    pub lm_hidden: usize,
    patch_w: Vec<f32>,
    patch_b: Option<Vec<f32>>,
    proj_w: Option<Vec<f32>>,
    proj_b: Option<Vec<f32>>,
}

impl VisionProjector {
    /// Checks whether the loaded model exposes visual patch-embedding weights.
    pub fn is_vision_loader(loader: &dyn oktin_loader::ModelFormatLoader) -> bool {
        loader.tensor_entries().iter().any(|e| {
            e.name == "model.visual.patch_embed.proj.weight"
                || e.name == "vision_tower.embeddings.patch_embedding.weight"
                || e.name == "visual.patch_embed.proj.weight"
        })
    }

    /// Loads patch-embedding and optional multimodal projector weights from SafeTensors.
    pub fn from_loader(
        loader: &dyn oktin_loader::ModelFormatLoader,
        lm_hidden: usize,
    ) -> Result<Self, String> {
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
        let pe = find(&[
            "model.visual.patch_embed.proj.weight",
            "vision_tower.embeddings.patch_embedding.weight",
            "visual.patch_embed.proj.weight",
        ])
        .ok_or_else(|| "missing visual patch_embed weight".to_string())?;
        let (vis_dim, patch_size) = match pe.shape.as_slice() {
            [out_d, in_c, kh, kw] if *in_c == 3 && *kh > 0 && *kh == *kw && *out_d > 0 => {
                (*out_d, *kh)
            }
            [out_d, flat]
                if *out_d > 0
                    && *flat >= 3
                    && (*flat).is_multiple_of(3)
                    && ((*flat / 3).isqrt() * (*flat / 3).isqrt() == *flat / 3) =>
            {
                (*out_d, (*flat / 3).isqrt())
            }
            _ => return Err("unsupported visual patch_embed tensor shape".to_string()),
        };
        let patch_w = load_f32(&pe)?;
        let patch_b = find(&[
            "model.visual.patch_embed.proj.bias",
            "vision_tower.embeddings.patch_embedding.bias",
            "visual.patch_embed.proj.bias",
        ])
        .and_then(|e| load_f32(&e).ok());
        let (proj_w, proj_b) = if let Some(pr) = find(&[
            "mm_projector.weight",
            "multi_modal_projector.linear_1.weight",
            "model.multi_modal_projector.linear_1.weight",
        ]) {
            let pw = load_f32(&pr).ok();
            let pb = find(&[
                "mm_projector.bias",
                "multi_modal_projector.linear_1.bias",
                "model.multi_modal_projector.linear_1.bias",
            ])
            .and_then(|e| load_f32(&e).ok());
            (pw, pb)
        } else {
            (None, None)
        };
        let image_size = if patch_size > 224 {
            return Err("unsupported visual patch_size > 224".to_string());
        } else {
            patch_size.saturating_mul(4).clamp(patch_size, 224)
        };
        Ok(Self {
            patch_size,
            image_size,
            vis_dim,
            lm_hidden,
            patch_w,
            patch_b,
            proj_w,
            proj_b,
        })
    }

    /// Decodes a base64 image, extracts normalized ViT patches, projects to `[n_patches, lm_hidden]`,
    /// and zeroizes transient raw pixel and patch buffers when `zeroize` is true.
    pub fn encode_image_base64(
        &self,
        b64: &str,
        zeroize: bool,
    ) -> Result<(Vec<f32>, usize), String> {
        let mut raw = decode_base64(b64)?;
        let img_res = decode_image_rgb(&raw);
        if zeroize {
            oktin_protocol::zeroize_bytes(&mut raw);
        }
        let mut img = img_res?;
        let mut resized = if img.width != self.image_size || img.height != self.image_size {
            let r = resize_bilinear(&img, self.image_size, self.image_size);
            if zeroize {
                img.zeroize();
            }
            r
        } else {
            img
        };
        let (mut patches, n_patches, pdim) =
            extract_patches(&resized, self.patch_size, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
        if zeroize {
            resized.zeroize();
        }
        if n_patches == 0 || self.patch_w.len() < self.vis_dim.saturating_mul(pdim) {
            if zeroize {
                oktin_protocol::zeroize_f32(&mut patches);
            }
            return Err("vision patch dimension mismatch".to_string());
        }
        if let Some(ref pw) = self.proj_w
            && pw.len() < self.lm_hidden.saturating_mul(self.vis_dim)
        {
            if zeroize {
                oktin_protocol::zeroize_f32(&mut patches);
            }
            return Err("vision projector dimension mismatch".to_string());
        }
        let Some(out_cap) = n_patches.checked_mul(self.lm_hidden) else {
            if zeroize {
                oktin_protocol::zeroize_f32(&mut patches);
            }
            return Err("vision output size overflow".to_string());
        };
        let mut out = Vec::with_capacity(out_cap);
        let mut vis = vec![0.0f32; self.vis_dim];
        for i in 0..n_patches {
            let p = &patches[i * pdim..(i + 1) * pdim];
            for (r, dst) in vis.iter_mut().enumerate() {
                let row = &self.patch_w[r * pdim..(r + 1) * pdim];
                let mut s = row.iter().zip(p).map(|(&a, &b)| a * b).sum::<f32>();
                if let Some(ref b) = self.patch_b
                    && let Some(&bv) = b.get(r)
                {
                    s += bv;
                }
                *dst = s;
            }
            if let Some(ref pw) = self.proj_w {
                for r in 0..self.lm_hidden {
                    let row = &pw[r * self.vis_dim..(r + 1) * self.vis_dim];
                    let mut s = row.iter().zip(&vis).map(|(&a, &b)| a * b).sum::<f32>();
                    if let Some(ref b) = self.proj_b
                        && let Some(&bv) = b.get(r)
                    {
                        s += bv;
                    }
                    out.push(s);
                }
            } else {
                for c in 0..self.lm_hidden {
                    out.push(vis.get(c).copied().unwrap_or(0.0));
                }
            }
        }
        if zeroize {
            oktin_protocol::zeroize_f32(&mut vis);
            oktin_protocol::zeroize_f32(&mut patches);
        }
        Ok((out, n_patches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_ppm_resize_and_patchify() {
        let raw =
            decode_base64("data:image/x-portable-pixmap;base64,UDYKMiAyCjI1NQAAAAAA").expect("b64");
        assert!(raw.starts_with(b"P6"));
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        let img = decode_image_rgb(&ppm).expect("ppm decode");
        assert_eq!((img.width, img.height), (2, 2));
        let resized = resize_bilinear(&img, 4, 4);
        assert_eq!((resized.width, resized.height), (4, 4));
        let (patches, n, pdim) = extract_patches(&resized, 2, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
        assert_eq!(n, 4);
        assert_eq!(pdim, 12);
        assert_eq!(patches.len(), 48);

        let vp = VisionProjector {
            patch_size: 2,
            image_size: 4,
            vis_dim: 4,
            lm_hidden: 6,
            patch_w: vec![0.1; 4 * 12],
            patch_b: Some(vec![0.0; 4]),
            proj_w: Some(vec![0.2; 6 * 4]),
            proj_b: Some(vec![0.0; 6]),
        };
        let b64_table = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut ppm_b64 = String::from("data:image/x-portable-pixmap;base64,");
        for chunk in ppm.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let v = (b0 << 16) | (b1 << 8) | b2;
            ppm_b64.push(b64_table[((v >> 18) & 63) as usize] as char);
            ppm_b64.push(b64_table[((v >> 12) & 63) as usize] as char);
            ppm_b64.push(if chunk.len() > 1 {
                b64_table[((v >> 6) & 63) as usize] as char
            } else {
                '='
            });
            ppm_b64.push(if chunk.len() > 2 {
                b64_table[(v & 63) as usize] as char
            } else {
                '='
            });
        }
        let (embeds, np) = vp
            .encode_image_base64(&ppm_b64, true)
            .expect("vision encode");
        assert_eq!(np, 4);
        assert_eq!(embeds.len(), 24);
        assert!(embeds.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_decode_bmp_rejects_bad_offset_and_overflow() {
        let mut bmp = vec![0u8; 64];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&10u32.to_le_bytes()); // offset < 54
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        assert!(decode_image_rgb(&bmp).is_err());

        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
        bmp[22..26].copy_from_slice(&i32::MAX.to_le_bytes());
        assert!(decode_image_rgb(&bmp).is_err());
    }
}
