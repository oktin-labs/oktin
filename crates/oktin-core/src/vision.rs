//! Pure-Rust zero-dependency Vision-Language frontend (`--features vision`).
//!
//! Includes Base64 decoding, uncompressed PPM (`P6`), 24/32-bit BMP, and 8-bit
//! RGB/RGBA PNG image decoding (pure-Rust RFC 1951 DEFLATE), bilinear resizing,
//! ImageNet/SigLIP normalization, and ViT patchification.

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

/// Decodes a PPM (`P6`), uncompressed 24/32-bit BMP, or 8-bit RGB/RGBA PNG image into [`RgbImage`].
pub fn decode_image_rgb(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.starts_with(b"P6") {
        return decode_ppm(bytes);
    }
    if bytes.starts_with(b"BM") {
        return decode_bmp(bytes);
    }
    if bytes.starts_with(PNG_SIG) {
        return decode_png(bytes);
    }
    Err(
        "unsupported image format (pure-Rust decoder supports P6 PPM, 24/32-bit BMP, and 8-bit RGB/RGBA PNG)"
            .to_string(),
    )
}

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MAX_PNG_DIM: usize = 8192;
const MAX_PNG_PIXELS: usize = 16 * 1024 * 1024;

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

const MAX_HUFF_BITS: usize = 15;
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        while self.bits < n && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        if self.bits < n {
            return Err("truncated deflate bitstream".to_string());
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
        let rewind = (self.bits / 8) as usize;
        self.pos -= rewind;
        self.buf = 0;
        self.bits = 0;
    }
}

struct Huff {
    counts: [u16; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
}

impl Huff {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_HUFF_BITS + 1];
        for &len in lengths {
            let l = len as usize;
            if l > MAX_HUFF_BITS {
                return Err("invalid Huffman code length".to_string());
            }
            if l > 0 {
                counts[l] += 1;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err("oversubscribed Huffman tree".to_string());
            }
        }
        let mut offsets = [0usize; MAX_HUFF_BITS + 1];
        let mut total = 0usize;
        for len in 1..=MAX_HUFF_BITS {
            offsets[len] = total;
            total += counts[len] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l > 0 {
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for &c in &self.counts[1..] {
            code |= br.read_bits(1)? as i32;
            let count = c as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code".to_string())
    }
}

fn fixed_huff_tables() -> Result<(Huff, Huff), String> {
    let mut lit_lens = [8u8; 288];
    lit_lens[144..256].fill(9);
    lit_lens[256..280].fill(7);
    let dist_lens = [5u8; 32];
    Ok((
        Huff::from_lengths(&lit_lens)?,
        Huff::from_lengths(&dist_lens)?,
    ))
}

fn dynamic_huff_tables(br: &mut BitReader<'_>) -> Result<(Huff, Huff), String> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("invalid dynamic Huffman table size".to_string());
    }
    let mut cl_lens = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lens[idx] = br.read_bits(3)? as u8;
    }
    let cl_huff = Huff::from_lengths(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_huff.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let &last = lens.last().ok_or("invalid Huffman repeat code")?;
                let rep = br.read_bits(2)? as usize + 3;
                if lens.len() + rep > total {
                    return Err("Huffman code length repeat overflow".to_string());
                }
                lens.resize(lens.len() + rep, last);
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                if lens.len() + rep > total {
                    return Err("Huffman zero repeat overflow".to_string());
                }
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                if lens.len() + rep > total {
                    return Err("Huffman zero repeat overflow".to_string());
                }
                lens.resize(lens.len() + rep, 0);
            }
            _ => return Err("invalid code length symbol".to_string()),
        }
    }
    if lens[256] == 0 {
        return Err("dynamic Huffman table missing EOB symbol".to_string());
    }
    Ok((
        Huff::from_lengths(&lens[..hlit])?,
        Huff::from_lengths(&lens[hlit..])?,
    ))
}

fn inflate_codes(
    br: &mut BitReader<'_>,
    lit_huff: &Huff,
    dist_huff: &Huff,
    out: &mut Vec<u8>,
    expected_len: usize,
) -> Result<(), String> {
    loop {
        let sym = lit_huff.decode(br)?;
        if sym < 256 {
            if out.len() >= expected_len {
                return Err("PNG inflated data exceeds expected scanline size".to_string());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let lidx = (sym - 257) as usize;
            let len = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
            let dsym = dist_huff.decode(br)? as usize;
            if dsym >= 30 {
                return Err("invalid deflate distance symbol".to_string());
            }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
            if dist == 0 || dist > 32768 || dist > out.len() {
                return Err("invalid deflate back-reference distance".to_string());
            }
            if out.len().checked_add(len).is_none_or(|n| n > expected_len) {
                return Err("PNG inflated data exceeds expected scanline size".to_string());
            }
            for _ in 0..len {
                let b = out[out.len() - dist];
                out.push(b);
            }
        } else {
            return Err("invalid deflate length symbol".to_string());
        }
    }
}

fn inflate_zlib(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("truncated PNG zlib stream".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return Err("invalid PNG zlib compression header".to_string());
    }
    if !((cmf as u16) * 256 + (flg as u16)).is_multiple_of(31) {
        return Err("invalid PNG zlib header checksum".to_string());
    }
    if (flg & 0x20) != 0 {
        return Err("PNG zlib preset dictionary is not supported".to_string());
    }
    let payload = &data[2..data.len() - 4];
    let expected_adler = u32::from_be_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]);

    let mut out = Vec::with_capacity(expected_len.min(payload.len().saturating_mul(4)));
    let mut br = BitReader::new(payload);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                if payload.len() - br.pos < 4 {
                    return Err("truncated PNG stored deflate block header".to_string());
                }
                let len = u16::from_le_bytes([payload[br.pos], payload[br.pos + 1]]);
                let nlen = u16::from_le_bytes([payload[br.pos + 2], payload[br.pos + 3]]);
                br.pos += 4;
                if (len ^ nlen) != 0xFFFF {
                    return Err("corrupt PNG stored deflate block length check".to_string());
                }
                let len = len as usize;
                if payload.len() - br.pos < len {
                    return Err("truncated PNG stored deflate block data".to_string());
                }
                if out.len().checked_add(len).is_none_or(|n| n > expected_len) {
                    return Err("PNG inflated data exceeds expected scanline size".to_string());
                }
                out.extend_from_slice(&payload[br.pos..br.pos + len]);
                br.pos += len;
            }
            1 => {
                let (lit, dist) = fixed_huff_tables()?;
                inflate_codes(&mut br, &lit, &dist, &mut out, expected_len)?;
            }
            2 => {
                let (lit, dist) = dynamic_huff_tables(&mut br)?;
                inflate_codes(&mut br, &lit, &dist, &mut out, expected_len)?;
            }
            _ => return Err("reserved deflate block type (BTYPE=11)".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    br.align_byte();
    if br.pos != payload.len() {
        return Err("trailing bytes after final PNG deflate block".to_string());
    }
    if out.len() != expected_len {
        return Err(format!(
            "PNG inflated byte count mismatch: got {}, expected {expected_len}",
            out.len()
        ));
    }
    let got_adler = adler32(&out);
    if got_adler != expected_adler {
        return Err(format!(
            "PNG Adler-32 checksum mismatch: got 0x{got_adler:08x}, expected 0x{expected_adler:08x}"
        ));
    }
    Ok(out)
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.len() < PNG_SIG.len() || !bytes.starts_with(PNG_SIG) {
        return Err("invalid PNG signature".to_string());
    }
    let mut pos = PNG_SIG.len();
    let mut ihdr: Option<(usize, usize, usize)> = None; // (width, height, channels)
    let mut idat = Vec::new();
    let mut saw_iend = false;

    while pos < bytes.len() {
        if bytes.len() - pos < 8 {
            return Err("truncated PNG chunk header".to_string());
        }
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos.checked_add(8).ok_or("PNG chunk offset overflow")?;
        let data_end = data_start
            .checked_add(len)
            .ok_or("PNG chunk length overflow")?;
        let chunk_end = data_end.checked_add(4).ok_or("PNG chunk CRC overflow")?;
        if chunk_end > bytes.len() {
            return Err("truncated PNG chunk data".to_string());
        }
        let cdata = &bytes[data_start..data_end];
        let expected_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let got_crc = crc32_ieee(&bytes[pos + 4..data_end]);
        if got_crc != expected_crc {
            return Err(format!(
                "PNG chunk CRC32 mismatch: got 0x{got_crc:08x}, expected 0x{expected_crc:08x}"
            ));
        }

        match ctype {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err("duplicate PNG IHDR chunk".to_string());
                }
                if cdata.len() != 13 {
                    return Err("invalid PNG IHDR length".to_string());
                }
                let width = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]) as usize;
                let height = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]) as usize;
                let bit_depth = cdata[8];
                let color_type = cdata[9];
                let compression = cdata[10];
                let filter_method = cdata[11];
                let interlace = cdata[12];
                if width == 0
                    || height == 0
                    || width > MAX_PNG_DIM
                    || height > MAX_PNG_DIM
                    || width.checked_mul(height).is_none_or(|p| p > MAX_PNG_PIXELS)
                {
                    return Err("unsupported or oversized PNG dimensions".to_string());
                }
                if bit_depth != 8 {
                    return Err(format!(
                        "unsupported PNG bit depth {bit_depth} (only 8-bit is supported)"
                    ));
                }
                let ch = match color_type {
                    2 => 3usize,
                    6 => 4usize,
                    _ => {
                        return Err(format!(
                            "unsupported PNG color type {color_type} (only RGB=2 and RGBA=6 are supported)"
                        ));
                    }
                };
                if compression != 0 || filter_method != 0 {
                    return Err("unsupported PNG compression or filter method".to_string());
                }
                if interlace != 0 {
                    return Err("interlaced PNG images are not supported".to_string());
                }
                ihdr = Some((width, height, ch));
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err("PNG IDAT chunk appeared before IHDR".to_string());
                }
                idat.extend_from_slice(cdata);
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
        pos = chunk_end;
    }

    let (width, height, ch) = ihdr.ok_or("missing PNG IHDR chunk")?;
    if !saw_iend {
        return Err("missing PNG IEND chunk".to_string());
    }
    if idat.is_empty() {
        return Err("missing PNG IDAT chunk".to_string());
    }

    let row_bytes = width.checked_mul(ch).ok_or("PNG row overflow")?;
    let stride = row_bytes.checked_add(1).ok_or("PNG stride overflow")?;
    let expected_raw = height.checked_mul(stride).ok_or("PNG size overflow")?;
    let inflated = inflate_zlib(&idat, expected_raw)?;

    let raw_len = height.checked_mul(row_bytes).ok_or("PNG pixel overflow")?;
    let mut raw = vec![0u8; raw_len];
    for y in 0..height {
        let filter = inflated[y * stride];
        let src = &inflated[y * stride + 1..y * stride + stride];
        let row_start = y * row_bytes;
        let (prev_rows, cur_rows) = raw.split_at_mut(row_start);
        let cur = &mut cur_rows[..row_bytes];
        let prev = if y > 0 {
            Some(&prev_rows[row_start - row_bytes..row_start])
        } else {
            None
        };
        for x in 0..row_bytes {
            let a = if x >= ch { cur[x - ch] } else { 0 };
            let b = prev.map_or(0, |p| p[x]);
            let c = if x >= ch {
                prev.map_or(0, |p| p[x - ch])
            } else {
                0
            };
            cur[x] = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => src[x].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(format!("unsupported PNG scanline filter type: {filter}")),
            };
        }
    }

    let pixels = if ch == 3 {
        raw
    } else {
        let out_len = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(3))
            .ok_or("PNG output size overflow")?;
        let mut rgb = Vec::with_capacity(out_len);
        for px in raw.as_chunks::<4>().0 {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        rgb
    };
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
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

    fn png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        let crc = crc32_ieee(&out[4..]);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01u8]; // CMF=8/CINFO=7, FLG check passes (0x7801 % 31 == 0)
        let len = raw.len() as u16;
        let nlen = !len;
        out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(raw);
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    fn build_png_raw(
        width: u32,
        height: u32,
        color_type: u8,
        interlace: u8,
        zlib_bytes: &[u8],
    ) -> Vec<u8> {
        let mut png = PNG_SIG.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(color_type);
        ihdr.push(0); // compression
        ihdr.push(0); // filter method
        ihdr.push(interlace);
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        // Split across two IDAT chunks to exercise concatenation.
        let mid = zlib_bytes.len() / 2;
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_bytes[..mid]));
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_bytes[mid..]));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    fn build_png(
        width: u32,
        height: u32,
        color_type: u8,
        interlace: u8,
        scanlines: &[u8],
    ) -> Vec<u8> {
        build_png_raw(
            width,
            height,
            color_type,
            interlace,
            &zlib_stored(scanlines),
        )
    }

    #[test]
    fn test_decode_png_rgb_filters_rgba_and_deflate_modes() {
        // 1) Stored deflate (BTYPE=00), 2x2 RGB with Sub (1) and Paeth (4).
        let r0 = [10u8, 20, 30, 40, 50, 60];
        let r1 = [70u8, 80, 90, 100, 110, 120];
        let mut scanlines = Vec::new();
        scanlines.push(1); // Sub
        for x in 0..6 {
            let a = if x >= 3 { r0[x - 3] } else { 0 };
            scanlines.push(r0[x].wrapping_sub(a));
        }
        scanlines.push(4); // Paeth
        for x in 0..6 {
            let a = if x >= 3 { r1[x - 3] } else { 0 };
            let b = r0[x];
            let c = if x >= 3 { r0[x - 3] } else { 0 };
            scanlines.push(r1[x].wrapping_sub(paeth_predictor(a, b, c)));
        }
        let png = build_png(2, 2, 2, 0, &scanlines);
        let img = decode_image_rgb(&png).expect("valid stored RGB PNG");
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(
            img.pixels,
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        );

        // 2) Fixed Huffman deflate (BTYPE=01), 4x5 RGB exercising all 5 filters (0, 1, 2, 3, 4).
        let z_fixed: &[u8] = &[
            120, 1, 99, 224, 18, 145, 211, 48, 178, 113, 11, 136, 74, 201, 171, 96, 228, 151, 84,
            150, 131, 1, 38, 86, 36, 192, 204, 47, 34, 41, 4, 3, 44, 200, 50, 0, 5, 20, 5, 198,
        ];
        assert_eq!((z_fixed[2] >> 1) & 3, 1);
        let png_fixed = build_png_raw(4, 5, 2, 0, z_fixed);
        let img_fixed = decode_image_rgb(&png_fixed).expect("valid fixed-Huffman RGB PNG");
        assert_eq!((img_fixed.width, img_fixed.height), (4, 5));
        let expected_fixed: Vec<u8> = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 15, 25, 35, 45, 55, 65, 75, 85, 95,
            105, 115, 125, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 25, 35, 45, 55, 65,
            75, 85, 95, 105, 115, 125, 135, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140,
        ];
        assert_eq!(img_fixed.pixels, expected_fixed);

        // 3) Dynamic Huffman deflate (BTYPE=10), 16x16 RGB exercising all 5 filters.
        let z_dyn: &[u8] = &[
            120, 218, 133, 145, 209, 106, 131, 64, 20, 68, 71, 83, 87, 136, 213, 218, 226, 166, 68,
            37, 1, 205, 133, 172, 144, 11, 154, 135, 107, 193, 224, 215, 47, 125, 200, 103, 180,
            31, 210, 164, 148, 180, 73, 213, 192, 176, 236, 14, 59, 15, 103, 6, 0, 124, 120, 17,
            230, 26, 79, 57, 146, 18, 203, 10, 171, 26, 101, 139, 109, 143, 157, 66, 19, 66, 18,
            116, 25, 156, 2, 202, 32, 112, 16, 120, 167, 192, 152, 222, 127, 46, 246, 226, 184,
            167, 192, 61, 217, 191, 207, 25, 22, 243, 7, 229, 141, 233, 83, 217, 91, 243, 156, 195,
            152, 236, 144, 41, 75, 95, 86, 145, 148, 90, 182, 185, 236, 74, 105, 42, 145, 90, 186,
            86, 156, 94, 148, 146, 32, 148, 56, 17, 157, 73, 90, 200, 218, 200, 198, 129, 187, 26,
            194, 181, 215, 208, 222, 52, 180, 157, 232, 96, 134, 151, 215, 107, 44, 123, 13, 237,
            77, 67, 219, 241, 2, 46, 226, 198, 103, 137, 184, 211, 236, 228, 172, 74, 14, 42, 142,
            107, 214, 45, 167, 61, 175, 21, 111, 66, 54, 9, 115, 198, 251, 130, 91, 195, 7, 7, 111,
            114, 179, 229, 208, 210, 191, 101, 184, 56, 122, 56, 218, 239, 243, 174, 206, 223, 102,
            8, 63, 38, 151, 254, 87, 198, 228, 210, 131, 101, 80, 224, 83, 28, 145, 214, 148, 230,
            180, 46, 105, 83, 145, 169, 137, 91, 218, 247, 212, 42, 58, 132, 228, 38, 228, 103,
            244, 88, 208, 179, 161, 197, 23, 121, 62, 61, 104,
        ];
        assert_eq!((z_dyn[2] >> 1) & 3, 2);
        let png_dyn = build_png_raw(16, 16, 2, 0, z_dyn);
        let img_dyn = decode_image_rgb(&png_dyn).expect("valid dynamic-Huffman RGB PNG");
        assert_eq!((img_dyn.width, img_dyn.height), (16, 16));
        let mut expected_dyn = Vec::with_capacity(16 * 16 * 3);
        for y in 0..16u8 {
            for x in 0..16u8 {
                expected_dyn.extend_from_slice(&[
                    (x * 7) % 64,
                    (y * 11) % 64,
                    (x.wrapping_add(y).wrapping_mul(5)) % 64,
                ]);
            }
        }
        assert_eq!(img_dyn.pixels, expected_dyn);

        // 4) RGBA (color_type=6) drops alpha channel cleanly.
        let rgba_scan = [0u8, 1, 2, 3, 255, 4, 5, 6, 128];
        let rgba_png = build_png(2, 1, 6, 0, &rgba_scan);
        let img_rgba = decode_image_rgb(&rgba_png).expect("valid RGBA PNG");
        assert_eq!(img_rgba.pixels, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn test_decode_png_rejects_corrupt_streams() {
        let scan = [0u8, 10, 20, 30]; // 1x1 RGB

        // Interlaced PNG rejected.
        let interlaced = build_png(1, 1, 2, 1, &scan);
        assert!(decode_image_rgb(&interlaced).is_err());

        // Bad chunk CRC32 rejected.
        let mut bad_crc = build_png(1, 1, 2, 0, &scan);
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        assert!(decode_image_rgb(&bad_crc).unwrap_err().contains("CRC32"));

        // Bad Adler-32 rejected.
        let mut bad_adler_z = zlib_stored(&scan);
        let last_z = bad_adler_z.len() - 1;
        bad_adler_z[last_z] ^= 0xFF;
        let bad_adler = build_png_raw(1, 1, 2, 0, &bad_adler_z);
        assert!(
            decode_image_rgb(&bad_adler)
                .unwrap_err()
                .contains("Adler-32")
        );

        // Trailing bytes after BFINAL=1 rejected.
        let mut trailing_z = zlib_stored(&scan);
        let insert_at = trailing_z.len() - 4;
        trailing_z.insert(insert_at, 0x00);
        let trailing_png = build_png_raw(1, 1, 2, 0, &trailing_z);
        assert!(
            decode_image_rgb(&trailing_png)
                .unwrap_err()
                .contains("trailing")
        );

        // Reserved deflate block type (BTYPE=11) rejected.
        let reserved_z = [0x78u8, 0x01, 0x07, 0x00, 0x00, 0x00, 0x00, 0x01];
        let reserved_png = build_png_raw(1, 1, 2, 0, &reserved_z);
        assert!(
            decode_image_rgb(&reserved_png)
                .unwrap_err()
                .contains("BTYPE=11")
        );

        // Invalid back-reference distance (dist=1 at out.len()==0) in fixed Huffman block:
        // BFINAL=1 (1b), BTYPE=01 (2b), sym=257/len=3 (7b: 0000001 -> reversed 1000000),
        // dist sym=0/dist=1 (5b: 00000) => bits LSB-first: 1, 1,0, 0,0,0,0,0,0,1, 0,0,0,0,0, 0,0
        // Packed: byte0 = 0b0000_0011 = 0x03, byte1 = 0b0000_0010 = 0x02, byte2 = 0x00
        let bad_dist_z = [0x78u8, 0x01, 0x03, 0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
        let bad_dist_png = build_png_raw(1, 1, 2, 0, &bad_dist_z);
        assert!(
            decode_image_rgb(&bad_dist_png)
                .unwrap_err()
                .contains("distance")
        );

        // Oversubscribed Huffman tree rejected directly.
        assert!(Huff::from_lengths(&[1, 1, 1]).is_err());

        // Unsupported format message mentions P6 PPM, 24/32-bit BMP, and 8-bit RGB/RGBA PNG.
        let uerr = decode_image_rgb(b"GIF89a").expect_err("GIF must fail");
        assert!(uerr.contains("P6 PPM"));
        assert!(uerr.contains("24/32-bit BMP"));
        assert!(uerr.contains("8-bit RGB/RGBA PNG"));
    }
}
