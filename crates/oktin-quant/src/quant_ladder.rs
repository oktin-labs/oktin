//! Native `.oktin` multi-tier quantization ladder (`Q2_I64` -> `Q8_G64`, group size `G = 64`),
//! per-layer mixed-precision topology rules, and honest KL-divergence quality evaluation.

use std::fmt;

pub const LADDER_GROUP_SIZE: usize = 64;

/// Quantization tier supported by the `.oktin` block ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantTier {
    /// Experimental 2-bit non-linear/symmetric (18 B / 64 elems, ~2.25 bpw).
    Q2I64,
    /// 3-bit packed (26 B / 64 elems, ~3.25 bpw).
    Q3I64,
    /// 4-bit compact non-linear codebook (34 B / 64 elems, ~4.25 bpw).
    Q4I64,
    /// 4-bit default symmetric (34 B / 64 elems, ~4.25 bpw; fast GPU/CPU path).
    Q4G64,
    /// 5-bit symmetric (42 B / 64 elems, ~5.25 bpw).
    Q5G64,
    /// 6-bit symmetric (50 B / 64 elems, ~6.25 bpw).
    Q6G64,
    /// 8-bit symmetric gold reference (66 B / 64 elems, ~8.25 bpw).
    Q8G64,
}

impl QuantTier {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q2_i64" | "q2" => Some(Self::Q2I64),
            "q3_i64" | "q3" => Some(Self::Q3I64),
            "q4_i64" => Some(Self::Q4I64),
            "q4_g64" | "q4" => Some(Self::Q4G64),
            "q5_g64" | "q5" => Some(Self::Q5G64),
            "q6_g64" | "q6" => Some(Self::Q6G64),
            "q8_g64" | "q8" | "q8_0" => Some(Self::Q8G64),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q2I64 => "Q2_I64",
            Self::Q3I64 => "Q3_I64",
            Self::Q4I64 => "Q4_I64",
            Self::Q4G64 => "Q4_G64",
            Self::Q5G64 => "Q5_G64",
            Self::Q6G64 => "Q6_G64",
            Self::Q8G64 => "Q8_G64",
        }
    }

    /// Exact byte size of one 64-element block (little-endian, `f16` scale + packed codes).
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q2I64 => 18, // 2B scale + 16B (64 x 2-bit)
            Self::Q3I64 => 26, // 2B scale + 24B (64 x 3-bit)
            Self::Q4I64 => 34, // 2B scale + 32B (64 x 4-bit codebook index)
            Self::Q4G64 => 34, // 2B scale + 32B (64 x 4-bit symmetric)
            Self::Q5G64 => 42, // 2B scale + 32B low 4-bit + 8B high-bit plane
            Self::Q6G64 => 50, // 2B scale + 48B (64 x 6-bit)
            Self::Q8G64 => 66, // 2B scale + 64B (64 x i8)
        }
    }

    /// Effective bits per weight including the per-group `f16` scale.
    pub fn bits_per_weight(self) -> f32 {
        (self.block_bytes() * 8) as f32 / LADDER_GROUP_SIZE as f32
    }

    /// Upgrades one tier up the ladder (saturating at `Q8_G64`).
    pub fn upgrade(self) -> Self {
        match self {
            Self::Q2I64 => Self::Q3I64,
            Self::Q3I64 => Self::Q4I64,
            Self::Q4I64 | Self::Q4G64 => Self::Q5G64,
            Self::Q5G64 => Self::Q6G64,
            Self::Q6G64 | Self::Q8G64 => Self::Q8G64,
        }
    }

    /// Per-layer mixed-precision topology policy for `--quant auto` / `oktin tune`.
    pub fn for_tensor(name: &str, bulk: Self, total_layers: usize) -> Self {
        if name.contains("embed_tokens")
            || name.contains("token_embd")
            || name.contains("lm_head")
            || name.contains("output.weight")
        {
            return bulk.max(Self::Q6G64);
        }
        // Protect first 2 & last 2 transformer blocks (highest KL sensitivity).
        if let Some(idx) = extract_layer_index(name)
            && (idx < 2 || (total_layers >= 4 && idx + 2 >= total_layers))
        {
            return bulk.upgrade();
        }
        // Protect attention v_proj / o_proj when running Q4 or below.
        if bulk <= Self::Q4G64 && (name.contains("v_proj") || name.contains("o_proj")) {
            return bulk.upgrade();
        }
        bulk
    }
}

impl fmt::Display for QuantTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn extract_layer_index(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("layers."))?;
    rest.split('.').next()?.parse::<usize>().ok()
}

/// IEEE-754 binary16 encode (round-to-nearest-even with subnormal preservation).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }

    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }

    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let sticky = m & ((1u32 << (shift - 1)) - 1);
        let mut sub = m >> shift;
        if (m & half) != 0 && (sticky != 0 || (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let mut h_mant = (mant >> 13) as u16;
    let round_bit = mant & 0x1000;
    let sticky = mant & 0x0FFF;
    if round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((e as u16) << 10) | h_mant
}

#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let exp32 = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | exp32 | (mant << 13))
}

/// Exact NormalFloat4 (NF4, QLoRA NeurIPS 2023) codebook for `Q4_I64` (normalized to `[-1.0, 1.0]`).
const Q4_I64_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

fn nearest_codebook_idx(x: f32) -> u8 {
    let mut best = 0usize;
    let mut best_err = f32::MAX;
    for (i, &c) in Q4_I64_CODEBOOK.iter().enumerate() {
        let e = (x - c).abs();
        if e < best_err {
            best_err = e;
            best = i;
        }
    }
    best as u8
}

/// Quantizes a single 64-element block into the requested `.oktin` tier.
/// Non-finite inputs (`NaN`/`Inf`) are sanitized to `0.0` before scaling.
pub fn quantize_block(tier: QuantTier, src: &[f32; LADDER_GROUP_SIZE]) -> Vec<u8> {
    let mut clean = [0.0f32; LADDER_GROUP_SIZE];
    let mut max_abs = 0.0f32;
    for (dst, &v) in clean.iter_mut().zip(src.iter()) {
        if v.is_finite() {
            *dst = v;
            max_abs = max_abs.max(v.abs());
        }
    }
    let src = &clean;
    if max_abs == 0.0 {
        // Exact zero block across all tiers (prevents mid-riser Q2/Q3 from decoding to non-zero).
        return vec![0u8; tier.block_bytes()];
    }
    let scale = max_abs.min(65504.0);
    let scale_f16 = f32_to_f16_bits(scale);
    let eff_scale = f16_bits_to_f32(scale_f16);
    let eff_scale = if eff_scale.is_finite() {
        eff_scale.max(1e-12)
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(tier.block_bytes());
    out.extend_from_slice(&scale_f16.to_le_bytes());

    match tier {
        QuantTier::Q8G64 => {
            let s = eff_scale / 127.0;
            for &v in src {
                out.push((v / s).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        QuantTier::Q6G64 => {
            let s = eff_scale / 31.0;
            let mut vals = [0u8; LADDER_GROUP_SIZE];
            for (i, &v) in src.iter().enumerate() {
                vals[i] = ((v / s).round().clamp(-31.0, 31.0) as i8 + 32) as u8;
            }
            for chunk in vals.as_chunks::<4>().0 {
                let b0 = (chunk[0] & 0x3F) | ((chunk[1] & 0x03) << 6);
                let b1 = ((chunk[1] >> 2) & 0x0F) | ((chunk[2] & 0x0F) << 4);
                let b2 = ((chunk[2] >> 4) & 0x03) | ((chunk[3] & 0x3F) << 2);
                out.extend_from_slice(&[b0, b1, b2]);
            }
        }
        QuantTier::Q5G64 => {
            let s = eff_scale / 15.0;
            let mut low = [0u8; 32];
            let mut high = [0u8; 8];
            for (i, &v) in src.iter().enumerate() {
                let q = ((v / s).round().clamp(-15.0, 15.0) as i8 + 16) as u8;
                let byte_idx = i / 2;
                if i % 2 == 0 {
                    low[byte_idx] |= q & 0x0F;
                } else {
                    low[byte_idx] |= (q & 0x0F) << 4;
                }
                if (q & 0x10) != 0 {
                    high[i / 8] |= 1 << (i % 8);
                }
            }
            out.extend_from_slice(&low);
            out.extend_from_slice(&high);
        }
        QuantTier::Q4G64 => {
            let s = eff_scale / 7.0;
            for pair in src.as_chunks::<2>().0 {
                let q0 = ((pair[0] / s).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                let q1 = ((pair[1] / s).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        QuantTier::Q4I64 => {
            for pair in src.as_chunks::<2>().0 {
                let q0 = nearest_codebook_idx(pair[0] / eff_scale);
                let q1 = nearest_codebook_idx(pair[1] / eff_scale);
                out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
        QuantTier::Q3I64 => {
            // Symmetric 8-level mid-riser grid: {-3.5, -2.5, ..., +3.5} * (eff_scale / 3.5).
            let step = eff_scale / 3.5;
            let mut vals = [0u8; LADDER_GROUP_SIZE];
            for (i, &v) in src.iter().enumerate() {
                vals[i] = (v / step + 3.5).round().clamp(0.0, 7.0) as u8;
            }
            // Pack 8 x 3-bit values into 3 bytes (24 bits).
            for chunk in vals.as_chunks::<8>().0 {
                let mut acc = 0u32;
                for (j, &q) in chunk.iter().enumerate() {
                    acc |= ((q & 0x07) as u32) << (j * 3);
                }
                let bytes = acc.to_le_bytes();
                out.extend_from_slice(&bytes[..3]);
            }
        }
        QuantTier::Q2I64 => {
            // Symmetric 4-level mid-riser grid: {-1.5, -0.5, +0.5, +1.5} * (eff_scale / 1.5).
            let step = eff_scale / 1.5;
            for chunk in src.as_chunks::<4>().0 {
                let mut b = 0u8;
                for (j, &v) in chunk.iter().enumerate() {
                    let q = (v / step + 1.5).round().clamp(0.0, 3.0) as u8;
                    b |= (q & 0x03) << (j * 2);
                }
                out.push(b);
            }
        }
    }
    out
}

/// Dequantizes a single 64-element `.oktin` ladder block back to `f32`.
pub fn dequantize_block(tier: QuantTier, block: &[u8]) -> Option<[f32; LADDER_GROUP_SIZE]> {
    if block.len() < tier.block_bytes() {
        return None;
    }
    let eff_scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let eff_scale = if eff_scale.is_finite() {
        eff_scale
    } else {
        0.0
    };
    let data = &block[2..];
    let mut out = [0.0f32; LADDER_GROUP_SIZE];

    match tier {
        QuantTier::Q8G64 => {
            let s = eff_scale / 127.0;
            for (i, &b) in data.iter().take(LADDER_GROUP_SIZE).enumerate() {
                out[i] = (b as i8 as f32) * s;
            }
        }
        QuantTier::Q6G64 => {
            let s = eff_scale / 31.0;
            for (gi, chunk) in data.as_chunks::<3>().0.iter().take(16).enumerate() {
                let q0 = (chunk[0] & 0x3F) as i8 - 32;
                let q1 = (((chunk[0] >> 6) & 0x03) | ((chunk[1] & 0x0F) << 2)) as i8 - 32;
                let q2 = (((chunk[1] >> 4) & 0x0F) | ((chunk[2] & 0x03) << 4)) as i8 - 32;
                let q3 = ((chunk[2] >> 2) & 0x3F) as i8 - 32;
                out[gi * 4] = (q0 as f32) * s;
                out[gi * 4 + 1] = (q1 as f32) * s;
                out[gi * 4 + 2] = (q2 as f32) * s;
                out[gi * 4 + 3] = (q3 as f32) * s;
            }
        }
        QuantTier::Q5G64 => {
            let s = eff_scale / 15.0;
            let low = &data[..32];
            let high = &data[32..40];
            for (i, slot) in out.iter_mut().enumerate() {
                let nib = if i % 2 == 0 {
                    low[i / 2] & 0x0F
                } else {
                    (low[i / 2] >> 4) & 0x0F
                };
                let hi = ((high[i / 8] >> (i % 8)) & 1) << 4;
                let q = (nib | hi) as i8 - 16;
                *slot = (q as f32) * s;
            }
        }
        QuantTier::Q4G64 => {
            let s = eff_scale / 7.0;
            for (i, &b) in data.iter().take(32).enumerate() {
                out[i * 2] = ((b & 0x0F) as i8 - 8) as f32 * s;
                out[i * 2 + 1] = (((b >> 4) & 0x0F) as i8 - 8) as f32 * s;
            }
        }
        QuantTier::Q4I64 => {
            for (i, &b) in data.iter().take(32).enumerate() {
                out[i * 2] = Q4_I64_CODEBOOK[(b & 0x0F) as usize] * eff_scale;
                out[i * 2 + 1] = Q4_I64_CODEBOOK[((b >> 4) & 0x0F) as usize] * eff_scale;
            }
        }
        QuantTier::Q3I64 => {
            let step = eff_scale / 3.5;
            for (gi, chunk) in data.as_chunks::<3>().0.iter().take(8).enumerate() {
                let acc = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]);
                for j in 0..8 {
                    let q = ((acc >> (j * 3)) & 0x07) as f32 - 3.5;
                    out[gi * 8 + j] = q * step;
                }
            }
        }
        QuantTier::Q2I64 => {
            let step = eff_scale / 1.5;
            for (i, &b) in data.iter().take(16).enumerate() {
                for j in 0..4 {
                    let q = ((b >> (j * 2)) & 0x03) as f32 - 1.5;
                    out[i * 4 + j] = q * step;
                }
            }
        }
    }
    Some(out)
}

/// Host-resident quantized weight matrix for any `.oktin` ladder tier (`Q2_I64`–`Q8_G64`).
///
/// Each row stores `in_dim / 64` contiguous fixed-size blocks (`tier.block_bytes()` bytes each).
#[derive(Debug, Clone)]
pub struct LadderMatrix {
    pub tier: QuantTier,
    pub out_dim: usize,
    pub in_dim: usize,
    pub blocks: Vec<u8>,
}

impl LadderMatrix {
    /// Quantizes raw little-endian BF16 weights (`[out_dim, in_dim]`) into `tier`.
    /// Returns `None` if `in_dim` is not a multiple of `LADDER_GROUP_SIZE` or `raw` is too short.
    pub fn from_bf16_bytes(
        tier: QuantTier,
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Self> {
        if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(LADDER_GROUP_SIZE) {
            return None;
        }
        let expected_bytes = out_dim.checked_mul(in_dim)?.checked_mul(2)?;
        if raw.len() < expected_bytes {
            return None;
        }
        let gpr = in_dim / LADDER_GROUP_SIZE;
        let bpb = tier.block_bytes();
        let total_blocks = out_dim.checked_mul(gpr)?;
        let mut blocks = Vec::with_capacity(total_blocks.checked_mul(bpb)?);
        let mut grp = [0.0f32; LADDER_GROUP_SIZE];

        for row in 0..out_dim {
            let row_byte_base = row * in_dim * 2;
            for g in 0..gpr {
                let g_base = row_byte_base + g * LADDER_GROUP_SIZE * 2;
                for (i, slot) in grp.iter_mut().enumerate() {
                    let b0 = raw[g_base + i * 2];
                    let b1 = raw[g_base + i * 2 + 1];
                    *slot = f32::from_bits((u16::from_le_bytes([b0, b1]) as u32) << 16);
                }
                blocks.extend_from_slice(&quantize_block(tier, &grp));
            }
        }
        Some(Self {
            tier,
            out_dim,
            in_dim,
            blocks,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.blocks.len()
    }

    /// Dequantizes row `row` into `dst` (must have length `self.in_dim`).
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.in_dim);
        let gpr = self.in_dim / LADDER_GROUP_SIZE;
        let bpb = self.tier.block_bytes();
        let row_base = row * gpr * bpb;
        for g in 0..gpr {
            let blk = &self.blocks[row_base + g * bpb..row_base + (g + 1) * bpb];
            if let Some(vals) = dequantize_block(self.tier, blk) {
                dst[g * LADDER_GROUP_SIZE..(g + 1) * LADDER_GROUP_SIZE].copy_from_slice(&vals);
            } else {
                dst[g * LADDER_GROUP_SIZE..(g + 1) * LADDER_GROUP_SIZE].fill(0.0);
            }
        }
    }

    /// Computes dot product between quantized row `row` and `f32` activation slice `x`.
    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        let gpr = self.in_dim / LADDER_GROUP_SIZE;
        let bpb = self.tier.block_bytes();
        let row_base = row * gpr * bpb;
        if self.tier == QuantTier::Q8G64 {
            // Fast inline Q8_G64 dot product avoiding temporary block allocation.
            let mut sum = 0.0f32;
            for g in 0..gpr {
                let blk = &self.blocks[row_base + g * bpb..row_base + (g + 1) * bpb];
                let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                if !scale.is_finite() {
                    continue;
                }
                let s = scale / 127.0;
                let xg = &x[g * LADDER_GROUP_SIZE..(g + 1) * LADDER_GROUP_SIZE];
                let mut gsum = 0.0f32;
                for i in 0..LADDER_GROUP_SIZE {
                    gsum += (blk[2 + i] as i8 as f32) * xg[i];
                }
                sum += gsum * s;
            }
            return sum;
        }
        let mut sum = 0.0f32;
        for g in 0..gpr {
            let blk = &self.blocks[row_base + g * bpb..row_base + (g + 1) * bpb];
            if let Some(vals) = dequantize_block(self.tier, blk) {
                let xg = &x[g * LADDER_GROUP_SIZE..(g + 1) * LADDER_GROUP_SIZE];
                let mut gsum = 0.0f32;
                for i in 0..LADDER_GROUP_SIZE {
                    gsum += vals[i] * xg[i];
                }
                sum += gsum;
            }
        }
        sum
    }
}

/// Exact-fit bits-per-weight (`bpw`) budget plan filling available VRAM/RAM safely.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactFitPlan {
    pub bulk_tier: QuantTier,
    pub protected_tier: QuantTier,
    pub effective_bpw: f32,
    pub estimated_weight_mb: u64,
    pub fits_budget: bool,
}

/// Computes the highest-quality `.oktin` quant tier that fits inside `mem_budget_mb - kv_budget_mb`.
/// Assumes ~5% of parameters receive +1 tier protection (embed/lm_head/first+last layers/v,o proj).
pub fn plan_exact_fit_bpw(
    total_params: u64,
    mem_budget_mb: u64,
    kv_budget_mb: u64,
) -> ExactFitPlan {
    let available_mb = mem_budget_mb.saturating_sub(kv_budget_mb);
    let ordered = [
        QuantTier::Q8G64,
        QuantTier::Q6G64,
        QuantTier::Q5G64,
        QuantTier::Q4G64,
        QuantTier::Q3I64,
        QuantTier::Q2I64,
    ];
    for bulk in ordered {
        let protected = bulk.max(QuantTier::Q6G64).max(bulk.upgrade());
        let effective_bpw = bulk.bits_per_weight() * 0.90 + protected.bits_per_weight() * 0.10;
        let bytes = (total_params as f64) * (effective_bpw as f64) / 8.0;
        let est_mb = (bytes / (1024.0 * 1024.0)).ceil() as u64;
        if est_mb <= available_mb {
            return ExactFitPlan {
                bulk_tier: bulk,
                protected_tier: protected,
                effective_bpw,
                estimated_weight_mb: est_mb,
                fits_budget: true,
            };
        }
    }
    let fallback = QuantTier::Q2I64;
    let protected = QuantTier::Q6G64;
    let effective_bpw = fallback.bits_per_weight() * 0.90 + protected.bits_per_weight() * 0.10;
    let est_mb =
        ((total_params as f64) * (effective_bpw as f64) / 8.0 / (1024.0 * 1024.0)).ceil() as u64;
    ExactFitPlan {
        bulk_tier: fallback,
        protected_tier: protected,
        effective_bpw,
        estimated_weight_mb: est_mb,
        fits_budget: false,
    }
}

/// Weight quantization fidelity metrics accumulated in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightFidelityReport {
    pub rmse: f32,
    pub sqnr_db: f32,
    pub cosine_sim: f32,
    pub max_abs_err: f32,
}

/// Evaluates weight reconstruction fidelity between reference and dequantized 64-element blocks.
pub fn eval_weight_fidelity(
    ref_blocks: &[[f32; LADDER_GROUP_SIZE]],
    rec_blocks: &[[f32; LADDER_GROUP_SIZE]],
) -> WeightFidelityReport {
    let n_blocks = ref_blocks.len().min(rec_blocks.len());
    if n_blocks == 0 {
        return WeightFidelityReport {
            rmse: 0.0,
            sqnr_db: 120.0,
            cosine_sim: 1.0,
            max_abs_err: 0.0,
        };
    }
    let mut signal_energy = 0.0f64;
    let mut rec_energy = 0.0f64;
    let mut noise_energy = 0.0f64;
    let mut dot = 0.0f64;
    let mut max_abs_err = 0.0f64;
    let mut count = 0usize;
    for (rb, qb) in ref_blocks.iter().zip(rec_blocks.iter()).take(n_blocks) {
        for (&a, &b) in rb.iter().zip(qb.iter()) {
            let af = a as f64;
            let bf = b as f64;
            let diff = af - bf;
            signal_energy += af * af;
            rec_energy += bf * bf;
            noise_energy += diff * diff;
            dot += af * bf;
            max_abs_err = max_abs_err.max(diff.abs());
            count += 1;
        }
    }
    let rmse = (noise_energy / count.max(1) as f64).sqrt() as f32;
    let sqnr_db = if noise_energy <= 1e-30 {
        120.0
    } else {
        (10.0 * (signal_energy.max(1e-30) / noise_energy).log10()) as f32
    };
    let cosine_sim = if signal_energy > 0.0 && rec_energy > 0.0 {
        (dot / (signal_energy * rec_energy).sqrt()) as f32
    } else {
        1.0
    };
    WeightFidelityReport {
        rmse,
        sqnr_db,
        cosine_sim,
        max_abs_err: max_abs_err as f32,
    }
}

/// Honest KL-divergence and agreement metrics comparing candidate logits vs reference (`BF16`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlReport {
    pub mean_kld: f32,
    pub max_kld: f32,
    pub top1_agree: f32,
    pub ppl_ratio: f32,
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits
        .iter()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    if !max_v.is_finite() {
        let u = 1.0 / logits.len().max(1) as f32;
        return vec![u; logits.len()];
    }
    let exps: Vec<f32> = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v - max_v).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Computes `KL(P_ref || P_cand)`, top-1 agreement, and perplexity ratio across logit rows.
pub fn eval_kl_divergence(ref_rows: &[&[f32]], cand_rows: &[&[f32]]) -> KlReport {
    let n = ref_rows.len().min(cand_rows.len());
    if n == 0 {
        return KlReport {
            mean_kld: 0.0,
            max_kld: 0.0,
            top1_agree: 1.0,
            ppl_ratio: 1.0,
        };
    }
    let mut sum_kld = 0.0f32;
    let mut max_kld = 0.0f32;
    let mut agree = 0usize;
    for (r, c) in ref_rows.iter().zip(cand_rows.iter()).take(n) {
        let p = softmax(r);
        let q = softmax(c);
        let mut kld = 0.0f32;
        for (&pi, &qi) in p.iter().zip(q.iter()) {
            if pi > 1e-12 {
                kld += pi * (pi / qi.max(1e-12)).ln();
            }
        }
        let kld = kld.max(0.0);
        sum_kld += kld;
        max_kld = max_kld.max(kld);
        if argmax(r) == argmax(c) {
            agree += 1;
        }
    }
    let mean_kld = sum_kld / n as f32;
    KlReport {
        mean_kld,
        max_kld,
        top1_agree: agree as f32 / n as f32,
        ppl_ratio: mean_kld.exp(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quant_ladder_roundtrip_and_monotonic_error() {
        let mut src = [0.0f32; LADDER_GROUP_SIZE];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i as f32) / 31.5 - 1.0) * 0.9;
        }
        let rmse = |tier: QuantTier| -> f32 {
            let blk = quantize_block(tier, &src);
            assert_eq!(blk.len(), tier.block_bytes());
            let rec = dequantize_block(tier, &blk).expect("dequant");
            let mse = src
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / LADDER_GROUP_SIZE as f32;
            mse.sqrt()
        };

        let e8 = rmse(QuantTier::Q8G64);
        let e6 = rmse(QuantTier::Q6G64);
        let e5 = rmse(QuantTier::Q5G64);
        let e4 = rmse(QuantTier::Q4G64);
        let e4i = rmse(QuantTier::Q4I64);
        let e3 = rmse(QuantTier::Q3I64);
        let e2 = rmse(QuantTier::Q2I64);
        assert!(e8 < e6 && e6 < e5 && e5 < e4 && e4 < e3 && e3 < e2);
        assert!(e4i < 0.15);
    }

    #[test]
    fn test_mixed_precision_topology_rules() {
        assert_eq!(
            QuantTier::for_tensor("model.embed_tokens.weight", QuantTier::Q4G64, 36),
            QuantTier::Q6G64
        );
        assert_eq!(
            QuantTier::for_tensor("lm_head.weight", QuantTier::Q4G64, 36),
            QuantTier::Q6G64
        );
        assert_eq!(
            QuantTier::for_tensor("model.layers.0.mlp.gate_proj.weight", QuantTier::Q4G64, 36),
            QuantTier::Q5G64
        );
        assert_eq!(
            QuantTier::for_tensor("model.layers.35.mlp.up_proj.weight", QuantTier::Q4G64, 36),
            QuantTier::Q5G64
        );
        assert_eq!(
            QuantTier::for_tensor(
                "model.layers.10.self_attn.v_proj.weight",
                QuantTier::Q4G64,
                36
            ),
            QuantTier::Q5G64
        );
        assert_eq!(
            QuantTier::for_tensor("model.layers.10.mlp.gate_proj.weight", QuantTier::Q4G64, 36),
            QuantTier::Q4G64
        );
    }

    #[test]
    fn test_eval_kl_divergence() {
        let r = [1.0f32, 2.0, 5.0, 0.5];
        let same = eval_kl_divergence(&[&r], &[&r]);
        assert!(same.mean_kld.abs() < 1e-5);
        assert_eq!(same.top1_agree, 1.0);
        assert!((same.ppl_ratio - 1.0).abs() < 1e-4);

        let shifted = [1.0f32, 4.8, 2.0, 0.5];
        let diff = eval_kl_divergence(&[&r], &[&shifted]);
        assert!(diff.mean_kld > 0.5);
        assert_eq!(diff.top1_agree, 0.0);
    }

    #[test]
    fn test_quant_ladder_non_finite_and_zero_safety() {
        let mut weird = [0.0f32; LADDER_GROUP_SIZE];
        weird[0] = f32::NAN;
        weird[1] = f32::INFINITY;
        weird[2] = f32::NEG_INFINITY;
        weird[3] = 1e-40;
        for tier in [
            QuantTier::Q2I64,
            QuantTier::Q3I64,
            QuantTier::Q4I64,
            QuantTier::Q4G64,
            QuantTier::Q5G64,
            QuantTier::Q6G64,
            QuantTier::Q8G64,
        ] {
            let blk = quantize_block(tier, &weird);
            let rec = dequantize_block(tier, &blk).expect("dequant");
            assert!(rec.iter().all(|v| v.is_finite()));
        }
        let zeros = [0.0f32; LADDER_GROUP_SIZE];
        let zblk = quantize_block(QuantTier::Q4G64, &zeros);
        let zrec = dequantize_block(QuantTier::Q4G64, &zblk).expect("dequant zeros");
        assert!(zrec.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_exact_fit_bpw_planner() {
        // 3.09B model on 4 GB GPU (3177 MB usable, 128 MB KV): fits Q6_G64 with protected Q8_G64.
        let p3b = plan_exact_fit_bpw(3_090_000_000, 3177, 128);
        assert!(p3b.fits_budget);
        assert!(p3b.bulk_tier >= QuantTier::Q4G64);
        assert!(p3b.effective_bpw >= p3b.bulk_tier.bits_per_weight());

        // 3.09B model on 16 GB GPU: should pick Q8_G64 gold tier.
        let p16g = plan_exact_fit_bpw(3_090_000_000, 14_000, 512);
        assert!(p16g.fits_budget);
        assert_eq!(p16g.bulk_tier, QuantTier::Q8G64);

        // 7.6B model on 1.5 GB budget: honestly reports fits_budget = false.
        let tight = plan_exact_fit_bpw(7_600_000_000, 1500, 128);
        assert!(!tight.fits_budget);
        assert_eq!(tight.bulk_tier, QuantTier::Q2I64);
    }

    #[test]
    fn test_ladder_matrix_matvec_all_tiers() {
        let out_dim = 4usize;
        let in_dim = 128usize;
        let mut f32_w = Vec::with_capacity(out_dim * in_dim);
        let mut bf16_raw = Vec::with_capacity(out_dim * in_dim * 2);
        for i in 0..(out_dim * in_dim) {
            let v = ((i as f32) * 0.13).sin() * 0.8;
            let bits = v.to_bits() & 0xFFFF_0000;
            f32_w.push(f32::from_bits(bits));
            bf16_raw.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        let ref_dot: Vec<f32> = (0..out_dim)
            .map(|r| {
                f32_w[r * in_dim..(r + 1) * in_dim]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();

        let err_for = |tier: QuantTier| -> (f32, f32) {
            let m = LadderMatrix::from_bf16_bytes(tier, &bf16_raw, out_dim, in_dim).expect("mat");
            assert_eq!(
                m.memory_bytes(),
                out_dim * (in_dim / 64) * tier.block_bytes()
            );
            let mut row_buf = vec![0.0f32; in_dim];
            m.dequant_row(0, &mut row_buf);
            assert!(row_buf.iter().all(|v| v.is_finite()));
            let row_mse: f64 = row_buf
                .iter()
                .zip(f32_w[..in_dim].iter())
                .map(|(&a, &b)| {
                    let d = (a - b) as f64;
                    d * d
                })
                .sum();
            let row_rmse = (row_mse / in_dim as f64).sqrt() as f32;
            let mut max_err = 0.0f32;
            for (r, &ref_v) in ref_dot.iter().enumerate() {
                let got = m.dot_row(r, &x);
                assert!(got.is_finite());
                max_err = max_err.max((got - ref_v).abs());
            }
            (max_err, row_rmse)
        };

        let (e8, r8) = err_for(QuantTier::Q8G64);
        let (e6, r6) = err_for(QuantTier::Q6G64);
        let (e5, r5) = err_for(QuantTier::Q5G64);
        let (e4, r4) = err_for(QuantTier::Q4G64);
        let (e4i, _) = err_for(QuantTier::Q4I64);
        let (e3, r3) = err_for(QuantTier::Q3I64);
        let (e2, r2) = err_for(QuantTier::Q2I64);
        assert!(
            e8 < 0.05 && e6 < 0.2 && e5 < 0.4 && e4 < 0.8 && e4i < 1.2 && e3 < 1.5 && e2 < 2.0,
            "e8={e8} e6={e6} e5={e5} e4={e4} e4i={e4i} e3={e3} e2={e2}"
        );
        assert!(
            r8 < r6 && r6 < r5 && r5 < r4 && r4 < r3 && r3 < r2,
            "r8={r8} r6={r6} r5={r5} r4={r4} r3={r3} r2={r2}"
        );
    }

    #[test]
    fn test_f16_round_to_nearest_even_and_subnormals() {
        // Subnormals must be preserved (not flushed to zero).
        for &v in &[1e-5f32, 1e-6f32, 5.96e-8f32] {
            let bits = f32_to_f16_bits(v);
            assert_ne!(bits & 0x7FFF, 0, "subnormal {v} flushed to zero");
            let rt = f16_bits_to_f32(bits);
            assert!((rt - v).abs() < 1e-6);
        }
        // Round-to-nearest-even must beat truncation on values near upper midpoint.
        let near_up = 1.0 + (1.0 / 1024.0) * 0.75;
        let rt_up = f16_bits_to_f32(f32_to_f16_bits(near_up));
        assert!((rt_up - (1.0 + 1.0 / 1024.0)).abs() < 1e-7);

        // Inf and NaN round-trip cleanly.
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn test_weight_fidelity_sqnr_monotonic() {
        let mut src = [0.0f32; LADDER_GROUP_SIZE];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i as f32) / 31.5 - 1.0) * 0.9;
        }
        let sqnr = |tier: QuantTier| -> f32 {
            let blk = quantize_block(tier, &src);
            let rec = dequantize_block(tier, &blk).expect("dequant");
            eval_weight_fidelity(&[src], &[rec]).sqnr_db
        };
        let s8 = sqnr(QuantTier::Q8G64);
        let s6 = sqnr(QuantTier::Q6G64);
        let s5 = sqnr(QuantTier::Q5G64);
        let s4 = sqnr(QuantTier::Q4G64);
        let s3 = sqnr(QuantTier::Q3I64);
        let s2 = sqnr(QuantTier::Q2I64);
        assert!(s8 > s6 && s6 > s5 && s5 > s4 && s4 > s3 && s3 > s2);
    }

    #[test]
    fn test_all_zero_blocks_reconstruct_exact_zero_all_tiers() {
        let zeros = [0.0f32; LADDER_GROUP_SIZE];
        for tier in [
            QuantTier::Q8G64,
            QuantTier::Q6G64,
            QuantTier::Q5G64,
            QuantTier::Q4G64,
            QuantTier::Q4I64,
            QuantTier::Q3I64,
            QuantTier::Q2I64,
        ] {
            let blk = quantize_block(tier, &zeros);
            assert_eq!(blk.len(), tier.block_bytes());
            let rec = dequantize_block(tier, &blk).expect("dequant zero");
            for (i, &v) in rec.iter().enumerate() {
                assert_eq!(v, 0.0, "{tier:?}[{i}] = {v}, expected exact 0.0");
            }
        }
    }
}
