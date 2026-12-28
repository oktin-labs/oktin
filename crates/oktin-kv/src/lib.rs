pub mod radix;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheTier {
    HotVram,
    WarmRam,
    ColdNvme,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantization {
    F32,
    Q8,
    Q4,
    /// Asymmetric affine 8-bit (`zero_point + q * scale`, MLX/oMLX style) for skewed KV channels.
    Affine8,
    /// Asymmetric affine 4-bit packed (`zero_point + q * scale`, MLX/oMLX style) for skewed KV channels.
    Affine4,
}

fn affine_params(values: &[f32], qmax: f64) -> (f64, f64) {
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in values {
        if v.is_finite() {
            let d = v as f64;
            min_v = min_v.min(d);
            max_v = max_v.max(d);
        }
    }
    if !min_v.is_finite() {
        return (0.0, 1.0);
    }
    let span = (max_v - min_v).max(0.0);
    let scale = if span == 0.0 || !span.is_finite() {
        1.0
    } else {
        (span / qmax).min(f32::MAX as f64)
    };
    (min_v, scale)
}

#[inline]
fn affine_quant(v: f32, min_v: f64, scale: f64, qmax: f64) -> f64 {
    let fv = if v.is_finite() { v as f64 } else { min_v };
    let q = (fv - min_v) / scale;
    if q.is_finite() {
        q.round().clamp(0.0, qmax)
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvHashMode {
    /// Fast non-cryptographic hash for single-user local mode.
    Fnv1a,
    /// Cryptographic SHA-256 hash (truncated to 64-bit) for multi-tenant IaaS isolation.
    Sha256,
}

#[derive(Debug, Clone)]
pub enum QuantizedPayload {
    F32(Vec<f32>),
    Q8 {
        scale: f32,
        data: Vec<i8>,
    },
    Q4 {
        scale: f32,
        len: usize,
        packed: Vec<u8>,
    },
    Affine8 {
        scale: f32,
        zero_point: f32,
        data: Vec<u8>,
    },
    Affine4 {
        scale: f32,
        zero_point: f32,
        len: usize,
        packed: Vec<u8>,
    },
}

impl QuantizedPayload {
    pub fn from_f32(values: &[f32], quant: KvQuantization) -> Self {
        match quant {
            KvQuantization::F32 => QuantizedPayload::F32(values.to_vec()),
            KvQuantization::Q8 => {
                let max_abs = values
                    .iter()
                    .filter(|v| v.is_finite())
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
                let data = values
                    .iter()
                    .map(|&v| {
                        if v.is_finite() {
                            (v / scale).round().clamp(-127.0, 127.0) as i8
                        } else {
                            0
                        }
                    })
                    .collect();
                QuantizedPayload::Q8 { scale, data }
            }
            KvQuantization::Q4 => {
                let max_abs = values
                    .iter()
                    .filter(|v| v.is_finite())
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
                let mut packed = Vec::with_capacity(values.len().div_ceil(2));
                for chunk in values.chunks(2) {
                    let v0 = if chunk[0].is_finite() { chunk[0] } else { 0.0 };
                    let q0 = ((v0 / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
                    let q1 = if chunk.len() > 1 {
                        let v1 = if chunk[1].is_finite() { chunk[1] } else { 0.0 };
                        ((v1 / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8
                    } else {
                        8
                    };
                    packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
                QuantizedPayload::Q4 {
                    scale,
                    len: values.len(),
                    packed,
                }
            }
            KvQuantization::Affine8 => {
                let (min_v, scale) = affine_params(values, 255.0);
                let data = values
                    .iter()
                    .map(|&v| affine_quant(v, min_v, scale, 255.0) as u8)
                    .collect();
                QuantizedPayload::Affine8 {
                    scale: scale as f32,
                    zero_point: min_v as f32,
                    data,
                }
            }
            KvQuantization::Affine4 => {
                let (min_v, scale) = affine_params(values, 15.0);
                let mut packed = Vec::with_capacity(values.len().div_ceil(2));
                for chunk in values.chunks(2) {
                    let q0 = affine_quant(chunk[0], min_v, scale, 15.0) as u8;
                    let q1 = if chunk.len() > 1 {
                        affine_quant(chunk[1], min_v, scale, 15.0) as u8
                    } else {
                        0
                    };
                    packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
                QuantizedPayload::Affine4 {
                    scale: scale as f32,
                    zero_point: min_v as f32,
                    len: values.len(),
                    packed,
                }
            }
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            QuantizedPayload::F32(v) => v.clone(),
            QuantizedPayload::Q8 { scale, data } => {
                data.iter().map(|&q| (q as f32) * scale).collect()
            }
            QuantizedPayload::Q4 { scale, len, packed } => {
                let mut out = Vec::with_capacity(*len);
                for &byte in packed {
                    if out.len() < *len {
                        let q0 = (byte & 0x0F) as i8 - 8;
                        out.push((q0 as f32) * scale);
                    }
                    if out.len() < *len {
                        let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
                        out.push((q1 as f32) * scale);
                    }
                }
                out
            }
            QuantizedPayload::Affine8 {
                scale,
                zero_point,
                data,
            } => data
                .iter()
                .map(|&q| {
                    (*zero_point as f64 + (q as f64) * (*scale as f64))
                        .clamp(f32::MIN as f64, f32::MAX as f64) as f32
                })
                .collect(),
            QuantizedPayload::Affine4 {
                scale,
                zero_point,
                len,
                packed,
            } => {
                let mut out = Vec::with_capacity(*len);
                let (zp, sc) = (*zero_point as f64, *scale as f64);
                for &byte in packed {
                    if out.len() < *len {
                        let q0 = (byte & 0x0F) as f64;
                        out.push((zp + q0 * sc).clamp(f32::MIN as f64, f32::MAX as f64) as f32);
                    }
                    if out.len() < *len {
                        let q1 = ((byte >> 4) & 0x0F) as f64;
                        out.push((zp + q1 * sc).clamp(f32::MIN as f64, f32::MAX as f64) as f32);
                    }
                }
                out
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            QuantizedPayload::F32(v) => v.len() * std::mem::size_of::<f32>(),
            QuantizedPayload::Q8 { data, .. } => data.len() + std::mem::size_of::<f32>(),
            QuantizedPayload::Q4 { packed, .. } => packed.len() + std::mem::size_of::<f32>(),
            QuantizedPayload::Affine8 { data, .. } => data.len() + 2 * std::mem::size_of::<f32>(),
            QuantizedPayload::Affine4 { packed, .. } => {
                packed.len() + 2 * std::mem::size_of::<f32>()
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            QuantizedPayload::F32(v) => {
                out.push(0);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for &f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            QuantizedPayload::Q8 { scale, data } => {
                out.push(1);
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                for &q in data {
                    out.push(q as u8);
                }
            }
            QuantizedPayload::Q4 { scale, len, packed } => {
                out.push(2);
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend_from_slice(&(*len as u32).to_le_bytes());
                out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                out.extend_from_slice(packed);
            }
            QuantizedPayload::Affine8 {
                scale,
                zero_point,
                data,
            } => {
                out.push(3);
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend_from_slice(&zero_point.to_le_bytes());
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                out.extend_from_slice(data);
            }
            QuantizedPayload::Affine4 {
                scale,
                zero_point,
                len,
                packed,
            } => {
                out.push(4);
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend_from_slice(&zero_point.to_le_bytes());
                out.extend_from_slice(&(*len as u32).to_le_bytes());
                out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                out.extend_from_slice(packed);
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let tag = *bytes.first()?;
        match tag {
            0 => {
                if bytes.len() < 5 {
                    return None;
                }
                let len = u32::from_le_bytes(bytes[1..5].try_into().ok()?) as usize;
                let data_bytes = len.checked_mul(4)?;
                if bytes.len() < 5usize.checked_add(data_bytes)? {
                    return None;
                }
                let mut v = Vec::with_capacity(len);
                let mut idx = 5;
                for _ in 0..len {
                    let f = f32::from_le_bytes(bytes.get(idx..idx + 4)?.try_into().ok()?);
                    v.push(f);
                    idx += 4;
                }
                Some(QuantizedPayload::F32(v))
            }
            1 => {
                if bytes.len() < 9 {
                    return None;
                }
                let scale = f32::from_le_bytes(bytes[1..5].try_into().ok()?);
                if !scale.is_finite() || scale < 0.0 {
                    return None;
                }
                let len = u32::from_le_bytes(bytes[5..9].try_into().ok()?) as usize;
                let end = 9usize.checked_add(len)?;
                let slice = bytes.get(9..end)?;
                let data = slice.iter().map(|&b| b as i8).collect();
                Some(QuantizedPayload::Q8 { scale, data })
            }
            2 => {
                if bytes.len() < 13 {
                    return None;
                }
                let scale = f32::from_le_bytes(bytes[1..5].try_into().ok()?);
                if !scale.is_finite() || scale < 0.0 {
                    return None;
                }
                let len = u32::from_le_bytes(bytes[5..9].try_into().ok()?) as usize;
                let plen = u32::from_le_bytes(bytes[9..13].try_into().ok()?) as usize;
                if plen != len.div_ceil(2) {
                    return None;
                }
                let end = 13usize.checked_add(plen)?;
                let packed = bytes.get(13..end)?.to_vec();
                Some(QuantizedPayload::Q4 { scale, len, packed })
            }
            3 => {
                if bytes.len() < 13 {
                    return None;
                }
                let scale = f32::from_le_bytes(bytes[1..5].try_into().ok()?);
                let zero_point = f32::from_le_bytes(bytes[5..9].try_into().ok()?);
                if !scale.is_finite() || scale < 0.0 || !zero_point.is_finite() {
                    return None;
                }
                let len = u32::from_le_bytes(bytes[9..13].try_into().ok()?) as usize;
                let end = 13usize.checked_add(len)?;
                let data = bytes.get(13..end)?.to_vec();
                Some(QuantizedPayload::Affine8 {
                    scale,
                    zero_point,
                    data,
                })
            }
            4 => {
                if bytes.len() < 17 {
                    return None;
                }
                let scale = f32::from_le_bytes(bytes[1..5].try_into().ok()?);
                let zero_point = f32::from_le_bytes(bytes[5..9].try_into().ok()?);
                if !scale.is_finite() || scale < 0.0 || !zero_point.is_finite() {
                    return None;
                }
                let len = u32::from_le_bytes(bytes[9..13].try_into().ok()?) as usize;
                let plen = u32::from_le_bytes(bytes[13..17].try_into().ok()?) as usize;
                if plen != len.div_ceil(2) {
                    return None;
                }
                let end = 17usize.checked_add(plen)?;
                let packed = bytes.get(17..end)?.to_vec();
                Some(QuantizedPayload::Affine4 {
                    scale,
                    zero_point,
                    len,
                    packed,
                })
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBlockRole {
    /// Pinned system prompt / static anchor prefix (kept at high precision).
    Anchor,
    /// Dynamic conversation history (compressed Q8 -> Q4 before eviction per MiKV).
    History,
}

#[derive(Debug, Clone)]
pub struct KvBlock {
    pub hash: u64,
    pub token_count: usize,
    pub tier: CacheTier,
    pub role: KvBlockRole,
    pub last_access_seq: u64,
    pub access_count: u64,
    pub byte_size: usize,
    payload: Option<QuantizedPayload>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KvStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_tokens_served: u64,
    pub hot_bytes: usize,
    pub warm_bytes: usize,
    pub cold_bytes: usize,
    pub demotions: u64,
    pub evictions: u64,
}

pub struct KvCacheManager {
    block_size: usize,
    quantization: KvQuantization,
    hash_mode: KvHashMode,
    hot_budget_bytes: usize,
    warm_budget_bytes: usize,
    cold_dir: Option<PathBuf>,
    blocks: HashMap<u64, KvBlock>,
    radix: radix::RadixPrefixTree,
    seq: u64,
    stats: KvStats,
}

impl KvCacheManager {
    pub fn new(
        block_size: usize,
        quantization: KvQuantization,
        hot_budget_bytes: usize,
        warm_budget_bytes: usize,
        cold_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_hash_mode(
            block_size,
            quantization,
            KvHashMode::Fnv1a,
            hot_budget_bytes,
            warm_budget_bytes,
            cold_dir,
        )
    }

    pub fn with_hash_mode(
        block_size: usize,
        quantization: KvQuantization,
        hash_mode: KvHashMode,
        hot_budget_bytes: usize,
        warm_budget_bytes: usize,
        cold_dir: Option<PathBuf>,
    ) -> Self {
        if let Some(dir) = &cold_dir {
            let _ = fs::create_dir_all(dir);
        }
        Self {
            block_size: block_size.max(1),
            quantization,
            hash_mode,
            hot_budget_bytes,
            warm_budget_bytes,
            cold_dir,
            blocks: HashMap::new(),
            radix: radix::RadixPrefixTree::new(),
            seq: 0,
            stats: KvStats::default(),
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Indexes a token sequence in the internal radix prefix tree for fine-grained reuse.
    pub fn radix_insert(&mut self, tokens: &[u32], slot_id: u64) -> usize {
        self.radix.insert(tokens, slot_id)
    }

    /// Returns the longest cached token prefix length in the radix prefix tree.
    pub fn radix_match_len(&mut self, tokens: &[u32]) -> usize {
        self.radix.longest_match(tokens).matched_tokens
    }

    /// Evicts unpinned cold radix leaves down to `max_tokens`.
    pub fn radix_evict_to_budget(&mut self, max_tokens: usize) -> usize {
        self.radix.evict_to_budget(max_tokens)
    }

    pub fn stats(&self) -> KvStats {
        let mut s = self.stats.clone();
        s.hot_bytes = self
            .blocks
            .values()
            .filter(|b| b.tier == CacheTier::HotVram)
            .map(|b| b.byte_size)
            .sum();
        s.warm_bytes = self
            .blocks
            .values()
            .filter(|b| b.tier == CacheTier::WarmRam)
            .map(|b| b.byte_size)
            .sum();
        s.cold_bytes = self
            .blocks
            .values()
            .filter(|b| b.tier == CacheTier::ColdNvme)
            .map(|b| b.byte_size)
            .sum();
        s
    }

    /// Computes a deterministic, tenant-isolated prefix hash chain over token blocks.
    pub fn prefix_block_hashes(
        &self,
        tenant_id: Option<&str>,
        model_id: &str,
        tokens: &[u32],
    ) -> Vec<(u64, usize)> {
        match self.hash_mode {
            KvHashMode::Fnv1a => {
                let mut state = fnv1a_seed(tenant_id, model_id);
                let mut out = Vec::new();
                for chunk in tokens.chunks(self.block_size) {
                    if chunk.len() < self.block_size {
                        break;
                    }
                    for &tok in chunk {
                        state = fnv1a_mix_u32(state, tok);
                    }
                    out.push((state, chunk.len()));
                }
                out
            }
            KvHashMode::Sha256 => {
                let mut prev_digest = sha256_seed(tenant_id, model_id);
                let mut out = Vec::new();
                for chunk in tokens.chunks(self.block_size) {
                    if chunk.len() < self.block_size {
                        break;
                    }
                    let mut block_input = Vec::with_capacity(32 + chunk.len() * 4);
                    block_input.extend_from_slice(&prev_digest);
                    for &tok in chunk {
                        block_input.extend_from_slice(&tok.to_le_bytes());
                    }
                    prev_digest = sha256(&block_input);
                    let hash_u64 = u64::from_le_bytes([
                        prev_digest[0],
                        prev_digest[1],
                        prev_digest[2],
                        prev_digest[3],
                        prev_digest[4],
                        prev_digest[5],
                        prev_digest[6],
                        prev_digest[7],
                    ]);
                    out.push((hash_u64, chunk.len()));
                }
                out
            }
        }
    }

    /// Looks up contiguous cached prefix blocks; stops at the first cache miss.
    /// Returns the number of cached tokens and their dequantized payloads.
    pub fn lookup_prefix(
        &mut self,
        tenant_id: Option<&str>,
        model_id: &str,
        tokens: &[u32],
    ) -> (usize, Vec<Vec<f32>>) {
        let hashes = self.prefix_block_hashes(tenant_id, model_id, tokens);
        let mut cached_tokens = 0usize;
        let mut payloads = Vec::new();

        for (hash, tok_count) in hashes {
            self.seq += 1;
            let seq = self.seq;

            let maybe_tier = self.blocks.get(&hash).map(|b| b.tier);
            match maybe_tier {
                Some(CacheTier::HotVram | CacheTier::WarmRam) => {
                    if let Some(block) = self.blocks.get_mut(&hash) {
                        block.last_access_seq = seq;
                        block.access_count += 1;
                        block.tier = CacheTier::HotVram;
                        if let Some(p) = &block.payload {
                            payloads.push(p.to_f32());
                        }
                    }
                    self.stats.hits += 1;
                    self.stats.cached_tokens_served += tok_count as u64;
                    cached_tokens += tok_count;
                }
                Some(CacheTier::ColdNvme) => {
                    if let Some(loaded) = self.read_cold_block(hash) {
                        let f32_vals = loaded.to_f32();
                        if let Some(block) = self.blocks.get_mut(&hash) {
                            block.last_access_seq = seq;
                            block.access_count += 1;
                            block.tier = CacheTier::HotVram;
                            block.payload = Some(loaded);
                        }
                        payloads.push(f32_vals);
                        self.stats.hits += 1;
                        self.stats.cached_tokens_served += tok_count as u64;
                        cached_tokens += tok_count;
                    } else {
                        self.blocks.remove(&hash);
                        self.stats.misses += 1;
                        break;
                    }
                }
                None => {
                    self.stats.misses += 1;
                    break;
                }
            }
        }

        self.enforce_budgets();
        (cached_tokens, payloads)
    }

    pub fn insert_block(&mut self, hash: u64, token_count: usize, kv_values: &[f32]) {
        self.insert_block_with_role(hash, token_count, kv_values, KvBlockRole::History);
    }

    pub fn insert_block_with_role(
        &mut self,
        hash: u64,
        token_count: usize,
        kv_values: &[f32],
        role: KvBlockRole,
    ) {
        self.seq += 1;
        let target_quant = match role {
            KvBlockRole::Anchor => self.quantization,
            KvBlockRole::History => self.quantization,
        };
        let payload = QuantizedPayload::from_f32(kv_values, target_quant);
        let byte_size = payload.byte_size();
        let block = KvBlock {
            hash,
            token_count,
            tier: CacheTier::HotVram,
            role,
            last_access_seq: self.seq,
            access_count: 1,
            byte_size,
            payload: Some(payload),
        };
        self.blocks.insert(hash, block);
        self.enforce_budgets();
    }

    /// MiKV precision downgrade: compresses non-anchor History blocks from F32/Q8 to Q4
    /// in-place to preserve recall without evicting context. Returns bytes reclaimed.
    pub fn compress_history_to_q4(&mut self) -> usize {
        let mut reclaimed = 0usize;
        for block in self.blocks.values_mut() {
            if block.role == KvBlockRole::Anchor {
                continue;
            }
            if let Some(payload) = &block.payload
                && !matches!(payload, QuantizedPayload::Q4 { .. })
            {
                let old_bytes = block.byte_size;
                let f32_vals = payload.to_f32();
                let q4 = QuantizedPayload::from_f32(&f32_vals, KvQuantization::Q4);
                let new_bytes = q4.byte_size();
                block.payload = Some(q4);
                block.byte_size = new_bytes;
                reclaimed += old_bytes.saturating_sub(new_bytes);
            }
        }
        reclaimed
    }

    pub fn block_role(&self, hash: u64) -> Option<KvBlockRole> {
        self.blocks.get(&hash).map(|b| b.role)
    }

    pub fn is_block_q4(&self, hash: u64) -> bool {
        self.blocks
            .get(&hash)
            .and_then(|b| b.payload.as_ref())
            .is_some_and(|p| matches!(p, QuantizedPayload::Q4 { .. }))
    }

    /// Persists all in-memory (HotVram / WarmRam) KV prefix blocks plus a manifest file
    /// to `cold_dir` so multi-turn coding sessions survive daemon restarts.
    pub fn persist_hot_blocks(&self) -> usize {
        let Some(ref dir) = self.cold_dir else {
            return 0;
        };
        if fs::create_dir_all(dir).is_err() {
            return 0;
        }
        let mut manifest = String::new();
        let mut saved = 0usize;
        for b in self.blocks.values() {
            let role_code = match b.role {
                KvBlockRole::Anchor => 'A',
                KvBlockRole::History => 'H',
            };
            let wrote = if let Some(ref payload) = b.payload {
                let bytes = payload.to_bytes();
                let tmp = dir.join(format!("{:016x}.kv.tmp", b.hash));
                let dst = dir.join(format!("{:016x}.kv", b.hash));
                if fs::write(&tmp, &bytes).is_ok() && fs::rename(&tmp, &dst).is_ok() {
                    true
                } else {
                    let _ = fs::remove_file(&tmp);
                    false
                }
            } else {
                // Already spilled to ColdNvme on disk.
                dir.join(format!("{:016x}.kv", b.hash)).exists()
            };
            if wrote {
                manifest.push_str(&format!(
                    "{:016x},{},{},{}\n",
                    b.hash, b.token_count, role_code, b.byte_size
                ));
                saved += 1;
            }
        }
        let manifest_tmp = dir.join("manifest.txt.tmp");
        let manifest_dst = dir.join("manifest.txt");
        if fs::write(&manifest_tmp, manifest.as_bytes()).is_ok() {
            let _ = fs::rename(&manifest_tmp, &manifest_dst);
        } else {
            let _ = fs::remove_file(&manifest_tmp);
        }
        saved
    }

    /// Removes persisted `*.kv` blocks and `manifest.txt` from `dir` (ZDR purge helper).
    pub fn purge_cold_dir(dir: &std::path::Path) -> usize {
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        let mut removed = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if (name_s.ends_with(".kv")
                || name_s.ends_with(".kv.tmp")
                || name_s == "manifest.txt"
                || name_s == "manifest.txt.tmp")
                && fs::remove_file(&path).is_ok()
            {
                removed += 1;
            }
        }
        removed
    }

    /// Restores previously persisted KV prefix blocks from `cold_dir/manifest.txt`.
    /// Entries are registered in `ColdNvme` and promoted lazily on `lookup_prefix`.
    pub fn restore_from_disk(&mut self) -> usize {
        let Some(ref dir) = self.cold_dir else {
            return 0;
        };
        let Ok(contents) = fs::read_to_string(dir.join("manifest.txt")) else {
            return 0;
        };
        let mut restored = 0usize;
        for line in contents.lines() {
            let mut parts = line.split(',');
            let (Some(h_str), Some(tok_str), Some(role_str), Some(sz_str)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let (Ok(hash), Ok(token_count), Ok(byte_size)) = (
                u64::from_str_radix(h_str, 16),
                tok_str.parse::<usize>(),
                sz_str.parse::<usize>(),
            ) else {
                continue;
            };
            if self.blocks.contains_key(&hash) || !dir.join(format!("{hash:016x}.kv")).exists() {
                continue;
            }
            let role = if role_str == "A" {
                KvBlockRole::Anchor
            } else {
                KvBlockRole::History
            };
            self.seq = self.seq.wrapping_add(1);
            self.blocks.insert(
                hash,
                KvBlock {
                    hash,
                    token_count,
                    byte_size,
                    tier: CacheTier::ColdNvme,
                    role,
                    access_count: 1,
                    last_access_seq: self.seq,
                    payload: None,
                },
            );
            restored += 1;
        }
        restored
    }

    fn enforce_budgets(&mut self) {
        // MiKV step 1: Before demoting/evicting blocks, compress History blocks to Q4.
        if self.tier_bytes(CacheTier::HotVram) > self.hot_budget_bytes {
            self.compress_history_to_q4();
        }

        // Demote HOT -> WARM if still over hot_budget_bytes
        while self.tier_bytes(CacheTier::HotVram) > self.hot_budget_bytes {
            let Some(victim_hash) = self.select_victim(CacheTier::HotVram) else {
                break;
            };
            if let Some(b) = self.blocks.get_mut(&victim_hash) {
                b.tier = CacheTier::WarmRam;
                self.stats.demotions += 1;
            }
        }

        // Demote WARM -> COLD (or evict) if over warm_budget_bytes
        while self.tier_bytes(CacheTier::WarmRam) > self.warm_budget_bytes {
            let Some(victim_hash) = self.select_victim(CacheTier::WarmRam) else {
                break;
            };
            if self.cold_dir.is_some() {
                let payload_bytes = self
                    .blocks
                    .get(&victim_hash)
                    .and_then(|b| b.payload.as_ref())
                    .map(QuantizedPayload::to_bytes);

                if let Some(bytes) = payload_bytes
                    && self.write_cold_block(victim_hash, &bytes)
                {
                    if let Some(b) = self.blocks.get_mut(&victim_hash) {
                        b.tier = CacheTier::ColdNvme;
                        b.payload = None;
                        self.stats.demotions += 1;
                    }
                    continue;
                }
            }

            self.blocks.remove(&victim_hash);
            self.stats.evictions += 1;
        }
    }

    fn tier_bytes(&self, tier: CacheTier) -> usize {
        self.blocks
            .values()
            .filter(|b| b.tier == tier)
            .map(|b| b.byte_size)
            .sum()
    }

    /// Weighted LRU victim selection: protects Anchor blocks over History blocks.
    fn select_victim(&self, tier: CacheTier) -> Option<u64> {
        self.blocks
            .values()
            .filter(|b| b.tier == tier)
            .min_by_key(|b| {
                let anchor_bonus = if b.role == KvBlockRole::Anchor {
                    1_000_000u64
                } else {
                    0
                };
                let reuse_weight = b.access_count.saturating_mul(4);
                b.last_access_seq
                    .saturating_add(reuse_weight)
                    .saturating_add(anchor_bonus)
            })
            .map(|b| b.hash)
    }

    fn cold_path(&self, hash: u64) -> Option<PathBuf> {
        self.cold_dir
            .as_ref()
            .map(|d| d.join(format!("{hash:016x}.kv")))
    }

    fn write_cold_block(&self, hash: u64, bytes: &[u8]) -> bool {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let Some(path) = self.cold_path(hash) else {
            return false;
        };
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("kv.{}.{seq}.tmp", std::process::id()));
        if fs::write(&tmp, bytes).is_err() {
            let _ = fs::remove_file(&tmp);
            return false;
        }
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
            return false;
        }
        true
    }

    fn read_cold_block(&self, hash: u64) -> Option<QuantizedPayload> {
        let path = self.cold_path(hash)?;
        let bytes = fs::read(path).ok()?;
        QuantizedPayload::from_bytes(&bytes)
    }
}

fn fnv1a_seed(tenant_id: Option<&str>, model_id: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    if let Some(t) = tenant_id {
        for &b in t.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    for &b in model_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn fnv1a_mix_u32(mut state: u64, val: u32) -> u64 {
    for b in val.to_le_bytes() {
        state ^= b as u64;
        state = state.wrapping_mul(0x100000001b3);
    }
    state
}

fn sha256_seed(tenant_id: Option<&str>, model_id: &str) -> [u8; 32] {
    let mut input = Vec::with_capacity(tenant_id.map_or(0, str::len) + model_id.len() + 18);
    match tenant_id {
        None => input.push(0x00),
        Some(t) => {
            input.push(0x01);
            input.extend_from_slice(&(t.len() as u64).to_le_bytes());
            input.extend_from_slice(t.as_bytes());
        }
    }
    input.extend_from_slice(&(model_id.len() as u64).to_le_bytes());
    input.extend_from_slice(model_id.as_bytes());
    sha256(&input)
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let vars = [a, b, c, d, e, f, g, hh];
        for (hi, vi) in h.iter_mut().zip(vars.iter()) {
            *hi = hi.wrapping_add(*vi);
        }
    }

    let mut out = [0u8; 32];
    for (i, val) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_cold_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!("oktin_kv_{name}_{nanos}"))
    }

    #[test]
    fn test_quantization_q8_and_q4_compression_and_accuracy() {
        let input: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();

        let q8 = QuantizedPayload::from_f32(&input, KvQuantization::Q8);
        let q4 = QuantizedPayload::from_f32(&input, KvQuantization::Q4);
        assert!(q8.byte_size() < input.len() * 4);
        assert!(q4.byte_size() < q8.byte_size());

        let rec_q8 = q8.to_f32();
        for (a, b) in input.iter().zip(rec_q8.iter()) {
            assert!((a - b).abs() < 0.05, "Q8 error too high: {a} vs {b}");
        }

        let rec_q4 = q4.to_f32();
        for (a, b) in input.iter().zip(rec_q4.iter()) {
            assert!((a - b).abs() < 0.5, "Q4 error too high: {a} vs {b}");
        }
    }

    #[test]
    fn test_tenant_isolation_and_tiered_eviction_to_cold_nvme() {
        let cold_dir = temp_cold_dir("tiered");
        let mut kv = KvCacheManager::new(4, KvQuantization::Q8, 40, 40, Some(cold_dir.clone()));

        let tokens_a: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let hashes_a = kv.prefix_block_hashes(Some("tenant-a"), "model-1", &tokens_a);
        assert_eq!(hashes_a.len(), 2);

        let payload = vec![0.5f32; 32]; // Q8 size = 32 + 4 = 36 bytes per block
        kv.insert_block_with_role(hashes_a[0].0, 4, &payload, KvBlockRole::Anchor);
        kv.insert_block_with_role(hashes_a[1].0, 4, &payload, KvBlockRole::Anchor);

        // With hot_budget=40 and warm_budget=40, inserting a 3rd block pushes block 0 to ColdNvme.
        let tokens_b: Vec<u32> = vec![9, 10, 11, 12];
        let hashes_b = kv.prefix_block_hashes(Some("tenant-a"), "model-1", &tokens_b);
        kv.insert_block_with_role(hashes_b[0].0, 4, &payload, KvBlockRole::Anchor);

        let stats = kv.stats();
        assert!(stats.demotions >= 2);
        assert!(stats.cold_bytes > 0);

        // Tenant A gets a full prefix hit (including promotion from ColdNvme).
        let (hit_tokens, _) = kv.lookup_prefix(Some("tenant-a"), "model-1", &tokens_a);
        assert_eq!(hit_tokens, 8);

        // Tenant B with identical tokens MUST NOT hit Tenant A's cache.
        let (miss_tokens, _) = kv.lookup_prefix(Some("tenant-b"), "model-1", &tokens_a);
        assert_eq!(miss_tokens, 0);

        let _ = fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn test_sha256_iaas_tenant_isolation() {
        let digest = sha256(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let kv = KvCacheManager::with_hash_mode(
            4,
            KvQuantization::Q8,
            KvHashMode::Sha256,
            10_000,
            10_000,
            None,
        );
        let tokens = [1u32, 2, 3, 4];
        let h_a = kv.prefix_block_hashes(Some("tenant-alpha"), "m1", &tokens);
        let h_b = kv.prefix_block_hashes(Some("tenant-beta"), "m1", &tokens);
        assert_ne!(h_a[0].0, h_b[0].0);
    }

    #[test]
    fn test_mikv_anchor_precision_preserved_while_history_compresses_to_q4() {
        let mut kv = KvCacheManager::new(4, KvQuantization::Q8, 10_000, 10_000, None);
        let payload = vec![0.25f32; 32];

        kv.insert_block_with_role(101, 4, &payload, KvBlockRole::Anchor);
        kv.insert_block_with_role(102, 4, &payload, KvBlockRole::History);

        let reclaimed = kv.compress_history_to_q4();
        assert!(reclaimed > 0);
        assert!(!kv.is_block_q4(101)); // Anchor stays Q8
        assert!(kv.is_block_q4(102)); // History compressed to Q4
    }

    #[test]
    fn test_persist_and_restore_prefix_cache() {
        let dir = std::env::temp_dir().join(format!(
            "oktin-kv-persist-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);

        let tokens = vec![10u32, 20, 30, 40, 50, 60, 70, 80];
        let payload = vec![0.5f32; 16];
        {
            let mut kv =
                KvCacheManager::new(4, KvQuantization::Q8, 10_000, 10_000, Some(dir.clone()));
            let hashes = kv.prefix_block_hashes(None, "qwen2.5-3b-instruct", &tokens);
            for (h, cnt) in hashes {
                kv.insert_block_with_role(h, cnt, &payload, KvBlockRole::Anchor);
            }
            assert_eq!(kv.persist_hot_blocks(), 2);
        }

        // Simulate fresh daemon restart
        let mut kv2 = KvCacheManager::new(4, KvQuantization::Q8, 10_000, 10_000, Some(dir.clone()));
        assert_eq!(kv2.restore_from_disk(), 2);
        let (hit_tokens, _) = kv2.lookup_prefix(None, "qwen2.5-3b-instruct", &tokens);
        assert_eq!(hit_tokens, 8);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_kv_quant_parity_json_fixture() {
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/parity/kv_quant_reference.json");
        let text = fs::read_to_string(&fixture_path).expect("read kv_quant_reference.json");

        let parse_f32_field = |key: &str| -> f32 {
            let pat = format!("\"{key}\":");
            let pos = text.find(&pat).expect(key) + pat.len();
            let s: String = text[pos..]
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
                .collect();
            s.parse::<f32>().expect(key)
        };
        let arr_start = text.find("\"values\":").expect("values");
        let lb = text[arr_start..].find('[').unwrap() + arr_start + 1;
        let rb = text[lb..].find(']').unwrap() + lb;
        let values: Vec<f32> = text[lb..rb]
            .split(',')
            .filter_map(|t| t.trim().parse::<f32>().ok())
            .collect();
        assert_eq!(values.len(), 16);

        let check = |q: KvQuantization, max_err: f32, min_cos: f32| {
            let recon = QuantizedPayload::from_f32(&values, q).to_f32();
            let err = values
                .iter()
                .zip(&recon)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dot: f32 = values.iter().zip(&recon).map(|(a, b)| a * b).sum();
            let na = values.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nb = recon.iter().map(|b| b * b).sum::<f32>().sqrt();
            let cos = dot / (na * nb);
            assert!(err <= max_err, "{q:?} max_err={err} > {max_err}");
            assert!(cos >= min_cos, "{q:?} cosine={cos} < {min_cos}");
        };

        check(
            KvQuantization::Q8,
            parse_f32_field("q8_max_abs_err"),
            parse_f32_field("q8_min_cosine"),
        );
        check(
            KvQuantization::Q4,
            parse_f32_field("q4_max_abs_err"),
            parse_f32_field("q4_min_cosine"),
        );
    }

    #[test]
    fn test_affine4_and_affine8_outperform_symmetric_on_skewed_kv() {
        let skewed: Vec<f32> = (0..64).map(|i| 4.0 + (i as f32) * 0.02).collect();
        let rmse = |orig: &[f32], q: KvQuantization| {
            let p = QuantizedPayload::from_f32(orig, q);
            let recon = p.to_f32();
            let mse = orig
                .iter()
                .zip(&recon)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / orig.len() as f32;
            (mse.sqrt(), p.byte_size())
        };
        let (sym4_err, sym4_sz) = rmse(&skewed, KvQuantization::Q4);
        let (aff4_err, aff4_sz) = rmse(&skewed, KvQuantization::Affine4);
        let (sym8_err, _) = rmse(&skewed, KvQuantization::Q8);
        let (aff8_err, _) = rmse(&skewed, KvQuantization::Affine8);

        assert!(
            aff4_err < sym4_err,
            "Affine4 ({aff4_err}) should beat symmetric Q4 ({sym4_err}) on skewed values"
        );
        assert!(
            aff8_err < sym8_err,
            "Affine8 ({aff8_err}) should beat symmetric Q8 ({sym8_err}) on skewed values"
        );
        assert_eq!(aff4_sz, sym4_sz + 4);

        // Extreme finite span must never overflow to NaN.
        let extreme = vec![-3.0e38f32, 0.0, 3.0e38f32];
        let p = QuantizedPayload::from_f32(&extreme, KvQuantization::Affine8);
        let bytes = p.to_bytes();
        let decoded = QuantizedPayload::from_bytes(&bytes).expect("valid Affine8 bytes");
        assert!(decoded.to_f32().iter().all(|v| v.is_finite()));
        // Corrupt negative/non-finite scale must be rejected by from_bytes.
        let mut bad = bytes.clone();
        bad[1..5].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(QuantizedPayload::from_bytes(&bad).is_none());
    }
}
