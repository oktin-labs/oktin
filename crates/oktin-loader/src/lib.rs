pub mod arch;
pub mod json_min;
pub mod q4_cache;
pub mod qwen4;
mod weight_map;

use json_min::{JsonValue, parse_json};
use memmap2::MmapOptions;
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use weight_map::WeightMap;
pub use weight_map::release_weights_enabled;

pub const MAGIC: [u8; 8] = *b"OKTIN0\0\0";
pub const DIR_MAGIC: [u8; 8] = *b"OKTDIR0\0";
pub const SUPPORTED_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    OktinNative,
    SafeTensors,
    SafeTensorsSharded,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TensorDtype {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Int4Awq = 5,
    Int4Gptq = 6,
    MlxQ4 = 7,
}

impl TensorDtype {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::BF16),
            3 => Some(Self::Q8_0),
            4 => Some(Self::Q4_0),
            5 => Some(Self::Int4Awq),
            6 => Some(Self::Int4Gptq),
            7 => Some(Self::MlxQ4),
            _ => None,
        }
    }

    pub fn from_safetensors_str(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "I8" | "Q8_0" => Some(Self::Q8_0),
            "U8" | "Q4_0" => Some(Self::Q4_0),
            "I32" => Some(Self::Int4Awq), // packed int32 container for AWQ/GPTQ
            _ => None,
        }
    }

    /// Exact byte width per tensor shape element for SafeTensors validation, or `0` if variable-packed.
    pub fn element_size(self) -> usize {
        match self {
            Self::F32 | Self::Int4Awq | Self::Int4Gptq => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 | Self::Q4_0 => 1,
            Self::MlxQ4 => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantMeta {
    pub group_size: u32,
    pub scales_offset: u64,
    pub zeros_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub data_offset: u64,
    pub byte_len: usize,
    pub quant_meta: Option<QuantMeta>,
}

/// Gated DeltaNet / hybrid linear-attention parameters parsed from `config.json`
/// (Qwen3.5-family `text_config`). Present only when the config declares linear-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttentionConfig {
    /// Depthwise causal conv1d kernel width (`linear_conv_kernel_dim`, typically 4).
    pub conv_kernel_dim: usize,
    /// Number of key/query heads in the recurrence (`linear_num_key_heads`).
    pub num_key_heads: usize,
    /// Number of value/state heads in the recurrence (`linear_num_value_heads`).
    pub num_value_heads: usize,
    /// Per-head key/query dimension (`linear_key_head_dim`).
    pub key_head_dim: usize,
    /// Per-head value/state dimension (`linear_value_head_dim`).
    pub value_head_dim: usize,
    /// Every Nth layer is full attention (`full_attention_interval`, e.g. 4 = 3:1 GDN:attention).
    pub full_attention_interval: usize,
    /// Whether full-attention layers apply an output gate (`attn_output_gate`).
    pub attn_output_gate: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelMetadata {
    pub format: ModelFormat,
    pub model_type: String,
    pub tensor_count: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub vocab_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub intermediate_size: u32,
    pub head_dim: Option<usize>,
    pub hidden_act: Option<String>,
    pub tie_word_embeddings: bool,
    pub query_pre_attn_scalar: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub sliding_window: Option<usize>,
    pub rope_local_base_freq: Option<f32>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub moe_intermediate_size: Option<usize>,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub max_position_embeddings: Option<u32>,
    pub quantization_method: Option<String>,
    pub architectures: Vec<String>,
    pub capabilities: Vec<String>,
    pub num_labels: Option<usize>,
    pub is_causal: bool,
    pub has_linear_attention: bool,
    pub layer_types: Vec<String>,
    /// Parsed GDN/hybrid linear-attention dimensions (Qwen3.5-family `text_config`).
    pub linear_attention: Option<LinearAttentionConfig>,
    pub has_vision: bool,
    pub has_audio: bool,
}

impl Default for ModelMetadata {
    fn default() -> Self {
        Self {
            format: ModelFormat::Unknown,
            model_type: String::new(),
            tensor_count: 0,
            hidden_size: 0,
            layer_count: 0,
            vocab_size: 0,
            num_attention_heads: 0,
            num_key_value_heads: 0,
            intermediate_size: 0,
            head_dim: None,
            hidden_act: None,
            tie_word_embeddings: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            sliding_window: None,
            rope_local_base_freq: None,
            num_experts: 0,
            num_experts_per_tok: 0,
            norm_topk_prob: true,
            moe_intermediate_size: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            partial_rotary_factor: 1.0,
            bos_token_id: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_method: None,
            architectures: Vec::new(),
            capabilities: Vec::new(),
            num_labels: None,
            is_causal: true,
            has_linear_attention: false,
            layer_types: Vec::new(),
            linear_attention: None,
            has_vision: false,
            has_audio: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdviceHint {
    Sequential,
    WillNeed,
    /// Consumed by a resident copy or upload. Clean file pages may be released.
    DontNeed,
}

pub trait ModelFormatLoader: Send + Sync {
    fn format(&self) -> ModelFormat;
    fn metadata(&self) -> &ModelMetadata;
    fn tensor_entries(&self) -> &[TensorEntry];
    fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError>;
    fn advise_tensor(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError>;

    /// Give an access hint for weights that may be reread on the next token.
    /// File-backed loaders keep the clean file cache for these reads.
    fn advise_streaming(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        self.advise_tensor(name, hint)
    }
}

#[derive(Debug, Clone)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
    pub quant_meta: Option<QuantMeta>,
}

/// Helper for serializing `.oktin` v1 format files with 4KB-aligned tensor payloads.
pub fn build_oktin_file(
    hidden_size: u32,
    layer_count: u32,
    vocab_size: u32,
    tensors: &[TensorSpec],
) -> Vec<u8> {
    // Pass 1: compute serialized directory byte length so tensor offsets start at the real
    // 4096-aligned payload base (handles models with >60 tensors whose directory exceeds 4032 bytes).
    let mut dir_len = DIR_MAGIC.len() + 4;
    for t in tensors {
        dir_len += 2 + t.name.len() + 1 + 1 + t.shape.len() * 8 + 8 + 8 + 1;
        if t.quant_meta.is_some() {
            dir_len += 4 + 8 + 8;
        }
    }
    let header_and_dir = 64 + dir_len;
    let payload_base = header_and_dir.div_ceil(4096) * 4096;

    let mut dir_buf = Vec::with_capacity(dir_len);
    dir_buf.extend_from_slice(&DIR_MAGIC);
    dir_buf.extend_from_slice(&(tensors.len() as u32).to_le_bytes());

    let mut current_offset: u64 = payload_base as u64;
    let mut payload_buf = Vec::new();

    for t in tensors {
        let name_bytes = t.name.as_bytes();
        dir_buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        dir_buf.extend_from_slice(name_bytes);
        dir_buf.push(t.dtype as u8);
        dir_buf.push(t.shape.len() as u8);
        for &dim in &t.shape {
            dir_buf.extend_from_slice(&(dim as u64).to_le_bytes());
        }

        // Align tensor payload start to 4096 bytes.
        let rem = payload_buf.len() % 4096;
        if rem != 0 {
            let pad = 4096 - rem;
            payload_buf.resize(payload_buf.len() + pad, 0);
            current_offset += pad as u64;
        }

        dir_buf.extend_from_slice(&current_offset.to_le_bytes());
        dir_buf.extend_from_slice(&(t.data.len() as u64).to_le_bytes());

        if let Some(qm) = t.quant_meta {
            dir_buf.push(1);
            dir_buf.extend_from_slice(&qm.group_size.to_le_bytes());
            dir_buf.extend_from_slice(&qm.scales_offset.to_le_bytes());
            dir_buf.extend_from_slice(&qm.zeros_offset.to_le_bytes());
        } else {
            dir_buf.push(0);
        }

        payload_buf.extend_from_slice(&t.data);
        current_offset += t.data.len() as u64;
    }

    let header = ModelHeader::new(
        tensors.len() as u32,
        hidden_size,
        layer_count,
        vocab_size,
        64,
    );

    let mut file_buf = Vec::with_capacity(payload_base + payload_buf.len());
    file_buf.extend_from_slice(&header.to_bytes());
    file_buf.resize(64, 0);
    file_buf.extend_from_slice(&dir_buf);
    file_buf.resize(payload_base, 0);
    file_buf.extend_from_slice(&payload_buf);
    file_buf
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub tensor_count: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub vocab_size: u32,
    pub data_offset: u32,
}

impl ModelHeader {
    pub fn new(
        tensor_count: u32,
        hidden_size: u32,
        layer_count: u32,
        vocab_size: u32,
        data_offset: u32,
    ) -> Self {
        Self {
            magic: MAGIC,
            version: SUPPORTED_VERSION,
            tensor_count,
            hidden_size,
            layer_count,
            vocab_size,
            data_offset,
        }
    }

    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        buf[20..24].copy_from_slice(&self.layer_count.to_le_bytes());
        buf[24..28].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[28..32].copy_from_slice(&self.data_offset.to_le_bytes());
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LoaderError> {
        if bytes.len() < HEADER_SIZE {
            return Err(LoaderError::FileTooShort {
                actual: bytes.len(),
                expected_min: HEADER_SIZE,
            });
        }

        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != MAGIC {
            return Err(LoaderError::InvalidMagic(magic));
        }

        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != SUPPORTED_VERSION {
            return Err(LoaderError::UnsupportedVersion(version));
        }

        let tensor_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let hidden_size = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let layer_count = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let vocab_size = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let data_offset = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);

        Ok(Self {
            magic,
            version,
            tensor_count,
            hidden_size,
            layer_count,
            vocab_size,
            data_offset,
        })
    }
}

#[derive(Debug)]
pub enum LoaderError {
    Io(io::Error),
    FileTooShort {
        actual: usize,
        expected_min: usize,
    },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u32),
    InvalidDataOffset {
        data_offset: u32,
        file_len: usize,
    },
    OutOfBounds {
        offset: usize,
        len: usize,
        available: usize,
    },
    InvalidFormat(String),
    TensorNotFound(String),
    UnsupportedArchitecture {
        model_type: Option<String>,
        architectures: Vec<String>,
        reason: String,
    },
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoaderError::Io(err) => write!(f, "I/O error: {err}"),
            LoaderError::FileTooShort {
                actual,
                expected_min,
            } => write!(
                f,
                "model file too short: {actual} bytes (minimum {expected_min} bytes)"
            ),
            LoaderError::InvalidMagic(magic) => write!(f, "invalid magic bytes: {magic:?}"),
            LoaderError::UnsupportedVersion(v) => write!(f, "unsupported model version: {v}"),
            LoaderError::InvalidDataOffset {
                data_offset,
                file_len,
            } => write!(
                f,
                "invalid data_offset {data_offset} for file length {file_len}"
            ),
            LoaderError::OutOfBounds {
                offset,
                len,
                available,
            } => write!(
                f,
                "weight slice out of bounds: offset={offset}, len={len}, available={available}"
            ),
            LoaderError::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
            LoaderError::TensorNotFound(name) => write!(f, "tensor not found: {name}"),
            LoaderError::UnsupportedArchitecture {
                model_type,
                architectures,
                reason,
            } => write!(
                f,
                "unsupported model architecture: model_type={}, architectures={}; {reason}",
                model_type.as_deref().unwrap_or("<none>"),
                if architectures.is_empty() {
                    "<none>".to_string()
                } else {
                    architectures.join(", ")
                }
            ),
        }
    }
}

impl std::error::Error for LoaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoaderError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for LoaderError {
    fn from(err: io::Error) -> Self {
        LoaderError::Io(err)
    }
}

#[derive(Debug)]
pub struct MappedModel {
    weights: WeightMap,
    header: ModelHeader,
    metadata: ModelMetadata,
    entries: Vec<TensorEntry>,
    entry_index: HashMap<String, usize>,
}

impl MappedModel {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, LoaderError> {
        let file = File::open(path)?;
        // SAFETY: The file is opened read-only and we validate all bounds before returning slices.
        let mmap = unsafe { MmapOptions::new().map(&file)? };

        let header = ModelHeader::from_bytes(&mmap)?;
        let data_offset = header.data_offset as usize;
        if data_offset < HEADER_SIZE || data_offset > mmap.len() {
            return Err(LoaderError::InvalidDataOffset {
                data_offset: header.data_offset,
                file_len: mmap.len(),
            });
        }

        let entries = parse_oktin_directory(&mmap, &header)?;
        let mut entry_index = HashMap::with_capacity(entries.len());
        for (idx, e) in entries.iter().enumerate() {
            entry_index.insert(e.name.clone(), idx);
        }

        let metadata = ModelMetadata {
            format: ModelFormat::OktinNative,
            tensor_count: header.tensor_count,
            hidden_size: header.hidden_size,
            layer_count: header.layer_count,
            vocab_size: header.vocab_size,
            ..ModelMetadata::default()
        };

        Ok(Self {
            weights: WeightMap::new(mmap, file),
            header,
            metadata,
            entries,
            entry_index,
        })
    }

    pub fn header(&self) -> &ModelHeader {
        &self.header
    }

    pub fn data_len(&self) -> usize {
        self.weights
            .mmap
            .len()
            .saturating_sub(self.header.data_offset as usize)
    }

    /// Returns a zero-copy byte slice from the weights data region starting at `data_offset + offset`.
    pub fn weights_slice(&self, offset: usize, len: usize) -> Result<&[u8], LoaderError> {
        let base = self.header.data_offset as usize;
        let available = self.data_len();
        let end_rel = offset.checked_add(len).ok_or(LoaderError::OutOfBounds {
            offset,
            len,
            available,
        })?;
        if end_rel > available {
            return Err(LoaderError::OutOfBounds {
                offset,
                len,
                available,
            });
        }
        let start = base + offset;
        let end = base + end_rel;
        Ok(&self.weights.mmap[start..end])
    }

    fn entry(&self, name: &str) -> Result<&TensorEntry, LoaderError> {
        let &idx = self
            .entry_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        let entry = &self.entries[idx];
        Ok(entry)
    }

    pub fn advise_range(&self, offset: usize, len: usize, hint: AdviceHint) -> io::Result<()> {
        self.weights.advise(offset, len, hint)
    }
}

impl ModelFormatLoader for MappedModel {
    fn format(&self) -> ModelFormat {
        ModelFormat::OktinNative
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn tensor_entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
        let entry = self.entry(name)?;
        let start = entry.data_offset as usize;
        let end = start
            .checked_add(entry.byte_len)
            .ok_or(LoaderError::OutOfBounds {
                offset: start,
                len: entry.byte_len,
                available: self.weights.mmap.len(),
            })?;
        if end > self.weights.mmap.len() {
            return Err(LoaderError::OutOfBounds {
                offset: start,
                len: entry.byte_len,
                available: self.weights.mmap.len(),
            });
        }
        Ok(&self.weights.mmap[start..end])
    }

    fn advise_tensor(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        let entry = self.entry(name)?;
        self.advise_range(entry.data_offset as usize, entry.byte_len, hint)?;
        Ok(())
    }
    fn advise_streaming(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        let entry = self.entry(name)?;
        self.weights
            .advise_mapping(entry.data_offset as usize, entry.byte_len, hint)?;
        Ok(())
    }
}

/// Parses optional Tensor Directory placed at `header.data_offset` when it starts with `DIR_MAGIC`.
/// Binary entry layout:
/// - `8 bytes`: `DIR_MAGIC` (`b"INFDIR0\0"`)
/// - `4 bytes`: `entry_count` (`u32` LE)
/// - Repeated `entry_count` times:
///   - `2 bytes`: `name_len` (`u16` LE)
///   - `name_len bytes`: UTF-8 tensor name
///   - `1 byte`: `dtype` (`u8`)
///   - `1 byte`: `ndim` (`u8`)
///   - `ndim * 8 bytes`: `shape` (`u64` LE each)
///   - `8 bytes`: `abs_data_offset` (`u64` LE)
///   - `8 bytes`: `byte_len` (`u64` LE)
///   - `1 byte`: `has_quant_meta` (`0` or `1`; if `1`, followed by `group_size: u32`, `scales_offset: u64`, `zeros_offset: u64`)
fn parse_oktin_directory(
    mmap: &[u8],
    header: &ModelHeader,
) -> Result<Vec<TensorEntry>, LoaderError> {
    let dir_off = header.data_offset as usize;
    if mmap.len() < dir_off + 12 || mmap[dir_off..dir_off + 8] != DIR_MAGIC {
        return Ok(Vec::new());
    }

    let mut pos = dir_off + 8;
    let count =
        u32::from_le_bytes([mmap[pos], mmap[pos + 1], mmap[pos + 2], mmap[pos + 3]]) as usize;
    pos += 4;
    // Each directory entry requires at least 21 bytes; reject impossible counts before allocating.
    let remaining = mmap.len().saturating_sub(pos);
    if count > remaining / 21 {
        return Err(LoaderError::InvalidFormat(format!(
            "tensor directory count {count} exceeds file bounds"
        )));
    }

    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 2 > mmap.len() {
            return Err(LoaderError::InvalidFormat(
                "truncated tensor directory name_len".to_string(),
            ));
        }
        let name_len = u16::from_le_bytes([mmap[pos], mmap[pos + 1]]) as usize;
        pos += 2;
        if pos + name_len + 2 > mmap.len() {
            return Err(LoaderError::InvalidFormat(
                "truncated tensor directory entry".to_string(),
            ));
        }
        let name = std::str::from_utf8(&mmap[pos..pos + name_len])
            .map_err(|e| LoaderError::InvalidFormat(format!("invalid tensor utf-8 name: {e}")))?
            .to_string();
        pos += name_len;

        let dtype_u8 = mmap[pos];
        pos += 1;
        let dtype = TensorDtype::from_u8(dtype_u8).ok_or_else(|| {
            LoaderError::InvalidFormat(format!("unknown tensor dtype byte: {dtype_u8}"))
        })?;
        let ndim = mmap[pos] as usize;
        pos += 1;
        if ndim == 0 || ndim > 8 {
            return Err(LoaderError::InvalidFormat(format!(
                "invalid ndim {ndim} in tensor '{name}'"
            )));
        }

        if pos + ndim * 8 + 17 > mmap.len() {
            return Err(LoaderError::InvalidFormat(
                "truncated tensor directory shape/offsets".to_string(),
            ));
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let dim = u64::from_le_bytes([
                mmap[pos],
                mmap[pos + 1],
                mmap[pos + 2],
                mmap[pos + 3],
                mmap[pos + 4],
                mmap[pos + 5],
                mmap[pos + 6],
                mmap[pos + 7],
            ]) as usize;
            shape.push(dim);
            pos += 8;
        }

        let data_offset = u64::from_le_bytes([
            mmap[pos],
            mmap[pos + 1],
            mmap[pos + 2],
            mmap[pos + 3],
            mmap[pos + 4],
            mmap[pos + 5],
            mmap[pos + 6],
            mmap[pos + 7],
        ]);
        pos += 8;
        let byte_len = u64::from_le_bytes([
            mmap[pos],
            mmap[pos + 1],
            mmap[pos + 2],
            mmap[pos + 3],
            mmap[pos + 4],
            mmap[pos + 5],
            mmap[pos + 6],
            mmap[pos + 7],
        ]) as usize;
        pos += 8;

        let has_q = mmap[pos];
        pos += 1;
        let quant_meta = if has_q == 1 {
            if pos + 20 > mmap.len() {
                return Err(LoaderError::InvalidFormat(
                    "truncated quant_meta in tensor directory".to_string(),
                ));
            }
            let group_size =
                u32::from_le_bytes([mmap[pos], mmap[pos + 1], mmap[pos + 2], mmap[pos + 3]]);
            let scales_offset = u64::from_le_bytes([
                mmap[pos + 4],
                mmap[pos + 5],
                mmap[pos + 6],
                mmap[pos + 7],
                mmap[pos + 8],
                mmap[pos + 9],
                mmap[pos + 10],
                mmap[pos + 11],
            ]);
            let zeros_offset = u64::from_le_bytes([
                mmap[pos + 12],
                mmap[pos + 13],
                mmap[pos + 14],
                mmap[pos + 15],
                mmap[pos + 16],
                mmap[pos + 17],
                mmap[pos + 18],
                mmap[pos + 19],
            ]);
            pos += 20;
            Some(QuantMeta {
                group_size,
                scales_offset,
                zeros_offset,
            })
        } else {
            None
        };

        let end = (data_offset as usize)
            .checked_add(byte_len)
            .ok_or_else(|| LoaderError::InvalidFormat("tensor offset overflow".to_string()))?;
        if end > mmap.len() {
            return Err(LoaderError::OutOfBounds {
                offset: data_offset as usize,
                len: byte_len,
                available: mmap.len(),
            });
        }

        entries.push(TensorEntry {
            name,
            dtype,
            shape,
            data_offset,
            byte_len,
            quant_meta,
        });
    }

    Ok(entries)
}

mod safetensors;
pub use safetensors::{
    ModelInspection, SafeTensorsLoader, TierMemoryEstimate, detect_format, inspect_model_headers,
    open_model_auto,
};
