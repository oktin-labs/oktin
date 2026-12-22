pub mod arch;
pub mod json_min;
pub mod q4_cache;

use json_min::{parse_json, JsonValue};
#[cfg(unix)]
use memmap2::{Advice, UncheckedAdvice};
use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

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

#[derive(Debug, Clone, PartialEq)]
pub struct ModelMetadata {
    pub format: ModelFormat,
    pub tensor_count: u32,
    pub hidden_size: u32,
    pub layer_count: u32,
    pub vocab_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub intermediate_size: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub max_position_embeddings: Option<u32>,
    pub quantization_method: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdviceHint {
    Sequential,
    WillNeed,
    DontNeed,
}

fn apply_mmap_advice(mmap: &Mmap, offset: usize, len: usize, hint: AdviceHint) -> io::Result<()> {
    if offset >= mmap.len() || len == 0 {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let clamped_len = len.min(mmap.len() - offset);
        match hint {
            AdviceHint::Sequential => mmap.advise_range(Advice::Sequential, offset, clamped_len),
            AdviceHint::WillNeed => mmap.advise_range(Advice::WillNeed, offset, clamped_len),
            AdviceHint::DontNeed => {
                // SAFETY: The mapping is strictly read-only and file-backed; MADV_DONTNEED only hints
                // the kernel to reclaim page cache pages for already-processed layers.
                unsafe {
                    mmap.unchecked_advise_range(UncheckedAdvice::DontNeed, offset, clamped_len)
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = hint;
        Ok(())
    }
}

pub trait ModelFormatLoader: Send + Sync {
    fn format(&self) -> ModelFormat;
    fn metadata(&self) -> &ModelMetadata;
    fn tensor_entries(&self) -> &[TensorEntry];
    fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError>;
    fn advise_tensor(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError>;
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

        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("slice len 4"));
        if version != SUPPORTED_VERSION {
            return Err(LoaderError::UnsupportedVersion(version));
        }

        let tensor_count = u32::from_le_bytes(bytes[12..16].try_into().expect("slice len 4"));
        let hidden_size = u32::from_le_bytes(bytes[16..20].try_into().expect("slice len 4"));
        let layer_count = u32::from_le_bytes(bytes[20..24].try_into().expect("slice len 4"));
        let vocab_size = u32::from_le_bytes(bytes[24..28].try_into().expect("slice len 4"));
        let data_offset = u32::from_le_bytes(bytes[28..32].try_into().expect("slice len 4"));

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
    mmap: Mmap,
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
            num_attention_heads: 0,
            num_key_value_heads: 0,
            intermediate_size: 0,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            bos_token_id: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_method: None,
        };

        Ok(Self {
            mmap,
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
        self.mmap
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
        Ok(&self.mmap[start..end])
    }

    pub fn advise_range(&self, offset: usize, len: usize, hint: AdviceHint) -> io::Result<()> {
        apply_mmap_advice(&self.mmap, offset, len, hint)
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
        let &idx = self
            .entry_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        let entry = &self.entries[idx];
        let start = entry.data_offset as usize;
        let end = start
            .checked_add(entry.byte_len)
            .ok_or(LoaderError::OutOfBounds {
                offset: start,
                len: entry.byte_len,
                available: self.mmap.len(),
            })?;
        if end > self.mmap.len() {
            return Err(LoaderError::OutOfBounds {
                offset: start,
                len: entry.byte_len,
                available: self.mmap.len(),
            });
        }
        Ok(&self.mmap[start..end])
    }

    fn advise_tensor(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        let &idx = self
            .entry_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        let entry = &self.entries[idx];
        self.advise_range(entry.data_offset as usize, entry.byte_len, hint)?;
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
    let count = u32::from_le_bytes(mmap[pos..pos + 4].try_into().unwrap()) as usize;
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
        let name_len = u16::from_le_bytes(mmap[pos..pos + 2].try_into().unwrap()) as usize;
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
            let dim = u64::from_le_bytes(mmap[pos..pos + 8].try_into().unwrap()) as usize;
            shape.push(dim);
            pos += 8;
        }

        let data_offset = u64::from_le_bytes(mmap[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let byte_len = u64::from_le_bytes(mmap[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;

        let has_q = mmap[pos];
        pos += 1;
        let quant_meta = if has_q == 1 {
            if pos + 20 > mmap.len() {
                return Err(LoaderError::InvalidFormat(
                    "truncated quant_meta in tensor directory".to_string(),
                ));
            }
            let group_size = u32::from_le_bytes(mmap[pos..pos + 4].try_into().unwrap());
            let scales_offset = u64::from_le_bytes(mmap[pos + 4..pos + 12].try_into().unwrap());
            let zeros_offset = u64::from_le_bytes(mmap[pos + 12..pos + 20].try_into().unwrap());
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

#[derive(Debug)]
struct ShardMap {
    mmap: Mmap,
}

#[derive(Debug)]
pub struct SafeTensorsLoader {
    shards: Vec<ShardMap>,
    metadata: ModelMetadata,
    entries: Vec<TensorEntry>,
    /// Maps tensor name -> (shard_idx, entry_idx)
    entry_index: HashMap<String, (usize, usize)>,
}

impl SafeTensorsLoader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, LoaderError> {
        let path = path.as_ref();
        let format = detect_format(path);
        match format {
            ModelFormat::SafeTensors => Self::open_shards(&[path.to_path_buf()], format),
            ModelFormat::SafeTensorsSharded => {
                let text = fs::read_to_string(path)?;
                let root = parse_json(&text).map_err(LoaderError::InvalidFormat)?;
                let weight_map = root
                    .as_object()
                    .and_then(|o| o.get("weight_map"))
                    .and_then(JsonValue::as_object)
                    .ok_or_else(|| {
                        LoaderError::InvalidFormat("index.json missing weight_map".to_string())
                    })?;

                let parent = path.parent().unwrap_or_else(|| Path::new("."));
                let mut shard_paths = Vec::new();
                for val in weight_map.values() {
                    if let Some(fname) = val.as_str() {
                        let p = parent.join(fname);
                        if !shard_paths.contains(&p) {
                            shard_paths.push(p);
                        }
                    }
                }
                if shard_paths.is_empty() {
                    return Err(LoaderError::InvalidFormat(
                        "no shard files found in weight_map".to_string(),
                    ));
                }
                Self::open_shards(&shard_paths, format)
            }
            _ => Err(LoaderError::InvalidFormat(format!(
                "unsupported safetensors path: {}",
                path.display()
            ))),
        }
    }

    fn open_shards(shard_paths: &[PathBuf], format: ModelFormat) -> Result<Self, LoaderError> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = Vec::new();
        let mut entry_index = HashMap::new();

        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let file = File::open(sp)?;
            let mmap = unsafe { MmapOptions::new().map(&file)? };
            if mmap.len() < 8 {
                return Err(LoaderError::FileTooShort {
                    actual: mmap.len(),
                    expected_min: 8,
                });
            }
            let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8usize
                .checked_add(header_len)
                .ok_or_else(|| LoaderError::InvalidFormat("header_len overflow".to_string()))?;
            if data_base > mmap.len() {
                return Err(LoaderError::InvalidFormat(
                    "safetensors header_len exceeds file length".to_string(),
                ));
            }

            let header_str = std::str::from_utf8(&mmap[8..data_base]).map_err(|e| {
                LoaderError::InvalidFormat(format!("invalid safetensors UTF-8 header: {e}"))
            })?;
            let root = parse_json(header_str).map_err(LoaderError::InvalidFormat)?;
            let obj = root.as_object().ok_or_else(|| {
                LoaderError::InvalidFormat("safetensors header is not a JSON object".to_string())
            })?;

            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let t_obj = val.as_object().ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("tensor '{name}' is not an object"))
                })?;

                let dtype_str = t_obj
                    .get("dtype")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| LoaderError::InvalidFormat(format!("'{name}' missing dtype")))?;
                let dtype = TensorDtype::from_safetensors_str(dtype_str).ok_or_else(|| {
                    LoaderError::InvalidFormat(format!(
                        "unsupported dtype '{dtype_str}' in '{name}'"
                    ))
                })?;

                let shape_arr = t_obj
                    .get("shape")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| LoaderError::InvalidFormat(format!("'{name}' missing shape")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for dim_val in shape_arr {
                    shape.push(dim_val.as_u64().ok_or_else(|| {
                        LoaderError::InvalidFormat(format!("invalid shape dim in '{name}'"))
                    })? as usize);
                }

                if shape.is_empty() {
                    return Err(LoaderError::InvalidFormat(format!(
                        "tensor '{name}' has empty shape (ndim=0)"
                    )));
                }
                let offsets = t_obj
                    .get("data_offsets")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| {
                        LoaderError::InvalidFormat(format!("'{name}' missing data_offsets"))
                    })?;
                if offsets.len() != 2 {
                    return Err(LoaderError::InvalidFormat(format!(
                        "'{name}' data_offsets must have 2 elements"
                    )));
                }
                let rel_start = offsets[0].as_u64().ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("invalid start offset in '{name}'"))
                })? as usize;
                let rel_end = offsets[1].as_u64().ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("invalid end offset in '{name}'"))
                })? as usize;
                let abs_end = data_base.checked_add(rel_end).ok_or_else(|| {
                    LoaderError::InvalidFormat(format!("'{name}' data_offsets overflow"))
                })?;
                if rel_end < rel_start || abs_end > mmap.len() {
                    return Err(LoaderError::OutOfBounds {
                        offset: rel_start,
                        len: rel_end.saturating_sub(rel_start),
                        available: mmap.len().saturating_sub(data_base),
                    });
                }

                let entry_idx = entries.len();
                entries.push(TensorEntry {
                    name: name.clone(),
                    dtype,
                    shape,
                    data_offset: (data_base + rel_start) as u64,
                    byte_len: rel_end - rel_start,
                    quant_meta: None,
                });
                entry_index.insert(name.clone(), (shard_idx, entry_idx));
            }

            shards.push(ShardMap { mmap });
        }

        let mut metadata = ModelMetadata {
            format,
            tensor_count: entries.len() as u32,
            hidden_size: 0,
            layer_count: 0,
            vocab_size: 0,
            num_attention_heads: 0,
            num_key_value_heads: 0,
            intermediate_size: 0,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            bos_token_id: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_method: None,
        };

        if let Some(first_shard) = shard_paths.first() {
            if let Some(parent) = first_shard.parent() {
                let config_path = parent.join("config.json");
                if let Ok(cfg_text) = fs::read_to_string(config_path) {
                    if let Ok(JsonValue::Object(cfg)) = parse_json(&cfg_text) {
                        metadata.hidden_size = cfg
                            .get("hidden_size")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0) as u32;
                        metadata.layer_count = cfg
                            .get("num_hidden_layers")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0) as u32;
                        metadata.vocab_size = cfg
                            .get("vocab_size")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0) as u32;
                        metadata.num_attention_heads =
                            cfg.get("num_attention_heads")
                                .and_then(JsonValue::as_u64)
                                .unwrap_or(0) as u32;
                        metadata.num_key_value_heads =
                            cfg.get("num_key_value_heads")
                                .and_then(JsonValue::as_u64)
                                .unwrap_or(0) as u32;
                        metadata.intermediate_size =
                            cfg.get("intermediate_size")
                                .and_then(JsonValue::as_u64)
                                .unwrap_or(0) as u32;
                        if let Some(eps) = cfg.get("rms_norm_eps").and_then(JsonValue::as_f64) {
                            metadata.rms_norm_eps = eps as f32;
                        }
                        if let Some(theta) = cfg.get("rope_theta").and_then(JsonValue::as_f64) {
                            metadata.rope_theta = theta as f32;
                        }
                        metadata.bos_token_id = cfg
                            .get("bos_token_id")
                            .and_then(JsonValue::as_u64)
                            .map(|v| v as u32);
                        metadata.eos_token_id = cfg.get("eos_token_id").and_then(|v| {
                            v.as_u64().map(|n| n as u32).or_else(|| {
                                v.as_array()
                                    .and_then(|arr| arr.first())
                                    .and_then(JsonValue::as_u64)
                                    .map(|n| n as u32)
                            })
                        });
                        metadata.max_position_embeddings = cfg
                            .get("max_position_embeddings")
                            .and_then(JsonValue::as_u64)
                            .map(|v| v as u32);
                        metadata.quantization_method = cfg
                            .get("quantization_config")
                            .and_then(JsonValue::as_object)
                            .and_then(|q| q.get("quant_method"))
                            .and_then(JsonValue::as_str)
                            .map(str::to_string);
                    }
                }
            }
        }

        Ok(Self {
            shards,
            metadata,
            entries,
            entry_index,
        })
    }
}

impl ModelFormatLoader for SafeTensorsLoader {
    fn format(&self) -> ModelFormat {
        self.metadata.format
    }

    fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    fn tensor_entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    fn weights_slice(&self, name: &str) -> Result<&[u8], LoaderError> {
        let &(shard_idx, entry_idx) = self
            .entry_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        let shard = &self.shards[shard_idx];
        let entry = &self.entries[entry_idx];
        let start = entry.data_offset as usize;
        let end = start + entry.byte_len;
        Ok(&shard.mmap[start..end])
    }

    fn advise_tensor(&self, name: &str, hint: AdviceHint) -> Result<(), LoaderError> {
        let &(shard_idx, entry_idx) = self
            .entry_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        let shard = &self.shards[shard_idx];
        let entry = &self.entries[entry_idx];
        apply_mmap_advice(
            &shard.mmap,
            entry.data_offset as usize,
            entry.byte_len,
            hint,
        )?;
        Ok(())
    }
}

pub fn detect_format<P: AsRef<Path>>(path: P) -> ModelFormat {
    let path = path.as_ref();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if name.ends_with(".oktin") || name.ends_with(".inf") {
        return ModelFormat::OktinNative;
    }
    if name.ends_with(".safetensors.index.json") {
        return ModelFormat::SafeTensorsSharded;
    }
    if name.ends_with(".safetensors") {
        return ModelFormat::SafeTensors;
    }

    // Fallback magic inspection
    if let Ok(mut f) = File::open(path) {
        use std::io::Read;
        let mut buf = [0u8; 8];
        if f.read_exact(&mut buf).is_ok() && buf == MAGIC {
            return ModelFormat::OktinNative;
        }
    }
    ModelFormat::Unknown
}

pub fn open_model_auto<P: AsRef<Path>>(path: P) -> Result<Box<dyn ModelFormatLoader>, LoaderError> {
    let path = path.as_ref();
    match detect_format(path) {
        ModelFormat::OktinNative => Ok(Box::new(MappedModel::open(path)?)),
        ModelFormat::SafeTensors | ModelFormat::SafeTensorsSharded => {
            Ok(Box::new(SafeTensorsLoader::open(path)?))
        }
        ModelFormat::Unknown => Err(LoaderError::InvalidFormat(format!(
            "unrecognized model format: {}",
            path.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_model_path(name: &str, ext: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!("oktin_test_{name}_{nanos}.{ext}"))
    }

    #[test]
    fn test_open_and_read_zero_copy_weights() {
        let path = temp_model_path("valid", "oktin");
        let header = ModelHeader::new(4, 4096, 32, 32000, 64);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&header.to_bytes());
        bytes.resize(64, 0);
        let payload = b"OKTIN_WEIGHTS_PAYLOAD_0123456789";
        bytes.extend_from_slice(payload);

        {
            let mut file = File::create(&path).expect("create");
            file.write_all(&bytes).expect("write");
        }

        let mapped = MappedModel::open(&path).expect("open");
        assert_eq!(mapped.header().tensor_count, 4);
        assert_eq!(mapped.header().hidden_size, 4096);
        assert_eq!(mapped.header().layer_count, 32);
        assert_eq!(mapped.header().vocab_size, 32000);
        assert_eq!(mapped.header().data_offset, 64);
        assert_eq!(mapped.data_len(), payload.len());
        assert_eq!(
            mapped.weights_slice(0, payload.len()).expect("slice"),
            payload
        );
        assert_eq!(mapped.weights_slice(6, 7).expect("subslice"), b"WEIGHTS");
        mapped
            .advise_range(64, payload.len(), AdviceHint::WillNeed)
            .expect("madvise");

        let err = mapped.weights_slice(payload.len(), 1).unwrap_err();
        assert!(matches!(err, LoaderError::OutOfBounds { .. }));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_oktin_tensor_directory_and_trait() {
        let path = temp_model_path("dir", "oktin");
        let tensor_name = b"model.layers.0.self_attn.q_proj.weight";
        let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];

        // Build directory at offset 64, payload aligned at offset 4096
        let payload_offset: u64 = 4096;
        let mut dir_buf = Vec::new();
        dir_buf.extend_from_slice(&DIR_MAGIC);
        dir_buf.extend_from_slice(&1u32.to_le_bytes()); // entry_count = 1
        dir_buf.extend_from_slice(&(tensor_name.len() as u16).to_le_bytes());
        dir_buf.extend_from_slice(tensor_name);
        dir_buf.push(TensorDtype::F16 as u8);
        dir_buf.push(2); // ndim = 2
        dir_buf.extend_from_slice(&2u64.to_le_bytes());
        dir_buf.extend_from_slice(&2u64.to_le_bytes());
        dir_buf.extend_from_slice(&payload_offset.to_le_bytes());
        dir_buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        dir_buf.push(0); // no quant_meta

        let header = ModelHeader::new(1, 2, 1, 16, 64);
        let mut file_buf = Vec::new();
        file_buf.extend_from_slice(&header.to_bytes());
        file_buf.resize(64, 0);
        file_buf.extend_from_slice(&dir_buf);
        file_buf.resize(payload_offset as usize, 0);
        file_buf.extend_from_slice(&payload);

        fs::write(&path, &file_buf).expect("write");

        let loader = open_model_auto(&path).expect("auto open");
        assert_eq!(loader.format(), ModelFormat::OktinNative);
        assert_eq!(loader.tensor_entries().len(), 1);
        assert_eq!(
            loader.tensor_entries()[0].name,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(loader.tensor_entries()[0].shape, vec![2, 2]);
        assert_eq!(
            loader
                .weights_slice("model.layers.0.self_attn.q_proj.weight")
                .expect("tensor slice"),
            &payload
        );
        loader
            .advise_tensor(
                "model.layers.0.self_attn.q_proj.weight",
                AdviceHint::DontNeed,
            )
            .expect("advise");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_safetensors_zero_copy_loader() {
        let path = temp_model_path("model", "safetensors");
        let header_json = r#"{"__metadata__":{"format":"pt"},"w.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let header_bytes = header_json.as_bytes();
        let payload = [42u8; 16];

        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_bytes);
        buf.extend_from_slice(&payload);
        fs::write(&path, &buf).expect("write safetensors");

        let loader = open_model_auto(&path).expect("open safetensors");
        assert_eq!(loader.format(), ModelFormat::SafeTensors);
        assert_eq!(loader.tensor_entries().len(), 1);
        assert_eq!(loader.tensor_entries()[0].dtype, TensorDtype::F16);
        assert_eq!(loader.tensor_entries()[0].shape, vec![2, 4]);
        assert_eq!(loader.weights_slice("w.weight").expect("slice"), &payload);
        loader
            .advise_tensor("w.weight", AdviceHint::WillNeed)
            .expect("advise");

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_reject_invalid_magic_and_short_file() {
        let err = ModelHeader::from_bytes(&[0u8; 16]).unwrap_err();
        assert!(matches!(err, LoaderError::FileTooShort { .. }));

        let mut bad = [0u8; HEADER_SIZE];
        bad[0..8].copy_from_slice(b"BADMAGIC");
        let err = ModelHeader::from_bytes(&bad).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidMagic(_)));
    }

    #[test]
    fn test_reject_unsupported_version_and_bad_offset() {
        let mut bad_ver = ModelHeader::new(1, 128, 2, 1000, 32).to_bytes();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        let err = ModelHeader::from_bytes(&bad_ver).unwrap_err();
        assert!(matches!(err, LoaderError::UnsupportedVersion(99)));

        let path = temp_model_path("bad_offset", "oktin");
        let bad_off = ModelHeader::new(1, 128, 2, 1000, 1024).to_bytes();
        fs::write(&path, bad_off).expect("write");
        let err = MappedModel::open(&path).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidDataOffset { .. }));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_build_oktin_file_with_large_directory() {
        let specs: Vec<TensorSpec> = (0..100)
            .map(|i| TensorSpec {
                name: format!("model.layers.{i}.self_attn.q_proj.weight"),
                dtype: TensorDtype::F32,
                shape: vec![2, 2],
                data: (i as f32).to_le_bytes().repeat(4),
                quant_meta: None,
            })
            .collect();
        let bytes = build_oktin_file(2, 100, 16, &specs);
        let path = temp_model_path("large_dir", "oktin");
        fs::write(&path, bytes).expect("write");
        let loader = MappedModel::open(&path).expect("open");
        assert_eq!(loader.tensor_entries().len(), 100);
        for i in [0usize, 50, 99] {
            let name = format!("model.layers.{i}.self_attn.q_proj.weight");
            let slice = ModelFormatLoader::weights_slice(&loader, &name).expect("slice");
            let first = f32::from_le_bytes(slice[0..4].try_into().unwrap());
            assert_eq!(first, i as f32);
        }
        let _ = fs::remove_file(&path);
    }
}
