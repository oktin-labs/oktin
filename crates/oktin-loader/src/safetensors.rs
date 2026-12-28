use super::*;
use crate::arch::ModelArch;
use std::collections::BTreeMap;

fn string_array_in(obj: &BTreeMap<String, JsonValue>, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

struct DetectedCapabilities {
    capabilities: Vec<String>,
    is_causal: bool,
    is_linear: bool,
    has_vision: bool,
    has_audio: bool,
    architectures: Vec<String>,
    layer_types: Vec<String>,
}

/// Inspects `config.json` and detects capabilities across causal LMs, encoders
/// (embeddings/rerankers/classifiers), hybrid linear-attention models (`Qwen3.5`/Mamba),
/// vision-language models, and audio/ASR models. Only truly unknown `model_type` values
/// fail fast here so multi-modal checkpoints can always be inspected cleanly.
fn detect_config_capabilities(cfg: &JsonValue) -> Result<DetectedCapabilities, LoaderError> {
    let Some(root) = cfg.as_object() else {
        return Ok(DetectedCapabilities {
            capabilities: Vec::new(),
            is_causal: true,
            is_linear: false,
            has_vision: false,
            has_audio: false,
            architectures: Vec::new(),
            layer_types: Vec::new(),
        });
    };
    let text_cfg = root.get("text_config").and_then(JsonValue::as_object);

    let model_type = root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .or_else(|| {
            text_cfg
                .and_then(|t| t.get("model_type"))
                .and_then(JsonValue::as_str)
        })
        .map(str::to_string);

    let mut architectures = string_array_in(root, "architectures");
    let mut layer_types = string_array_in(root, "layer_types");
    if let Some(t) = text_cfg {
        architectures.extend(string_array_in(t, "architectures"));
        layer_types.extend(string_array_in(t, "layer_types"));
    }

    let has_vision = root
        .get("vision_config")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
        || text_cfg.is_some_and(|t| {
            t.get("vision_config")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
        })
        || architectures.iter().any(|a| {
            let l = a.to_ascii_lowercase();
            l.contains("forimagetotext") || l.contains("forvision") || l.contains("_vl")
        });
    let has_audio = root
        .get("audio_config")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
        || model_type
            .as_deref()
            .is_some_and(|mt| mt.eq_ignore_ascii_case("whisper"))
        || architectures.iter().any(|a| {
            let l = a.to_ascii_lowercase();
            l.contains("whisper") || l.contains("audio")
        });
    let has_linear_attn = root
        .get("linear_attn_config")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
        || text_cfg.is_some_and(|t| {
            t.get("linear_attn_config")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
        })
        || layer_types
            .iter()
            .any(|t| t.eq_ignore_ascii_case("linear_attention"));

    let arch = model_type
        .as_deref()
        .map(ModelArch::from_model_type)
        .unwrap_or(ModelArch::Unknown);
    if let Some(mt) = model_type.as_deref()
        && !arch.is_supported()
    {
        let reason = format!(
            "unsupported model_type '{mt}'; supported types: {}",
            ModelArch::supported_model_types().join(", ")
        );
        return Err(LoaderError::UnsupportedArchitecture {
            model_type,
            architectures,
            reason,
        });
    }

    let desc = arch.descriptor();
    let is_causal = desc.is_causal;
    let is_linear = has_linear_attn || desc.has_linear_attention;
    let mut caps = Vec::new();
    let is_seq_cls = architectures
        .iter()
        .any(|a| a.to_ascii_lowercase().contains("forsequenceclassification"));
    let is_reward = architectures
        .iter()
        .any(|a| a.to_ascii_lowercase().contains("forreward"));

    if is_seq_cls || is_reward {
        caps.push("classification".to_string());
        caps.push("rerank".to_string());
    }
    if arch.is_encoder_only() {
        caps.push("embedding".to_string());
        if !caps.iter().any(|c| c == "rerank") {
            caps.push("rerank".to_string());
        }
    } else if !matches!(arch, ModelArch::Whisper) && !is_seq_cls && !is_reward {
        caps.push("text-generation".to_string());
        if desc.supports_embedding {
            caps.push("embedding".to_string());
        }
    }
    if is_linear {
        caps.push("hybrid-linear".to_string());
    }
    if has_vision {
        caps.push("vision-language".to_string());
    }
    if has_audio {
        caps.push("audio-asr".to_string());
    }
    Ok(DetectedCapabilities {
        capabilities: caps,
        is_causal,
        is_linear,
        has_vision,
        has_audio,
        architectures,
        layer_types,
    })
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
                        let mut comps = Path::new(fname).components();
                        let valid_single_file = matches!(
                            (comps.next(), comps.next()),
                            (Some(std::path::Component::Normal(_)), None)
                        );
                        if !valid_single_file {
                            return Err(LoaderError::InvalidFormat(format!(
                                "invalid shard filename in weight_map (path traversal blocked): {fname}"
                            )));
                        }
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
            const MAX_SAFETENSORS_HEADER_BYTES: usize = 100 * 1024 * 1024;
            let header_len_u64 = u64::from_le_bytes([
                mmap[0], mmap[1], mmap[2], mmap[3], mmap[4], mmap[5], mmap[6], mmap[7],
            ]);
            let header_len = usize::try_from(header_len_u64)
                .map_err(|_| LoaderError::InvalidFormat("header_len overflow".to_string()))?;
            if header_len > MAX_SAFETENSORS_HEADER_BYTES {
                return Err(LoaderError::InvalidFormat(
                    "safetensors header_len exceeds 100 MiB safety cap".to_string(),
                ));
            }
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

                let byte_len = rel_end - rel_start;
                let elem_count = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        LoaderError::InvalidFormat(format!("'{name}' shape element count overflow"))
                    })?;
                if dtype.element_size() > 0 {
                    let expected_bytes =
                        elem_count
                            .checked_mul(dtype.element_size())
                            .ok_or_else(|| {
                                LoaderError::InvalidFormat(format!(
                                    "'{name}' expected byte length overflow"
                                ))
                            })?;
                    if byte_len != expected_bytes {
                        return Err(LoaderError::InvalidFormat(format!(
                            "'{name}' byte length mismatch: got {byte_len}, expected {expected_bytes}"
                        )));
                    }
                }
                if entry_index.contains_key(name.as_str()) {
                    return Err(LoaderError::InvalidFormat(format!(
                        "duplicate tensor name '{name}' across shards"
                    )));
                }

                let entry_idx = entries.len();
                entries.push(TensorEntry {
                    name: name.clone(),
                    dtype,
                    shape,
                    data_offset: (data_base + rel_start) as u64,
                    byte_len,
                    quant_meta: None,
                });
                entry_index.insert(name.clone(), (shard_idx, entry_idx));
            }

            shards.push(ShardMap { mmap });
        }

        let mut metadata = ModelMetadata {
            format,
            tensor_count: entries.len() as u32,
            ..ModelMetadata::default()
        };

        if let Some(first_shard) = shard_paths.first()
            && let Some(parent) = first_shard.parent()
        {
            let config_path = parent.join("config.json");
            if config_path.exists() {
                let cfg_text = fs::read_to_string(&config_path).map_err(LoaderError::Io)?;
                let cfg_val = parse_json(&cfg_text).map_err(LoaderError::InvalidFormat)?;
                let detected = detect_config_capabilities(&cfg_val)?;
                if let JsonValue::Object(cfg) = cfg_val {
                    let text_cfg = cfg.get("text_config").and_then(JsonValue::as_object);
                    let get_val =
                        |key: &str| cfg.get(key).or_else(|| text_cfg.and_then(|t| t.get(key)));
                    metadata.capabilities = detected.capabilities;
                    metadata.is_causal = detected.is_causal;
                    metadata.has_linear_attention = detected.is_linear;
                    metadata.has_vision = detected.has_vision;
                    metadata.has_audio = detected.has_audio;
                    metadata.architectures = detected.architectures;
                    metadata.layer_types = detected.layer_types;
                    metadata.num_labels = get_val("num_labels")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);

                    metadata.model_type = cfg
                        .get("model_type")
                        .and_then(JsonValue::as_str)
                        .or_else(|| {
                            text_cfg
                                .and_then(|t| t.get("model_type"))
                                .and_then(JsonValue::as_str)
                        })
                        .unwrap_or("")
                        .to_string();
                    metadata.hidden_size = get_val("hidden_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.layer_count = get_val("num_hidden_layers")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.vocab_size = get_val("vocab_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.num_attention_heads = get_val("num_attention_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.num_key_value_heads = get_val("num_key_value_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.intermediate_size = get_val("intermediate_size")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.head_dim = get_val("head_dim")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);
                    metadata.hidden_act = get_val("hidden_act")
                        .or_else(|| get_val("hidden_activation"))
                        .and_then(JsonValue::as_str)
                        .map(str::to_string);
                    metadata.tie_word_embeddings = get_val("tie_word_embeddings")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    metadata.query_pre_attn_scalar = get_val("query_pre_attn_scalar")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.attn_logit_softcapping = get_val("attn_logit_softcapping")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.final_logit_softcapping = get_val("final_logit_softcapping")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.sliding_window = get_val("sliding_window")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);
                    metadata.rope_local_base_freq = get_val("rope_local_base_freq")
                        .and_then(JsonValue::as_f64)
                        .map(|v| v as f32);
                    metadata.num_experts = get_val("num_local_experts")
                        .or_else(|| get_val("num_experts"))
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.num_experts_per_tok = get_val("num_experts_per_tok")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as usize;
                    metadata.norm_topk_prob = get_val("norm_topk_prob")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true);
                    metadata.moe_intermediate_size = get_val("moe_intermediate_size")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as usize);
                    if let Some(eps) = get_val("rms_norm_eps").and_then(JsonValue::as_f64) {
                        metadata.rms_norm_eps = eps as f32;
                    }
                    if let Some(theta) = get_val("rope_theta").and_then(JsonValue::as_f64) {
                        metadata.rope_theta = theta as f32;
                    }
                    if let Some(prf) = get_val("partial_rotary_factor").and_then(JsonValue::as_f64)
                        && prf > 0.0
                        && prf <= 1.0
                    {
                        metadata.partial_rotary_factor = prf as f32;
                    }
                    metadata.bos_token_id = get_val("bos_token_id")
                        .and_then(JsonValue::as_u64)
                        .map(|v| v as u32);
                    metadata.eos_token_id = get_val("eos_token_id").and_then(|v| {
                        v.as_u64().map(|n| n as u32).or_else(|| {
                            v.as_array()
                                .and_then(|arr| arr.first())
                                .and_then(JsonValue::as_u64)
                                .map(|n| n as u32)
                        })
                    });
                    metadata.max_position_embeddings = get_val("max_position_embeddings")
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

#[derive(Debug, Clone, PartialEq)]
pub struct TierMemoryEstimate {
    pub tier: &'static str,
    pub bpw: f32,
    pub weights_mb: f64,
    pub kv_k8v4_mb: f64,
    pub total_mb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInspection {
    pub path: String,
    pub format: ModelFormat,
    pub model_type: String,
    pub arch: crate::arch::ModelArch,
    pub supported: bool,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    pub tensor_count: usize,
    pub dtypes: Vec<String>,
    pub param_count_2d: u64,
    pub param_count_1d: u64,
    pub layer_count: u32,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub has_tokenizer_json: bool,
    pub has_fused_qkv: bool,
    pub has_fused_gate_up: bool,
    pub has_moe_tensors: bool,
    pub estimates: Vec<TierMemoryEstimate>,
}

/// Header-only model inspection (never mmaps or reads weight payloads).
/// Tolerates unsupported dtypes (`F8_E4M3`, `I32`, `BOOL`, etc.) and 0-D scalar tensors.
pub fn inspect_model_headers<P: AsRef<Path>>(
    path: P,
    ctx_len: usize,
) -> Result<ModelInspection, LoaderError> {
    use std::io::Read;

    let path = path.as_ref();
    let format = detect_format(path);
    let mut tensor_names: Vec<String> = Vec::new();
    let mut dtypes: Vec<String> = Vec::new();
    let mut param_count_2d: u64 = 0;
    let mut param_count_1d: u64 = 0;
    let mut reasons: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let (shard_paths, parent_dir) = match format {
        ModelFormat::SafeTensors => (
            vec![path.to_path_buf()],
            path.parent().unwrap_or(Path::new(".")),
        ),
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
            let mut sp = Vec::new();
            for val in weight_map.values() {
                if let Some(fname) = val.as_str() {
                    let mut comps = Path::new(fname).components();
                    if !matches!(
                        (comps.next(), comps.next()),
                        (Some(std::path::Component::Normal(_)), None)
                    ) {
                        return Err(LoaderError::InvalidFormat(format!(
                            "invalid shard filename in weight_map: {fname}"
                        )));
                    }
                    let p = parent.join(fname);
                    if !sp.contains(&p) {
                        sp.push(p);
                    }
                }
            }
            (sp, parent)
        }
        ModelFormat::OktinNative => {
            let mapped = MappedModel::open(path)?;
            let m = mapped.metadata();
            for e in mapped.tensor_entries() {
                tensor_names.push(e.name.clone());
                let elems: u64 = e.shape.iter().map(|&d| d as u64).product();
                if e.shape.len() >= 2 {
                    param_count_2d = param_count_2d.saturating_add(elems);
                } else {
                    param_count_1d = param_count_1d.saturating_add(elems);
                }
                let dt = format!("{:?}", e.dtype);
                if !dtypes.contains(&dt) {
                    dtypes.push(dt);
                }
            }
            let head_dim = m
                .hidden_size
                .checked_div(m.num_attention_heads)
                .unwrap_or(0) as usize;
            let estimates = compute_tier_estimates(
                param_count_2d,
                param_count_1d,
                m.layer_count as usize,
                m.num_key_value_heads as usize,
                head_dim,
                ctx_len,
            );
            let has_tok = path
                .parent()
                .map(|p| p.join("tokenizer.json").exists())
                .unwrap_or(false);
            return Ok(ModelInspection {
                path: path.display().to_string(),
                format,
                model_type: "oktin".to_string(),
                arch: crate::arch::ModelArch::Unknown,
                supported: true,
                reasons,
                warnings,
                tensor_count: tensor_names.len(),
                dtypes,
                param_count_2d,
                param_count_1d,
                layer_count: m.layer_count,
                hidden_size: m.hidden_size,
                num_heads: m.num_attention_heads,
                num_kv_heads: m.num_key_value_heads,
                head_dim,
                num_experts: 0,
                num_experts_per_tok: 0,
                has_tokenizer_json: has_tok,
                has_fused_qkv: false,
                has_fused_gate_up: false,
                has_moe_tensors: false,
                estimates,
            });
        }
        ModelFormat::Unknown => {
            return Err(LoaderError::InvalidFormat(format!(
                "unrecognized model format: {}",
                path.display()
            )));
        }
    };

    const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;
    for sp in &shard_paths {
        let mut f = File::open(sp).map_err(|err| {
            LoaderError::InvalidFormat(format!(
                "missing or unreadable shard '{}': {err}",
                sp.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&sp.display().to_string())
            ))
        })?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = usize::try_from(u64::from_le_bytes(len_buf))
            .map_err(|_| LoaderError::InvalidFormat("header_len overflow".to_string()))?;
        if header_len > MAX_HEADER_BYTES {
            return Err(LoaderError::InvalidFormat(
                "safetensors header_len exceeds 100 MiB safety cap".to_string(),
            ));
        }
        let file_len = f.metadata().map_err(LoaderError::Io)?.len();
        if (header_len as u64) > file_len.saturating_sub(8) {
            return Err(LoaderError::InvalidFormat(
                "safetensors header_len exceeds file size".to_string(),
            ));
        }
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|e| LoaderError::InvalidFormat(format!("invalid UTF-8 header: {e}")))?;
        let root = parse_json(header_str).map_err(LoaderError::InvalidFormat)?;
        let obj = root.as_object().ok_or_else(|| {
            LoaderError::InvalidFormat("safetensors header is not an object".to_string())
        })?;
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            tensor_names.push(name.clone());
            if let Some(t_obj) = val.as_object() {
                if let Some(dt) = t_obj.get("dtype").and_then(JsonValue::as_str)
                    && !dtypes.iter().any(|d| d == dt)
                {
                    dtypes.push(dt.to_string());
                }
                if let Some(shape_arr) = t_obj.get("shape").and_then(JsonValue::as_array) {
                    let ndim = shape_arr.len();
                    let elems: u64 = shape_arr
                        .iter()
                        .filter_map(JsonValue::as_u64)
                        .fold(1u64, |acc, d| acc.saturating_mul(d));
                    if ndim >= 2 {
                        param_count_2d = param_count_2d.saturating_add(elems);
                    } else if ndim == 1 {
                        param_count_1d = param_count_1d.saturating_add(elems);
                    }
                }
            }
        }
    }

    let mut model_type = String::new();
    let mut layer_count: u32 = 0;
    let mut hidden_size: u32 = 0;
    let mut num_heads: u32 = 0;
    let mut num_kv_heads: u32 = 0;
    let mut head_dim: usize = 0;
    let mut num_experts: usize = 0;
    let mut num_experts_per_tok: usize = 0;
    let mut has_vision_config = false;
    let mut has_auto_map = false;
    let mut quant_method: Option<String> = None;

    let config_path = parent_dir.join("config.json");
    if let Ok(cfg_text) = fs::read_to_string(&config_path)
        && let Ok(JsonValue::Object(cfg)) = parse_json(&cfg_text)
    {
        let text_cfg = cfg.get("text_config").and_then(JsonValue::as_object);
        let get_val = |k: &str| cfg.get(k).or_else(|| text_cfg.and_then(|t| t.get(k)));
        model_type = cfg
            .get("model_type")
            .and_then(JsonValue::as_str)
            .or_else(|| {
                text_cfg
                    .and_then(|t| t.get("model_type"))
                    .and_then(JsonValue::as_str)
            })
            .unwrap_or("")
            .to_string();
        layer_count = get_val("num_hidden_layers")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        hidden_size = get_val("hidden_size")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        num_heads = get_val("num_attention_heads")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        num_kv_heads = get_val("num_key_value_heads")
            .and_then(JsonValue::as_u64)
            .unwrap_or(num_heads as u64) as u32;
        head_dim = get_val("head_dim")
            .and_then(JsonValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size.checked_div(num_heads).unwrap_or(0) as usize);
        num_experts = get_val("num_local_experts")
            .or_else(|| get_val("num_experts"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        num_experts_per_tok = get_val("num_experts_per_tok")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as usize;
        has_vision_config = cfg.contains_key("vision_config");
        has_auto_map = cfg.contains_key("auto_map");
        quant_method = cfg
            .get("quantization_config")
            .and_then(JsonValue::as_object)
            .and_then(|q| q.get("quant_method"))
            .and_then(JsonValue::as_str)
            .map(str::to_string);
    } else {
        warnings.push("config.json not found alongside safetensors file".to_string());
    }

    let arch = crate::arch::ModelArch::from_model_type(&model_type);
    let has_fused_qkv = tensor_names.iter().any(|n| n.ends_with(".qkv_proj.weight"));
    let has_fused_gate_up = tensor_names
        .iter()
        .any(|n| n.ends_with(".gate_up_proj.weight"));
    let has_moe_tensors = tensor_names
        .iter()
        .any(|n| n.contains(".experts.") || n.contains(".block_sparse_moe."));
    let has_quant_tensors = tensor_names.iter().any(|n| {
        n.ends_with(".qweight") || n.ends_with(".qzeros") || n.ends_with(".weight_scale_inv")
    });
    let has_fp8_dtype = dtypes.iter().any(|d| d.starts_with("F8_"));
    let has_vision_tensors = tensor_names.iter().any(|n| {
        n.contains("vision_tower.") || n.contains("visual.") || n.contains("vision_model.")
    });
    let has_tokenizer_json = parent_dir.join("tokenizer.json").exists();

    if let Some(ref qm) = quant_method {
        reasons.push(format!(
            "pre-quantized checkpoint ({qm}) is not natively executed; pull the BF16/FP16 base repo and run with --quant q4"
        ));
    } else if has_quant_tensors || has_fp8_dtype {
        reasons.push(
            "checkpoint contains packed quantized/FP8 tensors; pull the BF16/FP16 base repo and run with --quant q4"
                .to_string(),
        );
    }
    if has_vision_config || has_vision_tensors {
        warnings.push(
            "checkpoint includes vision tower weights; Oktin runs text-only inference".to_string(),
        );
        if !tensor_names.iter().any(|n| n.contains("language_model."))
            && arch == crate::arch::ModelArch::Unknown
        {
            reasons.push(
                "multimodal vision-language architecture is outside text-only scope".to_string(),
            );
        }
    }
    if has_auto_map {
        warnings.push("config.json declares auto_map (custom Python modeling code); Oktin ignores Python code".to_string());
        if arch == crate::arch::ModelArch::Unknown {
            reasons.push("custom auto_map architecture is not built in".to_string());
        }
    }
    let has_q = tensor_names.iter().any(|n| n.ends_with(".q_proj.weight")) || has_fused_qkv;
    let has_mlp = tensor_names
        .iter()
        .any(|n| n.ends_with(".gate_proj.weight"))
        || has_fused_gate_up
        || has_moe_tensors;
    if !has_q || !has_mlp {
        reasons.push(
            "missing standard attention/MLP projection tensors (q_proj/qkv_proj and gate_proj/gate_up_proj/experts)".to_string(),
        );
    }
    if !has_tokenizer_json {
        warnings.push("tokenizer.json not found in model directory".to_string());
    }

    let estimates = compute_tier_estimates(
        param_count_2d,
        param_count_1d,
        layer_count as usize,
        num_kv_heads as usize,
        head_dim,
        ctx_len,
    );

    Ok(ModelInspection {
        path: path.display().to_string(),
        format,
        model_type,
        arch,
        supported: reasons.is_empty(),
        reasons,
        warnings,
        tensor_count: tensor_names.len(),
        dtypes,
        param_count_2d,
        param_count_1d,
        layer_count,
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        num_experts,
        num_experts_per_tok,
        has_tokenizer_json,
        has_fused_qkv,
        has_fused_gate_up,
        has_moe_tensors,
        estimates,
    })
}

fn compute_tier_estimates(
    params_2d: u64,
    params_1d: u64,
    n_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    ctx_len: usize,
) -> Vec<TierMemoryEstimate> {
    let kv_dim = kv_heads.saturating_mul(head_dim);
    let kv_k8v4_bytes =
        (n_layers as f64) * (ctx_len as f64) * (1.5 * kv_dim as f64 + 8.0 * kv_heads as f64);
    let kv_k8v4_mb = kv_k8v4_bytes / (1024.0 * 1024.0);
    let norm_bytes = (params_1d as f64) * 2.0;
    const TIERS: [(&str, f32, f64); 7] = [
        ("bf16", 16.0, 2.0),
        ("q8", 8.25, 66.0 / 64.0),
        ("q6", 6.25, 50.0 / 64.0),
        ("q5", 5.25, 42.0 / 64.0),
        ("q4", 4.25, 34.0 / 64.0),
        ("q3", 3.25, 26.0 / 64.0),
        ("q2", 2.25, 18.0 / 64.0),
    ];
    TIERS
        .into_iter()
        .map(|(tier, bpw, bpp)| {
            let weights_mb = ((params_2d as f64) * bpp + norm_bytes) / (1024.0 * 1024.0);
            TierMemoryEstimate {
                tier,
                bpw,
                weights_mb,
                kv_k8v4_mb,
                total_mb: weights_mb + kv_k8v4_mb + 64.0,
            }
        })
        .collect()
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

    fn temp_model_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("oktin_arch_test_{tag}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_minimal_safetensors(dir: &Path) -> PathBuf {
        let path = dir.join("model.safetensors");
        let header_json = r#"{"w.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json.as_bytes());
        buf.extend_from_slice(&[42u8; 16]);
        fs::write(&path, &buf).expect("write safetensors");
        path
    }

    fn assert_unsupported(path: &Path, expected_fragments: &[&str]) {
        let err = match open_model_auto(path) {
            Ok(_) => panic!("expected UnsupportedArchitecture, but model loaded"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            matches!(&err, LoaderError::UnsupportedArchitecture { .. }),
            "expected UnsupportedArchitecture, got {err:?}"
        );
        for fragment in expected_fragments {
            assert!(msg.contains(fragment), "expected '{fragment}' in '{msg}'");
        }
    }

    #[test]
    fn test_detect_qwen35_conditional_generation_capabilities() {
        let dir = temp_model_dir("qwen35");
        let config = r#"{
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1280},
            "text_config": {
                "model_type": "qwen3_5",
                "num_hidden_layers": 32,
                "layer_types": ["linear_attention", "full_attention"]
            }
        }"#;
        fs::write(dir.join("config.json"), config).expect("write config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("qwen3_5 should load for capability routing");
        let meta = loader.metadata();
        assert!(meta.has_vision);
        assert!(meta.has_linear_attention);
        assert!(meta.capabilities.iter().any(|c| c == "hybrid-linear"));
        assert!(meta.capabilities.iter().any(|c| c == "vision-language"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_detect_hybrid_linear_attention_config() {
        let dir = temp_model_dir("gdn");
        let config = r#"{
            "model_type": "qwen3_5_text",
            "architectures": ["Qwen3_5ForCausalLM"],
            "text_config": {
                "layer_types": ["linear_attention", "linear_attention", "full_attention"],
                "linear_attn_config": {"linear_conv_kernel_dim": 4}
            }
        }"#;
        fs::write(dir.join("config.json"), config).expect("write config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("hybrid linear config should load");
        let meta = loader.metadata();
        assert!(meta.has_linear_attention);
        assert_eq!(meta.layer_types.len(), 3);
        assert!(meta.capabilities.iter().any(|c| c == "hybrid-linear"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_detect_encoder_classifier_and_multimodal_configs() {
        let dir_bert = temp_model_dir("bert");
        fs::write(
            dir_bert.join("config.json"),
            r#"{"model_type":"bert","architectures":["BertModel"],"hidden_size":384}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir_bert)).expect("bert load");
        assert!(!loader.metadata().is_causal);
        assert!(
            loader
                .metadata()
                .capabilities
                .iter()
                .any(|c| c == "embedding")
        );
        let _ = fs::remove_dir_all(&dir_bert);

        let dir_cls = temp_model_dir("qwen3_cls");
        fs::write(
            dir_cls.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForSequenceClassification"],"num_labels":2}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir_cls)).expect("cls load");
        assert_eq!(loader.metadata().num_labels, Some(2));
        assert!(
            loader
                .metadata()
                .capabilities
                .iter()
                .any(|c| c == "classification")
        );
        assert!(loader.metadata().capabilities.iter().any(|c| c == "rerank"));
        let _ = fs::remove_dir_all(&dir_cls);

        let dir_wh = temp_model_dir("whisper");
        fs::write(
            dir_wh.join("config.json"),
            r#"{"model_type":"whisper","architectures":["WhisperForConditionalGeneration"]}"#,
        )
        .expect("write config");
        let loader = open_model_auto(write_minimal_safetensors(&dir_wh)).expect("whisper load");
        assert!(loader.metadata().has_audio);
        assert!(
            loader
                .metadata()
                .capabilities
                .iter()
                .any(|c| c == "audio-asr")
        );
        let _ = fs::remove_dir_all(&dir_wh);
    }

    #[test]
    fn test_reject_unknown_model_type() {
        let dir = temp_model_dir("unknown_arch");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"future_arch","architectures":["FutureArchForCausalLM"]}"#,
        )
        .expect("write config");
        let path = write_minimal_safetensors(&dir);

        assert_unsupported(&path, &["unsupported model_type", "qwen2"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_supported_config_still_loads() {
        let dir = temp_model_dir("qwen2");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"hidden_size":2048}"#,
        )
        .expect("write config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("supported config should load");
        assert_eq!(loader.metadata().hidden_size, 2048);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_missing_config_remains_backward_compatible() {
        let dir = temp_model_dir("no_config");
        let path = write_minimal_safetensors(&dir);

        let loader = open_model_auto(&path).expect("missing config should still load");
        assert_eq!(loader.tensor_entries().len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
