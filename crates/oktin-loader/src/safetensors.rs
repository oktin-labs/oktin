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

/// Fail fast with an actionable error when `config.json` declares an architecture
/// that cannot be executed by the decoder-only Transformer engine, instead of
/// letting the forward pass fail later with a misleading `missing tensor` error.
fn check_model_config(cfg: &JsonValue) -> Result<(), LoaderError> {
    let Some(root) = cfg.as_object() else {
        return Ok(());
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

    let reason = if has_vision {
        Some(
            "vision/multimodal models are not supported (text-only decoder weights required)"
                .to_string(),
        )
    } else if has_linear_attn {
        Some("hybrid linear attention (Gated DeltaNet) layers are not supported".to_string())
    } else if architectures.iter().any(|a| {
        let lower = a.to_ascii_lowercase();
        lower.contains("conditionalgeneration")
            || lower.contains("forimagetotext")
            || lower.contains("forvision")
    }) {
        Some("multimodal conditional-generation architectures are not supported".to_string())
    } else if let Some(mt) = model_type.as_deref()
        && !ModelArch::from_model_type(mt).is_supported()
    {
        Some(format!(
            "unsupported model_type; supported types: {}",
            ModelArch::supported_model_types().join(", ")
        ))
    } else {
        None
    };

    if let Some(reason) = reason {
        return Err(LoaderError::UnsupportedArchitecture {
            model_type,
            architectures,
            reason,
        });
    }
    Ok(())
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

        if let Some(first_shard) = shard_paths.first()
            && let Some(parent) = first_shard.parent()
        {
            let config_path = parent.join("config.json");
            if let Ok(cfg_text) = fs::read_to_string(config_path)
                && let Ok(cfg_val) = parse_json(&cfg_text)
            {
                check_model_config(&cfg_val)?;
                if let JsonValue::Object(cfg) = cfg_val {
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
                    metadata.num_attention_heads = cfg
                        .get("num_attention_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.num_key_value_heads = cfg
                        .get("num_key_value_heads")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0) as u32;
                    metadata.intermediate_size = cfg
                        .get("intermediate_size")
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
    fn test_reject_qwen35_conditional_generation_config() {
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

        assert_unsupported(
            &path,
            &[
                "model_type=qwen3_5",
                "Qwen3_5ForConditionalGeneration",
                "vision/multimodal",
            ],
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_reject_hybrid_linear_attention_config() {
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

        assert_unsupported(&path, &["linear attention", "Gated DeltaNet"]);

        let _ = fs::remove_dir_all(&dir);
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
