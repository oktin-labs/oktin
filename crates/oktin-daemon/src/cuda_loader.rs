#[cfg(feature = "cuda")]
use oktin_cuda::resident::{
    DeviceBuf, DeviceWeight, ResidentConfig, ResidentCudaEngine, ResidentLayerWeights,
};
#[cfg(feature = "cuda")]
use oktin_loader::{AdviceHint, ModelFormatLoader, TensorDtype};

#[cfg(feature = "cuda")]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[cfg(feature = "cuda")]
fn to_bf16_bytes<'a>(
    name: &str,
    dtype: TensorDtype,
    raw: &'a [u8],
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    match dtype {
        TensorDtype::BF16 => Ok(std::borrow::Cow::Borrowed(raw)),
        TensorDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(format!(
                    "tensor '{name}' has odd F16 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.as_chunks::<2>().0 {
                let f = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let bf = oktin_cuda::resident::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        TensorDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(format!(
                    "tensor '{name}' has invalid F32 byte length {}",
                    raw.len()
                ));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let bf = oktin_cuda::resident::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        other => Err(format!(
            "unsupported tensor dtype '{other:?}' for '{name}' on CUDA backend (expected BF16, F16, or F32)"
        )),
    }
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
) -> Result<ResidentCudaEngine, String> {
    load_resident_cuda_with_kv_quant(
        loader,
        max_seq,
        use_q4,
        gpu_layer_limit,
        oktin_protocol::KvMode::Bf16,
    )
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_kv_quant(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
) -> Result<ResidentCudaEngine, String> {
    load_resident_cuda_with_options(loader, max_seq, use_q4, gpu_layer_limit, kv_quant, None)
}

#[cfg(feature = "cuda")]
pub fn load_resident_cuda_with_options(
    loader: &dyn ModelFormatLoader,
    max_seq: usize,
    use_q4: bool,
    gpu_layer_limit: Option<usize>,
    kv_quant: oktin_protocol::KvMode,
    cache_tag: Option<&str>,
) -> Result<ResidentCudaEngine, String> {
    use oktin_loader::q4_cache::{
        Q4CacheEntry, Q4CacheMmap, compute_fingerprint, default_q4_cache_dir, save_q4_cache,
    };

    let entries = loader.tensor_entries();
    let meta = loader.metadata();
    let n_layers = meta.layer_count as usize;
    let gpu_layers = gpu_layer_limit.unwrap_or(n_layers).min(n_layers);
    let total_tensor_bytes: u64 = entries.iter().map(|e| e.byte_len as u64).sum();
    let cache_fp = cache_tag.filter(|_| use_q4).map(|tag| {
        let keyed = format!("{tag}#gpu{gpu_layers}");
        compute_fingerprint(&keyed, total_tensor_bytes, entries.len() as u32)
    });
    let cache_path = cache_fp.map(|fp| default_q4_cache_dir().join(format!("{fp:016x}.oktin")));
    let verify_cache = std::env::var("OKTIN_VERIFY_CACHE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let q4_cache = match (cache_fp, cache_path.as_ref()) {
        (Some(fp), Some(path)) if path.is_file() => {
            Q4CacheMmap::open_with_options(path, fp, verify_cache).ok()
        }
        _ => None,
    };
    struct CachedQ4Tensor {
        name: String,
        out_dim: usize,
        in_dim: usize,
        q4: Vec<u8>,
        scales: Vec<u8>,
    }
    let new_cache_items: std::cell::RefCell<Vec<CachedQ4Tensor>> =
        std::cell::RefCell::new(Vec::new());
    let should_save_cache = cache_fp.is_some() && q4_cache.is_none();

    let find = |candidates: &[&str]| -> Result<&oktin_loader::TensorEntry, String> {
        for c in candidates {
            if let Some(e) = entries.iter().find(|e| e.name == *c) {
                return Ok(e);
            }
        }
        Err(format!("missing tensor: {}", candidates.join(", ")))
    };

    let upload_buf = |name_candidates: &[&str]| -> Result<DeviceBuf, String> {
        let e = find(name_candidates)?;
        let bytes = loader
            .weights_slice(&e.name)
            .map_err(|err| format!("read {}: {err}", e.name))?;
        let bf16 = to_bf16_bytes(&e.name, e.dtype, bytes)?;
        let res = DeviceBuf::upload_bytes(&bf16).map_err(|err| format!("upload {}: {err}", e.name));
        let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
        res
    };

    let upload_weight = |name_candidates: &[&str]| -> Result<DeviceWeight, String> {
        let e = find(name_candidates)?;
        if use_q4
            && e.shape.len() == 2
            && let Some(ref cache) = q4_cache
            && let Some((od, id, q4, scales)) = cache.get(&e.name)
            && od == e.shape[0]
            && id == e.shape[1]
        {
            return DeviceWeight::upload_q4_raw(q4, scales)
                .map_err(|err| format!("upload cached q4 {}: {err}", e.name));
        }
        let bytes = loader
            .weights_slice(&e.name)
            .map_err(|err| format!("read {}: {err}", e.name))?;
        let bf16 = to_bf16_bytes(&e.name, e.dtype, bytes)?;
        let res = if use_q4 && e.shape.len() == 2 {
            if let Some((packed, scales_bf16)) =
                DeviceWeight::quantize_bf16_to_q4_g64_packed(&bf16, e.shape[0], e.shape[1])
            {
                let uploaded = DeviceWeight::upload_q4_raw(&packed, &scales_bf16)
                    .map_err(|err| format!("upload q4 {}: {err}", e.name));
                if should_save_cache && uploaded.is_ok() {
                    new_cache_items.borrow_mut().push(CachedQ4Tensor {
                        name: e.name.clone(),
                        out_dim: e.shape[0],
                        in_dim: e.shape[1],
                        q4: packed,
                        scales: scales_bf16,
                    });
                }
                uploaded
            } else {
                DeviceWeight::upload_bf16(&bf16)
                    .map_err(|err| format!("upload bf16 {}: {err}", e.name))
            }
        } else {
            DeviceWeight::upload_bf16(&bf16).map_err(|err| format!("upload bf16 {}: {err}", e.name))
        };
        // Immediately advise OS to drop mmap backing pages so host VmRSS stays low (~500 MB)
        let _ = loader.advise_tensor(&e.name, AdviceHint::DontNeed);
        res
    };

    let upload_opt_buf = |name: &str| -> Result<Option<DeviceBuf>, String> {
        if let Some(e) = entries.iter().find(|e| e.name == name) {
            let bytes = loader
                .weights_slice(name)
                .map_err(|err| format!("read {name}: {err}"))?;
            let bf16 = to_bf16_bytes(name, e.dtype, bytes)?;
            let res = DeviceBuf::upload_bytes(&bf16).map_err(|err| format!("upload {name}: {err}"));
            let _ = loader.advise_tensor(name, AdviceHint::DontNeed);
            Ok(Some(res?))
        } else {
            Ok(None)
        }
    };

    let hidden = meta.hidden_size as usize;
    let vocab = meta.vocab_size as usize;
    let rms_eps = if meta.rms_norm_eps > 0.0 {
        meta.rms_norm_eps
    } else {
        1e-6
    };
    let rope_theta = if meta.rope_theta > 0.0 {
        meta.rope_theta
    } else {
        1_000_000.0
    };

    let q0 = find(&["model.layers.0.self_attn.q_proj.weight"])?;
    let k0 = find(&["model.layers.0.self_attn.k_proj.weight"])?;
    let g0 = find(&["model.layers.0.mlp.gate_proj.weight"])?;
    let q_dim = q0.shape.first().copied().unwrap_or(hidden);
    let kv_dim = k0.shape.first().copied().unwrap_or(hidden);
    let inter_dim = g0.shape.first().copied().unwrap_or(hidden * 2);

    let num_heads = if meta.num_attention_heads > 0 {
        meta.num_attention_heads as usize
    } else {
        (q_dim / 128).max(1)
    };
    let head_dim = (q_dim / num_heads).max(1);
    let num_kv_heads = if meta.num_key_value_heads > 0 {
        meta.num_key_value_heads as usize
    } else {
        (kv_dim / head_dim).max(1)
    };

    let embed_w = upload_weight(&["model.embed_tokens.weight", "embed_tokens.weight"])?;
    let final_norm_w = upload_buf(&["model.norm.weight", "norm.weight"])?;
    let lm_head_w = if entries.iter().any(|e| e.name == "lm_head.weight") {
        Some(upload_weight(&["lm_head.weight"])?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(gpu_layers);
    for l in 0..gpu_layers {
        layers.push(ResidentLayerWeights {
            in_norm: upload_buf(&[&format!("model.layers.{l}.input_layernorm.weight")])?,
            q_w: upload_weight(&[&format!("model.layers.{l}.self_attn.q_proj.weight")])?,
            q_b: upload_opt_buf(&format!("model.layers.{l}.self_attn.q_proj.bias"))?,
            q_norm: upload_opt_buf(&format!("model.layers.{l}.self_attn.q_norm.weight"))?,
            k_w: upload_weight(&[&format!("model.layers.{l}.self_attn.k_proj.weight")])?,
            k_b: upload_opt_buf(&format!("model.layers.{l}.self_attn.k_proj.bias"))?,
            k_norm: upload_opt_buf(&format!("model.layers.{l}.self_attn.k_norm.weight"))?,
            v_w: upload_weight(&[&format!("model.layers.{l}.self_attn.v_proj.weight")])?,
            v_b: upload_opt_buf(&format!("model.layers.{l}.self_attn.v_proj.bias"))?,
            o_w: upload_weight(&[&format!("model.layers.{l}.self_attn.o_proj.weight")])?,
            post_norm: upload_buf(&[&format!("model.layers.{l}.post_attention_layernorm.weight")])?,
            gate_w: upload_weight(&[&format!("model.layers.{l}.mlp.gate_proj.weight")])?,
            up_w: upload_weight(&[&format!("model.layers.{l}.mlp.up_proj.weight")])?,
            down_w: upload_weight(&[&format!("model.layers.{l}.mlp.down_proj.weight")])?,
        });
    }

    let mut cpu_layers = Vec::with_capacity(n_layers.saturating_sub(gpu_layers));
    for l in gpu_layers..n_layers {
        cpu_layers.push(oktin_core::cpu_engine::CpuLayer::load(loader, l, use_q4)?);
    }

    let cfg = ResidentConfig {
        hidden,
        q_dim,
        kv_dim,
        inter_dim,
        vocab,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_eps,
        rope_theta,
        max_seq,
    };

    if should_save_cache {
        let items = new_cache_items.into_inner();
        if !items.is_empty()
            && let (Some(fp), Some(path)) = (cache_fp, cache_path.as_ref())
        {
            let refs: Vec<Q4CacheEntry<'_>> = items
                .iter()
                .map(|t| Q4CacheEntry {
                    name: t.name.as_str(),
                    out_dim: t.out_dim,
                    in_dim: t.in_dim,
                    q4_data: t.q4.as_slice(),
                    scales_bf16: t.scales.as_slice(),
                })
                .collect();
            let _ = save_q4_cache(path, fp, &refs);
        }
    }

    let mut engine = ResidentCudaEngine::new_with_kv_quant(
        cfg.clone(),
        embed_w,
        final_norm_w,
        lm_head_w,
        layers,
        kv_quant,
    )
    .map_err(|e| format!("ResidentCudaEngine init failed: {e}"))?;
    if !cpu_layers.is_empty() {
        let cpu_cfg = oktin_core::cpu_engine::CpuModelConfig {
            hidden: cfg.hidden,
            q_dim: cfg.q_dim,
            kv_dim: cfg.kv_dim,
            inter_dim: cfg.inter_dim,
            vocab: cfg.vocab,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta,
            max_seq: cfg.max_seq,
        };
        let rope = oktin_core::cpu_engine::Rope::new(cfg.head_dim, cfg.rope_theta);
        engine.set_cpu_overflow(Box::new(oktin_core::cpu_engine::CpuOverflowRunner {
            layers: cpu_layers,
            cfg: cpu_cfg,
            rope,
            scratch: oktin_core::cpu_engine::CpuDecodeScratch::default(),
        }));
    }
    let _ = engine.warmup_graphs();
    Ok(engine)
}
