//! Minimal per-model/hardware calibration planner for `oktin calibrate`.
//! Probes optimal GPU/CPU layer split, thread count, KV quant mode, and tile size,
//! and optionally caches the recommendation under `~/.cache/oktin/calibration/<model>.json`.

use oktin_cuda::{CudaDeviceInfo, VramBudget};
use oktin_hw::HardwareProfile;
use oktin_loader::ModelFormatLoader;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalibrationProfile {
    pub model: String,
    pub total_layers: usize,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub threads: usize,
    pub kv_quant: String,
    pub m_tile: usize,
    pub usable_vram_mb: u64,
    pub mb_per_layer: u64,
}

impl CalibrationProfile {
    pub fn compute(
        model: &str,
        loader: &dyn ModelFormatLoader,
        profile: &HardwareProfile,
        gpu: &CudaDeviceInfo,
        max_seq: usize,
        kv_quant: &str,
    ) -> Self {
        let meta = loader.metadata();
        let total_layers = meta.layer_count as usize;
        let h = meta.hidden_size as u64;
        let vocab = meta.vocab_size as u64;
        let inter = if meta.intermediate_size > 0 {
            meta.intermediate_size as u64
        } else {
            h * 3
        };
        let n_heads = meta.num_attention_heads.max(1) as u64;
        let n_kv = if meta.num_key_value_heads > 0 {
            meta.num_key_value_heads as u64
        } else {
            n_heads
        };
        let entries = loader.tensor_entries();
        let layer_prefix = if entries.iter().any(|e| e.name.starts_with("model.layers.")) {
            "model.layers."
        } else {
            "layers."
        };
        let q_name = format!("{layer_prefix}0.self_attn.q_proj.weight");
        let k_name = format!("{layer_prefix}0.self_attn.k_proj.weight");
        let q_dim = entries
            .iter()
            .find(|e| e.name == q_name)
            .and_then(|e| e.shape.first().copied())
            .map(|d| d as u64)
            .unwrap_or(h);
        let kv_dim = entries
            .iter()
            .find(|e| e.name == k_name)
            .and_then(|e| e.shape.first().copied())
            .map(|d| d as u64)
            .unwrap_or_else(|| n_kv * (h / n_heads).max(1));

        let b_per_w_scaled = 53125u64; // Q4_G64 / 100_000 bytes per weight
        let weights_per_layer =
            (q_dim * h + 2 * kv_dim * h + h * q_dim + 3 * h * inter) * b_per_w_scaled / 100_000;
        let kv_scales_bytes = match kv_quant {
            "k8v4" | "q8" => 2 * (max_seq as u64) * n_kv * 4,
            _ => 0,
        };
        let kv_per_layer = match kv_quant {
            "k8v4" => (3 * (max_seq as u64) * kv_dim) / 2 + kv_scales_bytes,
            "q8" => 2 * (max_seq as u64) * kv_dim + kv_scales_bytes,
            _ => 4 * (max_seq as u64) * kv_dim,
        };
        let has_untied_lm_head = entries.iter().any(|e| e.name == "lm_head.weight");
        let embed_mult = if has_untied_lm_head { 2u64 } else { 1u64 };
        let base_embed_mb =
            ((embed_mult * vocab * h * b_per_w_scaled / 100_000).div_ceil(1024 * 1024)) + 128;

        let vram = VramBudget::from_info_with_rounding(gpu, base_embed_mb);
        let mb_per_layer = (weights_per_layer + kv_per_layer)
            .div_ceil(1024 * 1024)
            .max(1);
        let (gpu_layers, cpu_layers) = if gpu.available {
            vram.plan_layer_offload_guarded(total_layers, mb_per_layer)
        } else {
            (0, total_layers)
        };

        Self {
            model: model.to_string(),
            total_layers,
            gpu_layers,
            cpu_layers,
            threads: profile.budget.thread_budget,
            kv_quant: kv_quant.to_string(),
            m_tile: 8,
            usable_vram_mb: vram.usable_vram_mb,
            mb_per_layer,
        }
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"model\": \"{}\",\n  \"total_layers\": {},\n  \"gpu_layers\": {},\n  \"cpu_layers\": {},\n  \"threads\": {},\n  \"kv_quant\": \"{}\",\n  \"m_tile\": {},\n  \"usable_vram_mb\": {},\n  \"mb_per_layer\": {}\n}}\n",
            self.model.replace('"', "\\\""),
            self.total_layers,
            self.gpu_layers,
            self.cpu_layers,
            self.threads,
            self.kv_quant,
            self.m_tile,
            self.usable_vram_mb,
            self.mb_per_layer
        )
    }
}

pub fn default_calibration_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("oktin").join("calibration");
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("oktin")
            .join("calibration");
    }
    std::env::temp_dir().join("oktin-calibration")
}

pub fn sanitize_model_key(model: &str) -> String {
    let base = Path::new(model)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model);
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "default".to_string()
    } else {
        cleaned
    }
}

pub fn calibration_path_for(model: &str) -> PathBuf {
    default_calibration_dir().join(format!("{}.json", sanitize_model_key(model)))
}

pub fn save_calibration(profile: &CalibrationProfile) -> io::Result<PathBuf> {
    let dir = default_calibration_dir();
    fs::create_dir_all(&dir)?;
    let path = calibration_path_for(&profile.model);
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    fs::write(&tmp, profile.to_json())?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

pub fn load_calibration(model: &str) -> Option<CalibrationProfile> {
    let path = calibration_path_for(model);
    let text = fs::read_to_string(path).ok()?;
    let get_u64 = |key: &str| -> Option<u64> {
        let pat = format!("\"{key}\":");
        text.split(&pat)
            .nth(1)?
            .trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse::<u64>()
            .ok()
    };
    let get_str = |key: &str| -> Option<String> {
        let pat = format!("\"{key}\":");
        let after = text.split(&pat).nth(1)?.trim_start();
        let after_q = after.strip_prefix('"')?;
        let val = after_q.split('"').next()?;
        Some(val.to_string())
    };
    Some(CalibrationProfile {
        model: get_str("model").unwrap_or_else(|| sanitize_model_key(model)),
        total_layers: get_u64("total_layers")? as usize,
        gpu_layers: get_u64("gpu_layers")? as usize,
        cpu_layers: get_u64("cpu_layers")? as usize,
        threads: get_u64("threads").unwrap_or(1) as usize,
        kv_quant: get_str("kv_quant").unwrap_or_else(|| "bf16".to_string()),
        m_tile: get_u64("m_tile").unwrap_or(8) as usize,
        usable_vram_mb: get_u64("usable_vram_mb").unwrap_or(0),
        mb_per_layer: get_u64("mb_per_layer").unwrap_or(1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calibration_json_format() {
        let p = CalibrationProfile {
            model: "qwen2.5-3b-instruct".to_string(),
            total_layers: 36,
            gpu_layers: 36,
            cpu_layers: 0,
            threads: 6,
            kv_quant: "k8v4".to_string(),
            m_tile: 8,
            usable_vram_mb: 3100,
            mb_per_layer: 41,
        };
        let json = p.to_json();
        assert!(json.contains("\"model\": \"qwen2.5-3b-instruct\""));
        assert!(json.contains("\"gpu_layers\": 36"));
        assert!(json.contains("\"kv_quant\": \"k8v4\""));
        assert!(json.contains("\"m_tile\": 8"));

        assert_eq!(
            sanitize_model_key("/home/u/models/qwen2.5-3b-instruct"),
            "qwen2.5-3b-instruct"
        );
        assert_eq!(sanitize_model_key("../bad/model name!"), "model_name_");
    }
}
