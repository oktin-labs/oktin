//! Model architecture metadata detection for Phase 3 ecosystem expansion
//! (Qwen2, Qwen3/MoE, Gemma 3, Phi-4-mini, Mistral, Llama).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Gemma3,
    Phi4Mini,
    Mistral,
    Llama,
    Unknown,
}

impl ModelArch {
    pub fn from_model_type(model_type: &str) -> Self {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2_vl" => Self::Qwen2,
            "qwen3" => Self::Qwen3,
            "qwen3_moe" => Self::Qwen3Moe,
            "gemma3" | "gemma3_text" => Self::Gemma3,
            "phi3" | "phi4" | "phi4_mini" => Self::Phi4Mini,
            "mistral" | "mixtral" => Self::Mistral,
            "llama" | "smollm" | "smollm2" => Self::Llama,
            _ => Self::Unknown,
        }
    }

    pub fn requires_qk_norm(&self) -> bool {
        matches!(self, Self::Qwen3 | Self::Qwen3Moe | Self::Gemma3)
    }

    pub fn is_moe(&self) -> bool {
        matches!(self, Self::Qwen3Moe)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3_moe",
            Self::Gemma3 => "gemma3",
            Self::Phi4Mini => "phi4_mini",
            Self::Mistral => "mistral",
            Self::Llama => "llama",
            Self::Unknown => "unknown",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arch_detection_and_traits() {
        assert_eq!(ModelArch::from_model_type("qwen2"), ModelArch::Qwen2);
        assert_eq!(ModelArch::from_model_type("qwen3"), ModelArch::Qwen3);
        assert!(ModelArch::from_model_type("qwen3_moe").is_moe());
        assert!(ModelArch::from_model_type("qwen3").requires_qk_norm());
        assert!(ModelArch::from_model_type("gemma3_text").requires_qk_norm());
        assert_eq!(ModelArch::from_model_type("phi4_mini"), ModelArch::Phi4Mini);
        assert_eq!(ModelArch::from_model_type("mistral"), ModelArch::Mistral);
        assert_eq!(ModelArch::from_model_type("llama"), ModelArch::Llama);
        assert!(!ModelArch::Qwen2.requires_qk_norm());
    }
}
