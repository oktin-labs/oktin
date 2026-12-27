//! Declarative model architecture registry for day-0 ecosystem support
//! (Qwen2, Qwen3/MoE, Gemma 3, Phi-4-mini, Mistral, Llama, DeepSeek).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Gemma3,
    Phi4Mini,
    Mistral,
    Llama,
    DeepSeek,
    Unknown,
}

/// Declarative descriptor isolating architecture traits & chat-template conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArchDescriptor {
    pub arch: ModelArch,
    pub tensor_prefix: &'static str,
    pub requires_qk_norm: bool,
    pub is_moe: bool,
    pub default_rope_theta: f32,
    pub chat_role_start: &'static str,
    pub chat_role_end: &'static str,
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
            "deepseek" | "deepseek_v2" | "deepseek_v3" => Self::DeepSeek,
            _ => Self::Unknown,
        }
    }

    /// Model types explicitly recognized by the declarative architecture registry.
    pub fn supported_model_types() -> &'static [&'static str] {
        &[
            "qwen2",
            "qwen2_vl",
            "qwen3",
            "qwen3_moe",
            "gemma3",
            "gemma3_text",
            "phi3",
            "phi4",
            "phi4_mini",
            "mistral",
            "mixtral",
            "llama",
            "smollm",
            "smollm2",
            "deepseek",
            "deepseek_v2",
            "deepseek_v3",
        ]
    }

    pub fn is_supported(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    pub fn descriptor(self) -> ArchDescriptor {
        match self {
            Self::Qwen2 | Self::Qwen3 | Self::Qwen3Moe => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: matches!(self, Self::Qwen3 | Self::Qwen3Moe),
                is_moe: matches!(self, Self::Qwen3Moe),
                default_rope_theta: 1_000_000.0,
                chat_role_start: "<|im_start|>",
                chat_role_end: "<|im_end|>",
            },
            Self::Gemma3 => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: true,
                is_moe: false,
                default_rope_theta: 1_000_000.0,
                chat_role_start: "<start_of_turn>",
                chat_role_end: "<end_of_turn>",
            },
            Self::Phi4Mini => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "<|user|>",
                chat_role_end: "<|end|>",
            },
            Self::Mistral => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                default_rope_theta: 1_000_000.0,
                chat_role_start: "[INST]",
                chat_role_end: "[/INST]",
            },
            Self::Llama => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                default_rope_theta: 500_000.0,
                chat_role_start: "<|start_header_id|>",
                chat_role_end: "<|eot_id|>",
            },
            Self::DeepSeek => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: true,
                default_rope_theta: 10_000.0,
                chat_role_start: "<｜User｜>",
                chat_role_end: "<｜Assistant｜>",
            },
            Self::Unknown => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "",
                chat_role_end: "",
            },
        }
    }

    pub fn requires_qk_norm(&self) -> bool {
        self.descriptor().requires_qk_norm
    }

    pub fn is_moe(&self) -> bool {
        self.descriptor().is_moe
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
            Self::DeepSeek => "deepseek",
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
        assert!(ModelArch::from_model_type("deepseek_v3").is_moe());
        assert!(!ModelArch::Qwen2.requires_qk_norm());
        assert!(ModelArch::Qwen2.is_supported());
        assert!(!ModelArch::from_model_type("qwen3_5").is_supported());
        assert!(ModelArch::supported_model_types().contains(&"qwen3"));
    }

    #[test]
    fn test_supported_model_types_match_registry() {
        for mt in ModelArch::supported_model_types() {
            assert!(ModelArch::from_model_type(mt).is_supported(), "{mt}");
        }
    }

    #[test]
    fn test_declarative_chat_template_golden_descriptors() {
        for (model_type, expected_start, expected_end) in [
            ("qwen2", "<|im_start|>", "<|im_end|>"),
            ("llama", "<|start_header_id|>", "<|eot_id|>"),
            ("gemma3", "<start_of_turn>", "<end_of_turn>"),
            ("mistral", "[INST]", "[/INST]"),
            ("deepseek_v3", "<｜User｜>", "<｜Assistant｜>"),
        ] {
            let desc = ModelArch::from_model_type(model_type).descriptor();
            assert_eq!(desc.chat_role_start, expected_start);
            assert_eq!(desc.chat_role_end, expected_end);
            assert_eq!(desc.tensor_prefix, "model.layers.");
        }
    }
}
