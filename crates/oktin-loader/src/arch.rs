//! Declarative model architecture registry for day-0 ecosystem support
//! (Qwen2/3/3.5, Gemma 2/3/4, Phi-3/4-mini, Mistral/Mixtral, Llama, DeepSeek,
//! BERT/RoBERTa/XLM-R/Nomic encoders, Mamba SSM, and Whisper ASR).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen3_5,
    Qwen3_5Moe,
    Gemma2,
    Gemma3,
    Gemma4,
    Phi4Mini,
    Mistral,
    Mixtral,
    Llama,
    DeepSeek,
    Bert,
    Roberta,
    XlmRoberta,
    NomicBert,
    Mamba,
    Whisper,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationKind {
    SiLU,
    GeluTanh,
    Gelu,
}

/// Declarative descriptor isolating architecture traits & chat-template conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArchDescriptor {
    pub arch: ModelArch,
    pub tensor_prefix: &'static str,
    pub requires_qk_norm: bool,
    pub is_moe: bool,
    pub rmsnorm_unit_offset: bool,
    pub scale_embeddings: bool,
    pub activation: ActivationKind,
    pub has_sandwich_norm: bool,
    pub default_rope_theta: f32,
    pub chat_role_start: &'static str,
    pub chat_role_end: &'static str,
    pub is_causal: bool,
    pub has_linear_attention: bool,
    pub supports_embedding: bool,
    pub supports_classification: bool,
    pub default_pooling: &'static str,
}

impl ModelArch {
    pub fn from_model_type(model_type: &str) -> Self {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2_vl" => Self::Qwen2,
            "qwen2_moe" => Self::Qwen2Moe,
            "qwen3" => Self::Qwen3,
            "qwen3_moe" => Self::Qwen3Moe,
            "qwen3_5" | "qwen3_5_text" => Self::Qwen3_5,
            "qwen3_5_moe" => Self::Qwen3_5Moe,
            "gemma2" => Self::Gemma2,
            "gemma3" | "gemma3_text" => Self::Gemma3,
            "gemma4" | "gemma4_text" => Self::Gemma4,
            "phi3" | "phi4" | "phi4_mini" => Self::Phi4Mini,
            "mistral" => Self::Mistral,
            "mixtral" => Self::Mixtral,
            "llama" | "smollm" | "smollm2" => Self::Llama,
            "deepseek" | "deepseek_v2" | "deepseek_v3" => Self::DeepSeek,
            "bert" => Self::Bert,
            "roberta" => Self::Roberta,
            "xlm-roberta" | "xlm_roberta" | "xlmroberta" => Self::XlmRoberta,
            "nomic_bert" => Self::NomicBert,
            "mamba" | "mamba2" => Self::Mamba,
            "whisper" => Self::Whisper,
            _ => Self::Unknown,
        }
    }

    /// Model types explicitly recognized by the declarative architecture registry.
    pub fn supported_model_types() -> &'static [&'static str] {
        &[
            "qwen2",
            "qwen2_vl",
            "qwen2_moe",
            "qwen3",
            "qwen3_moe",
            "qwen3_5",
            "qwen3_5_text",
            "qwen3_5_moe",
            "gemma2",
            "gemma3",
            "gemma3_text",
            "gemma4",
            "gemma4_text",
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
            "bert",
            "roberta",
            "xlm-roberta",
            "nomic_bert",
            "mamba",
            "whisper",
        ]
    }

    pub fn is_supported(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    pub fn is_encoder_only(self) -> bool {
        matches!(
            self,
            Self::Bert | Self::Roberta | Self::XlmRoberta | Self::NomicBert
        )
    }

    pub fn descriptor(self) -> ArchDescriptor {
        match self {
            Self::Qwen2 | Self::Qwen2Moe | Self::Qwen3 | Self::Qwen3Moe => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: matches!(self, Self::Qwen3 | Self::Qwen3Moe),
                is_moe: matches!(self, Self::Qwen2Moe | Self::Qwen3Moe),
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 1_000_000.0,
                chat_role_start: "<|im_start|>",
                chat_role_end: "<|im_end|>",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::Qwen3_5 | Self::Qwen3_5Moe => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: true,
                is_moe: matches!(self, Self::Qwen3_5Moe),
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 1_000_000.0,
                chat_role_start: "<|im_start|>",
                chat_role_end: "<|im_end|>",
                is_causal: true,
                has_linear_attention: true,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::Gemma2 | Self::Gemma3 | Self::Gemma4 => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: matches!(self, Self::Gemma3 | Self::Gemma4),
                is_moe: false,
                rmsnorm_unit_offset: true,
                scale_embeddings: true,
                activation: ActivationKind::GeluTanh,
                has_sandwich_norm: true,
                default_rope_theta: if matches!(self, Self::Gemma3 | Self::Gemma4) {
                    1_000_000.0
                } else {
                    10_000.0
                },
                chat_role_start: "<start_of_turn>",
                chat_role_end: "<end_of_turn>",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::Phi4Mini => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "<|user|>",
                chat_role_end: "<|end|>",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::Mistral | Self::Mixtral => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: matches!(self, Self::Mixtral),
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 1_000_000.0,
                chat_role_start: "[INST]",
                chat_role_end: "[/INST]",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::Llama => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 500_000.0,
                chat_role_start: "<|start_header_id|>",
                chat_role_end: "<|eot_id|>",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::DeepSeek => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: true,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "<｜User｜>",
                chat_role_end: "<｜Assistant｜>",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: false,
                default_pooling: "last",
            },
            Self::Bert | Self::Roberta | Self::XlmRoberta | Self::NomicBert => ArchDescriptor {
                arch: self,
                tensor_prefix: "encoder.layer.",
                requires_qk_norm: false,
                is_moe: false,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::Gelu,
                has_sandwich_norm: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "",
                chat_role_end: "",
                is_causal: false,
                has_linear_attention: false,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: if matches!(self, Self::Bert) {
                    "cls"
                } else {
                    "mean"
                },
            },
            Self::Mamba => ArchDescriptor {
                arch: self,
                tensor_prefix: "backbone.layers.",
                requires_qk_norm: false,
                is_moe: false,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "",
                chat_role_end: "",
                is_causal: true,
                has_linear_attention: true,
                supports_embedding: true,
                supports_classification: true,
                default_pooling: "last",
            },
            Self::Whisper => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.encoder.layers.",
                requires_qk_norm: false,
                is_moe: false,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::Gelu,
                has_sandwich_norm: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "",
                chat_role_end: "",
                is_causal: false,
                has_linear_attention: false,
                supports_embedding: false,
                supports_classification: false,
                default_pooling: "mean",
            },
            Self::Unknown => ArchDescriptor {
                arch: self,
                tensor_prefix: "model.layers.",
                requires_qk_norm: false,
                is_moe: false,
                rmsnorm_unit_offset: false,
                scale_embeddings: false,
                activation: ActivationKind::SiLU,
                has_sandwich_norm: false,
                default_rope_theta: 10_000.0,
                chat_role_start: "",
                chat_role_end: "",
                is_causal: true,
                has_linear_attention: false,
                supports_embedding: false,
                supports_classification: false,
                default_pooling: "mean",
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
            Self::Qwen2Moe => "qwen2_moe",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3_moe",
            Self::Qwen3_5 => "qwen3_5",
            Self::Qwen3_5Moe => "qwen3_5_moe",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Gemma4 => "gemma4",
            Self::Phi4Mini => "phi4_mini",
            Self::Mistral => "mistral",
            Self::Mixtral => "mixtral",
            Self::Llama => "llama",
            Self::DeepSeek => "deepseek",
            Self::Bert => "bert",
            Self::Roberta => "roberta",
            Self::XlmRoberta => "xlm-roberta",
            Self::NomicBert => "nomic_bert",
            Self::Mamba => "mamba",
            Self::Whisper => "whisper",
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
        assert!(ModelArch::from_model_type("qwen2_moe").is_moe());
        assert_eq!(ModelArch::from_model_type("qwen3"), ModelArch::Qwen3);
        assert!(ModelArch::from_model_type("qwen3_moe").is_moe());
        assert!(ModelArch::from_model_type("qwen3").requires_qk_norm());
        assert_eq!(ModelArch::from_model_type("qwen3_5"), ModelArch::Qwen3_5);
        assert!(ModelArch::Qwen3_5.descriptor().has_linear_attention);
        assert!(ModelArch::Qwen3_5.is_supported());
        assert_eq!(ModelArch::from_model_type("gemma2"), ModelArch::Gemma2);
        assert!(ModelArch::Gemma2.descriptor().rmsnorm_unit_offset);
        assert!(ModelArch::Gemma2.descriptor().scale_embeddings);
        assert!(ModelArch::Gemma2.descriptor().has_sandwich_norm);
        assert_eq!(
            ModelArch::Gemma2.descriptor().activation,
            ActivationKind::GeluTanh
        );
        assert!(ModelArch::from_model_type("gemma3_text").requires_qk_norm());
        assert_eq!(ModelArch::from_model_type("gemma4"), ModelArch::Gemma4);
        assert!(ModelArch::Gemma4.is_supported());
        assert_eq!(ModelArch::from_model_type("phi4_mini"), ModelArch::Phi4Mini);
        assert_eq!(ModelArch::from_model_type("mistral"), ModelArch::Mistral);
        assert!(!ModelArch::Mistral.is_moe());
        assert_eq!(ModelArch::from_model_type("mixtral"), ModelArch::Mixtral);
        assert!(ModelArch::Mixtral.is_moe());
        assert_eq!(ModelArch::from_model_type("llama"), ModelArch::Llama);
        assert!(ModelArch::from_model_type("deepseek_v3").is_moe());
        assert_eq!(ModelArch::from_model_type("bert"), ModelArch::Bert);
        assert!(!ModelArch::Bert.descriptor().is_causal);
        assert_eq!(ModelArch::Bert.descriptor().default_pooling, "cls");
        assert!(ModelArch::Bert.is_encoder_only());
        assert_eq!(
            ModelArch::from_model_type("xlm-roberta"),
            ModelArch::XlmRoberta
        );
        assert_eq!(ModelArch::from_model_type("mamba"), ModelArch::Mamba);
        assert!(ModelArch::Mamba.descriptor().has_linear_attention);
        assert_eq!(ModelArch::from_model_type("whisper"), ModelArch::Whisper);
        assert!(!ModelArch::Qwen2.requires_qk_norm());
        assert!(ModelArch::Qwen2.is_supported());
        assert!(ModelArch::Qwen2Moe.is_supported());
        assert!(ModelArch::Gemma2.is_supported());
        assert!(!ModelArch::from_model_type("unknown_future_arch").is_supported());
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
