//! Multi-modal & multi-task capability DTOs shared across loader, IPC, backends, daemon, and edge.

/// Capability declared by a model checkpoint or supported by an execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ModelCapability {
    #[default]
    TextGeneration,
    Embedding,
    Rerank,
    Classification,
    HybridLinear,
    VisionLanguage,
    AudioAsr,
}

impl ModelCapability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TextGeneration => "text-generation",
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
            Self::Classification => "classification",
            Self::HybridLinear => "hybrid-linear",
            Self::VisionLanguage => "vision-language",
            Self::AudioAsr => "audio-asr",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "text-generation" | "text_generation" | "generate" | "llm" => {
                Some(Self::TextGeneration)
            }
            "embedding" | "embeddings" | "embed" => Some(Self::Embedding),
            "rerank" | "reranker" | "score" | "cross-encoder" => Some(Self::Rerank),
            "classification" | "classify" | "reward" => Some(Self::Classification),
            "hybrid-linear" | "hybrid_linear" | "gdn" | "linear-attention" | "ssm" => {
                Some(Self::HybridLinear)
            }
            "vision-language" | "vision_language" | "vision" | "vlm" | "ocr" => {
                Some(Self::VisionLanguage)
            }
            "audio-asr" | "audio_asr" | "audio" | "asr" | "transcribe" => Some(Self::AudioAsr),
            _ => None,
        }
    }
}

/// Token-sequence pooling strategy for dense embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolingMode {
    #[default]
    Mean,
    Cls,
    Last,
    WeightedMean,
}

impl PoolingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Cls => "cls",
            Self::Last => "last",
            Self::WeightedMean => "weighted_mean",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean" | "avg" | "average" => Some(Self::Mean),
            "cls" | "first" => Some(Self::Cls),
            "last" | "eos" => Some(Self::Last),
            "weighted_mean" | "weighted-mean" | "weighted" => Some(Self::WeightedMean),
            _ => None,
        }
    }
}

/// Request payload for dense vector embedding extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedRequest {
    pub id: String,
    pub model: String,
    pub input: String,
    pub pooling: PoolingMode,
    pub normalize: bool,
}

/// Dense vector embedding response.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedResponse {
    pub id: String,
    pub embedding: Vec<f32>,
    pub prompt_tokens: usize,
}

/// Request payload for cross-encoder reranking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RerankRequest {
    pub id: String,
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
}

/// Single document relevance score returned by a reranker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankScore {
    pub index: usize,
    pub score: f32,
}

/// Ranked document relevance scores returned by a reranker.
#[derive(Debug, Clone, PartialEq)]
pub struct RerankResponse {
    pub id: String,
    pub results: Vec<RerankScore>,
    pub prompt_tokens: usize,
}

/// Request payload for sequence classification or reward scoring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifyRequest {
    pub id: String,
    pub model: String,
    pub input: String,
}

/// Single label probability or logit returned by a classifier/reward model.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassifyScore {
    pub label: String,
    pub index: usize,
    pub score: f32,
}

/// Classification or reward scoring response.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassifyResponse {
    pub id: String,
    pub scores: Vec<ClassifyScore>,
    pub prompt_tokens: usize,
}

/// Request payload for audio transcription (ASR).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscribeRequest {
    pub id: String,
    pub model: String,
    pub language: Option<String>,
}

/// Audio transcription response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscribeResponse {
    pub id: String,
    pub text: String,
    pub language: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_capability_and_pooling_roundtrip() {
        for cap in [
            ModelCapability::TextGeneration,
            ModelCapability::Embedding,
            ModelCapability::Rerank,
            ModelCapability::Classification,
            ModelCapability::HybridLinear,
            ModelCapability::VisionLanguage,
            ModelCapability::AudioAsr,
        ] {
            assert_eq!(ModelCapability::parse(cap.as_str()), Some(cap));
        }
        assert_eq!(ModelCapability::parse("unknown"), None);

        for mode in [
            PoolingMode::Mean,
            PoolingMode::Cls,
            PoolingMode::Last,
            PoolingMode::WeightedMean,
        ] {
            assert_eq!(PoolingMode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(PoolingMode::parse("invalid"), None);
    }
}
