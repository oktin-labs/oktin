// Instantiate the same forward pass with Flash Next dimensions and ABI.
#define OKTIN_FLASH_NEXT
#define oq_experts oq38_experts
#define oq_work_size oq38_work_size
#define oq_state_size oq38_state_size
#define oq_set_stream oq38_set_stream
#define oq_stage oq38_stage
#define oq_embed oq38_embed
#define oq_mix oq38_mix
#define oq_delta oq38_delta
#define oq_moe oq38_moe
#define oq_logits oq38_logits
#define oq_download oq38_download
#define oq_lexical oq38_lexical
#define oq_attention oq38_attention
#define oq_argmax oq38_argmax
#include "qwen4_runtime.cu"
