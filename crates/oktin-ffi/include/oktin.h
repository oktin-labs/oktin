#ifndef OKTIN_FFI_H
#define OKTIN_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OktinEngineHandle OktinEngineHandle;

/**
 * Callback invoked for each generated token.
 * Return 1 to continue generation, 0 to cancel early.
 */
typedef int32_t (*oktin_token_cb)(uint32_t token_id, const char *text_utf8, void *user_data);

uint32_t oktin_abi_version(void);

OktinEngineHandle *oktin_engine_load(const char *model_path, const char *device, const char *kv_mode);

int32_t oktin_engine_generate(
    OktinEngineHandle *handle,
    const uint32_t *prompt_tokens,
    size_t n_tokens,
    size_t max_tokens,
    float temperature,
    oktin_token_cb callback,
    void *user_data
);

int32_t oktin_engine_generate_text(
    OktinEngineHandle *handle,
    const char *prompt_utf8,
    size_t max_tokens,
    float temperature,
    oktin_token_cb callback,
    void *user_data
);

void oktin_engine_cancel(OktinEngineHandle *handle);

size_t oktin_engine_trim(OktinEngineHandle *handle);

size_t oktin_engine_stats_json(OktinEngineHandle *handle, char *out_buf, size_t out_cap);

void oktin_engine_free(OktinEngineHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* OKTIN_FFI_H */
