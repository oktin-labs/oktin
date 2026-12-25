#include <stdio.h>
#include <stdint.h>
#include "../../../crates/oktin-ffi/include/oktin.h"

static int on_token(uint32_t token_id, const char *text_utf8, void *user_data) {
    (void)token_id;
    (void)user_data;
    if (text_utf8) {
        fputs(text_utf8, stdout);
        fflush(stdout);
    }
    return 1; /* return 0 to cancel */
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_path>\n", argv[0]);
        return 1;
    }
    printf("Oktin ABI version: %u\n", oktin_abi_version());
    OktinEngineHandle *engine = oktin_engine_load(argv[1], "auto", "k8v4");
    if (!engine) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    int rc = oktin_engine_generate_text(
        engine,
        "Explain Rust ownership in one sentence.",
        64,
        0.0f,
        on_token,
        NULL
    );
    printf("\nGenerated tokens: %d\n", rc);
    oktin_engine_free(engine);
    return rc < 0 ? 1 : 0;
}
