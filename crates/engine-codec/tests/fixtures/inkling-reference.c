// llama.cpp b13852 vocabulary API adapter; the caller supplies zero-tensor GGUF.
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    ggml_backend_dev_t devices[] = { NULL };
    struct llama_model_params p = llama_model_default_params();
    p.vocab_only = true;
    p.n_gpu_layers = 0;
    p.devices = devices;
    struct llama_model *m = llama_model_load_from_file(argv[1], p);
    if (!m) return 3;
    const struct llama_vocab *v = llama_model_get_vocab(m);
    for (int i = 0; i < llama_vocab_n_tokens(v); ++i) {
        if (llama_vocab_is_eog(v, i)) {
            fprintf(stderr, "EOG %d %s\n", i, llama_vocab_get_text(v, i));
        }
    }
    for (int i = 2; i < argc; i++) {
        const char *s = argv[i] + 1;
        int len = (int)strlen(s), cap = len + 4;
        llama_token *out = malloc((size_t)cap * sizeof(*out));
        if (!out) return 4;
        int n = llama_tokenize(v, s, len, out, cap, false, argv[i][0] == '1');
        if (n < 0) return 5;
        printf("[");
        for (int j = 0; j < n; j++) printf("%s%d", j ? "," : "", out[j]);
        puts("]");
        free(out);
    }
    llama_model_free(m);
}
