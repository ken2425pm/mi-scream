// detok.cpp - turn the engine's generated token IDs back into text.
// The MI-Scream serve protocol emits only IDs, so scoring and diagnosis need this.
//   detok <model.gguf> <id> [<id> ...]      or      detok <model.gguf> -   (ids from stdin)
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf <id...> | -\n", argv[0]); return 2; }
    std::vector<llama_token> ids;
    if (std::strcmp(argv[2], "-") == 0) {
        long v; while (scanf("%ld", &v) == 1) ids.push_back((llama_token) v);
    } else {
        for (int i = 2; i < argc; ++i) ids.push_back((llama_token) atol(argv[i]));
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;                      // we only need the vocabulary
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "failed to load vocab from %s\n", argv[1]); return 1; }

    const llama_vocab *vocab = llama_model_get_vocab(m);
    std::string out;
    char buf[256];
    for (llama_token t : ids) {
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, /*special=*/false);
        if (n < 0) { out += "<?>"; continue; }
        out.append(buf, n);
    }
    fputs(out.c_str(), stdout);
    fputc('\n', stdout);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
