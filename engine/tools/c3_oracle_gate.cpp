// c3_oracle_gate.cpp — the C3-11 oracle gate: the engine's raw logits at every position of a prompt, for the KL
// comparison against llama.cpp's reference (ref/logits_short_top64.jsonl). Writes float32 [n_tokens][vocab] to out.bin.
//
//   c3_oracle_gate MODEL.gguf <ids csv> out.bin
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/c3_engine.hpp"
#include "../src/model.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf ids_csv out.bin\n", argv[0]);
        return 2;
    }
    std::vector<int> ids;
    {
        const char* p = argv[2];
        while (*p) {
            char* e = nullptr;
            long v = std::strtol(p, &e, 10);
            if (e == p) break;
            ids.push_back((int) v);
            p = (*e == ',') ? e + 1 : e;
        }
    }
    if (ids.empty()) { std::fprintf(stderr, "c3_oracle_gate: no ids\n"); return 2; }
    try {
        fnx::C3Engine eng;
        eng.load(argv[1], (int) ids.size() + 64);
        eng.reset();
        std::vector<float> xh((size_t) fnx::MAXT * fnx::N);
        std::vector<float> lg;
        std::FILE* f = std::fopen(argv[3], "wb");
        if (!f) { std::fprintf(stderr, "c3_oracle_gate: cannot write %s\n", argv[3]); return 2; }
        const int n = (int) ids.size();
        for (int pos = 0; pos < n; pos += fnx::MAXT) {
            const int T = std::min(fnx::MAXT, n - pos);
            eng.embed(&ids[(size_t) pos], T, xh.data());
            eng.forward(xh.data(), pos, T);
            for (int t = 0; t < T; ++t) {
                eng.logits(xh.data() + (size_t) t * fnx::N, lg);
                if (std::fwrite(lg.data(), 4, lg.size(), f) != lg.size()) { std::fprintf(stderr, "write failed\n"); return 2; }
            }
        }
        std::fclose(f);
        std::fprintf(stderr, "c3_oracle_gate: wrote %d x %zu logits to %s\n", n, lg.size(), argv[3]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "c3_oracle_gate: %s\n", e.what());
        return 1;
    }
    return 0;
}
