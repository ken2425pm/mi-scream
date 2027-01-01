// c3_serve.cpp — the Cascade-3 engine process for the bench harness (C3-10): the same line protocol sfnx speaks
// (token ids on stdin/stdout, the server tokenizes): GEN <max_new> [key=value ...] <ids csv> -> T <id> per token,
// DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> 0 0 0, then prints "READY <max_ctx> stop" once
// the model is loaded. Banana: the model has no draft block (no MTP): --mtp / --draft-vocab / --spec / --lookup are
// accepted and ignored. No chat template, no stop strings (temperature=0 greedy; temperature>0 plain softmax sampling).
//
//   c3_serve --serve --native /media/ken/data/llm/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf [--max-context N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <cuda_runtime.h>
#include <vector>

#include "../src/c3_engine.hpp"
#include "../src/model.hpp"

namespace {

uint64_t rng_next(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

int pick_token(const std::vector<float>& lg, double temp, uint64_t seed, int top_k, int gen_so_far) {
    const int V = (int) lg.size();
    if (temp <= 0.0) {   // greedy: argmax, lowest index on ties
        int best = 0;
        for (int i = 1; i < V; ++i)
            if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        return best;
    }
    // softmax over the full vocab (host), optional top-k
    double mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::fmax(mx, (double) lg[(size_t) i]);
    std::vector<int> cand;
    if (top_k > 0 && top_k < V) {
        std::vector<int> idx((size_t) V);
        for (int i = 0; i < V; ++i) idx[(size_t) i] = i;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
        cand.assign(idx.begin(), idx.begin() + top_k);
    } else {
        cand.resize((size_t) V);
        for (int i = 0; i < V; ++i) cand[(size_t) i] = i;
    }
    double Z = 0.0;
    std::vector<double> p(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        const double e = std::exp(((double) lg[(size_t) cand[i]] - mx) / temp);
        p[i] = e;
        Z += e;
    }
    uint64_t st = seed ? seed ^ (uint64_t) gen_so_far * 0x9E3779B97F4A7C15ull : 0x5EED5EED00000000ull + (uint64_t) gen_so_far;
    double u = (double) (rng_next(st) >> 11) * (1.0 / 9007199254740992.0) * Z;
    double acc = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        acc += p[i];
        if (u <= acc) return cand[i];
    }
    return cand.back();
}

std::vector<int> parse_ids(const std::string& csv) {
    std::vector<int> ids;
    std::string cur;
    for (size_t i = 0; i <= csv.size(); ++i) {
        const char ch = i < csv.size() ? csv[i] : ',';
        if (ch == ',') {
            if (!cur.empty()) ids.push_back(std::atoi(cur.c_str()));
            cur.clear();
        } else if (ch >= '0' && ch <= '9') {
            cur.push_back(ch);
        }
    }
    return ids;
}

double now_ms() {
    return (double) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() / 1000.0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    int max_ctx = 32768;
    bool serve = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--serve") serve = true;
        else if (k == "--native" && i + 1 < argc) model = argv[++i];
        else if (k == "--max-context" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (k == "--mtp" || k == "--draft-vocab" || k == "--spec" || k == "--lookup" || k == "--conversation-cache-mib" ||
                 k == "--batch") { if (i + 1 < argc) ++i; }   // no draft block, single slot: accepted and ignored
        else { std::fprintf(stderr, "c3_serve: unknown argument %s\n", k.c_str()); return 2; }
    }
    if (!serve || model.empty()) {
        std::fprintf(stderr, "usage: c3_serve --serve --native MODEL.gguf [--max-context N]\n");
        return 2;
    }
    try {
        fnx::C3Engine eng;
        eng.load(model, max_ctx);
        const int eos = eng.eos(), V = eng.vocab();
        std::printf("READY %d stop\n", max_ctx);
        std::fflush(stdout);
        std::fprintf(stderr, "c3_serve: READY max_ctx %d eos %d vocab %d\n", max_ctx, eos, V);

        // pinned host staging for the GEN buffers (lets forward() upload x asynchronously directly from it)
        float* xh_pin = nullptr;
        {
            void* p_ = nullptr;
            if (cudaHostAlloc(&p_, (size_t) fnx::C3Engine::PROMPT_CHUNK * fnx::N * sizeof(float), cudaHostAllocPortable) == cudaSuccess)
                xh_pin = (float*) p_;
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream ss(line);
            std::string cmd;
            ss >> cmd;
            if (cmd == "GEN") {
                long max_new = 0;
                ss >> max_new;
                std::vector<std::string> fields;
                std::string f;
                while (ss >> f) fields.push_back(f);
                double temp = 0.0;
                uint64_t seed = 0;
                int top_k = 0;
                std::string csv;
                for (size_t i = 0; i < fields.size(); ++i) {
                    const size_t eq = fields[i].find('=');
                    const bool last = (i + 1 == fields.size());
                    if (last && eq == std::string::npos) { csv = fields[i]; break; }
                    if (eq != std::string::npos) {
                        const std::string key = fields[i].substr(0, eq), val = fields[i].substr(eq + 1);
                        if (key == "temperature") temp = std::atof(val.c_str());
                        else if (key == "seed") seed = std::strtoull(val.c_str(), nullptr, 10);
                        else if (key == "top_k") top_k = std::atoi(val.c_str());
                        // other keys (top_p, min_p, ...) ignored: plain softmax sampling
                    } else if (last) {
                        csv = fields[i];
                    }
                }
                std::vector<int> ids = parse_ids(csv);
                if (ids.empty() || (long) ids.size() > max_ctx) {
                    std::printf("ERR GEN: prompt %zu tokens vs max_ctx %d\n", ids.size(), max_ctx);
                    std::fflush(stdout);
                    continue;
                }
                const int n = (int) ids.size();
                // speculative decode (DFlash2): ON by default for greedy requests when the drafter is loaded
                // (FNX_C3_SPEC=0 disables; FNX_C3_DFLASH2=0/none/off skips the drafter). Taps/ingest in forward are
                // only enabled on requests that will actually draft (temp > 0 stays on the plain path with none).
                const char* spece_ = std::getenv("FNX_C3_SPEC");
                const bool spec_want = !(spece_ && spece_[0] == '0');
                const bool spec_on = spec_want && eng.d2_ready() && temp <= 0.0;
                eng.d2_ingest_on(spec_on);
                eng.reset();
                std::vector<float> xh_v;
                if (!xh_pin) xh_v.assign((size_t) fnx::C3Engine::PROMPT_CHUNK * fnx::N, 0.0f);
                float* xh_d = xh_pin ? xh_pin : xh_v.data();
                const double t0 = now_ms();
                int pos = 0, lastT = 0;
                int chunk = fnx::C3Engine::PROMPT_CHUNK;
                { const char* e_ = std::getenv("FNX_C3_CHUNK"); if (e_ && e_[0]) { const int v_ = std::atoi(e_); if (v_ >= 1 && v_ <= fnx::C3Engine::PROMPT_CHUNK) chunk = v_; } }
                for (; pos < n; pos += chunk) {
                    lastT = std::min(chunk, n - pos);
                    eng.embed(&ids[(size_t) pos], lastT, xh_d);
                    eng.forward(xh_d, pos, lastT);
                }
                const double prompt_ms = now_ms() - t0;
                std::vector<float> lg;
                eng.logits(xh_d + (size_t) (lastT - 1) * fnx::N, lg);
                const double td = now_ms();
                if (std::getenv("FNX_C3_LOGITS")) {
                    std::vector<std::pair<float,int>> tv;
                    for (int i = 0; i < (int) lg.size(); ++i) tv.push_back({lg[i], i});
                    std::partial_sort(tv.begin(), tv.begin() + 5, tv.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    std::fprintf(stderr, "top5:");
                    for (int k = 0; k < 5; ++k) std::fprintf(stderr, " %d=%.6f", tv[k].second, tv[k].first);
                    std::fprintf(stderr, "\n");
                }
                int generated = 0;
                std::string finish = "length";
                long sp_rounds = 0, sp_drafted = 0, sp_accepted = 0, sp_singles = 0;
                bool sp_fallback = false;
                if (spec_on) {
                    // DFlash2 drafter verify loop (greedy): state processed through pos-1 tokens; lg = logits at pos-1
                    // (predicts the token at pos). The anchor token at pos is picked from lg, drafted forward with the
                    // block's D2BLK-1=7 candidates at pos+1.., verified in one forward of [anchor, drafts...] at
                    // positions pos..pos+k; the matching prefix + the correction token are emitted.
                    auto argmax_row = [&](const float* p) { int b = 0; for (int i = 1; i < V; ++i) if (p[i] > p[(size_t) b]) b = i; return b; };
                    int pos = n;
                    std::vector<float> lgm;
                    bool done = false;
                    bool use_spec = true;
                    int draft_k = 7;
                    const bool sdbg = std::getenv("FNX_C3_SPECDBG") != nullptr;
                    if (const char* dk = std::getenv("FNX_C3_DRAFT_K"); dk && dk[0]) draft_k = std::atoi(dk);
                    if (draft_k < 1) draft_k = 1;
                    if (draft_k > 7) draft_k = 7;
                    while (!done && generated < (int) max_new) {
                        int tok = argmax_row(lg.data());
                        if (tok == eos) { finish = "stop"; break; }
                        std::vector<int> drafts;
                        const double t0 = now_ms();
                        if (use_spec) eng.d2_draft(tok, pos, draft_k, drafts);
                        const double tdraft = now_ms() - t0;
                        int m = 0;
                        if (use_spec && !drafts.empty()) {
                            const int k = (int) drafts.size();
                            ++sp_rounds;
                            sp_drafted += k;
                            const double t1 = now_ms();
                            std::vector<int> btoks;
                            btoks.reserve((size_t) k + 1);
                            btoks.push_back(tok);
                            for (int d : drafts) btoks.push_back(d);
                            eng.tok_snap_en(true);
                            eng.embed(btoks.data(), k + 1, xh_d);
                            eng.forward(xh_d, pos, k + 1);
                            eng.tok_snap_en(false);
                            eng.logits_multi(xh_d, k + 1, lgm);
                            const double t2 = now_ms();
                            for (int r = 0; r < k; ++r) {
                                const int c = argmax_row(&lgm[(size_t) r * (size_t) V]);
                                if (c == drafts[(size_t) r]) ++m; else break;
                            }
                            if (sdbg)
                                std::fprintf(stderr, "specdbg r=%ld pos=%d k=%d m=%d draft=%.2fms verify=%.2fms host=%.2fms\n",
                                             sp_rounds, pos, k, m, tdraft, t2 - t1, now_ms() - t2);
                            if (m < k) {
                                // mismatch at draft m: roll back the Mamba states to the per-token snapshot after
                                // anchor + m drafts (index m); lgm row m is the logits at that state
                                eng.snap_restore_token(m);
                            }
                            sp_accepted += m;
                            if (use_spec) {
                                const bool severe = sp_rounds >= 3 && sp_accepted == 0 && sp_drafted >= 21;
                                const bool marginal = sp_rounds >= 2 && sp_accepted > 0 && sp_accepted * 4 < sp_drafted;   // early positive but < 25 %
                                const bool low = sp_rounds >= 4 && sp_accepted * 10 < sp_drafted * 4;   // < 40 % acceptance
                                if (severe || marginal || low) {
                                    use_spec = false;   // plain greedy for the rest of this request
                                    sp_fallback = true;
                                }
                            }
                            lg.assign(lgm.begin() + (size_t) m * (size_t) V, lgm.begin() + (size_t) (m + 1) * (size_t) V);
                            std::printf("T %d\n", tok);
                            std::fflush(stdout);
                            ++generated;
                            for (int i = 0; i < m; ++i) {
                                const int dt = drafts[(size_t) i];
                                if (dt == eos) { finish = "stop"; done = true; break; }
                                if (generated >= (int) max_new) break;
                                std::printf("T %d\n", dt);
                                std::fflush(stdout);
                                ++generated;
                            }
                            pos += m + 1;
                            continue;
                        }
                        // plain greedy step (drafter returned nothing, or fallback after low acceptance)
                        if (use_spec) ++sp_singles;
                        std::printf("T %d\n", tok);
                        std::fflush(stdout);
                        ++generated;
                        if (generated >= (int) max_new) break;
                        eng.embed(&tok, 1, xh_d);
                        eng.forward(xh_d, pos, 1);
                        pos += 1;
                        eng.logits(xh_d, lg);
                    }
                } else {
                    int tok = pick_token(lg, temp, seed, top_k, 0);
                    for (;;) {
                        if (tok == eos) { finish = "stop"; break; }
                        std::printf("T %d\n", tok);
                        std::fflush(stdout);
                        ++generated;
                        if (generated >= (int) max_new) { finish = "length"; break; }
                        eng.embed(&tok, 1, xh_d);
                        eng.forward(xh_d, n + generated - 1, 1);
                        eng.logits(xh_d, lg);
                        tok = pick_token(lg, temp, seed, top_k, generated);
                    }
                }
                const double decode_ms = now_ms() - td;
                if (spec_on) {
                    const double pct = sp_drafted > 0 ? 100.0 * (double) sp_accepted / (double) sp_drafted : 0.0;
                    const double tpr = sp_rounds > 0 ? (double) (sp_rounds + sp_accepted + sp_rounds) / (double) sp_rounds : 0.0;
                    std::fprintf(stderr, "c3 spec: rounds %ld, drafted %ld, accepted %ld (%.1f %%), singles %ld, %.2f tokens per round%s\n",
                                 sp_rounds, sp_drafted, sp_accepted, pct, sp_singles, tpr, sp_fallback ? ", fallback" : "");
                }
                std::printf("DONE %d %d %.1f %.1f %s 0 0 0\n", generated, n, prompt_ms, decode_ms, finish.c_str());
                std::fflush(stdout);
                std::fprintf(stderr, "c3_serve: prompt %d tokens %.1f ms, %d generated %.1f ms (%.2f tok/s), finish %s\n",
                             n, prompt_ms, generated, decode_ms, decode_ms > 0 ? generated * 1000.0 / decode_ms : 0.0,
                             finish.c_str());
            } else if (cmd == "STOP" || cmd == "BSTOP" || cmd == "BYIELD") {
                // single-request mode: nothing to cancel
            } else {
                std::printf("ERR unknown command %s\n", cmd.c_str());
                std::fflush(stdout);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "c3_serve: %s\n", e.what());
        std::printf("ERR %s\n", e.what());
        std::fflush(stdout);
        return 1;
    }
    return 0;
}
