// c3_engine.hpp — the assembled Cascade-3 engine (FNX_C3, C3-10): the device loader and the 52-block forward, host API.
// One C3Engine owns the two cards' weights, states (Mamba-2 S/conv history, int8 K/V pools) and workspaces.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fnx {

class C3Engine {
public:
    static constexpr int PROMPT_CHUNK = 64;   // tokens per prompt window (C3-9: chunked prefill; decode windows are 1)

    C3Engine();
    ~C3Engine();
    C3Engine(const C3Engine&) = delete;
    C3Engine& operator=(const C3Engine&) = delete;

    // validate + plan + upload to devices 0 and 1; max_ctx = KV/attention positions the pools hold
    void load(const std::string& gguf, int max_ctx);
    int vocab() const;
    int eos() const;
    float eps() const;
    // zero the Mamba-2 states and conv histories (a new conversation, position 0)
    void reset();
    // host rows: token ids -> [T][N] embeddings (token_embd Q5_0 rows dequantized on the host)
    void embed(const int* ids, int T, float* xh) const;
    // T tokens at absolute positions pos0..pos0+T-1 (T <= 16); xh [T][N] in place (residual carried on the host)
    void forward(float* xh, int pos0, int T);
    // vocab logits for one host row [N]
    void logits(const float* xrow, std::vector<float>& out);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace fnx
