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
    static constexpr int PROMPT_CHUNK = 256;  // tokens per prompt window (C3-9: chunked prefill; decode windows are 1; 64->256 t_6abfc5e4: MoE buckets amortize the dequant)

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
    // DFlash2 drafter (t_04818eee; loaded when FNX_C3_DFLASH2 names the drafter gguf):
    bool d2_ready() const;
    void d2_ingest_on(bool on);   // enable/disable tap capture + drafter chunk ingest (prompt path) per request
    // greedy candidate walk for the anchor token at position pos (anchor = the next token to process at pos)
    void d2_draft(int anchor, int pos, int max_drafts, std::vector<int>& drafts);
    // vocab logits for T host rows (out [T][vocab])
    void logits_multi(const float* xrows, int T, std::vector<float>& out);
    // snapshot / restore the Mamba-2 states (verify rollback)
    void states_save();
    void states_restore();
    // per-token Mamba snapshots for the verify rollback (8 tokens): enable around a verify forward, restore index idx
    void tok_snap_en(bool on);
    void snap_restore_token(int idx);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace fnx
