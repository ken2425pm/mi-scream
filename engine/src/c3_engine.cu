// c3_engine.cu — the assembled Cascade-3 engine (FNX_C3, C3-10): device loader (per-card slices of the GGUF, the
// Q5_0 -> Q5_1 repack, the Mamba-2 states and the int8 KV pools) and the 52-block forward built from the C3-5..8
// kernel families (Mamba-2, attention, MoE, dense mixed-quant GEMVs) + the RMSNorm.
//
// Two cards, one process: device 0 and device 1. Per block l of the 52 (kind from C3_KIND: S Mamba-2, A attention,
// E MoE): x -> rmsnorm(attn_norm) -> card 0 and card 1 sublayer partials -> host y = x + p0 + p1. Decode window T <= 16.
// KV-head-per-card attention (C3-6): each card holds the whole cache of its own KV head. All weights resident.
#include <filesystem>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "c3_engine.hpp"

#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "c3_attn.cuh"
#include "c3_common.cuh"
#include "c3_dense.cuh"
#include "c3_load.hpp"
#include "c3_mamba.cuh"
#include "c3_moe.cuh"
#include "c3_prompt.cuh"
#include "c3_moe_grouped.cuh"
#include "c3_dflash2.cuh"
#include "gguf.hpp"

namespace fnx {

namespace {
// t_0? t_5ba5cab2 r4a: parallel host add of the two cards' partials. The prompt path's host-add stage measured
// 31 ms a 256-token chunk as one scalar loop (memory-bound single core); persistent pool of 7 workers + caller.
struct C3AddPool {
    int nth = 0;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    unsigned long gen = 0;
    int done = 0;
    bool stop = false;
    float* x = nullptr;
    const float* a = nullptr;
    const float* b = nullptr;
    size_t n = 0;
    static void range(float* x_, const float* a_, const float* b_, size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) x_[i] += a_[i] + b_[i];
    }
    C3AddPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        nth = hw > 8 ? 7 : (hw > 1 ? (int) hw - 1 : 0);
        for (int i = 0; i < nth; ++i) th.emplace_back([this, i] { work(i); });
    }
    ~C3AddPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv.notify_all();
        for (auto& t : th) if (t.joinable()) t.join();
    }
    void work(int id) {
        unsigned long seen = 0;
        for (;;) {
            float* x_; const float *a_, *b_; size_t n_;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                x_ = x; a_ = a; b_ = b; n_ = n;
            }
            const size_t i0 = n_ * (size_t) id / (size_t) (nth + 1);
            const size_t i1 = n_ * (size_t) (id + 1) / (size_t) (nth + 1);
            range(x_, a_, b_, i0, i1);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (++done == nth) cv_done.notify_one();
            }
        }
    }
    void run(float* x_, const float* a_, const float* b_, size_t n_) {
        {
            std::lock_guard<std::mutex> lk(mu);
            x = x_; a = a_; b = b_; n = n_; done = 0;
            ++gen;
        }
        cv.notify_all();
        range(x_, a_, b_, n_ * (size_t) nth / (size_t) (nth + 1), n_);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return done == nth; });
    }
};
inline void c3_host_add(float* x, const float* a, const float* b, size_t n) {
    if (n < 32768) {
        for (size_t i = 0; i < n; ++i) x[i] += a[i] + b[i];
        return;
    }
    static C3AddPool pool;
    pool.run(x, a, b, n);
}
}  // namespace
namespace {

constexpr int NCD = 2;               // the 2-card plan (the split tables are for two cards)
constexpr int NCH = NVH / NCD;       // 32 Mamba-2 heads a card
static_assert(NCARD == 2 && NCD == 2, "the C3 engine is the two-card plan");

std::string dev_err(const char* what, cudaError_t e) {
    return std::string("c3 engine: ") + what + ": " + cudaGetErrorString(e);
}

uint8_t* dev_alloc(int dev, size_t bytes) {
    if (cudaSetDevice(dev) != cudaSuccess) throw std::runtime_error("c3 engine: cudaSetDevice");
    void* d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) throw std::runtime_error(dev_err("cudaMalloc", cudaGetLastError()));
    return (uint8_t*) d;
}
uint8_t* dev_copy(int dev, const void* src, size_t bytes) {
    if (cudaSetDevice(dev) != cudaSuccess) throw std::runtime_error("c3 engine: cudaSetDevice");
    void* d = nullptr;
    cudaError_t e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) throw std::runtime_error(dev_err("cudaMalloc", e));
    e = cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) throw std::runtime_error(dev_err("cudaMemcpy weights", e));
    return (uint8_t*) d;
}

// bytes of `nin` input columns of one row of a ggml tensor of type ty
size_t slice_bytes(uint32_t ty, int nin) {
    if (ty == T_Q4_K) return (size_t) (nin / 256) * 144;
    if (ty == T_Q5_K) return (size_t) (nin / 256) * 176;
    if (ty == T_Q5_1) return (size_t) (nin / 32) * 24;
    if (ty == T_Q8_0) return (size_t) (nin / 32) * 34;
    throw std::runtime_error("c3 engine: slice_bytes: type " + std::to_string(ty));
}

// Q5_0 -> Q5_1 over nblocks consecutive blocks
std::vector<uint8_t> repack_q5(const uint8_t* src, size_t nblocks) {
    std::vector<uint8_t> d(nblocks * 24);
    for (size_t i = 0; i < nblocks; ++i) c3_q5_0_block_to_q5_1(src + i * 22, d.data() + i * 24);
    return d;
}
// a column slice of `nrows` rows (each full row full_row bytes; take len bytes at off) compacted
std::vector<uint8_t> cols_copy(const uint8_t* src, int nrows, size_t full_row, size_t off, size_t len) {
    std::vector<uint8_t> d((size_t) nrows * len);
    for (int r = 0; r < nrows; ++r) std::memcpy(d.data() + (size_t) r * len, src + (size_t) r * full_row + off, len);
    return d;
}

}  // namespace

struct C3Engine::Impl {
    int max_ctx = 32768;
    float eps = 1e-5f;
    bool use_prompt = true;   // C3-9 prompt GEMMs for chunks T > 1 (FNX_C3_PROMPT=0 forces the decode path)
    int p8_min = 16;          // smallest T using the adaptive pipelined p-tile grouped MoE kernel (FNX_C3_P8_MIN; 99999 = p4)
    bool use_grouped = true;  // C3-9 warp-per-row grouped MoE expert prompt GEMM (x1.20..x1.74 at T>=32; FNX_C3_GROUPED=0 turns it off)
    int pp_min = 2;           // smallest T that takes the prompt dense GEMM path (FNX_C3_PP_MIN; 9 -> verify batches use decode gemv)
    int ppm_min = 2;          // smallest T that takes the prompt MoE path (prompt chunks unchanged; verify batches bypass the prompt path via tok_snap)
    bool pp_dense = true;     // stage 3 debug: prompt dense GEMMs (FNX_C3_PP_DENSE=0 -> decode gemv for dense)
    bool pp_moe = true;       // stage 3 debug: prompt MoE path (FNX_C3_PP_MOE=0 -> decode c3_moe for the MoE blocks)
    bool dev_resid = true;    // stage 4: T=1 decode keeps x on the device and sums the cards via pinned staging + events
    // DFlash2 drafter (t_04818eee): loaded when FNX_C3_DFLASH2=<drafter gguf>; taps at blocks d2_taps[]
    bool d2_on = false;
    bool d2_ingest = true;   // taps/ingest active in forward (set per request by the serve client)
    c3d::D2Card d2[NCD];
    c3d::D2Conf d2conf;
    int d2_taps[c3d::D2TAPS] = {21, 28, 35, 44, 50};
    int d2_tap_of[NL];
    int d2_mask = 18;
    std::unique_ptr<Gguf> d2g;    // the drafter gguf stays mapped (selector tables)
    const Tensor *d2_selp = nullptr, *d2_seln = nullptr;
    float *d2_htv = nullptr, *d2_hgate = nullptr, *d2_hemb = nullptr;
    int *d2_hti = nullptr, *d2_hctl = nullptr;
    double d2_minp = 0.05;
    float* d2_snap[NCD] = {nullptr, nullptr};
    size_t d2_snap_bytes = 0;
    // per-token Mamba state snapshots (stage 5 rollback without a re-forward): 8 tokens x SSM layers
    bool tok_snap = false;
    int ssm_ord[NL];
    float* d2_ssnap[NCD] = {nullptr, nullptr};
    float* d2_csnap[NCD] = {nullptr, nullptr};
    cudaEvent_t evB[NCD] = {nullptr, nullptr};     // per-card: partial D2H done
    cudaEvent_t evRead[NCD] = {nullptr, nullptr};  // per-card: other card's partial read (H2D) done
    int eos = 11;
    int vocab_size = 131072;
    std::unique_ptr<Gguf> g;                 // keeps the mapping alive (token_embd stays host-side)
    const uint8_t* tok_embd = nullptr;

    struct L {
        const float* norm = nullptr;
        // S: Mamba-2
        const float *convw = nullptr, *convb = nullptr, *ssmA = nullptr, *ssmD = nullptr, *ssmDtb = nullptr, *ssmNorm = nullptr;
        const uint8_t* ssmIn = nullptr;       // [5152][84*24] Q5_1
        const uint8_t *ssmOut = nullptr;      // compact [N][ssmOutRow]
        uint32_t ssmOutType = 0;
        size_t ssmOutRow = 0;
        // A: attention
        const uint8_t *attnQ = nullptr, *attnK = nullptr, *attnV = nullptr, *attnOut = nullptr;
        uint32_t attnQType = 0;
        size_t attnQRow = 0, attnOutRow = 0;
        // E: MoE
        const float *gateInp = nullptr, *expBias = nullptr;
        const uint8_t *upExps = nullptr, *downExps = nullptr, *shUp = nullptr, *shDown = nullptr;
        uint32_t downType = 0;
        size_t downRow = 0, downExpStride = 0;
        // state
        float* S = nullptr;      // [32][64][128]
        float* CS = nullptr;     // [3072][3]
        int8_t *K = nullptr, *V = nullptr;
        uint16_t *KS = nullptr, *VS = nullptr;
    };
    struct Card {
        int dev = 0;
        cudaStream_t st = nullptr;   // this card's stream (both cards run their block concurrently)
        cudaStream_t st2 = nullptr;  // second stream: the shared expert beside the routed path (t_71b32e2b)
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        L l[NL];
        // workspaces (MAXT rows)
        float *x = nullptr, *xn = nullptr, *y = nullptr, *yo = nullptr;
        float* d2t = nullptr;   // drafter tap rows [D2TAPS][PROMPT_CHUNK][N] of the current chunk
        float *U = nullptr, *xbc = nullptr, *ypre = nullptr, *mo = nullptr;
        float *q = nullptr, *kf = nullptr, *vf = nullptr, *ao = nullptr;
        float *rlog = nullptr, *rprob = nullptr, *rwt = nullptr;
        int* rsel = nullptr;
        float *upout = nullptr, *dnout = nullptr, *shuout = nullptr, *shout = nullptr;
        float* attn_work = nullptr;   // C3-9/t_eae20767: split-K attention partials [C3_AT_SPLIT][T][16][130]
        float* vout = nullptr;        // [1][65536]
        const uint8_t* outW = nullptr;   // [65536][N/32*34] Q8_0
        const float* outNorm = nullptr;  // [N] f32
        C3MoeG g;                     // grouped prompt MoE workspaces (C3-9)
    };
    Card card[NCD];
    std::vector<float> hb[NCD];   // partial downloads [MAXT][N] (unused in the async path)
    float* hx = nullptr;          // pinned host staging: x upload [PROMPT_CHUNK][N]
    float* hy[NCD] = {nullptr, nullptr};   // pinned host staging: partial downloads [PROMPT_CHUNK][N]
    bool prof = false;            // FNX_C3_PROF=1: per-block-kind ms on stderr
    double prof_ms[4] = {0, 0, 0, 0};   // S, A, E, host ring add
    long prof_n[4] = {0, 0, 0, 0};
    int prof_T = 0, prof_pos0 = 0;
};

C3Engine::C3Engine() : p_(new Impl) {}
C3Engine::~C3Engine() = default;

int C3Engine::vocab() const { return p_->vocab_size; }
int C3Engine::eos() const { return p_->eos; }
float C3Engine::eps() const { return p_->eps; }

void C3Engine::load(const std::string& path, int max_ctx) {
    Impl& im = *p_;
    im.max_ctx = max_ctx;
    im.g.reset(new Gguf(path));
    Gguf& g = *im.g;
    c3_validate(g);
    C3Plan plan = c3_plan(g);
    c3_print_plan(plan, stderr);
    im.eps = (float) g.f(std::string("nemotron_h_moe.") + "attention.layer_norm_rms_epsilon");
    { const char* e_ = std::getenv("FNX_C3_PROMPT"); im.use_prompt = !(e_ && e_[0] == '0' && e_[1] == 0); }
    { const char* e_ = std::getenv("FNX_C3_GROUPED"); im.use_grouped = !(e_ && e_[0] == '0' && e_[1] == 0); }
    { const char* e_ = std::getenv("FNX_C3_P8_MIN"); if (e_ && e_[0]) im.p8_min = std::atoi(e_); }   // warp-body grouped MoE is the default for prompt chunks (x1.40 @T=64); FNX_C3_GROUPED=0 disables
    { const char* e_ = std::getenv("FNX_C3_PROF"); im.prof = (e_ && e_[0] == '1'); }
    { const char* e_ = std::getenv("FNX_C3_DEVRES"); if (e_ && e_[0] == '0') im.dev_resid = false; }
    { const char* e_ = std::getenv("FNX_C3_PP_DENSE"); if (e_ && e_[0] == '0') im.pp_dense = false; }
    { const char* e_ = std::getenv("FNX_C3_PP_MIN"); if (e_ && e_[0]) im.pp_min = std::atoi(e_); }
    { const char* e_ = std::getenv("FNX_C3_PPM_MIN"); if (e_ && e_[0]) im.ppm_min = std::atoi(e_); }
    { const char* e_ = std::getenv("FNX_C3_D2_MINP"); if (e_ && e_[0]) im.d2_minp = std::atof(e_); }
    { const char* e_ = std::getenv("FNX_C3_PP_MOE"); if (e_ && e_[0] == '0') im.pp_moe = false; }
    im.eos = g.has("tokenizer.ggml.eos_token_id") ? (int) g.i("tokenizer.ggml.eos_token_id") : 11;
    im.tok_embd = g.t("token_embd.weight").data;
    im.vocab_size = (int) g.t("token_embd.weight").ne[1];

    auto now = [] { return std::chrono::steady_clock::now(); };
    const auto t0 = now();
    {
        const size_t nb = (size_t) C3Engine::PROMPT_CHUNK * N * 4;
        cudaError_t e = cudaHostAlloc((void**) &im.hx, nb, cudaHostAllocPortable);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("pinned hx", e));
        for (int c = 0; c < NCD; ++c) {
            e = cudaHostAlloc((void**) &im.hy[c], nb, cudaHostAllocPortable);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("pinned hy", e));
        }
    }
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        cd.dev = c;
        {
            cudaError_t e = cudaSetDevice(cd.dev);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("setdevice", e));
            e = cudaStreamCreate(&cd.st);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("stream create", e));
            e = cudaStreamCreateWithFlags(&cd.st2, cudaStreamNonBlocking);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("stream2 create", e));
            e = cudaEventCreateWithFlags(&cd.ev0, cudaEventDisableTiming);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("event create", e));
            e = cudaEventCreateWithFlags(&cd.ev1, cudaEventDisableTiming);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("event create", e));
            e = cudaEventCreateWithFlags(&im.evB[c], cudaEventDisableTiming);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("event evB create", e));
            e = cudaEventCreateWithFlags(&im.evRead[c], cudaEventDisableTiming);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("event evRead create", e));
        }
        im.hb[c].assign((size_t) C3Engine::PROMPT_CHUNK * N, 0.0f);   // [T][N] partial downloads (chunk-sized)
        auto up = [&](const void* src, size_t bytes) -> const uint8_t* { return dev_copy(cd.dev, src, bytes); };
        auto f32s = [&](const float* src, int off, int count) -> const float* {
            std::vector<float> h((size_t) count);
            std::memcpy(h.data(), src + off, (size_t) count * 4);
            return (const float*) up(h.data(), h.size() * 4);
        };
        cd.outNorm = f32s((const float*) g.t("output_norm.weight").data, 0, N);

        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            Impl::L& L = cd.l[l];
            const Tensor& tn = g.t(b + "attn_norm.weight");
            L.norm = (const float*) up(tn.data, tn.nbytes);

            if (c3_is_ssm(l)) {
                // ssm_in Q5_0 [N, 10304]: card rows z [c*2048,+2048), x [4096+c*2048,+2048), B [8192+c*512,+512),
                // C [9216+c*512,+512), dt [10240+c*32,+32) -> Q5_1 compact [5152][84*24]
                const Tensor& si = g.t(b + "ssm_in.weight");
                const size_t rowb = si.row_bytes();     // 84 * 22
                const int nb = N / 32;
                struct Run { int a, n; };
                const Run runs[5] = {{c * 2048, 2048}, {4096 + c * 2048, 2048}, {8192 + c * 512, 512},
                                     {9216 + c * 512, 512}, {10240 + c * 32, 32}};
                std::vector<uint8_t> st;
                st.reserve((size_t) (N / NCD + 2 * (SSM_GROUPS / NCD) * SSM_STATE + NCH) * nb * 24);
                for (const Run& r : runs) {
                    std::vector<uint8_t> rr = repack_q5(si.data + (size_t) r.a * rowb, (size_t) r.n * nb);
                    st.insert(st.end(), rr.begin(), rr.end());
                }
                L.ssmIn = up(st.data(), st.size());

                // conv1d [4, 6144] f32 (channel-major 4 taps), bias [6144]; card channels: x, B, C
                const Tensor& cw = g.t(b + "ssm_conv1d.weight");
                const Tensor& cb = g.t(b + "ssm_conv1d.bias");
                const float* cwf = (const float*) cw.data;
                const float* cbf = (const float*) cb.data;
                std::vector<float> wst((size_t) C3_MB_CONVCH * 4), bst((size_t) C3_MB_CONVCH);
                int o = 0;
                auto take = [&](int ch0, int n) {
                    for (int k = 0; k < n; ++k, ++o) {
                        std::memcpy(&wst[(size_t) o * 4], cwf + (size_t) (ch0 + k) * 4, 16);
                        bst[(size_t) o] = cbf[ch0 + k];
                    }
                };
                take(c * 2048, 2048);
                take(4096 + c * 512, 512);
                take(5120 + c * 512, 512);
                L.convw = (const float*) up(wst.data(), wst.size() * 4);
                L.convb = (const float*) up(bst.data(), bst.size() * 4);
                L.ssmA = f32s((const float*) g.t(b + "ssm_a").data, c * NCH, NCH);
                L.ssmD = f32s((const float*) g.t(b + "ssm_d").data, c * NCH, NCH);
                L.ssmDtb = f32s((const float*) g.t(b + "ssm_dt.bias").data, c * NCH, NCH);
                // ssm_norm [512, 8]: this card's 4 groups (groups c*4..+4)
                const Tensor& sn = g.t(b + "ssm_norm.weight");
                L.ssmNorm = f32s((const float*) sn.data, c * (C3_MB_GROUPS * 512), C3_MB_GROUPS * 512);
                // ssm_out [4096, N] (Q4_K or Q8_0): this card's 2048 input columns, compacted
                const Tensor& so = g.t(b + "ssm_out.weight");
                const size_t sl = slice_bytes(so.type, 2048);
                std::vector<uint8_t> sc = cols_copy(so.data, N, so.row_bytes(), (size_t) c * sl, sl);
                L.ssmOut = up(sc.data(), sc.size());
                L.ssmOutType = so.type;
                L.ssmOutRow = sl;
                L.S = (float*) dev_alloc(cd.dev, (size_t) NCH * HS * SSM_STATE * 4);
                L.CS = (float*) dev_alloc(cd.dev, (size_t) C3_MB_CONVCH * 3 * 4);
            } else if (c3_is_attn(l)) {
                // attn_q [N, 4096] Q5_0 or Q8_0: this card's 2048 rows (16 Q heads * 128)
                const Tensor& aq = g.t(b + "attn_q.weight");
                if (aq.type == T_Q5_0) {
                    std::vector<uint8_t> st = repack_q5(aq.data + (size_t) (c * 2048) * aq.row_bytes(), (size_t) 2048 * (N / 32));
                    L.attnQ = up(st.data(), st.size());
                    L.attnQType = T_Q5_1;
                    L.attnQRow = (size_t) (N / 32) * 24;
                } else {
                    const size_t bytes = (size_t) 2048 * aq.row_bytes();
                    L.attnQ = up(aq.data + (size_t) (c * 2048) * aq.row_bytes(), bytes);
                    L.attnQType = T_Q8_0;
                    L.attnQRow = aq.row_bytes();
                }
                // attn_k / attn_v [N, 256] Q8_0: this card's KV head (128 rows)
                const Tensor& ak = g.t(b + "attn_k.weight");
                const Tensor& av = g.t(b + "attn_v.weight");
                L.attnK = up(ak.data + (size_t) (c * 128) * ak.row_bytes(), (size_t) 128 * ak.row_bytes());
                L.attnV = up(av.data + (size_t) (c * 128) * av.row_bytes(), (size_t) 128 * av.row_bytes());
                // attn_output [4096, N] Q5_K: this card's 2048 input columns, compacted
                const Tensor& ao = g.t(b + "attn_output.weight");
                const size_t sl = slice_bytes(T_Q5_K, 2048);
                std::vector<uint8_t> sc = cols_copy(ao.data, N, ao.row_bytes(), (size_t) c * sl, sl);
                L.attnOut = up(sc.data(), sc.size());
                L.attnOutRow = sl;
                // the card's KV pool: [max_ctx][128] int8 + [max_ctx][4] f16 scales, K and V
                L.K = (int8_t*) dev_alloc(cd.dev, (size_t) im.max_ctx * 128);
                L.V = (int8_t*) dev_alloc(cd.dev, (size_t) im.max_ctx * 128);
                L.KS = (uint16_t*) dev_alloc(cd.dev, (size_t) im.max_ctx * 4 * 2);
                L.VS = (uint16_t*) dev_alloc(cd.dev, (size_t) im.max_ctx * 4 * 2);
            } else {
                // router (F32 [N, 128]: row per expert) and bias, replicated
                const Tensor& gi = g.t(b + "ffn_gate_inp.weight");
                L.gateInp = (const float*) up(gi.data, gi.nbytes);
                const Tensor& eb = g.t(b + "exp_probs_b.bias");
                L.expBias = (const float*) up(eb.data, eb.nbytes);
                // ffn_up_exps Q5_0 [N, FF, NEXP]: per expert this card's 928 rows, Q5_1 compact
                const Tensor& ue = g.t(b + "ffn_up_exps.weight");
                const size_t urow = ue.row_bytes();   // 84 * 22
                const int nb = N / 32;
                const int ffh = C3_MO_FF;             // 928
                // repacked Q5_1 in the SoA expert-row layout (t_71b32e2b stage 3: chunk-of-32 blocks, aligned pieces)
                std::vector<uint8_t> ust((size_t) NEXP * ffh * C3_MO_UP_ROW_SOA);
                for (int e = 0; e < NEXP; ++e) {
                    const uint8_t* base = ue.data + (size_t) e * FF * urow + (size_t) (c * ffh) * urow;
                    for (int r = 0; r < ffh; ++r) {
                        uint8_t* orow = ust.data() + ((size_t) e * ffh + r) * C3_MO_UP_ROW_SOA;
                        for (int k = 0; k < nb; ++k) {
                            uint8_t blk[24];
                            c3_q5_0_block_to_q5_1(base + (size_t) r * urow + (size_t) k * 22, blk);
                            c3_soa_q5_put(orow, nb, k, blk);
                        }
                    }
                }
                L.upExps = up(ust.data(), ust.size());
                // ffn_down_exps [FF, N, NEXP] Q5_0 or Q8_0: per expert this card's 928 input columns,
                // compacted (Q5_1 repack for Q5_0)
                const Tensor& de = g.t(b + "ffn_down_exps.weight");
                const size_t drow = de.row_bytes();   // 58 blocks
                if (de.type == T_Q5_0) {
                    const int sblk = C3_MO_FF / 32;   // 29
                    const size_t offb = (size_t) c * sblk * 22;
                    std::vector<uint8_t> dst((size_t) NEXP * N * C3_MO_DN_ROW_Q5_SOA);
                    for (int e = 0; e < NEXP; ++e) {
                        const uint8_t* ebk = de.data + (size_t) e * N * drow + offb;
                        for (int r = 0; r < N; ++r) {
                            const uint8_t* rb = ebk + (size_t) r * drow;
                            uint8_t* orow = dst.data() + ((size_t) e * N + r) * C3_MO_DN_ROW_Q5_SOA;
                            for (int k = 0; k < sblk; ++k) {
                                uint8_t blk[24];
                                c3_q5_0_block_to_q5_1(rb + (size_t) k * 22, blk);
                                c3_soa_q5_put(orow, sblk, k, blk);
                            }
                        }
                    }
                    L.downExps = up(dst.data(), dst.size());
                    L.downType = T_Q5_1;
                    L.downRow = (size_t) C3_MO_DN_ROW_Q5_SOA;
                } else {
                    const size_t sl = slice_bytes(T_Q8_0, C3_MO_FF);   // 29 * 34 = 986
                    const int sblk = C3_MO_FF / 32;
                    std::vector<uint8_t> dst((size_t) NEXP * N * C3_MO_DN_ROW_Q8_SOA);
                    for (int e = 0; e < NEXP; ++e) {
                        const uint8_t* ebk = de.data + (size_t) e * N * drow + (size_t) c * sl;
                        for (int r = 0; r < N; ++r) {
                            const uint8_t* rb = ebk + (size_t) r * drow;
                            uint8_t* orow = dst.data() + ((size_t) e * N + r) * C3_MO_DN_ROW_Q8_SOA;
                            for (int k = 0; k < sblk; ++k) c3_soa_q8_put(orow, sblk, k, rb + (size_t) k * 34);
                        }
                    }
                    L.downExps = up(dst.data(), dst.size());
                    L.downType = T_Q8_0;
                    L.downRow = (size_t) C3_MO_DN_ROW_Q8_SOA;
                }
                L.downExpStride = (size_t) N * L.downRow;
                // shared expert Q8_0: up rows [c*1856, +1856); down input columns [c*1856, +1856) compacted
                const Tensor& su = g.t(b + "ffn_up_shexp.weight");
                {
                    const int nb_sh = N / 32;
                    const size_t srow = su.row_bytes();
                    std::vector<uint8_t> ss((size_t) C3_MO_SH * C3_MO_SHUP_ROW_SOA);
                    for (int r = 0; r < C3_MO_SH; ++r) {
                        const uint8_t* src = su.data + (size_t) (c * C3_MO_SH + r) * srow;
                        uint8_t* orow = ss.data() + (size_t) r * C3_MO_SHUP_ROW_SOA;
                        for (int k = 0; k < nb_sh; ++k) c3_soa_q8_put(orow, nb_sh, k, src + (size_t) k * 34);
                    }
                    L.shUp = up(ss.data(), ss.size());
                }
                const Tensor& sd = g.t(b + "ffn_down_shexp.weight");
                const size_t sl = slice_bytes(T_Q8_0, C3_MO_SH);   // 58 * 34 = 1972
                {
                    const int nbs = C3_MO_SH / 32;
                    const size_t drow2 = sd.row_bytes();
                    std::vector<uint8_t> sc((size_t) N * C3_MO_SHDN_ROW_SOA);
                    for (int r = 0; r < N; ++r) {
                        const uint8_t* src = sd.data + (size_t) r * drow2 + (size_t) c * sl;
                        uint8_t* orow = sc.data() + (size_t) r * C3_MO_SHDN_ROW_SOA;
                        for (int k = 0; k < nbs; ++k) c3_soa_q8_put(orow, nbs, k, src + (size_t) k * 34);
                    }
                    L.shDown = up(sc.data(), sc.size());
                }
            }
        }
        // output head [N, 131072] Q8_0: this card's vocabulary rows [c*65536, +65536)
        const Tensor& ow = g.t("output.weight");
        const int vstep = (im.vocab_size + NCD - 1) / NCD;   // 65536
        const int v0 = c * vstep, vn = std::min(im.vocab_size, (c + 1) * vstep) - v0;
        cd.outW = up(ow.data + (size_t) v0 * ow.row_bytes(), (size_t) vn * ow.row_bytes());

        // workspaces (prompt chunk = PROMPT_CHUNK rows; decode windows are 1 row)
        const size_t t = C3Engine::PROMPT_CHUNK;
        cd.x = (float*) dev_alloc(cd.dev, t * N * 4);
        cd.xn = (float*) dev_alloc(cd.dev, t * N * 4);
        cd.y = (float*) dev_alloc(cd.dev, t * N * 4);
        cd.yo = (float*) dev_alloc(cd.dev, t * N * 4);   // the other card's partial (stage 4 device sum)
        cd.U = (float*) dev_alloc(cd.dev, t * C3_MB_DPROJ * 4);
        cd.xbc = (float*) dev_alloc(cd.dev, t * C3_MB_CONVCH * 4);
        cd.ypre = (float*) dev_alloc(cd.dev, t * C3_MB_X * 4);
        cd.mo = (float*) dev_alloc(cd.dev, t * C3_MB_X * 4);
        cd.q = (float*) dev_alloc(cd.dev, t * C3_AT_QW * 4);
        cd.attn_work = (float*) dev_alloc(cd.dev, (size_t) C3_AT_SPLIT * t * C3_AT_HEADS * C3_AT_PLEN * 4);
        cd.kf = (float*) dev_alloc(cd.dev, t * 128 * 4);
        cd.vf = (float*) dev_alloc(cd.dev, t * 128 * 4);
        cd.ao = (float*) dev_alloc(cd.dev, t * C3_AT_QW * 4);
        cd.rlog = (float*) dev_alloc(cd.dev, t * NEXP * 4);
        cd.rprob = (float*) dev_alloc(cd.dev, t * NEXP * 4);
        cd.rwt = (float*) dev_alloc(cd.dev, t * TOPK * 4);
        cd.rsel = (int*) dev_alloc(cd.dev, t * TOPK * 4);
        cd.upout = (float*) dev_alloc(cd.dev, (size_t) TOPK * t * C3_MO_FF * 4);
        cd.dnout = (float*) dev_alloc(cd.dev, (size_t) TOPK * t * N * 4);
        cd.shuout = (float*) dev_alloc(cd.dev, t * C3_MO_SH * 4);
        cd.shout = (float*) dev_alloc(cd.dev, t * N * 4);
        cd.vout = (float*) dev_alloc(cd.dev, (size_t) 16 * vstep * 4);   // up to 16 rows (stage-5 verify batches)
        {
            const size_t np = (size_t) C3Engine::PROMPT_CHUNK * TOPK;
            cd.g.off = (int*) dev_alloc(cd.dev, (NEXP + 1) * 4);
            cd.g.cursor = (int*) dev_alloc(cd.dev, NEXP * 4);
            cd.g.ptok = (int*) dev_alloc(cd.dev, np * 4);
            cd.g.ppos = (int*) dev_alloc(cd.dev, np * 4);
            cd.g.xp = (float*) dev_alloc(cd.dev, np * N * 4);
            cd.g.upg = (float*) dev_alloc(cd.dev, np * C3_MO_FF * 4);
            cd.g.dng = (float*) dev_alloc(cd.dev, np * N * 4);
        }
    }
    // DFlash2 drafter (t_04818eee): FNX_C3_DFLASH2=<drafter gguf>. Loaded on both cards (the drafter weights are
    // replicated; the draft head is each card's output.weight vocabulary half). Taps at blocks 21/28/35/44/50.
    std::fill(im.d2_tap_of, im.d2_tap_of + NL, -1);
    // Drafter path: FNX_C3_DFLASH2=<path> override; unset -> auto-discover a "*DFlash2*.gguf" sibling of the model
    // file (prefer <model prefix>-DFlash2-Q8_0.gguf where the prefix is the model base name before "-Q...");
    // "0" / "none" / "off" disables.
    std::string d2path;
    bool d2_auto = true;
    if (const char* e_ = std::getenv("FNX_C3_DFLASH2")) {
        const std::string v_(e_);
        if (v_ == "0" || v_ == "none" || v_ == "off") d2_auto = false;
        else if (!v_.empty()) { d2_auto = false; d2path = v_; }
    }
    if (d2path.empty() && d2_auto) {
        namespace fs = std::filesystem;
        const size_t sl = path.find_last_of('/');
        const std::string dir = sl == std::string::npos ? "." : path.substr(0, sl);
        std::string base = sl == std::string::npos ? path : path.substr(sl + 1);
        if (base.size() > 5 && base.compare(base.size() - 5, 5, ".gguf") == 0) base.resize(base.size() - 5);
        std::string pref = base;
        size_t q = base.rfind("-Q");
        if (q == std::string::npos) q = base.rfind("-IQ");
        if (q != std::string::npos && q > 0) pref = base.substr(0, q);
        std::error_code ec;
        const std::string exact = dir + "/" + pref + "-DFlash2-Q8_0.gguf";
        if (fs::exists(exact, ec)) d2path = exact;
        else {
            for (const auto& it : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
                const std::string fn = it.path().filename().string();
                if (fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0 &&
                    fn.find("DFlash2") != std::string::npos && fn.compare(0, pref.size(), pref) == 0) {
                    d2path = it.path().string();
                    break;
                }
            }
        }
    }
    if (!d2path.empty()) std::fprintf(stderr, "c3: drafter %s (%s)\n", d2path.c_str(), d2_auto ? "auto" : "env");
    else std::fprintf(stderr, "c3: drafter none — DFlash2 speculative decode disabled\n");
    if (!d2path.empty()) {
        const char* d2p = d2path.c_str();
        im.d2g.reset(new Gguf(d2p));
        Gguf& dg = *im.d2g;
        const c3d::D2Meta meta = c3d::d2c_check_meta(dg);
        im.d2_selp = &dg.t("selector_predecessor.weight");
        im.d2_seln = &dg.t("selector_successor.weight");
        for (const Tensor* t : {im.d2_selp, im.d2_seln})
            if (t->type != T_Q8_0 || t->ne[0] != c3d::D2RANK || (int) t->nrows() != im.vocab_size)
                throw std::runtime_error("c3 engine: selector table is not [vocab][256] Q8_0");
        for (int k = 0; k < c3d::D2TAPS; ++k) {
            im.d2_taps[k] = meta.taps[k];
            im.d2_tap_of[meta.taps[k]] = k;
        }
        im.d2_mask = meta.mask_token;
        im.d2conf.eps = meta.eps;
        im.d2conf.rope_base = meta.rope_base;
        const Tensor& ow = g.t("output.weight");
        const int vstep = (im.vocab_size + NCD - 1) / NCD;
        for (int c = 0; c < NCD; ++c) {
            Impl::Card& cd = im.card[c];
            const int v0 = c * vstep, vn = std::min(im.vocab_size, (c + 1) * vstep) - v0;
            c3d::d2c_load(dg, cd.dev, im.d2[c], true, &ow, v0, vn);
            cd.d2t = (float*) dev_alloc(cd.dev, (size_t) c3d::D2TAPS * C3Engine::PROMPT_CHUNK * N * 4);
        }
        {
            const auto hpin = [](size_t bytes) {
                void* p = nullptr;
                cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
                if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 pin", e));
                std::memset(p, 0, bytes);
                return p;
            };
            im.d2_htv = (float*) hpin((size_t) NCD * c3d::D2BLK * c3d::D2K * 4);
            im.d2_hti = (int*) hpin((size_t) NCD * c3d::D2BLK * c3d::D2K * 4);
            im.d2_hgate = (float*) hpin((size_t) c3d::D2BLK * c3d::D2RANK * 4);
            im.d2_hemb = (float*) hpin((size_t) 2 * N * 4);
            im.d2_hctl = (int*) hpin(16);
            size_t snap = 0;
            for (int l = 0; l < NL; ++l)
                if (c3_is_ssm(l)) snap += (size_t) NCH * HS * SSM_STATE * 4 + (size_t) C3_MB_CONVCH * 3 * 4;
            im.d2_snap_bytes = snap;
            int nssm = 0;
            for (int l = 0; l < NL; ++l) {
                im.ssm_ord[l] = -1;
                if (c3_is_ssm(l)) im.ssm_ord[l] = nssm++;
            }
            for (int c = 0; c < NCD; ++c) {
                im.d2_snap[c] = (float*) dev_alloc(im.card[c].dev, snap);
                im.d2_ssnap[c] = (float*) dev_alloc(im.card[c].dev, (size_t) nssm * 8 * C3_MB_HEADS * HS * SSM_STATE * 4);
                im.d2_csnap[c] = (float*) dev_alloc(im.card[c].dev, (size_t) nssm * 8 * C3_MB_CONVCH * 3 * 4);
            }
        }
        im.d2_on = true;
        std::fprintf(stderr, "c3 engine: dflash2 drafter %s loaded on %d cards (taps %d %d %d %d %d, mask %d)\n", d2p, NCD,
                     im.d2_taps[0], im.d2_taps[1], im.d2_taps[2], im.d2_taps[3], im.d2_taps[4], im.d2_mask);
    }
    cudaDeviceSynchronize();
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(dev_err("load", e));
    const double s = std::chrono::duration<double>(now() - t0).count();
    std::fprintf(stderr, "c3 engine: loaded in %.1f s (max_ctx %d, eos %d, vocab %d)\n", s, im.max_ctx, im.eos, im.vocab_size);
}

void C3Engine::reset() {
    Impl& im = *p_;
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        cudaSetDevice(cd.dev);
        for (int l = 0; l < NL; ++l) {
            Impl::L& L = cd.l[l];
            if (L.S) {
                cudaMemset(L.S, 0, (size_t) NCH * HS * SSM_STATE * 4);
                cudaMemset(L.CS, 0, (size_t) C3_MB_CONVCH * 3 * 4);
            }
        }
        cudaDeviceSynchronize();
    }
}

void C3Engine::embed(const int* ids, int T, float* xh) const {
    const Impl& im = *p_;
    const size_t nb = N / 32;
    const size_t rowb = nb * 22;
    for (int t = 0; t < T; ++t) {
        if (ids[t] < 0 || ids[t] >= im.vocab_size) throw std::runtime_error("c3 engine: token id out of range");
        const uint8_t* row = im.tok_embd + (size_t) ids[t] * rowb;
        float* o = xh + (size_t) t * N;
        for (size_t b = 0; b < nb; ++b) c3_q5_0_block_dequant(row + b * 22, o + b * 32);
    }
}

namespace {
// decode device-resident residual: x += (y_own + y_other)  (t_71b32e2b stage 4; same float association as the host add)
__global__ void k_c3_add3(float* __restrict__ x, const float* __restrict__ y0, const float* __restrict__ y1, int n) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i < n) {
        const float t = y0[i] + y1[i];
        x[i] += t;
    }
}
double c3_now_ms() {
    return (double) std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count() / 1000.0;
}
}  // namespace

void C3Engine::forward(float* xh, int pos0, int T) {
    Impl& im = *p_;
    if (T <= 0 || T > C3Engine::PROMPT_CHUNK) throw std::runtime_error("c3 engine: forward T out of range");
    if (pos0 < 0 || pos0 + T > im.max_ctx) throw std::runtime_error("c3 engine: position past max_ctx");
    const bool pbase = im.use_prompt && T > 1 && !im.tok_snap;   // verify batches (tok_snap) take the decode-identical kernels
    const bool ppd = pbase && T >= im.pp_min && im.pp_dense;   // dense projections on the prompt GEMM path
    const bool ppm = pbase && T >= im.ppm_min && im.pp_moe;    // MoE block on the prompt path
    const size_t nbytes = (size_t) T * N * 4;
    const size_t n = (size_t) T * N;
    if (im.prof) { im.prof_T = T; im.prof_pos0 = pos0; }
    // one block of layer l on one card: the norm input is cd.xn (rmsnorm of cd.x), the partial output is cd.y
    auto block = [&](Impl::Card& cd, const Impl::L& L, int kind, cudaStream_t s, int c, int l) {
        // verify batches (tok_snap, T = k+1 in 2..8) use the weight-shared dense projection: same per-token
        // summation order as c3_dense_gemv, weight bytes read once for all T rows
        const bool wsh = im.tok_snap && T >= 2 && T <= 8;
        auto dgemv = [&](uint32_t ty, const uint8_t* W, size_t rs, size_t co, int nout, int nin, const float* x, float* y) {
            // shared-weight wins for the large row counts (bench3: 1.1-1.8x); 128-row attn k/v stay on the base kernel
            if (wsh && nout >= 512) c3_dense_gemv_shared(ty, W, rs, co, nout, nin, x, y, T, s);
            else c3_dense_gemv(ty, W, rs, co, nout, nin, x, y, T, s);
        };
        if (kind == 0) {
            if (ppd) c3_pgemm16(T_Q5_1, L.ssmIn, (size_t) N / 32 * 24, C3_MB_DPROJ, N, cd.xn, cd.U, T, 0, s);
            else dgemv(T_Q5_1, L.ssmIn, (size_t) N / 32 * 24, 0, C3_MB_DPROJ, N, cd.xn, cd.U);
            float* Sn = nullptr;
            float* CSn = nullptr;
            if (im.tok_snap && T <= 8 && im.d2_ssnap[c] && im.ssm_ord[l] >= 0) {
                Sn = im.d2_ssnap[c] + (size_t) im.ssm_ord[l] * 8 * C3_MB_HEADS * HS * SSM_STATE;
                CSn = im.d2_csnap[c] + (size_t) im.ssm_ord[l] * 8 * C3_MB_CONVCH * 3;
            }
            c3_mamba(cd.U, L.convw, L.convb, L.ssmA, L.ssmD, L.ssmDtb, L.ssmNorm, L.S, L.CS, cd.xbc, cd.ypre, cd.mo,
                     T, im.eps, s, Sn, CSn);
            if (ppd) c3_pgemm16(L.ssmOutType, L.ssmOut, L.ssmOutRow, N, C3_MB_X, cd.mo, cd.y, T, 0, s);
            else dgemv(L.ssmOutType, L.ssmOut, L.ssmOutRow, 0, N, C3_MB_X, cd.mo, cd.y);
        } else if (kind == 1) {
            if (ppd) {
                c3_pgemm16(L.attnQType, L.attnQ, L.attnQRow, 2048, N, cd.xn, cd.q, T, 0, s);
                c3_pgemm16(T_Q8_0, L.attnK, (size_t) N / 32 * 34, 128, N, cd.xn, cd.kf, T, 0, s);
                c3_pgemm16(T_Q8_0, L.attnV, (size_t) N / 32 * 34, 128, N, cd.xn, cd.vf, T, 0, s);
            } else {
                dgemv(L.attnQType, L.attnQ, L.attnQRow, 0, 2048, N, cd.xn, cd.q);
                dgemv(T_Q8_0, L.attnK, (size_t) N / 32 * 34, 0, 128, N, cd.xn, cd.kf);
                dgemv(T_Q8_0, L.attnV, (size_t) N / 32 * 34, 0, 128, N, cd.xn, cd.vf);
            }
            if (T > 1 && im.tok_snap) c3_attn2_rows(cd.q, cd.kf, cd.vf, L.K, L.KS, L.V, L.VS, cd.attn_work, cd.ao, pos0, T, s);
            else if (T > 1) c3_attn4(cd.q, cd.kf, cd.vf, L.K, L.KS, L.V, L.VS, cd.ao, pos0, T, s);
            else c3_attn2(cd.q, cd.kf, cd.vf, L.K, L.KS, L.V, L.VS, cd.attn_work, cd.ao, pos0, T, s);
            if (ppd) c3_pgemm16(T_Q5_K, L.attnOut, L.attnOutRow, N, 2048, cd.ao, cd.y, T, 0, s);
            else dgemv(T_Q5_K, L.attnOut, L.attnOutRow, 0, N, 2048, cd.ao, cd.y);
        } else {
            C3MoeW mw;
            mw.router = L.gateInp;
            mw.bias = L.expBias;
            mw.up = L.upExps;
            mw.down = L.downExps;
            mw.down_type = L.downType;
            mw.down_row_bytes = L.downRow;
            mw.sh_up = L.shUp;
            mw.sh_down = L.shDown;
            C3MoeWs mws;
            mws.logits = cd.rlog;
            mws.probs = cd.rprob;
            mws.sel = cd.rsel;
            mws.wt = cd.rwt;
            mws.up_out = cd.upout;
            mws.dn_out = cd.dnout;
            mws.sh_up_out = cd.shuout;
            mws.sh_out = cd.shout;
            mws.expert_up_stride = (size_t) C3_MO_FF * C3_MO_UP_ROW_SOA;
            mws.expert_dn_stride = L.downExpStride;
            if (ppm && im.use_grouped) {   // grouped body: adaptive pipelined p-tile kernel from T>=p8_min (bitwise same as p4/p8)
                if (T >= im.p8_min) c3_moe_prompt_grouped_w8b(mw, mws, cd.g, cd.xn, cd.y, T, s);
                else c3_moe_prompt_grouped_w(mw, mws, cd.g, cd.xn, cd.y, T, s);
            }
            else if (ppm) c3_moe_prompt(mw, mws, cd.xn, cd.y, T, s);
            else c3_moe(mw, mws, cd.xn, cd.y, T, s, (void*) cd.st2, (void*) cd.ev0, (void*) cd.ev1, wsh);
        }
    };
    // DFlash2 drafter taps (t_04818eee): the layer input rows at blocks 21/28/35/44/50, then the chunk's ingest
    auto d2_capture = [&](int c, int k, cudaStream_t s) {
        Impl::Card& cd = im.card[c];
        cudaMemcpyAsync(cd.d2t + (size_t) k * C3Engine::PROMPT_CHUNK * N, cd.x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, s);
    };
    auto d2_ingest_chunk = [&](int c, int pos0_, cudaStream_t s) {
        Impl::Card& cd = im.card[c];
        for (int t0 = 0; t0 < T; t0 += MAXT) {
            const int n = std::min(MAXT, T - t0);
            for (int k = 0; k < c3d::D2TAPS; ++k) {
                const float* tp = cd.d2t + ((size_t) k * C3Engine::PROMPT_CHUNK + (size_t) t0) * N;
                c3d::d2_fc(im.d2[c], im.d2[c].fck[k], tp, n, k > 0, s);
            }
            c3d::d2_ingest_at(im.d2conf, im.d2[c], im.d2[c].cx, n, pos0_ + t0, s);
        }
    };
    const bool devres = im.dev_resid && T == 1 && NCD == 2;
    if (devres) {
        // stage 4 decode: x stays on the device; per layer the two cards hand their partial through pinned staging with
        // cross-device events (no host sync between layers); x += (own + other) on both cards, same association as the
        // host add, so both cards keep bit-identical x and the outputs equal the host-add path.
        for (int c = 0; c < NCD; ++c) {
            Impl::Card& cd = im.card[c];
            cudaSetDevice(cd.dev);
            cudaError_t e = cudaMemcpyAsync(cd.x, xh, nbytes, cudaMemcpyHostToDevice, cd.st);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("x upload", e));
        }
        for (int l = 0; l < NL; ++l) {
            const int kind = c3_is_ssm(l) ? 0 : (c3_is_attn(l) ? 1 : 2);
            const double t0 = im.prof ? c3_now_ms() : 0.0;
            for (int c = 0; c < NCD; ++c) {   // compute the block, hand the partial to the host staging buffer
                Impl::Card& cd = im.card[c];
                const Impl::L& L = cd.l[l];
                cudaSetDevice(cd.dev);
                cudaStream_t s = cd.st;
                if (im.d2_on && im.d2_ingest && im.d2_tap_of[l] >= 0) d2_capture(c, im.d2_tap_of[l], s);
                c3_rmsnorm(cd.x, L.norm, cd.xn, T, im.eps, s);
                block(cd, L, kind, s, c, l);
                if (im.d2_on && im.d2_ingest && l == im.d2_taps[c3d::D2TAPS - 1]) d2_ingest_chunk(c, pos0, s);
                if (l > 0) cudaStreamWaitEvent(s, im.evRead[1 - c], 0);   // the other card finished reading hy[c] (layer l-1)
                cudaMemcpyAsync(im.hy[c], cd.y, nbytes, cudaMemcpyDeviceToHost, s);
                cudaEventRecord(im.evB[c], s);
            }
            for (int c = 0; c < NCD; ++c) {   // x += y_own + y_other on the device
                Impl::Card& cd = im.card[c];
                cudaSetDevice(cd.dev);
                cudaStream_t s = cd.st;
                cudaStreamWaitEvent(s, im.evB[1 - c], 0);
                cudaMemcpyAsync(cd.yo, im.hy[1 - c], nbytes, cudaMemcpyHostToDevice, s);
                cudaEventRecord(im.evRead[c], s);
                k_c3_add3<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(cd.x, cd.y, cd.yo, (int) n);
            }
            if (im.prof) {   // profiling syncs the layer, so the time is true per-layer wall (device + hand-off)
                for (int c = 0; c < NCD; ++c) {
                    cudaSetDevice(im.card[c].dev);
                    cudaStreamSynchronize(im.card[c].st);
                }
                im.prof_ms[kind] += c3_now_ms() - t0;
                im.prof_n[kind] += 1;
            }
        }
        for (int c = 0; c < NCD; ++c) {
            Impl::Card& cd = im.card[c];
            cudaSetDevice(cd.dev);
            cudaError_t e = cudaStreamSynchronize(cd.st);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("block sync", e));
        }
        cudaSetDevice(im.card[0].dev);
        cudaError_t e = cudaMemcpy(xh, im.card[0].x, nbytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("x download", e));
    } else {
        for (int l = 0; l < NL; ++l) {
            // upload directly from the caller's buffer (c3_serve passes pinned memory; pageable callers copy sync)
            const int kind = c3_is_ssm(l) ? 0 : (c3_is_attn(l) ? 1 : 2);
            const double t0 = im.prof ? c3_now_ms() : 0.0;
            // enqueue both cards (each on its own stream), then sync once: the cards work concurrently
            for (int c = 0; c < NCD; ++c) {
                Impl::Card& cd = im.card[c];
                const Impl::L& L = cd.l[l];
                cudaSetDevice(cd.dev);
                cudaStream_t s = cd.st;
                cudaError_t e = cudaMemcpyAsync(cd.x, xh, nbytes, cudaMemcpyHostToDevice, s);
                if (e != cudaSuccess) throw std::runtime_error(dev_err("x upload", e));
                if (im.d2_on && im.d2_ingest && im.d2_tap_of[l] >= 0) d2_capture(c, im.d2_tap_of[l], s);
                c3_rmsnorm(cd.x, L.norm, cd.xn, T, im.eps, s);
                block(cd, L, kind, s, c, l);
                if (im.d2_on && im.d2_ingest && l == im.d2_taps[c3d::D2TAPS - 1]) d2_ingest_chunk(c, pos0, s);
                e = cudaMemcpyAsync(im.hy[c], cd.y, nbytes, cudaMemcpyDeviceToHost, s);
                if (e != cudaSuccess) throw std::runtime_error(dev_err("y download", e));
            }
            for (int c = 0; c < NCD; ++c) {
                cudaSetDevice(im.card[c].dev);
                cudaError_t e = cudaStreamSynchronize(im.card[c].st);
                if (e != cudaSuccess) throw std::runtime_error(dev_err("block sync", e));
            }
            const double t1 = im.prof ? c3_now_ms() : 0.0;
            const float* p0 = im.hy[0];
            const float* p1 = im.hy[1];
            c3_host_add(xh, p0, p1, n);
            if (im.prof) {
                im.prof_ms[kind] += t1 - t0;
                im.prof_n[kind] += 1;
                im.prof_ms[3] += c3_now_ms() - t1;
                im.prof_n[3] += 1;
            }
        }
    }
    if (im.prof) {
        std::fprintf(stderr, "c3 prof: T=%2d pos0=%5d  S %.1f ms x%ld  A %.1f ms x%ld  E %.1f ms x%ld  host-add %.2f ms x%ld  total %.1f ms\n",
                     im.prof_T, im.prof_pos0, im.prof_ms[0], im.prof_n[0], im.prof_ms[1], im.prof_n[1],
                     im.prof_ms[2], im.prof_n[2], im.prof_ms[3], im.prof_n[3],
                     im.prof_ms[0] + im.prof_ms[1] + im.prof_ms[2] + im.prof_ms[3]);
        for (int i = 0; i < 4; ++i) { im.prof_ms[i] = 0; im.prof_n[i] = 0; }
    }
}

void C3Engine::logits(const float* xrow, std::vector<float>& out) {
    Impl& im = *p_;
    out.assign((size_t) im.vocab_size, 0.0f);
    const int vstep = (im.vocab_size + NCD - 1) / NCD;
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        cudaSetDevice(cd.dev);
        cudaMemcpy(cd.x, xrow, (size_t) N * 4, cudaMemcpyHostToDevice);
        c3_rmsnorm(cd.x, cd.outNorm, cd.xn, 1, im.eps, 0);
        c3_dense_gemv(T_Q8_0, cd.outW, (size_t) N / 32 * 34, 0, vstep, N, cd.xn, cd.vout, 1, 0);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(dev_err("logits sync", e));
        const int vn = std::min(im.vocab_size, (c + 1) * vstep) - c * vstep;
        e = cudaMemcpy(&out[(size_t) c * vstep], cd.vout, (size_t) vn * 4, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("logits copy", e));
    }
}


bool C3Engine::d2_ready() const { return p_->d2_on; }

void C3Engine::d2_ingest_on(bool on) { p_->d2_ingest = on; }

void C3Engine::tok_snap_en(bool on) { p_->tok_snap = on; }

// restore the Mamba states (S and conv history) to the per-token snapshot idx (after idx+1 tokens of the last
// snapshot-enabled forward)
void C3Engine::snap_restore_token(int idx) {
    Impl& im = *p_;
    if (!im.d2_on || idx < 0 || idx >= 8) return;
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        cudaSetDevice(cd.dev);
        for (int l = 0; l < NL; ++l) {
            if (im.ssm_ord[l] < 0) continue;
            Impl::L& L = cd.l[l];
            const float* ssrc = im.d2_ssnap[c] + ((size_t) im.ssm_ord[l] * 8 + (size_t) idx) * C3_MB_HEADS * HS * SSM_STATE;
            const float* csrc = im.d2_csnap[c] + ((size_t) im.ssm_ord[l] * 8 + (size_t) idx) * C3_MB_CONVCH * 3;
            cudaMemcpyAsync(L.S, ssrc, (size_t) C3_MB_HEADS * HS * SSM_STATE * 4, cudaMemcpyDeviceToDevice, cd.st);
            cudaMemcpyAsync(L.CS, csrc, (size_t) C3_MB_CONVCH * 3 * 4, cudaMemcpyDeviceToDevice, cd.st);
        }
        cudaError_t e = cudaStreamSynchronize(cd.st);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("snap restore", e));
    }
}

void C3Engine::logits_multi(const float* xrows, int T, std::vector<float>& out) {
    Impl& im = *p_;
    out.assign((size_t) T * im.vocab_size, 0.0f);
    const int vstep = (im.vocab_size + NCD - 1) / NCD;
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        cudaSetDevice(cd.dev);
        cudaError_t e = cudaMemcpy(cd.x, xrows, (size_t) T * N * 4, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("logits_multi upload", e));
        c3_rmsnorm(cd.x, cd.outNorm, cd.xn, T, im.eps, 0);
        if (T == 1) c3_dense_gemv(T_Q8_0, cd.outW, (size_t) N / 32 * 34, 0, vstep, N, cd.xn, cd.vout, T, 0);
        else if (T <= 8) c3_dense_gemv_shared(T_Q8_0, cd.outW, (size_t) N / 32 * 34, 0, vstep, N, cd.xn, cd.vout, T, 0);   // verify batch: weight-shared, bitwise == T=1 row
        else c3_pgemm16(T_Q8_0, cd.outW, (size_t) N / 32 * 34, vstep, N, cd.xn, cd.vout, T, 0, 0);   // weights read once per chunk
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(dev_err("logits_multi sync", e));
        const int vn = std::min(im.vocab_size, (c + 1) * vstep) - c * vstep;
        for (int t = 0; t < T; ++t) {
            e = cudaMemcpy(&out[(size_t) t * im.vocab_size + (size_t) c * vstep], cd.vout + (size_t) t * vstep,
                           (size_t) vn * 4, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("logits_multi copy", e));
        }
    }
}

void C3Engine::states_save() {
    Impl& im = *p_;
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        if (!im.d2_snap[c]) continue;
        cudaSetDevice(cd.dev);
        char* dst = (char*) im.d2_snap[c];
        size_t off = 0;
        for (int l = 0; l < NL; ++l) {
            Impl::L& L = cd.l[l];
            if (!L.S) continue;
            const size_t sb = (size_t) NCH * HS * SSM_STATE * 4, cb = (size_t) C3_MB_CONVCH * 3 * 4;
            cudaMemcpy(dst + off, L.S, sb, cudaMemcpyDeviceToDevice);
            off += sb;
            cudaMemcpy(dst + off, L.CS, cb, cudaMemcpyDeviceToDevice);
            off += cb;
        }
    }
}

void C3Engine::states_restore() {
    Impl& im = *p_;
    for (int c = 0; c < NCD; ++c) {
        Impl::Card& cd = im.card[c];
        if (!im.d2_snap[c]) continue;
        cudaSetDevice(cd.dev);
        const char* src = (const char*) im.d2_snap[c];
        size_t off = 0;
        for (int l = 0; l < NL; ++l) {
            Impl::L& L = cd.l[l];
            if (!L.S) continue;
            const size_t sb = (size_t) NCH * HS * SSM_STATE * 4, cb = (size_t) C3_MB_CONVCH * 3 * 4;
            cudaMemcpy(L.S, src + off, sb, cudaMemcpyDeviceToDevice);
            off += sb;
            cudaMemcpy(L.CS, src + off, cb, cudaMemcpyDeviceToDevice);
            off += cb;
        }
    }
}

// the selector row of a Q8_0 [vocab][256] table as 256 floats (as dflash2.cpp sel_row)
static void c3_sel_row(const Tensor* t, int id, float* out) {
    const uint8_t* row = t->data + (size_t) id * t->row_bytes();
    for (int b = 0; b < c3d::D2RANK / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        __half h;
        std::memcpy(&h, &dh, 2);
        const float d = __half2float(h);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[b * 34 + 2 + j];
    }
}

// greedy candidate walk for the anchor token at position pos (anchor = the token that will sit at pos; the block's
// rows are [anchor, mask..] at positions pos..pos+D2BLK-1; row e's hidden predicts the token at pos+1+e)
void C3Engine::d2_draft(int anchor, int pos, int max_drafts, std::vector<int>& drafts) {
    Impl& im = *p_;
    drafts.clear();
    if (!im.d2_on || max_drafts <= 0) return;
    const int ids[2] = {anchor, im.d2_mask};
    embed(ids, 2, im.d2_hemb);
    im.d2_hctl[0] = pos;
    im.d2_hctl[1] = std::max(0, pos - (c3d::D2RING - c3d::D2BLK));
    for (int c = 0; c < NCD; ++c) {   // launch both cards first, then sync both (the two blocks run concurrently)
        Impl::Card& cd = im.card[c];
        cudaSetDevice(cd.dev);
        cudaStream_t s = cd.st;
        cudaError_t e = cudaMemcpyAsync(im.d2[c].emb, im.d2_hemb, (size_t) 2 * N * 4, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 emb upload", e));
        e = cudaMemcpyAsync(im.d2[c].ctl, im.d2_hctl, 8, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 ctl upload", e));
        c3d::d2c_block(im.d2[c], im.d2conf, s);
        e = cudaMemcpyAsync(im.d2_htv + (size_t) c * c3d::D2BLK * c3d::D2K, im.d2[c].tv,
                            (size_t) (c3d::D2BLK - 1) * c3d::D2K * 4, cudaMemcpyDeviceToHost, s);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 tv copy", e));
        e = cudaMemcpyAsync(im.d2_hti + (size_t) c * c3d::D2BLK * c3d::D2K, im.d2[c].ti,
                            (size_t) (c3d::D2BLK - 1) * c3d::D2K * 4, cudaMemcpyDeviceToHost, s);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 ti copy", e));
        if (c == 0) {
            e = cudaMemcpyAsync(im.d2_hgate, im.d2[c].gout, (size_t) (c3d::D2BLK - 1) * c3d::D2RANK * 4,
                                cudaMemcpyDeviceToHost, s);
            if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 gate copy", e));
        }
    }
    for (int c = 0; c < NCD; ++c) {
        cudaSetDevice(im.card[c].dev);
        cudaError_t e = cudaStreamSynchronize(im.card[c].st);
        if (e != cudaSuccess) throw std::runtime_error(dev_err("d2 block sync", e));
    }
    const int vstep = (im.vocab_size + NCD - 1) / NCD;
    int prev = anchor;
    for (int e = 0; e < c3d::D2BLK - 1 && (int) drafts.size() < max_drafts; ++e) {
        float A[c3d::D2RANK], B[c3d::D2RANK];
        c3_sel_row(im.d2_selp, prev, A);
        const float* gv = im.d2_hgate + (size_t) e * c3d::D2RANK;
        for (int r = 0; r < c3d::D2RANK; ++r) A[r] *= gv[r];
        int at[NCD] = {};
        std::vector<std::pair<float, int>> cand;
        cand.reserve(c3d::D2K);
        while ((int) cand.size() < c3d::D2K) {
            int best = -1;
            float bv = 0.f;
            for (int c = 0; c < NCD; ++c) {
                if (at[c] >= c3d::D2K) continue;
                const float v = im.d2_htv[((size_t) c * c3d::D2BLK + (size_t) e) * c3d::D2K + (size_t) at[c]];
                if (best < 0 || v > bv) best = c, bv = v;
            }
            if (best < 0) break;
            const int idx = im.d2_hti[((size_t) best * c3d::D2BLK + (size_t) e) * c3d::D2K + (size_t) at[best]++];
            if (idx < 0) continue;
            const int tok = best * vstep + idx;
            if (tok < 0 || tok >= im.vocab_size) continue;
            c3_sel_row(im.d2_seln, tok, B);
            float a = 0.0f;
            for (int r = 0; r < c3d::D2RANK; ++r) a += A[r] * B[r];
            const float sc = bv + a;
            if (std::isfinite(sc)) cand.emplace_back(sc, tok);
        }
        if (cand.empty()) break;
        std::sort(cand.begin(), cand.end(), [](const std::pair<float, int>& x, const std::pair<float, int>& y) {
            return x.first > y.first || (x.first == y.first && x.second < y.second);
        });
        double Z = 0.0;
        const double mx = cand[0].first;
        for (const auto& cd2 : cand) Z += std::exp((double) cd2.first - mx);
        const double pbest = 1.0 / Z;
        if (pbest < im.d2_minp) break;
        drafts.push_back(cand[0].second);
        prev = cand[0].second;
    }
}

}  // namespace fnx
