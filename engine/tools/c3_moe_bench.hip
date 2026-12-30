// c3_moe_bench.hip — the MoE FFN block of the Cascade-3 path on its own (C3-7).
//
//   bash engine/tools/build-c3-moe-bench.sh
//   ./c3_moe_bench c3_moe_weights.bin c3_moe_dump_layer1.bin [iters]
//
// Weights: blk.1 card-0 slice (mk_c3_moe_weights.py). Dump: llama.cpp's layer-1 router tensors on the short prompt
// (c3_moe_dump). Prints: (1) our router vs llama.cpp's own on llama.cpp's activation (probs, top-6, weights);
// (2) the full block output vs an fp64 reference on that activation; (3) T=1..16 random x: checksums + fp64 at
// T=1,4,16, bit-stable; (4) timings at T=1 and T=16 and the per-token cost of 23 MoE blocks.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "c3_moe.cuh"

using namespace fnx;

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    uint64_t s = 0x5EED5EEDB0B0B0B0ull;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float gauss() { float a = 0; for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0)); return (a - 2.0f) * 0.8f; }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_moe_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float h2f(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}
static void deq_q5_1_row(const uint8_t* p, int nb, float* out) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* q = p + (size_t) b * 24;
        const float d = h2f(*(const uint16_t*) q), m = h2f(*(const uint16_t*) (q + 2));
        uint32_t qh;
        std::memcpy(&qh, q + 4, 4);
        const uint8_t* qs = q + 8;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xb = qs[j];
            out[b * 32 + j] = d * (float) ((int) ((xb & 0x0Fu) | (((qh >> j) << 4) & 0x10u))) + m;
            out[b * 32 + j + 16] = d * (float) ((int) ((xb >> 4) | ((qh >> (j + 12)) & 0x10u))) + m;
        }
    }
}
static void deq_q8_0_row(const uint8_t* p, int nb, float* out) {
    for (int b = 0; b < nb; ++b) {
        const uint8_t* q = p + (size_t) b * 34;
        const float d = h2f(*(const uint16_t*) q);
        const int8_t* qs = (const int8_t*) (q + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) qs[j];
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s c3_moe_weights.bin c3_moe_dump_layer1.bin [iters]\n", argv[0]); return 2; }
    const int iters = argc > 3 ? std::atoi(argv[3]) : 20;
    const int TMAX = 16;
    bool pass = true;
    Rng rng;

    // ---- weights: host copies + dequantized reference arrays ----
    const size_t n_up = (size_t) NEXP * C3_MO_FF * C3_MO_UP_ROW, n_dn = (size_t) NEXP * N * C3_MO_DN_ROW;
    const size_t n_shu = (size_t) C3_MO_SH * C3_MO_SHUP_ROW, n_shd = (size_t) N * C3_MO_SHDN_ROW;
    std::vector<float> router((size_t) NEXP * N), bias((size_t) NEXP);
    std::vector<uint8_t> up(n_up), dn(n_dn), shu(n_shu), shd(n_shd);
    {
        std::FILE* f = std::fopen(argv[1], "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
        auto rd = [&](void* p, size_t n) { if (std::fread(p, 1, n, f) != n) { std::fprintf(stderr, "short weights\n"); std::exit(2); } };
        rd(router.data(), router.size() * 4);
        rd(bias.data(), bias.size() * 4);
        rd(up.data(), up.size());
        rd(dn.data(), dn.size());
        rd(shu.data(), shu.size());
        rd(shd.data(), shd.size());
        std::fclose(f);
    }
    std::printf("weights: router %.1f MB, up %.1f MB, down %.1f MB, sh_up %.1f MB, sh_down %.1f MB\n",
                router.size() * 4 / 1e6, up.size() / 1e6, dn.size() / 1e6, shu.size() / 1e6, shd.size() / 1e6);
    // dequantized (float, exact from the file's blocks) for the fp64 reference
    std::vector<float> upf((size_t) NEXP * C3_MO_FF * N), dnf((size_t) NEXP * N * C3_MO_FF);
    std::vector<float> shuf((size_t) C3_MO_SH * N), shdf((size_t) N * C3_MO_SH);
    for (int e = 0; e < NEXP; ++e) {
        const uint8_t* eu = up.data() + (size_t) e * C3_MO_FF * C3_MO_UP_ROW;
        for (int r = 0; r < C3_MO_FF; ++r) deq_q5_1_row(eu + (size_t) r * C3_MO_UP_ROW, N / 32, &upf[((size_t) e * C3_MO_FF + r) * N]);
        const uint8_t* ed = dn.data() + (size_t) e * N * C3_MO_DN_ROW;
        for (int r = 0; r < N; ++r) deq_q8_0_row(ed + (size_t) r * C3_MO_DN_ROW, C3_MO_FF / 32, &dnf[((size_t) e * N + r) * C3_MO_FF]);
    }
    for (int r = 0; r < C3_MO_SH; ++r) deq_q8_0_row(shu.data() + (size_t) r * C3_MO_SHUP_ROW, N / 32, &shuf[(size_t) r * N]);
    for (int r = 0; r < N; ++r) deq_q8_0_row(shd.data() + (size_t) r * C3_MO_SHDN_ROW, C3_MO_SH / 32, &shdf[(size_t) r * C3_MO_SH]);

    // repack the row-major file blocks into the SoA expert-row layout (t_71b32e2b stage 3; same bytes + padding)
    const int nb_up = N / 32, nb_dn = C3_MO_FF / 32, nb_shu = N / 32, nb_shd = C3_MO_SH / 32;
    std::vector<uint8_t> upS((size_t) NEXP * C3_MO_FF * C3_MO_UP_ROW_SOA), dnS((size_t) NEXP * N * C3_MO_DN_ROW_Q8_SOA);
    std::vector<uint8_t> shuS((size_t) C3_MO_SH * C3_MO_SHUP_ROW_SOA), shdS((size_t) N * C3_MO_SHDN_ROW_SOA);
    for (int e = 0; e < NEXP; ++e) {
        for (int r = 0; r < C3_MO_FF; ++r)
            for (int k = 0; k < nb_up; ++k)
                c3_soa_q5_put(&upS[((size_t) e * C3_MO_FF + r) * C3_MO_UP_ROW_SOA], nb_up, k,
                              &up[((size_t) e * C3_MO_FF + r) * C3_MO_UP_ROW + (size_t) k * 24]);
        for (int r = 0; r < N; ++r)
            for (int k = 0; k < nb_dn; ++k)
                c3_soa_q8_put(&dnS[((size_t) e * N + r) * C3_MO_DN_ROW_Q8_SOA], nb_dn, k,
                              &dn[((size_t) e * N + r) * C3_MO_DN_ROW + (size_t) k * 34]);
    }
    for (int r = 0; r < C3_MO_SH; ++r)
        for (int k = 0; k < nb_shu; ++k)
            c3_soa_q8_put(&shuS[(size_t) r * C3_MO_SHUP_ROW_SOA], nb_shu, k, &shu[(size_t) r * C3_MO_SHUP_ROW + (size_t) k * 34]);
    for (int r = 0; r < N; ++r)
        for (int k = 0; k < nb_shd; ++k)
            c3_soa_q8_put(&shdS[(size_t) r * C3_MO_SHDN_ROW_SOA], nb_shd, k, &shd[(size_t) r * C3_MO_SHDN_ROW + (size_t) k * 34]);

    // ---- device ----
    float *d_router, *d_bias, *d_logits, *d_probs, *d_wt, *d_upout, *d_dnout, *d_shuout, *d_shout, *d_y, *d_x;
    int* d_sel;
    uint8_t *d_up, *d_dn, *d_shu, *d_shd;
    CK(cudaMalloc(&d_router, router.size() * 4)); CK(cudaMemcpy(d_router, router.data(), router.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_bias, bias.size() * 4)); CK(cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_up, upS.size())); CK(cudaMemcpy(d_up, upS.data(), upS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dn, dnS.size())); CK(cudaMemcpy(d_dn, dnS.data(), dnS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shu, shuS.size())); CK(cudaMemcpy(d_shu, shuS.data(), shuS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shd, shdS.size())); CK(cudaMemcpy(d_shd, shdS.data(), shdS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&d_y, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&d_logits, (size_t) TMAX * NEXP * 4));
    CK(cudaMalloc(&d_probs, (size_t) TMAX * NEXP * 4));
    CK(cudaMalloc(&d_sel, (size_t) TMAX * TOPK * 4));
    CK(cudaMalloc(&d_wt, (size_t) TMAX * TOPK * 4));
    CK(cudaMalloc(&d_upout, (size_t) TOPK * TMAX * C3_MO_FF * 4));
    CK(cudaMalloc(&d_dnout, (size_t) TOPK * TMAX * N * 4));
    CK(cudaMalloc(&d_shuout, (size_t) TMAX * C3_MO_SH * 4));
    CK(cudaMalloc(&d_shout, (size_t) TMAX * N * 4));
    C3MoeW w;
    w.router = d_router; w.bias = d_bias; w.up = d_up; w.down = d_dn; w.down_type = T_Q8_0; w.down_row_bytes = C3_MO_DN_ROW_Q8_SOA;
    w.sh_up = d_shu; w.sh_down = d_shd;
    C3MoeWs ws;
    ws.logits = d_logits; ws.probs = d_probs; ws.sel = d_sel; ws.wt = d_wt; ws.up_out = d_upout; ws.dn_out = d_dnout;
    ws.sh_up_out = d_shuout; ws.sh_out = d_shout;
    ws.expert_up_stride = (size_t) C3_MO_FF * C3_MO_UP_ROW_SOA;
    ws.expert_dn_stride = (size_t) N * C3_MO_DN_ROW_Q8_SOA;

    // ---- fp64 reference of the full block for one token (on the dequantized weights) ----
    auto ref_moe = [&](const std::vector<float>& x, std::vector<double>& y, int* sel6, double* wt6) {
        y.assign(N, 0.0);
        double lg[NEXP], pr[NEXP], sb[NEXP];
        for (int e = 0; e < NEXP; ++e) {
            double s = 0.0;
            const float* we = &router[(size_t) e * N];
            for (int i = 0; i < N; ++i) s += (double) we[i] * (double) x[i];
            lg[e] = s;
            pr[e] = 1.0 / (1.0 + std::exp(-s));
            sb[e] = pr[e] + (double) bias[e];
        }
        int chosen[TOPK];
        double pv[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            int best = -1; double bv = -1e300;
            for (int e = 0; e < NEXP; ++e) if (sb[e] > bv) { bv = sb[e]; best = e; }
            chosen[k] = best; pv[k] = pr[best]; sb[best] = -1e300;
        }
        double sum = 0.0; for (int k = 0; k < TOPK; ++k) sum += pv[k];
        const double denom = sum < 6.103515625e-5 ? 6.103515625e-5 : sum;
        for (int k = 0; k < TOPK; ++k) { if (sel6) sel6[k] = chosen[k]; if (wt6) wt6[k] = pv[k] / denom * 2.5; }
        std::vector<double> u(C3_MO_FF);
        for (int k = 0; k < TOPK; ++k) {
            const int e = chosen[k];
            const float* we = &upf[(size_t) e * C3_MO_FF * N];
            for (int r = 0; r < C3_MO_FF; ++r) {
                double s = 0.0;
                const float* wr = we + (size_t) r * N;
                for (int i = 0; i < N; ++i) s += (double) wr[i] * (double) x[i];
                s = s > 0 ? s * s : 0.0;
                u[r] = s;
            }
            const float* wd = &dnf[(size_t) e * N * C3_MO_FF];
            const double wtk = pv[k] / denom * 2.5;
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                const float* wr = wd + (size_t) r * C3_MO_FF;
                for (int i = 0; i < C3_MO_FF; ++i) s += (double) wr[i] * u[i];
                y[(size_t) r] += wtk * s;
            }
        }
        // shared
        std::vector<double> us(C3_MO_SH);
        for (int r = 0; r < C3_MO_SH; ++r) {
            double s = 0.0;
            const float* wr = &shuf[(size_t) r * N];
            for (int i = 0; i < N; ++i) s += (double) wr[i] * (double) x[i];
            us[r] = s > 0 ? s * s : 0.0;
        }
        for (int r = 0; r < N; ++r) {
            double s = 0.0;
            const float* wr = &shdf[(size_t) r * C3_MO_SH];
            for (int i = 0; i < C3_MO_SH; ++i) s += (double) wr[i] * us[i];
            y[(size_t) r] += s;
        }
    };

    // ---- oracle dump (llama.cpp layer-1 router tensors on the short prompt) ----
    struct Rec { int id = -1, type = -1; int64_t ne[4] = {1, 1, 1, 1}; std::vector<uint8_t> data; };
    std::vector<Rec> recs;
    {
        std::FILE* f = std::fopen(argv[2], "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
        int nrec = 0;
        if (std::fread(&nrec, 4, 1, f) != 1) return 2;
        for (int i = 0; i < nrec; ++i) {
            Rec r;
            int64_t nb = 0;
            if (std::fread(&r.id, 4, 1, f) != 1 || std::fread(&r.type, 4, 1, f) != 1 || std::fread(r.ne, 8, 4, f) != 4 ||
                std::fread(&nb, 8, 1, f) != 1) { std::fprintf(stderr, "bad dump\n"); return 2; }
            r.data.resize((size_t) nb);
            if (std::fread(r.data.data(), 1, (size_t) nb, f) != (size_t) nb) { std::fprintf(stderr, "bad dump\n"); return 2; }
            recs.push_back(std::move(r));
        }
        std::fclose(f);
    }
    auto get_rec = [&](int id) -> const Rec& {
        for (const auto& r : recs) if (r.id == id) return r;
        std::fprintf(stderr, "dump: no record %d\n", id);
        std::exit(2);
    };
    const Rec& rx = get_rec(0);        // routed activation [2688, 6]
    const Rec& rlg = get_rec(1);       // logits [128, 6]
    const Rec& rtk = get_rec(2);       // top-k ids (view over the 128-wide argsort row) [128, 6]
    const Rec& rws = get_rec(3);       // weights_scaled [1, 6, 6]
    const Rec& rpr = get_rec(4);       // probs [128, 6]
    const int Tor = (int) rx.ne[1];    // 6 tokens
    if (Tor > TMAX) { std::fprintf(stderr, "dump has %d tokens > TMAX\n", Tor); return 2; }
    {
        const float* xa = (const float*) rx.data.data();
        CK(cudaMemcpy(d_x, xa, (size_t) Tor * N * 4, cudaMemcpyHostToDevice));
        k_c3_router_logits<<<dim3(NEXP, (unsigned) Tor), 256, 0, 0>>>(d_router, d_x, d_logits, Tor);
        k_c3_router_topk<<<(unsigned) Tor, 128, 0, 0>>>(d_logits, d_bias, d_sel, d_wt, d_probs, Tor);
        CK(cudaDeviceSynchronize());
        std::vector<float> lg((size_t) Tor * NEXP), pr((size_t) Tor * NEXP), wt((size_t) Tor * TOPK);
        std::vector<int> sel((size_t) Tor * TOPK);
        CK(cudaMemcpy(lg.data(), d_logits, lg.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pr.data(), d_probs, pr.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wt.data(), d_wt, wt.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sel.data(), d_sel, sel.size() * 4, cudaMemcpyDeviceToHost));
        // compare: logits, probs (llama ['128','6'] = e + 128*t), top-k ids (argsort view: row t at t*128, first 6),
        // weights_scaled (ne [1,6,6]: slot s + 6*t)
        // note: in this dump record 1 (logits) was overwritten by the probs record's src[0] (== probs in this
        // llama.cpp build), so the logits are compared against logit(probs) = log(p/(1-p)); the gating check is the
        // probs match, the top-6 and the weights
        double lg_n = 0, lg_e = 0, pr_e = 0; int id_diff = 0, set_diff = 0, wdiff_big = 0; double wmax = 0, w_n = 0;
        for (int t = 0; t < Tor; ++t) {
            for (int e = 0; e < NEXP; ++e) {
                const double pb = ((const float*) rpr.data.data())[e + NEXP * t];
                const double a = lg[(size_t) t * NEXP + e];
                const double b = std::log(pb / (1.0 - pb));     // logit(probs): informative only
                lg_n = std::fmax(lg_n, std::fabs(b)); lg_e = std::fmax(lg_e, std::fabs(a - b));
                const double pa = pr[(size_t) t * NEXP + e];
                pr_e = std::fmax(pr_e, std::fabs(pa - pb));
            }
            const int32_t* tk = (const int32_t*) rtk.data.data() + (size_t) t * 128;
            bool same_order = true;
            for (int s = 0; s < TOPK; ++s) {
                if (sel[(size_t) t * TOPK + s] != tk[s]) same_order = false;
                const double b = ((const float*) rws.data.data())[s + 6 * t];
                const double a = wt[(size_t) t * TOPK + s];
                wmax = std::fmax(wmax, std::fabs(a - b)); w_n = std::fmax(w_n, std::fabs(b));
                if (std::fabs(a - b) > 1e-5 * std::fmax(1.0, std::fabs(b))) ++wdiff_big;
            }
            if (!same_order) {
                // set compare
                int a6[TOPK], b6[TOPK];
                for (int s = 0; s < TOPK; ++s) { a6[s] = sel[(size_t) t * TOPK + s]; b6[s] = tk[s]; }
                for (int i = 0; i < TOPK; ++i) for (int j = i + 1; j < TOPK; ++j) {
                    if (a6[j] < a6[i]) std::swap(a6[i], a6[j]);
                    if (b6[j] < b6[i]) std::swap(b6[i], b6[j]);
                }
                bool same_set = true;
                for (int s = 0; s < TOPK; ++s) same_set = same_set && a6[s] == b6[s];
                if (!same_set) ++set_diff; else ++id_diff;   // order differs only
            }
        }
        std::printf("ORACLE layer 1, %d tokens: probs max abs %.2e (logits vs logit(probs) rel %.2e, informative), top-6: %d tokens differ in order only, %d differ as sets, weights max abs %.2e (max rel %.2e, %d over 1e-5)\n",
                    Tor, pr_e, lg_e / std::fmax(lg_n, 1e-30), id_diff, set_diff, wmax, wmax / std::fmax(w_n, 1e-30), wdiff_big);
        if (pr_e > 1e-5 || set_diff > 0 || wdiff_big > 0) pass = false;

        // (2) full block on the oracle activation vs fp64 (T = Tor)
        c3_moe(w, ws, d_x, d_y, Tor, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg((size_t) Tor * N);
        CK(cudaMemcpy(yg.data(), d_y, yg.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0, nrm = 0;
        for (int t = 0; t < Tor; ++t) {
            std::vector<float> xt(xa + (size_t) t * N, xa + (size_t) (t + 1) * N);
            std::vector<double> yr;
            ref_moe(xt, yr, nullptr, nullptr);
            for (int i = 0; i < N; ++i) {
                worst = std::fmax(worst, std::fabs((double) yg[(size_t) t * N + i] - yr[(size_t) i]));
                nrm = std::fmax(nrm, std::fabs(yr[(size_t) i]));
            }
        }
        std::printf("full block on the oracle activation: T=%d normwise vs fp64 %.2e\n", Tor, worst / std::fmax(nrm, 1e-30));
        if (worst / std::fmax(nrm, 1e-30) > 2e-5) pass = false;
    }

    // ---- (3) T = 1..16 random x: checksums; fp64 at T=1,4,16; bit-stable ----
    std::vector<float> hX((size_t) TMAX * N);
    for (auto& v : hX) v = rng.gauss();
    CK(cudaMemcpy(d_x, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
    for (int T = 1; T <= TMAX; ++T) {
        c3_moe(w, ws, d_x, d_y, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg((size_t) T * N);
        CK(cudaMemcpy(yg.data(), d_y, yg.size() * 4, cudaMemcpyDeviceToHost));
        const uint64_t c = fnv(yg.data(), yg.size());
        c3_moe(w, ws, d_x, d_y, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg2((size_t) T * N);
        CK(cudaMemcpy(yg2.data(), d_y, yg2.size() * 4, cudaMemcpyDeviceToHost));
        const bool stable = fnv(yg2.data(), yg2.size()) == c;
        double err = 0;
        const bool doref = (T == 1 || T == 4 || T == 16);
        if (doref) {
            double worst = 0, nrm = 0;
            for (int t = 0; t < T; ++t) {
                std::vector<float> xt(&hX[(size_t) t * N], &hX[(size_t) (t + 1) * N]);
                std::vector<double> yr;
                ref_moe(xt, yr, nullptr, nullptr);
                for (int i = 0; i < N; ++i) {
                    worst = std::fmax(worst, std::fabs((double) yg[(size_t) t * N + i] - yr[(size_t) i]));
                    nrm = std::fmax(nrm, std::fabs(yr[(size_t) i]));
                }
            }
            err = worst / std::fmax(nrm, 1e-30);
            if (err > 2e-5) pass = false;
        }
        if (!stable) pass = false;
        if (doref) std::printf("T=%2d  out %016llx  fp64 %.2e  %s\n", T, (unsigned long long) c, err, stable ? "stable" : "UNSTABLE");
        else std::printf("T=%2d  out %016llx  %s\n", T, (unsigned long long) c, stable ? "stable" : "UNSTABLE");
    }

    // ---- (4) timings ----
    auto time_it = [&](int T, int it) {
        c3_moe(w, ws, d_x, d_y, T, 0);
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < it; ++i) c3_moe(w, ws, d_x, d_y, T, 0);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        return ms * 1000.0 / it;
    };
    const double t1 = time_it(1, iters), t16 = time_it(16, iters / 4 + 1);
    std::printf("MoE block call: T=1 %.2f us, T=16 %.2f us (%.2f us a token at 16)\n", t1, t16, t16 / 16);
    std::printf("per token: 23 MoE blocks x %.2f us (T=1) = %.2f ms\n", t1, 23 * t1 / 1000.0);
    // per-kernel breakdown at T=1 (each launch timed alone, 50 launches)
    {
        c3_moe(w, ws, d_x, d_y, 1, 0);
        CK(cudaDeviceSynchronize());
#define C3MK(label, call) do { \
            cudaEvent_t a_, b_; CK(cudaEventCreate(&a_)); CK(cudaEventCreate(&b_)); \
            for (int q_ = 0; q_ < 5; ++q_) { call; } CK(cudaDeviceSynchronize()); \
            CK(cudaEventRecord(a_)); for (int q_ = 0; q_ < 50; ++q_) { call; } CK(cudaEventRecord(b_)); \
            CK(cudaEventSynchronize(b_)); float ms_ = 0; CK(cudaEventElapsedTime(&ms_, a_, b_)); \
            CK(cudaEventDestroy(a_)); CK(cudaEventDestroy(b_)); \
            std::printf("  kernel %-16s %8.2f us a launch\n", label, ms_ * 1000.0 / 50); } while (0)
        C3MK("router_logits", (k_c3_router_logits<<<dim3(NEXP, 1), 256, 0, 0>>>(w.router, d_x, ws.logits, 1)));
        C3MK("router_topk", (k_c3_router_topk<<<1, 128, 0, 0>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, 1)));
        C3MK("up_q5_1", (c3_gemv_v2<T_Q5_1>(w.up, ws.expert_up_stride, ws.sel, d_x, ws.up_out, C3_MO_FF, N, 1, 0, 1, 0)));
        C3MK("down_q8_0", (c3_gemv_v2<T_Q8_0>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out, N, C3_MO_FF, 1, 1, 0, 0)));
        C3MK("sh_up_q8_0", (c3_gemv_v2<T_Q8_0>(w.sh_up, 0, nullptr, d_x, ws.sh_up_out, C3_MO_SH, N, 1, 0, 1, 0)));
        C3MK("sh_down_q8_0", (c3_gemv_v2<T_Q8_0>(w.sh_down, 0, nullptr, ws.sh_up_out, ws.sh_out, N, C3_MO_SH, 1, 0, 0, 0)));
        C3MK("moe_sum", (k_c3_moe_sum<<<dim3((N + 255) / 256, 1), 256, 0, 0>>>(ws.wt, ws.dn_out, ws.sh_out, d_y, 1)));
#undef C3MK
    }
    // (5) c3_moe with the shared expert on a second stream (the engine's t_71b32e2b path) vs the sequential call
    {
        cudaStream_t s2 = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming));
        auto time_ref = [&](int it, bool streamed) {
            c3_moe(w, ws, d_x, d_y, 1, 0, streamed ? (void*) s2 : nullptr, streamed ? (void*) ev0 : nullptr,
                   streamed ? (void*) ev1 : nullptr);
            CK(cudaDeviceSynchronize());
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a));
            for (int i = 0; i < it; ++i)
                c3_moe(w, ws, d_x, d_y, 1, 0, streamed ? (void*) s2 : nullptr, streamed ? (void*) ev0 : nullptr,
                       streamed ? (void*) ev1 : nullptr);
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
            return ms * 1000.0 / it;
        };
        const double ts = time_ref(50, false), tst = time_ref(50, true);
        std::printf("c3_moe T=1: sequential %.2f us, shared-on-stream2 %.2f us (x%.2f)\n", ts, tst, ts / tst);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1)); CK(cudaStreamDestroy(s2));
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
