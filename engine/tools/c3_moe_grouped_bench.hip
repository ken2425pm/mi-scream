// c3_moe_grouped_bench.hip — the grouped MoE expert prompt GEMM (C3-9 item 3) on real blk.1 card-0 weights:
// c3_moe_prompt_grouped vs the decode-style c3_moe (per token, per slot gemvs), T = 8..128: agreement (normwise),
// checksums (bit-stable), the routing-table sanity (offsets sum, ppos permutation) and the timing.
//   bash engine/tools/build-c3-moe-grouped-bench.sh
//   ./c3_moe_grouped_bench ref/c3_moe_weights.bin [iters]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "c3_moe_grouped.cuh"

using namespace fnx;

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    uint64_t s = 0x5EED5EEDC3C3C3C3ull;
    uint64_t next() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    float gauss() { float a = 0; for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0)); return (a - 2.0f) * 0.8f; }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_moe_grouped_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static double nrm_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0, nrm = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        worst = std::fmax(worst, std::fabs((double) a[i] - (double) b[i]));
        nrm = std::fmax(nrm, std::fabs((double) b[i]));
    }
    return worst / std::fmax(nrm, 1e-30);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s ref/c3_moe_weights.bin [iters]\n", argv[0]); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 10;
    const int TMAX = 256;
    bool pass = true;
    Rng rng;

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
    // repack the row-major file blocks into the SoA expert-row layout (t_71b32e2b stage 3)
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
    float *d_router, *d_bias, *d_log, *d_pr, *d_wt, *d_upo, *d_dno, *d_shuo, *d_sho, *d_x, *d_y1, *d_y2;
    int* d_sel;
    uint8_t *d_up, *d_dn, *d_shu, *d_shd;
    CK(cudaMalloc(&d_router, router.size() * 4)); CK(cudaMemcpy(d_router, router.data(), router.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_bias, bias.size() * 4)); CK(cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_up, upS.size())); CK(cudaMemcpy(d_up, upS.data(), upS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dn, dnS.size())); CK(cudaMemcpy(d_dn, dnS.data(), dnS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shu, shuS.size())); CK(cudaMemcpy(d_shu, shuS.data(), shuS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shd, shdS.size())); CK(cudaMemcpy(d_shd, shdS.data(), shdS.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&d_y1, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&d_y2, (size_t) TMAX * N * 4));
    CK(cudaMalloc(&d_log, (size_t) TMAX * NEXP * 4));
    CK(cudaMalloc(&d_pr, (size_t) TMAX * NEXP * 4));
    CK(cudaMalloc(&d_sel, (size_t) TMAX * TOPK * 4));
    CK(cudaMalloc(&d_wt, (size_t) TMAX * TOPK * 4));
    CK(cudaMalloc(&d_upo, (size_t) TOPK * TMAX * C3_MO_FF * 4));
    CK(cudaMalloc(&d_dno, (size_t) TOPK * TMAX * N * 4));
    CK(cudaMalloc(&d_shuo, (size_t) TMAX * C3_MO_SH * 4));
    CK(cudaMalloc(&d_sho, (size_t) TMAX * N * 4));
    C3MoeW w;
    w.router = d_router; w.bias = d_bias; w.up = d_up; w.down = d_dn; w.down_type = T_Q8_0; w.down_row_bytes = C3_MO_DN_ROW_Q8_SOA;
    w.sh_up = d_shu; w.sh_down = d_shd;
    C3MoeWs ws;
    ws.logits = d_log; ws.probs = d_pr; ws.sel = d_sel; ws.wt = d_wt; ws.up_out = d_upo; ws.dn_out = d_dno;
    ws.sh_up_out = d_shuo; ws.sh_out = d_sho;
    ws.expert_up_stride = (size_t) C3_MO_FF * C3_MO_UP_ROW_SOA;
    ws.expert_dn_stride = (size_t) N * C3_MO_DN_ROW_Q8_SOA;
    C3MoeG g;
    {
        const size_t np = (size_t) TMAX * TOPK;
        int *d_off, *d_cur, *d_ptk, *d_pps; float *d_xp, *d_upg, *d_dng;
        CK(cudaMalloc(&d_off, (NEXP + 1) * 4)); CK(cudaMalloc(&d_cur, NEXP * 4));
        CK(cudaMalloc(&d_ptk, np * 4)); CK(cudaMalloc(&d_pps, np * 4));
        CK(cudaMalloc(&d_xp, np * N * 4)); CK(cudaMalloc(&d_upg, np * C3_MO_FF * 4)); CK(cudaMalloc(&d_dng, np * N * 4));
        g.off = d_off; g.cursor = d_cur; g.ptok = d_ptk; g.ppos = d_pps; g.xp = d_xp; g.upg = d_upg; g.dng = d_dng;
    }
    std::vector<float> hX((size_t) TMAX * N);
    for (auto& v : hX) v = rng.gauss();
    CK(cudaMemcpy(d_x, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));

    for (int T : {8, 16, 32, 64, 128, 256}) {
        c3_moe(w, ws, d_x, d_y1, T, 0);
        CK(cudaDeviceSynchronize());
        c3_moe_prompt_grouped(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y1((size_t) T * N), y2((size_t) T * N);
        CK(cudaMemcpy(y1.data(), d_y1, y1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y2.data(), d_y2, y2.size() * 4, cudaMemcpyDeviceToHost));
        const double diff = nrm_rel(y2, y1);
        // routing table sanity: offsets sum to 6T, ppos a permutation
        std::vector<int> off((size_t) NEXP + 1), ppos((size_t) T * TOPK);
        CK(cudaMemcpy(off.data(), g.off, off.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ppos.data(), g.ppos, ppos.size() * 4, cudaMemcpyDeviceToHost));
        bool perm = off[NEXP] == T * TOPK;
        std::vector<char> seen((size_t) T * TOPK, 0);
        for (int p = 0; p < T * TOPK && perm; ++p) { if (ppos[(size_t) p] < 0 || ppos[(size_t) p] >= T * TOPK || seen[(size_t) ppos[(size_t) p]]) perm = false; else seen[(size_t) ppos[(size_t) p]] = 1; }
        for (int e = 0; e <= NEXP && perm; ++e) if (off[(size_t) e] < 0 || off[(size_t) e] > T * TOPK) perm = false;
        // warp-per-row grouped variant: agreement vs decode, stability, timing
        c3_moe_prompt_grouped_w(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y4((size_t) T * N);
        CK(cudaMemcpy(y4.data(), d_y2, y4.size() * 4, cudaMemcpyDeviceToHost));
        const double diffw = nrm_rel(y4, y1);
        c3_moe_prompt_grouped_w(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y5((size_t) T * N);
        CK(cudaMemcpy(y5.data(), d_y2, y5.size() * 4, cudaMemcpyDeviceToHost));
        const bool stablew = fnv(y4.data(), y4.size()) == fnv(y5.data(), y5.size());
        // stability of the tiled grouped path
        c3_moe_prompt_grouped(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y3((size_t) T * N);
        CK(cudaMemcpy(y3.data(), d_y2, y3.size() * 4, cudaMemcpyDeviceToHost));
        const bool stable = fnv(y2.data(), y2.size()) == fnv(y3.data(), y3.size());
        if (diff > 2e-5 || diffw > 2e-5 || !perm || !stable || !stablew) pass = false;
        // timings
        auto time_it = [&](int which, int it) {
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < it; ++i) {
                if (which == 0) c3_moe(w, ws, d_x, d_y1, T, 0);
                else if (which == 1) c3_moe_prompt_grouped(w, ws, g, d_x, d_y2, T, 0);
                else c3_moe_prompt_grouped_w(w, ws, g, d_x, d_y2, T, 0);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            return ms * 1000.0 / it;
        };
        // adaptive p8 kernel: bitwise same as p4 (checksum), timing
        c3_moe_prompt_grouped_w8(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y6((size_t) T * N);
        CK(cudaMemcpy(y6.data(), d_y2, y6.size() * 4, cudaMemcpyDeviceToHost));
        const bool p8same = fnv(y6.data(), y6.size()) == fnv(y4.data(), y4.size());
        const double diffp8 = nrm_rel(y6, y4);
        if (diffp8 > 2e-5) pass = false;
        const int it = T >= 128 ? (iters / 3 + 1) : (T >= 64 ? (iters / 2 + 1) : iters);
        const double td = time_it(0, it), tg = time_it(1, it), tw = time_it(2, it);
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int q = 0; q < 2; ++q) c3_moe_prompt_grouped_w8(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < it; ++i) c3_moe_prompt_grouped_w8(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms8 = 0; CK(cudaEventElapsedTime(&ms8, e0, e1));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        const double t8 = ms8 * 1000.0 / it;
        std::printf("T=%3d  tile %.2e warp %.2e (vs decode) tables %s warp-chk %016llx %s | decode %8.1f us  tile-grp %8.1f us x%.2f  warp-grp %8.1f us x%.2f  p8 %8.1f us x%.2f bitwise=%s\n",
                    T, diff, diffw, perm ? "ok" : "BAD", (unsigned long long) fnv(y4.data(), y4.size()),
                    stablew ? "stable" : "UNSTABLE", td, tg, td / tg, tw, td / tw, t8, td / t8, p8same ? "yes" : "no");
        // pipelined p8b: bitwise vs p8 + timing
        c3_moe_prompt_grouped_w8b(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y7((size_t) T * N);
        CK(cudaMemcpy(y7.data(), d_y2, y7.size() * 4, cudaMemcpyDeviceToHost));
        const bool p8bsame = fnv(y7.data(), y7.size()) == fnv(y6.data(), y6.size());
        if (!p8bsame) { float mx = 0; for (size_t i = 0; i < y7.size(); ++i) mx = std::fmax(mx, std::fabs(y7[i] - y6[i])); std::printf("p8b differs from p8 maxdiff %.3g\n", mx); }
        cudaEvent_t e2, e3; CK(cudaEventCreate(&e2)); CK(cudaEventCreate(&e3));
        for (int q = 0; q < 2; ++q) c3_moe_prompt_grouped_w8b(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e2));
        for (int i = 0; i < it; ++i) c3_moe_prompt_grouped_w8b(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaEventRecord(e3)); CK(cudaEventSynchronize(e3));
        float ms8b = 0; CK(cudaEventElapsedTime(&ms8b, e2, e3));
        CK(cudaEventDestroy(e2)); CK(cudaEventDestroy(e3));
        const double t8b = ms8b * 1000.0 / it;
        std::printf("       p8b %8.1f us (x%.2f vs p8) bitwise_p8=%s\n", t8b, t8 / t8b, p8bsame ? "yes" : "NO");
        if (!p8bsame) pass = false;
        // 64-row tile, 2 rows a thread (p8c): bitwise vs p8b + timing
        c3_moe_prompt_grouped_w8c(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y8((size_t) T * N);
        CK(cudaMemcpy(y8.data(), d_y2, y8.size() * 4, cudaMemcpyDeviceToHost));
        const bool p8csame = fnv(y8.data(), y8.size()) == fnv(y7.data(), y7.size());
        if (!p8csame) { float mx = 0; for (size_t i = 0; i < y8.size(); ++i) mx = std::fmax(mx, std::fabs(y8[i] - y7[i])); std::printf("p8c differs from p8b maxdiff %.3g\n", mx); }
        cudaEvent_t e4, e5; CK(cudaEventCreate(&e4)); CK(cudaEventCreate(&e5));
        for (int q = 0; q < 2; ++q) c3_moe_prompt_grouped_w8c(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e4));
        for (int i = 0; i < it; ++i) c3_moe_prompt_grouped_w8c(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaEventRecord(e5)); CK(cudaEventSynchronize(e5));
        float ms8c = 0; CK(cudaEventElapsedTime(&ms8c, e4, e5));
        CK(cudaEventDestroy(e4)); CK(cudaEventDestroy(e5));
        const double t8c = ms8c * 1000.0 / it;
        std::printf("       p8c %8.1f us (x%.2f vs p8b) bitwise_p8b=%s\n", t8c, t8b / t8c, p8csame ? "yes" : "NO");
        if (!p8csame) pass = false;
    }
    // per-kernel breakdown of c3_moe_prompt_grouped_w at T=64 (each launch timed alone)
    {
        const int T = 64;
        c3_moe_prompt_grouped_w(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        const int np = T * TOPK;
#define G3MK(label, it, call) do { \
            cudaEvent_t a_, b_; CK(cudaEventCreate(&a_)); CK(cudaEventCreate(&b_)); \
            for (int q_ = 0; q_ < 3; ++q_) { call; } CK(cudaDeviceSynchronize()); \
            CK(cudaEventRecord(a_)); for (int q_ = 0; q_ < it; ++q_) { call; } CK(cudaEventRecord(b_)); \
            CK(cudaEventSynchronize(b_)); float ms_ = 0; CK(cudaEventElapsedTime(&ms_, a_, b_)); \
            CK(cudaEventDestroy(a_)); CK(cudaEventDestroy(b_)); \
            std::printf("  grow T=64 %-16s %8.1f us a launch\n", label, ms_ * 1000.0 / it); } while (0)
        G3MK("router_pgemm", 50, (c3_pgemm(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, d_x, ws.logits, T, 0)));
        G3MK("router_topk", 50, (k_c3_router_topk<<<(unsigned) T, 128, 0, 0>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T)));
        G3MK("route_tables", 50, (k_c3_route_tables<<<1, 128, 0, 0>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos)));
        G3MK("gather_rows", 30, (k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, 0>>>(d_x, g.ptok, g.xp, N)));
        G3MK("p4_up_q5_1", 20, (k_c3_moe_p4<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, 0>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp, g.upg, C3_MO_FF, N, 1)));
        G3MK("p4_down_q8_0", 20, (k_c3_moe_p4<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, 0>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg, g.dng, N, C3_MO_FF, 0)));
        G3MK("sh_up_pg16", 30, (c3_pgemm16(T_Q8_0, w.sh_up, (size_t) N / 32 * 34, C3_MO_SH, N, d_x, ws.sh_up_out, T, 1, 0)));
        G3MK("sh_down_pg16", 30, (c3_pgemm16(T_Q8_0, w.sh_down, (size_t) C3_MO_SH / 32 * 34, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, 0)));
        G3MK("sum_ppos", 50, (k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, 0>>>(ws.wt, g.dng, ws.sh_out, g.ppos, d_y2, T)));
        G3MK("p8_up_q5_1", 20, (k_c3_moe_p8<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, 0>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp, g.upg, C3_MO_FF, N, 1)));
        G3MK("p8_down_q8_0", 20, (k_c3_moe_p8<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, 0>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg, g.dng, N, C3_MO_FF, 0)));
        G3MK("p8b_up_q5_1", 20, (k_c3_moe_p8b<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, 0>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp, g.upg, C3_MO_FF, N, 1)));
        G3MK("p8b_down_q8_0", 20, (k_c3_moe_p8b<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, 0>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg, g.dng, N, C3_MO_FF, 0)));
#undef G3MK
    }
    // per-kernel breakdown at T=256 (real chunk): p8 vs p8b routed kernels + the other MoE kernels
    {
        const int T = 256;
        c3_moe_prompt_grouped_w8(w, ws, g, d_x, d_y2, T, 0);
        CK(cudaDeviceSynchronize());
        const int np = T * TOPK;
#define G4MK(label, it, call) do { \
            cudaEvent_t a_, b_; CK(cudaEventCreate(&a_)); CK(cudaEventCreate(&b_)); \
            for (int q_ = 0; q_ < 2; ++q_) { call; } CK(cudaDeviceSynchronize()); \
            CK(cudaEventRecord(a_)); for (int q_ = 0; q_ < it; ++q_) { call; } CK(cudaEventRecord(b_)); \
            CK(cudaEventSynchronize(b_)); float ms_ = 0; CK(cudaEventElapsedTime(&ms_, a_, b_)); \
            CK(cudaEventDestroy(a_)); CK(cudaEventDestroy(b_)); \
            std::printf("  T=256 %-16s %8.1f us a launch\n", label, ms_ * 1000.0 / it); } while (0)
        G4MK("router_pg", 20, (c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, d_x, ws.logits, T, 0, 0)));
        G4MK("topk", 20, (k_c3_router_topk<<<(unsigned) T, 128, 0, 0>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T)));
        G4MK("route_tables", 20, (k_c3_route_tables<<<1, 128, 0, 0>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos)));
        G4MK("gather_rows", 10, (k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, 0>>>(d_x, g.ptok, g.xp, N)));
        G4MK("p8_up", 10, (k_c3_moe_p8<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, 0>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp, g.upg, C3_MO_FF, N, 1)));
        G4MK("p8_down", 10, (k_c3_moe_p8<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, 0>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg, g.dng, N, C3_MO_FF, 0)));
        G4MK("p8b_up", 10, (k_c3_moe_p8b<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, 0>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp, g.upg, C3_MO_FF, N, 1)));
        G4MK("p8b_down", 10, (k_c3_moe_p8b<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, 0>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg, g.dng, N, C3_MO_FF, 0)));
        G4MK("p8c_up", 10, (k_c3_moe_p8c<T_Q5_1><<<dim3((C3_MO_FF + 63) / 64, NEXP), 128, 0, 0>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp, g.upg, C3_MO_FF, N, 1)));
        G4MK("p8c_down", 10, (k_c3_moe_p8c<T_Q8_0><<<dim3((N + 63) / 64, NEXP), 128, 0, 0>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg, g.dng, N, C3_MO_FF, 0)));
        G4MK("sh_up_pg16", 20, (c3_pgemm16(T_Q8_0, w.sh_up, (size_t) N / 32 * 34, C3_MO_SH, N, d_x, ws.sh_up_out, T, 1, 0)));
        G4MK("sh_down_pg16", 20, (c3_pgemm16(T_Q8_0, w.sh_down, (size_t) C3_MO_SH / 32 * 34, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, 0)));
        G4MK("sum_ppos", 50, (k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, 0>>>(ws.wt, g.dng, ws.sh_out, g.ppos, d_y2, T)));
#undef G4MK
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
