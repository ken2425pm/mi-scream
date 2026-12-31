// c3_mamba_bench.hip — the Mamba-2 mixer of the Cascade-3 path on its own (C3-5).
//
//   bash engine/tools/build-c3-mamba-bench.sh
//   ./c3_mamba_bench weights.bin [iters]
//
// weights.bin: blk.0 and blk.2 of the GGUF, card-0 slices (mk_c3_mamba_weights.py). Prints: for T = 1..16 the FNV-1a
// 64 checksums of out / final state / conv state (new files; a re-run must reproduce them), the normwise error
// against a fp64 reference of the same formulas, a 64-token run in 4 chunks of 16 vs one call (bit-identical), and
// timings at T=1 and T=16 plus the per-token cost of 23 Mamba-2 layers.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "c3_mamba.cuh"

using namespace fnx;

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    uint64_t s = 0x5EED5EEDC3C3C3C3ull;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float gauss() {   // sum of 4 uniforms - 2: roughly N(0, 1/3)
        float a = 0.f;
        for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0));
        return (a - 2.0f) * 0.8f;
    }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_mamba_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

struct W {
    std::vector<float> cw, cb, A, D, dtb, nw;   // per block: 3072*4, 3072, 32, 32, 32, 2048
};
static std::vector<W> load_w(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "c3_mamba_bench: cannot open %s\n", path); std::exit(1); }
    std::vector<W> blocks(2);
    for (auto& b : blocks) {
        b.cw.resize(C3_MB_CONVCH * 4); b.cb.resize(C3_MB_CONVCH); b.A.resize(C3_MB_HEADS); b.D.resize(C3_MB_HEADS);
        b.dtb.resize(C3_MB_HEADS); b.nw.resize(C3_MB_GROUPS * C3_MB_GRP_HEADS * HS);
        for (auto* v : {&b.cw, &b.cb, &b.A, &b.D, &b.dtb, &b.nw}) {
            if (std::fread(v->data(), 4, v->size(), f) != v->size()) { std::fprintf(stderr, "c3_mamba_bench: short weights\n"); std::exit(1); }
        }
    }
    std::fclose(f);
    return blocks;
}

// fp64 reference of the same formulas (conv+silu, dt softplus, SSM step, D, gate, group RMSNorm), state carried.
struct RefState { std::vector<double> S, CS; };
static void ref_mamba(const W& w, const std::vector<float>& U, RefState& st, std::vector<double>& out,
                      int T0, int T, float eps) {
    const int H = C3_MB_HEADS, HD = HS, DS = SSM_STATE, VB = C3_MB_CONVCH, XP = C3_MB_X;
    std::vector<double> xbc((size_t) T * VB), y((size_t) T * XP);
    for (int t = 0; t < T; ++t) {
        const int tt = T0 + t;
        for (int c = 0; c < VB; ++c) {
            const double u = U[(size_t) tt * C3_MB_DPROJ + XP + c];
            double acc = (double) w.cb[c];
            for (int k = 0; k < 4; ++k) {
                const double win = k < 3 ? st.CS[(size_t) c * 3 + k] : u;
                acc += (double) w.cw[(size_t) c * 4 + k] * win;
            }
            xbc[(size_t) t * VB + c] = acc / (1.0 + std::exp(-acc));
        }
        for (int c = 0; c < VB; ++c) {
            st.CS[(size_t) c * 3 + 0] = st.CS[(size_t) c * 3 + 1];
            st.CS[(size_t) c * 3 + 1] = st.CS[(size_t) c * 3 + 2];
            st.CS[(size_t) c * 3 + 2] = U[(size_t) tt * C3_MB_DPROJ + XP + c];
        }
    }
    // the state must be kept per-CS (one vector per channel for the history; here CS lives in the first of st)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const int g = h / C3_MB_GRP_HEADS;
            const double dtz = (double) U[(size_t) (T0 + t) * C3_MB_DPROJ + XP + VB + h] + (double) w.dtb[h];
            const double dtp = dtz > 20.0 ? dtz : std::log1p(std::exp(dtz));
            const double dA = std::exp(dtp * (double) w.A[h]);
            double* S = &st.S[(size_t) h * HD * DS];
            for (int i = 0; i < HD; ++i) {
                const double xdt = dtp * (double) xbc[(size_t) t * VB + h * HD + i];
                double acc = 0.0;
                for (int j = 0; j < DS; ++j) {
                    const double bj = (double) xbc[(size_t) t * VB + XP + g * DS + j];
                    const double cj = (double) xbc[(size_t) t * VB + XP + C3_MB_BC + g * DS + j];
                    S[i * DS + j] = S[i * DS + j] * dA + xdt * bj;
                    acc += S[i * DS + j] * cj;
                }
                y[(size_t) t * XP + h * HD + i] = acc + (double) w.D[h] * (double) xbc[(size_t) t * VB + h * HD + i];
            }
        }
    }
    out.assign((size_t) T * XP, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < C3_MB_GROUPS; ++g) {
            const int W5 = C3_MB_GRP_HEADS * HS;
            double sq = 0.0;
            std::vector<double> gv((size_t) W5);
            for (int j = 0; j < W5; ++j) {
                const double zv = (double) U[(size_t) (T0 + t) * C3_MB_DPROJ + g * W5 + j];
                gv[(size_t) j] = y[(size_t) t * XP + g * W5 + j] * (zv / (1.0 + std::exp(-zv)));
                sq += gv[(size_t) j] * gv[(size_t) j];
            }
            const double inv = 1.0 / std::sqrt(sq / (double) W5 + (double) eps);
            for (int j = 0; j < W5; ++j)
                out[(size_t) t * XP + g * W5 + j] = gv[(size_t) j] * inv * (double) w.nw[(size_t) g * W5 + j];
        }
    }
}
static double nrm_rel(const std::vector<float>& got, const std::vector<double>& ref) {
    double nrm = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        nrm = std::fmax(nrm, std::fabs(ref[i]));
        mx = std::fmax(mx, std::fabs((double) got[i] - ref[i]));
    }
    return mx / std::fmax(nrm, 1e-30);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s weights.bin [iters]\n", argv[0]); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    const auto w = load_w(argv[1]);
    const int MAXT = 256;
    Rng rng;
    std::vector<float> hU((size_t) MAXT * C3_MB_DPROJ);
    for (auto& v : hU) v = rng.gauss();
    const float eps = 1e-5f;
    bool pass = true;

    // device buffers
    float *dU, *dS, *dCS, *dX, *dY, *dO;
    CK(cudaMalloc(&dU, hU.size() * 4));
    CK(cudaMemcpy(dU, hU.data(), hU.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dS, (size_t) C3_MB_HEADS * HS * SSM_STATE * 4));
    CK(cudaMalloc(&dCS, (size_t) C3_MB_CONVCH * 3 * 4));
    CK(cudaMalloc(&dX, (size_t) MAXT * C3_MB_CONVCH * 4));
    CK(cudaMalloc(&dY, (size_t) MAXT * C3_MB_X * 4));
    CK(cudaMalloc(&dO, (size_t) MAXT * C3_MB_X * 4));
    struct DW { float *cw, *cb, *A, *D, *dtb, *nw; };
    DW dw[2];
    for (int b = 0; b < 2; ++b) {
        CK(cudaMalloc(&dw[b].cw, w[b].cw.size() * 4)); CK(cudaMemcpy(dw[b].cw, w[b].cw.data(), w[b].cw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dw[b].cb, w[b].cb.size() * 4)); CK(cudaMemcpy(dw[b].cb, w[b].cb.data(), w[b].cb.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dw[b].A, w[b].A.size() * 4)); CK(cudaMemcpy(dw[b].A, w[b].A.data(), w[b].A.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dw[b].D, w[b].D.size() * 4)); CK(cudaMemcpy(dw[b].D, w[b].D.data(), w[b].D.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dw[b].dtb, w[b].dtb.size() * 4)); CK(cudaMemcpy(dw[b].dtb, w[b].dtb.data(), w[b].dtb.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dw[b].nw, w[b].nw.size() * 4)); CK(cudaMemcpy(dw[b].nw, w[b].nw.data(), w[b].nw.size() * 4, cudaMemcpyHostToDevice));
    }
    const size_t nout = (size_t) MAXT * C3_MB_X, nS = (size_t) C3_MB_HEADS * HS * SSM_STATE, nCS = (size_t) C3_MB_CONVCH * 3;
    std::vector<float> hO(nout), hS(nS), hCS(nCS);
    std::vector<uint64_t> prev[3];

    // --- T = 1..16: checksums, fp64 error, bit-stability ---
    for (int T = 1; T <= 16; ++T, prev[0].clear()) {
        CK(cudaMemset(dS, 0, nS * 4)); CK(cudaMemset(dCS, 0, nCS * 4));
        c3_mamba(dU, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw, dS, dCS, dX, dY, dO, T, eps, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hO.data(), dO, (size_t) T * C3_MB_X * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hS.data(), dS, nS * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hCS.data(), dCS, nCS * 4, cudaMemcpyDeviceToHost));
        const uint64_t c0 = fnv(hO.data(), (size_t) T * C3_MB_X), c1 = fnv(hS.data(), nS), c2 = fnv(hCS.data(), nCS);
        // fp64 reference from zero state
        RefState st;
        st.S.assign(nS, 0.0); st.CS.assign(nCS, 0.0);
        std::vector<double> ref;
        ref_mamba(w[0], hU, st, ref, 0, T, eps);
        std::vector<float> cut(hO.begin(), hO.begin() + (size_t) T * C3_MB_X);
        const double err = nrm_rel(cut, ref);
        // second run: same checksums?
        CK(cudaMemset(dS, 0, nS * 4)); CK(cudaMemset(dCS, 0, nCS * 4));
        c3_mamba(dU, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw, dS, dCS, dX, dY, dO, T, eps, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hO.data(), dO, (size_t) T * C3_MB_X * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hS.data(), dS, nS * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hCS.data(), dCS, nCS * 4, cudaMemcpyDeviceToHost));
        const bool stable = fnv(hO.data(), (size_t) T * C3_MB_X) == c0 && fnv(hS.data(), nS) == c1 && fnv(hCS.data(), nCS) == c2;
        if (!stable || err > 5e-5) pass = false;
        std::printf("T=%2d  out %016llx  state %016llx  cs %016llx  fp64 %.2e  %s\n", T,
                    (unsigned long long) c0, (unsigned long long) c1, (unsigned long long) c2, err, stable ? "stable" : "UNSTABLE");
    }

    // --- 64 tokens: one call vs 4 chunks of 16, state + conv state carried; bit-identical, and vs fp64 ---
    {
        float *dS2, *dCS2, *dO2;
        CK(cudaMalloc(&dS2, nS * 4)); CK(cudaMalloc(&dCS2, nCS * 4)); CK(cudaMalloc(&dO2, (size_t) MAXT * C3_MB_X * 4));
        CK(cudaMemset(dS, 0, nS * 4)); CK(cudaMemset(dCS, 0, nCS * 4));
        c3_mamba(dU, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw, dS, dCS, dX, dY, dO, 64, eps, 0);
        CK(cudaMemset(dS2, 0, nS * 4)); CK(cudaMemset(dCS2, 0, nCS * 4));
        std::vector<float> ho(64ull * C3_MB_X), hc(64ull * C3_MB_X);
        for (int k = 0; k < 4; ++k) {
            c3_mamba(dU + (size_t) k * 16 * C3_MB_DPROJ, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw,
                     dS2, dCS2, dX, dY, dO2, 16, eps, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hc.data() + (size_t) k * 16 * C3_MB_X, dO2, (size_t) 16 * C3_MB_X * 4, cudaMemcpyDeviceToHost));
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(ho.data(), dO, ho.size() * 4, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < ho.size(); ++i) diff += ho[i] != hc[i];
        RefState st;
        st.S.assign(nS, 0.0); st.CS.assign(nCS, 0.0);
        std::vector<double> ref;
        ref_mamba(w[0], hU, st, ref, 0, 64, eps);
        const double err = nrm_rel(ho, ref);
        if (diff || err > 5e-5) pass = false;
        std::printf("64 tokens: chunks of 16 vs one call: %zu of %zu outputs differ; fp64 %.2e\n", diff, ho.size(), err);
        CK(cudaFree(dS2)); CK(cudaFree(dCS2)); CK(cudaFree(dO2));
    }

    // --- timings (block 0: one of the 23 Mamba-2 layers) ---
    auto time_it = [&](int T, int it) {
        CK(cudaMemset(dS, 0, nS * 4)); CK(cudaMemset(dCS, 0, nCS * 4));
        for (int i = 0; i < 5; ++i)
            c3_mamba(dU, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw, dS, dCS, dX, dY, dO, T, eps, 0);
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < it; ++i)
            c3_mamba(dU, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw, dS, dCS, dX, dY, dO, T, eps, 0);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        return ms * 1000.0 / it;
    };
    const double t1 = time_it(1, iters), t16 = time_it(16, iters / 4 + 1);
    std::printf("Mamba-2 call: T=1 %6.2f us, T=16 %6.2f us (%.2f us a token at 16)\n", t1, t16, t16 / 16);
    std::printf("per token: 23 Mamba-2 layers x %.2f us (T=1) = %.2f ms\n", t1, 23 * t1 / 1000.0);
    {
        // T=256: whole-call timing, per-kernel breakdown, and parallel-conv checksum vs sequential at T=64/256
        const int T = 256;
        const double t256 = time_it(T, 4);
        std::printf("Mamba-2 call: T=256 %8.1f us (%.2f us a token)\n", t256, t256 / T);
        auto tk = [&](auto fn, int it) {
            cudaEvent_t a, c; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&c));
            fn(); CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(a)); for (int i = 0; i < it; ++i) fn(); CK(cudaEventRecord(c));
            CK(cudaEventSynchronize(c)); float ms = 0; CK(cudaEventElapsedTime(&ms, a, c));
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(c));
            return ms * 1000.0 / it;
        };
        const double kc = tk([&]() { k_c3_mamba_conv<<<(C3_MB_CONVCH + 255) / 256, 256, 0, 0>>>(dU, dw[0].cw, dw[0].cb, dCS, dX, T, nullptr); }, 20);
        const double kcp = tk([&]() { k_c3_mamba_conv_p<<<dim3((unsigned) T, (C3_MB_CONVCH + 255) / 256), 256, 0, 0>>>(dU, dw[0].cw, dw[0].cb, dCS, dX, T, nullptr); }, 20);
        const double ksc = tk([&]() { k_c3_mamba_scan<<<C3_MB_HEADS, 256, 0, 0>>>(dU, dX, dw[0].A, dw[0].D, dw[0].dtb, dS, dY, T, nullptr); }, 20);
        const double kscp = tk([&]() { k_c3_mamba_scan_p<<<C3_MB_HEADS, 256, 0, 0>>>(dU, dX, dw[0].A, dw[0].D, dw[0].dtb, dS, dY, T, nullptr); }, 20);
        const double ksc5 = tk([&]() { k_c3_mamba_scan_w512<<<C3_MB_HEADS, 512, 0, 0>>>(dU, dX, dw[0].A, dw[0].D, dw[0].dtb, dS, dY, T, nullptr); }, 20);
        std::printf("  T=256 scan variants: scan %7.1f us  scan_p %7.1f us  scan_w512 %7.1f us\n", ksc, kscp, ksc5);
        // scan timing vs T (scaling check): T=1/16/64/256
        for (int Ts : {1, 16, 64, 256}) {
            const double u = tk([&]() { k_c3_mamba_scan<<<C3_MB_HEADS, 256, 0, 0>>>(dU, dX, dw[0].A, dw[0].D, dw[0].dtb, dS, dY, Ts, nullptr); }, 20);
            std::printf("    scan T=%3d: %8.1f us (%.2f us a token)\n", Ts, u, u / Ts);
        }
        const double knm = tk([&]() { k_c3_mamba_norm<<<dim3((unsigned) T, C3_MB_GROUPS), 256, 0, 0>>>(dU, dY, dw[0].nw, dO, T, eps); }, 20);
        std::printf("  T=256 kernels: conv seq %7.1f us  conv_p %7.1f us  scan %7.1f us  norm %7.1f us\n", kc, kcp, ksc, knm);
        // bitwise: sequential conv (old kernel) vs c3_mamba's T>=32 path at T=256
        CK(cudaMemset(dS, 0, nS * 4)); CK(cudaMemset(dCS, 0, nCS * 4));
        c3_mamba(dU, dw[0].cw, dw[0].cb, dw[0].A, dw[0].D, dw[0].dtb, dw[0].nw, dS, dCS, dX, dY, dO, T, eps, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> o1((size_t) T * C3_MB_X), cs1(nCS), s1(nS);
        CK(cudaMemcpy(o1.data(), dO, o1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cs1.data(), dCS, nCS * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1.data(), dS, nS * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemset(dS, 0, nS * 4)); CK(cudaMemset(dCS, 0, nCS * 4));
        // old path: sequential conv
        k_c3_mamba_conv<<<(C3_MB_CONVCH + 255) / 256, 256, 0, 0>>>(dU, dw[0].cw, dw[0].cb, dCS, dX, T, nullptr);
        k_c3_mamba_scan<<<C3_MB_HEADS, 256, 0, 0>>>(dU, dX, dw[0].A, dw[0].D, dw[0].dtb, dS, dY, T, nullptr);
        k_c3_mamba_norm<<<dim3((unsigned) T, C3_MB_GROUPS), 256, 0, 0>>>(dU, dY, dw[0].nw, dO, T, eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> o2((size_t) T * C3_MB_X), cs2(nCS), s2(nS);
        CK(cudaMemcpy(o2.data(), dO, o2.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cs2.data(), dCS, nCS * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s2.data(), dS, nS * 4, cudaMemcpyDeviceToHost));
        const bool eq = fnv(o1.data(), o1.size()) == fnv(o2.data(), o2.size()) && fnv(cs1.data(), cs1.size()) == fnv(cs2.data(), cs2.size());
        std::printf("  T=256 conv_p path == sequential path (out+CS) bitwise=%s\n", eq ? "yes" : "NO");
        if (!eq) pass = false;
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
