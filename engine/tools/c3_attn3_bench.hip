// c3_attn3_bench.hip — the query-tiled prompt attention (t_9d5f19bd: TQ=8 rows a block, TK=32 keys staged in
// shared, lane = key). Gates: T=1..16 at pos0=300 vs fp64 over the dequantized KV; edge n_kv 1/31/32/33/300/4096
// (T=1) and T=2 straddling a key tile; T=64 at pos0=300 vs fp64; bit-stable checksums; timings T=64 at
// n_kv 4096/16384/32768 and T=16 at 4096 against the v2 decode kernel (decode2+merge) on the same buffers.
//   bash engine/tools/build-c3-attn3-bench.sh
//   ./c3_attn3_bench [iters]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "c3_attn.cuh"

using namespace fnx;

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    uint64_t s = 0x5EED5EEDA77AA77Bull;
    uint64_t next() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    float gauss() { float a = 0; for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0)); return (a - 2.0f) * 0.8f; }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_attn3_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float half_to_f32(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }

static int pick_split(int T, int nkv) {
    int split = 128 / (T * C3_AT_HEADS);
    if (split < 1) split = 1;
    if (split > C3_AT_SPLIT) split = C3_AT_SPLIT;
    const int cap = nkv / 256;
    if (split > cap) split = cap < 1 ? 1 : cap;
    return split;
}

static void ref_attn(const std::vector<float>& q, const std::vector<float>& Kdq, const std::vector<float>& Vdq,
                     std::vector<double>& out, int pos0, int T) {
    const int HD = 128, H = 16;
    out.assign((size_t) T * H * HD, 0.0);
    for (int t = 0; t < T; ++t) {
        const int nkv = pos0 + t + 1;
        for (int h = 0; h < H; ++h) {
            const float* qh = &q[((size_t) t * H + h) * HD];
            std::vector<double> sc((size_t) nkv);
            double mx = -1e300;
            for (int j = 0; j < nkv; ++j) {
                const float* kj = &Kdq[(size_t) j * HD];
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += (double) qh[d] * (double) kj[d];
                sc[(size_t) j] = dot / std::sqrt(128.0);
                if (sc[(size_t) j] > mx) mx = sc[(size_t) j];
            }
            std::vector<double> acc((size_t) HD, 0.0);
            double sum = 0.0;
            for (int j = 0; j < nkv; ++j) {
                const double p = std::exp(sc[(size_t) j] - mx);
                sum += p;
                const float* vj = &Vdq[(size_t) j * HD];
                for (int d = 0; d < HD; ++d) acc[(size_t) d] += p * (double) vj[d];
            }
            for (int d = 0; d < HD; ++d) out[((size_t) t * H + h) * HD + d] = acc[(size_t) d] / sum;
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
    const int iters = argc > 1 ? std::atoi(argv[1]) : 10;
    const int MAXN = 32768 + 256, TMAX = 256, N0 = 300;
    Rng rng;
    bool pass = true;
    int8_t *dK, *dV; uint16_t *dKS, *dVS;
    CK(cudaMalloc(&dK, (size_t) MAXN * 128)); CK(cudaMalloc(&dV, (size_t) MAXN * 128));
    CK(cudaMalloc(&dKS, (size_t) MAXN * 4 * 2)); CK(cudaMalloc(&dVS, (size_t) MAXN * 4 * 2));
    float *dQ, *dKF, *dVF, *dO, *dWork;
    CK(cudaMalloc(&dQ, (size_t) TMAX * C3_AT_QW * 4));
    CK(cudaMalloc(&dKF, (size_t) MAXN * 128 * 4));
    CK(cudaMalloc(&dVF, (size_t) MAXN * 128 * 4));
    CK(cudaMalloc(&dO, (size_t) TMAX * C3_AT_QW * 4));
    CK(cudaMalloc(&dWork, (size_t) C3_AT_SPLIT * TMAX * C3_AT_HEADS * C3_AT_PLEN * 4));

    // --- 1) T=1..16 at pos0=300 through c3_attn3 vs fp64 ---
    {
        const int NN = N0 + TMAX + 16;
        std::vector<float> Kh((size_t) NN * 128), Vh((size_t) NN * 128);
        for (auto& x : Kh) x = rng.gauss();
        for (auto& x : Vh) x = rng.gauss();
        CK(cudaMemcpy(dKF, Kh.data(), Kh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dVF, Vh.data(), Vh.size() * 4, cudaMemcpyHostToDevice));
        k_c3_kv_write<<<dim3(NN, 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, 0, NN);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> Kq((size_t) NN * 128), Vq((size_t) NN * 128);
        std::vector<uint16_t> KSq((size_t) NN * 4), VSq((size_t) NN * 4);
        CK(cudaMemcpy(Kq.data(), dK, Kq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Vq.data(), dV, Vq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(KSq.data(), dKS, KSq.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(VSq.data(), dVS, VSq.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> Kdq((size_t) NN * 128), Vdq((size_t) NN * 128);
        for (int j = 0; j < NN; ++j)
            for (int d = 0; d < 128; ++d) {
                Kdq[(size_t) j * 128 + d] = (float) Kq[(size_t) j * 128 + d] * half_to_f32(KSq[(size_t) j * 4 + d / 32]);
                Vdq[(size_t) j * 128 + d] = (float) Vq[(size_t) j * 128 + d] * half_to_f32(VSq[(size_t) j * 4 + d / 32]);
            }
        std::vector<float> q((size_t) TMAX * C3_AT_QW);
        for (auto& x : q) x = rng.gauss();
        CK(cudaMemcpy(dQ, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        for (int T = 1; T <= 16; ++T) {
            const int pos0 = N0;
            CK(cudaMemcpy(dKF, Kh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dVF, Vh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            c3_attn3(dQ, dKF, dVF, dK, dKS, dV, dVS, dO, pos0, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO.data(), dO, hO.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            ref_attn(q, Kdq, Vdq, ref, pos0, T);
            const double err = nrm_rel(hO, ref);
            c3_attn3(dQ, dKF, dVF, dK, dKS, dV, dVS, dO, pos0, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO2((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO2.data(), dO, hO2.size() * 4, cudaMemcpyDeviceToHost));
            const bool stable = fnv(hO.data(), hO.size()) == fnv(hO2.data(), hO2.size());
            if (!stable || err > 1e-5) pass = false;
            std::printf("T=%2d  out %016llx  fp64 %.2e  %s\n", T, (unsigned long long) fnv(hO.data(), hO.size()), err,
                        stable ? "stable" : "UNSTABLE");
        }
        // --- T=64 at pos0=300 (crosses the 8-row and 32-key tiles) ---
        {
            const int T = 64, pos0 = N0;
            CK(cudaMemcpy(dKF, Kh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dVF, Vh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            c3_attn3(dQ, dKF, dVF, dK, dKS, dV, dVS, dO, pos0, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO.data(), dO, hO.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            ref_attn(q, Kdq, Vdq, ref, pos0, T);
            const double err = nrm_rel(hO, ref);
            c3_attn3(dQ, dKF, dVF, dK, dKS, dV, dVS, dO, pos0, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO2((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO2.data(), dO, hO2.size() * 4, cudaMemcpyDeviceToHost));
            const bool stable = fnv(hO.data(), hO.size()) == fnv(hO2.data(), hO2.size());
            if (!stable || err > 1e-5) pass = false;
            std::printf("T=64  out %016llx  fp64 %.2e  %s\n", (unsigned long long) fnv(hO.data(), hO.size()), err,
                        stable ? "stable" : "UNSTABLE");
        }
    }

    // --- 2) edge n_kv sizes vs fp64 (T=1, pos0 = nkv-1) and T=2 at pos0=31 (straddles the 32-key tile) ---
    {
        const int sizes[] = {1, 31, 32, 33, 300, 4096};
        for (int nkv : sizes) {
            std::vector<float> Kh((size_t) nkv * 128), Vh((size_t) nkv * 128);
            for (auto& x : Kh) x = rng.gauss();
            for (auto& x : Vh) x = rng.gauss();
            CK(cudaMemcpy(dKF, Kh.data(), Kh.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dVF, Vh.data(), Vh.size() * 4, cudaMemcpyHostToDevice));
            k_c3_kv_write<<<dim3((unsigned) nkv, 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, 0, nkv);
            std::vector<float> q(C3_AT_QW);
            for (auto& x : q) x = rng.gauss();
            CK(cudaMemcpy(dQ, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            c3_attn3(dQ, dKF, dVF, dK, dKS, dV, dVS, dO, nkv - 1, 1, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO(C3_AT_QW);
            CK(cudaMemcpy(hO.data(), dO, hO.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<int8_t> Kq((size_t) nkv * 128), Vq((size_t) nkv * 128);
            std::vector<uint16_t> KSq((size_t) nkv * 4), VSq((size_t) nkv * 4);
            CK(cudaMemcpy(Kq.data(), dK, Kq.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Vq.data(), dV, Vq.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(KSq.data(), dKS, KSq.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(VSq.data(), dVS, VSq.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> Kdq((size_t) nkv * 128), Vdq((size_t) nkv * 128);
            for (int j = 0; j < nkv; ++j)
                for (int d = 0; d < 128; ++d) {
                    Kdq[(size_t) j * 128 + d] = (float) Kq[(size_t) j * 128 + d] * half_to_f32(KSq[(size_t) j * 4 + d / 32]);
                    Vdq[(size_t) j * 128 + d] = (float) Vq[(size_t) j * 128 + d] * half_to_f32(VSq[(size_t) j * 4 + d / 32]);
                }
            std::vector<double> ref;
            ref_attn(q, Kdq, Vdq, ref, nkv - 1, 1);
            const double err = nrm_rel(hO, ref);
            if (err > 1e-5) pass = false;
            std::printf("n_kv=%5d T=1  fp64 %.2e  %s\n", nkv, err, err <= 1e-5 ? "ok" : "FAIL");
            if (nkv == 32) {   // T=2 at pos0=31: keys 0..31 and 0..32 across the tile edge
                std::vector<float> Kh2((size_t) (32 + 2) * 128), Vh2((size_t) (32 + 2) * 128);
                for (auto& x : Kh2) x = rng.gauss();
                for (auto& x : Vh2) x = rng.gauss();
                CK(cudaMemcpy(dKF, Kh2.data(), Kh2.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dVF, Vh2.data(), Vh2.size() * 4, cudaMemcpyHostToDevice));
                k_c3_kv_write<<<dim3(32 + 2, 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, 0, 32 + 2);
                std::vector<float> q2((size_t) 2 * C3_AT_QW);
                for (auto& x : q2) x = rng.gauss();
                CK(cudaMemcpy(dQ, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice));
                c3_attn3(dQ, dKF, dVF, dK, dKS, dV, dVS, dO, 31, 2, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> hO2((size_t) 2 * C3_AT_QW);
                CK(cudaMemcpy(hO2.data(), dO, hO2.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<int8_t> Kq2((size_t) 34 * 128), Vq2((size_t) 34 * 128);
                std::vector<uint16_t> KSq2((size_t) 34 * 4), VSq2((size_t) 34 * 4);
                CK(cudaMemcpy(Kq2.data(), dK, Kq2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(Vq2.data(), dV, Vq2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(KSq2.data(), dKS, KSq2.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(VSq2.data(), dVS, VSq2.size() * 2, cudaMemcpyDeviceToHost));
                std::vector<float> Kdq2((size_t) 34 * 128), Vdq2((size_t) 34 * 128);
                for (int j = 0; j < 34; ++j)
                    for (int d = 0; d < 128; ++d) {
                        Kdq2[(size_t) j * 128 + d] = (float) Kq2[(size_t) j * 128 + d] * half_to_f32(KSq2[(size_t) j * 4 + d / 32]);
                        Vdq2[(size_t) j * 128 + d] = (float) Vq2[(size_t) j * 128 + d] * half_to_f32(VSq2[(size_t) j * 4 + d / 32]);
                    }
                std::vector<double> ref2;
                ref_attn(q2, Kdq2, Vdq2, ref2, 31, 2);
                const double err2 = nrm_rel(hO2, ref2);
                if (err2 > 1e-5) pass = false;
                std::printf("n_kv=   32 T=2 (pos0=31)  fp64 %.2e  %s\n", err2, err2 <= 1e-5 ? "ok" : "FAIL");
            }
        }
    }

    // --- 3) timings: v3 (k_c3_attn_prompt alone) vs v2 (decode2+merge) on the same zeroed buffers ---
    {
        CK(cudaMemset(dK, 0, (size_t) MAXN * 128)); CK(cudaMemset(dV, 0, (size_t) MAXN * 128));
        CK(cudaMemset(dKS, 0, (size_t) MAXN * 4 * 2)); CK(cudaMemset(dVS, 0, (size_t) MAXN * 4 * 2));
        CK(cudaMemset(dQ, 0, (size_t) TMAX * C3_AT_QW * 4));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto timeit = [&](int T, int nkv, bool v3, double& us) {
            const int pos0 = nkv - T;
            const int it = nkv >= 16384 ? 3 : iters;
            const int sp = pick_split(T, nkv);
            // warm
            if (v3) c3_attn3_prompt(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
            else {
                k_c3_attn_decode2<<<dim3((unsigned) T, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, pos0, T, sp);
                k_c3_attn_merge<<<dim3((unsigned) T, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, T, sp);
            }
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int k = 0; k < it; ++k) {
                if (v3) c3_attn3_prompt(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                else {
                    k_c3_attn_decode2<<<dim3((unsigned) T, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, pos0, T, sp);
                    k_c3_attn_merge<<<dim3((unsigned) T, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, T, sp);
                }
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us = ms * 1000.0 / it;
        };
        const int cfgs[][2] = {{64, 4096}, {64, 16384}, {64, 32768}, {16, 4096}, {64, 301}};
        for (auto& c : cfgs) {
            const int T = c[0], nkv = c[1];
            double u3 = 0, u2 = 0;
            timeit(T, nkv, true, u3);
            timeit(T, nkv, false, u2);
            std::printf("T=%2d n_kv=%6d : v3 %8.1f us (%5.1f us a token) | v2 %8.1f us (%5.1f us a token) | v2/v3 = %.2f\n",
                        T, nkv, u3, u3 / T, u2, u2 / T, u2 / u3);
        }
        // v4 (2 query rows a warp) vs v3: bitwise + timing at T=256 and T=64
        for (int T : {64, 256}) {
            for (int nkv : {4096, 16384, 32768}) {
                const int pos0 = nkv - T;
                const int it = nkv >= 16384 ? 3 : iters;
                // buffers for v4 outputs
                c3_attn3_prompt(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> o3((size_t) T * C3_AT_HEADS * C3_AT_HD);
                CK(cudaMemcpy(o3.data(), dO, o3.size() * 4, cudaMemcpyDeviceToHost));
                c3_attn3_prompt2(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> o4((size_t) T * C3_AT_HEADS * C3_AT_HD);
                CK(cudaMemcpy(o4.data(), dO, o4.size() * 4, cudaMemcpyDeviceToHost));
                const bool same = fnv(o3.data(), o3.size()) == fnv(o4.data(), o4.size());
                double mx = 0;
                for (size_t i = 0; i < o3.size(); ++i) mx = std::fmax(mx, std::fabs((double) o3[i] - o4[i]));
                auto t4 = [&](bool v4, double& us) {
                    if (v4) c3_attn3_prompt2(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                    else c3_attn3_prompt(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                    CK(cudaDeviceSynchronize());
                    CK(cudaEventRecord(e0));
                    for (int k = 0; k < it; ++k) {
                        if (v4) c3_attn3_prompt2(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                        else c3_attn3_prompt(dQ, dK, dKS, dV, dVS, dO, pos0, T, 0);
                    }
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                    us = ms * 1000.0 / it;
                };
                double u3 = 0, u4 = 0;
                t4(false, u3); t4(true, u4);
                std::printf("T=%3d n_kv=%6d : v4 %8.1f us vs v3 %8.1f us  x%.2f  bitwise=%s maxdiff=%.3g\n", T, nkv, u4, u3, u3 / u4, same ? "yes" : "NO", mx);
                if (!same && mx > 0) pass = false;
            }
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
