// c3_attn2_bench.hip — the depth-capable decode attention (C3-6 v2: split-K + 4 keys in flight + word loads).
// Gates: T=1..16 at pos0=300 vs fp64 over the dequantized KV; edge n_kv 1/31/32/33/300/4096; bit-stable checksums;
// timings T=1 at n_kv 1024/4096/32768/524288 (with the v1 numbers beside them) and T=16 at 4096.
//   bash engine/tools/build-c3-attn2-bench.sh
//   ./c3_attn2_bench [iters]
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
    std::fprintf(stderr, "c3_attn2_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float half_to_f32(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }
static uint16_t f32_to_half(float f) { const _Float16 h = (_Float16) f; uint16_t u; std::memcpy(&u, &h, 2); return u; }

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
    const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
    const int MAXN = 524288, TMAX = 16, N0 = 300;
    Rng rng;
    bool pass = true;
    int8_t *dK, *dV; uint16_t *dKS, *dVS;
    CK(cudaMalloc(&dK, (size_t) MAXN * 128)); CK(cudaMalloc(&dV, (size_t) MAXN * 128));
    CK(cudaMalloc(&dKS, (size_t) MAXN * 4 * 2)); CK(cudaMalloc(&dVS, (size_t) MAXN * 4 * 2));
    float *dQ, *dKF, *dVF, *dO, *dWork;
    CK(cudaMalloc(&dQ, (size_t) TMAX * C3_AT_QW * 4));
    CK(cudaMalloc(&dKF, (size_t) 4096 * 128 * 4));
    CK(cudaMalloc(&dVF, (size_t) 4096 * 128 * 4));
    CK(cudaMalloc(&dO, (size_t) TMAX * C3_AT_QW * 4));
    CK(cudaMalloc(&dWork, (size_t) C3_AT_SPLIT * TMAX * C3_AT_HEADS * C3_AT_PLEN * 4));

    // --- 1) T=1..16 at pos0=300 through c3_attn2 vs fp64 over the dequantized KV ---
    {
        std::vector<float> Kh((size_t) (N0 + TMAX) * 128), Vh((size_t) (N0 + TMAX) * 128);
        for (auto& x : Kh) x = rng.gauss();
        for (auto& x : Vh) x = rng.gauss();
        CK(cudaMemcpy(dKF, Kh.data(), Kh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dVF, Vh.data(), Vh.size() * 4, cudaMemcpyHostToDevice));
        k_c3_kv_write<<<dim3(N0 + TMAX, 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, 0, N0 + TMAX);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> Kq((size_t) (N0 + TMAX) * 128), Vq((size_t) (N0 + TMAX) * 128);
        std::vector<uint16_t> KSq((size_t) (N0 + TMAX) * 4), VSq((size_t) (N0 + TMAX) * 4);
        CK(cudaMemcpy(Kq.data(), dK, Kq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Vq.data(), dV, Vq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(KSq.data(), dKS, KSq.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(VSq.data(), dVS, VSq.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> Kdq((size_t) (N0 + TMAX) * 128), Vdq((size_t) (N0 + TMAX) * 128);
        for (int j = 0; j < N0 + TMAX; ++j)
            for (int d = 0; d < 128; ++d) {
                Kdq[(size_t) j * 128 + d] = (float) Kq[(size_t) j * 128 + d] * half_to_f32(KSq[(size_t) j * 4 + d / 32]);
                Vdq[(size_t) j * 128 + d] = (float) Vq[(size_t) j * 128 + d] * half_to_f32(VSq[(size_t) j * 4 + d / 32]);
            }
        std::vector<float> q((size_t) TMAX * C3_AT_QW);
        for (auto& x : q) x = rng.gauss();
        CK(cudaMemcpy(dQ, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        for (int T = 1; T <= TMAX; ++T) {
            const int pos0 = N0;
            CK(cudaMemcpy(dKF, Kh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dVF, Vh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            c3_attn2(dQ, dKF, dVF, dK, dKS, dV, dVS, dWork, dO, pos0, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO.data(), dO, hO.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            ref_attn(q, Kdq, Vdq, ref, pos0, T);
            const double err = nrm_rel(hO, ref);
            c3_attn2(dQ, dKF, dVF, dK, dKS, dV, dVS, dWork, dO, pos0, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO2((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO2.data(), dO, hO2.size() * 4, cudaMemcpyDeviceToHost));
            const bool stable = fnv(hO.data(), hO.size()) == fnv(hO2.data(), hO2.size());
            if (!stable || err > 1e-5) pass = false;
            std::printf("T=%2d  out %016llx  fp64 %.2e  %s  (split %d)\n", T, (unsigned long long) fnv(hO.data(), hO.size()), err,
                        stable ? "stable" : "UNSTABLE", pick_split(T, pos0 + T));
        }
        CK(cudaMemcpy(dQ, q.data(), q.size() * 4, cudaMemcpyHostToDevice));  // restore (same q)
    }

    // --- 2) edge n_kv sizes vs fp64 (T=1, pos0 = nkv-1), decode2+merge directly ---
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
            const int sp = pick_split(1, nkv);
            k_c3_attn_decode2<<<dim3(1, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, nkv - 1, 1, sp);
            k_c3_attn_merge<<<dim3(1, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, 1, sp);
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
            std::printf("n_kv=%5d  split %d  fp64 %.2e  %s\n", nkv, sp, err, err <= 1e-5 ? "ok" : "FAIL");
        }
    }

    // --- 3) timings T=1 at depth (zeros: content does not matter), decode2+merge only; v1 numbers beside ---
    {
        CK(cudaMemset(dK, 0, (size_t) MAXN * 128)); CK(cudaMemset(dV, 0, (size_t) MAXN * 128));
        CK(cudaMemset(dKS, 0, (size_t) MAXN * 4 * 2)); CK(cudaMemset(dVS, 0, (size_t) MAXN * 4 * 2));
        const int nkvs[] = {1024, 4096, 32768, 524288};
        const double v1_us[] = {290.2, 789.7, 8910.0, 143500.0};
        for (int i = 0; i < 4; ++i) {
            const int nkv = nkvs[i];
            const int sp = pick_split(1, nkv);
            const int it = nkv >= 32768 ? 10 : iters;
            k_c3_attn_decode2<<<dim3(1, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, nkv - 1, 1, sp);
            k_c3_attn_merge<<<dim3(1, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, 1, sp);
            CK(cudaDeviceSynchronize());
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int k = 0; k < it; ++k) {
                k_c3_attn_decode2<<<dim3(1, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, nkv - 1, 1, sp);
                k_c3_attn_merge<<<dim3(1, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, 1, sp);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            const double us = ms * 1000.0 / it;
            std::printf("T=1 n_kv=%6d split %d: v2 %8.2f us a call (v1 was %9.1f us, x%.1f); 6 layers = %.2f ms/token\n", nkv, sp, us,
                        v1_us[i], v1_us[i] / us, 6 * us / 1000.0);
        }
        // T=16 at 4096 (prompt chunk)
        {
            const int nkv = 4096;
            const int sp = pick_split(16, nkv);
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            k_c3_attn_decode2<<<dim3(16, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, nkv - 16, 16, sp);
            k_c3_attn_merge<<<dim3(16, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, 16, sp);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int k = 0; k < 5; ++k) {
                k_c3_attn_decode2<<<dim3(16, C3_AT_HEADS, (unsigned) sp), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dWork, nkv - 16, 16, sp);
                k_c3_attn_merge<<<dim3(16, C3_AT_HEADS), 128, 0, 0>>>(dWork, dO, 16, sp);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            std::printf("T=16 n_kv=%6d split %d: v2 %8.2f us a call (%.1f us a token)\n", nkv, sp, ms * 1000.0 / 5, ms * 1000.0 / 5 / 16);
        }
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
