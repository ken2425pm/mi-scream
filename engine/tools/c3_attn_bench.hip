// c3_attn_bench.hip — the NoPE GQA attention of the Cascade-3 path on its own (C3-6).
//
//   bash engine/tools/build-c3-attn-bench.sh
//   ./c3_attn_bench [iters]
//
// Prints: (1) the KV write checked bit-exact against the stated rounding on random rows; (2) T = 1..16 attention
// outputs vs an fp64 reference over the dequantized (f16-scaled) KV: normwise error + FNV-1a checksums (new files;
// a re-run must reproduce them); (3) n_kv = 1, 31, 32, 33, 300, 4096 vs fp64; (4) timings at n_kv 1k / 4k / 32k /
// 524k and the per-token cost of 6 attention layers.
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
    uint64_t s = 0x5EED5EEDA77AA77Aull;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float gauss() {
        float a = 0.f;
        for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0));
        return (a - 2.0f) * 0.8f;
    }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_attn_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float half_to_f32(uint16_t u) {   // host: the same f16 bit layout as the device
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}
static uint16_t f32_to_half(float f) {
    const _Float16 h = (_Float16) f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// fp64 dense causal attention over the dequantized KV: for token t at position pos0+t, head h (0..15), keys 0..pos0+t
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
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const int MAXN = 524288, TMAX = 16;
    Rng rng;
    bool pass = true;

    int8_t *dK, *dV;
    uint16_t *dKS, *dVS;
    CK(cudaMalloc(&dK, (size_t) MAXN * C3_AT_HD));
    CK(cudaMalloc(&dV, (size_t) MAXN * C3_AT_HD));
    CK(cudaMalloc(&dKS, (size_t) MAXN * C3_AT_VG * 2));
    CK(cudaMalloc(&dVS, (size_t) MAXN * C3_AT_VG * 2));
    float *dQ, *dKF, *dVF, *dO;
    CK(cudaMalloc(&dQ, (size_t) TMAX * C3_AT_QW * 4));
    CK(cudaMalloc(&dKF, (size_t) 4096 * C3_AT_HD * 4));
    CK(cudaMalloc(&dVF, (size_t) 4096 * C3_AT_HD * 4));
    CK(cudaMalloc(&dO, (size_t) TMAX * C3_AT_QW * 4));

    // --- 1) KV write: bit-exact against the stated rounding (scale = amax/127 -> f16; int8 = nearbyint, clamp) ---
    {
        const int T = 16, pos0 = 100;
        std::vector<float> kf((size_t) T * C3_AT_HD), vf((size_t) T * C3_AT_HD);
        for (auto& x : kf) x = rng.gauss();
        for (auto& x : vf) x = rng.gauss();
        // a couple of edge rows: zeros and a value above 1
        for (int d = 0; d < 128; ++d) { kf[0 * 128 + d] = 0.0f; vf[1 * 128 + d] = (d == 5 ? 3.0f : 0.0f); }
        CK(cudaMemcpy(dKF, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dVF, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice));
        k_c3_kv_write<<<dim3(T, 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, pos0, T);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> K((size_t) T * 128), V((size_t) T * 128);
        std::vector<uint16_t> KS((size_t) T * 4), VS((size_t) T * 4);
        CK(cudaMemcpy(K.data(), dK + (size_t) pos0 * 128, K.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(V.data(), dV + (size_t) pos0 * 128, V.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(KS.data(), dKS + (size_t) pos0 * 4, KS.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(VS.data(), dVS + (size_t) pos0 * 4, VS.size() * 2, cudaMemcpyDeviceToHost));
        int diffq = 0, diffs = 0;
        for (int t = 0; t < T; ++t)
            for (int which = 0; which < 2; ++which) {
                const std::vector<float>& src = which == 0 ? kf : vf;
                const int8_t* got = which == 0 ? &K[(size_t) t * 128] : &V[(size_t) t * 128];
                const uint16_t* gsc = which == 0 ? &KS[(size_t) t * 4] : &VS[(size_t) t * 4];
                for (int b = 0; b < 4; ++b) {
                    float am = 0.0f;
                    for (int k = 0; k < 32; ++k) am = std::fmax(am, std::fabs(src[(size_t) t * 128 + b * 32 + k]));
                    const float scale = am / 127.0f;
                    const uint16_t want_sc = (uint16_t) 0; (void) want_sc;
                    // compare the scale via its f32 value (f16 round-trip of scale)
                    const float got_sc = half_to_f32(gsc[b]);
                    const float sc16 = (float) (double) got_sc;   // the f16 value the kernel stored
                    (void) sc16;
                    const uint16_t h = f32_to_half(scale);
                    if (h != gsc[b]) ++diffs;
                    const float sc = half_to_f32(gsc[b]);
                    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        float q = std::nearbyint(src[(size_t) t * 128 + b * 32 + k] * inv);
                        q = std::fmin(127.0f, std::fmax(-127.0f, q));
                        if ((int) q != (int) got[b * 32 + k]) ++diffq;
                    }
                }
            }
        std::printf("KV write: %d scale diffs, %d int8 diffs of %d\n", diffs, diffq, 2 * T * 128);
        if (diffs || diffq) pass = false;
    }

    // --- 2) T = 1..16: attention vs fp64 over the dequantized KV; checksums ---
    {
        const int N0 = 300;                    // pre-filled history
        std::vector<float> Kh((size_t) (N0 + TMAX) * 128), Vh((size_t) (N0 + TMAX) * 128);
        for (auto& x : Kh) x = rng.gauss();
        for (auto& x : Vh) x = rng.gauss();
        CK(cudaMemcpy(dKF, Kh.data(), (size_t) (N0 + TMAX) * 128 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dVF, Vh.data(), (size_t) (N0 + TMAX) * 128 * 4, cudaMemcpyHostToDevice));
        k_c3_kv_write<<<dim3((unsigned) (N0 + TMAX), 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, 0, N0 + TMAX);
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
            // new rows for tokens pos0..pos0+T-1 come from Kh/Vh (already quantized above); rewrite them once so the
            // cached KV matches the host-side reference for the causal range 0..pos0+T-1
            CK(cudaMemcpy(dKF, Kh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dVF, Vh.data() + (size_t) pos0 * 128, (size_t) T * 128 * 4, cudaMemcpyHostToDevice));
            k_c3_kv_write<<<dim3((unsigned) T, 2), 128, 0, 0>>>(dKF, dVF, dK, dKS, dV, dVS, pos0, T);
            k_c3_attn_decode<<<dim3((unsigned) T, C3_AT_HEADS), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dO, pos0, T);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO.data(), dO, hO.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref;
            ref_attn(q, Kdq, Vdq, ref, pos0, T);
            const double err = nrm_rel(hO, ref);
            // re-run for bit-stability
            k_c3_attn_decode<<<dim3((unsigned) T, C3_AT_HEADS), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dO, pos0, T);
            CK(cudaDeviceSynchronize());
            std::vector<float> hO2((size_t) T * C3_AT_QW);
            CK(cudaMemcpy(hO2.data(), dO, hO2.size() * 4, cudaMemcpyDeviceToHost));
            const bool stable = fnv(hO.data(), hO.size()) == fnv(hO2.data(), hO2.size());
            if (!stable || err > 1e-5) pass = false;
            std::printf("T=%2d  out %016llx  fp64 %.2e  %s\n", T, (unsigned long long) fnv(hO.data(), hO.size()), err,
                        stable ? "stable" : "UNSTABLE");
        }
    }

    // --- 3) n_kv edge sizes vs fp64 (T=1, pos0 = nkv-1) ---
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
            k_c3_attn_decode<<<dim3(1, C3_AT_HEADS), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dO, nkv - 1, 1);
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
            std::printf("n_kv=%5d  fp64 %.2e  %s\n", nkv, err, err <= 1e-5 ? "ok" : "FAIL");
        }
    }

    // --- 4) timings: T=1 at several depths; 6 layers a token ---
    for (int nkv : {1024, 4096, 32768, 524288}) {
        for (int i = 0; i < 3; ++i)
            k_c3_attn_decode<<<dim3(1, C3_AT_HEADS), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dO, nkv - 1, 1);
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int it = nkv >= 32768 ? 10 : iters;
        CK(cudaEventRecord(e0));
        for (int i = 0; i < it; ++i)
            k_c3_attn_decode<<<dim3(1, C3_AT_HEADS), 256, 0, 0>>>(dQ, dK, dKS, dV, dVS, dO, nkv - 1, 1);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        const double us = ms * 1000.0 / it;
        std::printf("attention T=1 n_kv=%6d: %8.2f us a call; 6 layers = %.2f ms/token\n", nkv, us, 6 * us / 1000.0);
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
