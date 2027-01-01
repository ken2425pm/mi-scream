// c3_prompt_bench.hip — the C3-9 prompt GEMM (c3_pgemm) on its own: vs fp64 over dequantized weights, vs the decode
// dense gemv at the same T (the two accumulation orders), and the timing against the decode path.
//   bash engine/tools/build-c3-prompt-bench.sh
//   ./c3_prompt_bench <ref/dense dir> [iters]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "c3_prompt.cuh"

using namespace fnx;

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    uint64_t s = 0x5EED5EED99999999ull;
    uint64_t next() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    float gauss() { float a = 0; for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0)); return (a - 2.0f) * 0.8f; }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_prompt_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float h2f(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }
static void scale_min_k4(int j, const uint8_t* q, double* dsc, double* dmn) {
    int d, m;
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
    *dsc = (double) d; *dmn = (double) m;
}
static void deq_slice(uint32_t ty, const uint8_t* W, size_t row_stride, int n_out, int n_in, std::vector<double>& out) {
    out.assign((size_t) n_out * n_in, 0.0);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* row = W + (size_t) r * row_stride;
        double* o = &out[(size_t) r * n_in];
        for (int i = 0; i < n_in; ++i) {
            if (ty == T_Q5_1) {
                const uint8_t* p = row + (size_t) (i / 32) * 24;
                const int j = i % 32;
                const double d = h2f(*(const uint16_t*) p), m = h2f(*(const uint16_t*) (p + 2));
                uint32_t qh; std::memcpy(&qh, p + 4, 4);
                const uint8_t xb = p[8 + (j & 15)];
                const int q = (j < 16) ? (int) ((xb & 0x0Fu) | (((qh >> j) << 4) & 0x10u))
                                       : (int) ((xb >> 4) | ((qh >> (j - 4)) & 0x10u));
                o[i] = d * q + m;
            } else if (ty == T_Q8_0) {
                const uint8_t* p = row + (size_t) (i / 32) * 34;
                o[i] = (double) h2f(*(const uint16_t*) p) * (double) (int8_t) p[2 + (i % 32)];
            } else if (ty == T_F32) {
                o[i] = (double) ((const float*) row)[i];
            } else {
                const int bs = (ty == T_Q4_K) ? 144 : 176;
                const uint8_t* p = row + (size_t) (i / 256) * bs;
                const int s = (i % 256) / 32, u = (i % 32);
                const double d = h2f(*(const uint16_t*) p), dmn = h2f(*(const uint16_t*) (p + 2));
                double sc, sm; scale_min_k4(s, p + 4, &sc, &sm);
                const uint8_t* qs = p + ((ty == T_Q4_K) ? 16 : 48) + 32 * (s >> 1);
                int q = (s & 1) ? (qs[u] >> 4) : (qs[u] & 0xF);
                if (ty == T_Q5_K) q += ((p[16 + u] >> s) & 1) << 4;
                o[i] = d * sc * (double) q - dmn * sm;
            }
        }
    }
}

struct Spec { const char* name; const char* file; uint32_t ty; int n_out, n_in; size_t row_stride; };

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s ref/dense [iters]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int iters = argc > 2 ? std::atoi(argv[2]) : 50;
    Rng rng;
    bool pass = true;
    const int TMAX = 256;
    std::vector<float> hX((size_t) TMAX * 2688);
    for (auto& v : hX) v = rng.gauss();
    float *dX, *dY1, *dY2;
    CK(cudaMalloc(&dX, hX.size() * 4)); CK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));

    const Spec SPECS[] = {
        {"attn_q", "attn_q.bin", T_Q5_1, 2048, 2688, 2016},
        {"ssm_in", "ssm_in.bin", T_Q5_1, 5152, 2688, 2016},
        {"ssm_out_q4", "ssm_out_q4.bin", T_Q4_K, 2688, 2048, 1152},
        {"attn_out", "attn_out.bin", T_Q5_K, 2688, 2048, 1408},
        {"attn_k", "attn_k.bin", T_Q8_0, 128, 2688, 2856},
        {"sh_up", "sh_up.bin", T_Q8_0, 1856, 2688, 2856},
    };
    for (const Spec& sp : SPECS) {
        const size_t bytes = (size_t) sp.n_out * sp.row_stride;
        std::vector<uint8_t> hW(bytes);
        {
            std::FILE* f = std::fopen((dir + "/" + sp.file).c_str(), "rb");
            if (!f) { std::fprintf(stderr, "cannot open %s\n", sp.file); return 2; }
            // the files store full rows (row_stride 4352 for ssm_out_q8, 2304 q4, 2816 attn_out, ...): compact the
            // first n_in columns of each row to match row_stride
            std::vector<uint8_t> full;
            std::fseek(f, 0, SEEK_END);
            const long flen = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            full.resize((size_t) flen);
            if (std::fread(full.data(), 1, full.size(), f) != full.size()) return 2;
            std::fclose(f);
            const size_t full_row = (size_t) flen / sp.n_out;
            for (int r = 0; r < sp.n_out; ++r)
                std::memcpy(hW.data() + (size_t) r * sp.row_stride, full.data() + (size_t) r * full_row, sp.row_stride);
        }
        uint8_t* dW;
        CK(cudaMalloc(&dW, bytes)); CK(cudaMemcpy(dW, hW.data(), bytes, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dY1, (size_t) TMAX * sp.n_out * 4));
        CK(cudaMalloc(&dY2, (size_t) TMAX * sp.n_out * 4));
        std::vector<double> Wd;
        deq_slice(sp.ty, hW.data(), sp.row_stride, sp.n_out, sp.n_in, Wd);

        // pgemm T=16 and T=32 vs fp64 and vs the decode gemv at T=16
        double err16 = 0, err32 = 0, dvg = 0, nrm = 0;
        for (int T : {16, 32}) {
            c3_pgemm(sp.ty, dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY1, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> y((size_t) T * sp.n_out);
            CK(cudaMemcpy(y.data(), dY1, y.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (int t = 0; t < T; ++t) {
                const float* x = &hX[(size_t) t * sp.n_in];
                for (int r = 0; r < sp.n_out; ++r) {
                    const double* wr = &Wd[(size_t) r * sp.n_in];
                    double s = 0;
                    for (int i = 0; i < sp.n_in; ++i) s += wr[i] * (double) x[i];
                    nrm = std::fmax(nrm, std::fabs(s));
                    worst = std::fmax(worst, std::fabs((double) y[(size_t) t * sp.n_out + r] - s));
                }
            }
            if (T == 16) err16 = worst; else err32 = worst;
            if (T == 16) {
                c3_dense_gemv(sp.ty, dW, sp.row_stride, 0, sp.n_out, sp.n_in, dX, dY2, T, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> yg((size_t) T * sp.n_out);
                CK(cudaMemcpy(yg.data(), dY2, yg.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < yg.size(); ++i) dvg = std::fmax(dvg, std::fabs((double) y[i] - yg[i]));
            }
        }
        err16 /= nrm; err32 /= nrm; dvg /= nrm;
        if (err16 > 2e-5 || err32 > 2e-5 || dvg > 2e-5) pass = false;
        // checksums T=16 stable
        c3_pgemm(sp.ty, dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY1, 16, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y1((size_t) 16 * sp.n_out);
        CK(cudaMemcpy(y1.data(), dY1, y1.size() * 4, cudaMemcpyDeviceToHost));
        c3_pgemm(sp.ty, dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY1, 16, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y2((size_t) 16 * sp.n_out);
        CK(cudaMemcpy(y2.data(), dY1, y2.size() * 4, cudaMemcpyDeviceToHost));
        const bool stable = fnv(y1.data(), y1.size()) == fnv(y2.data(), y2.size());
        if (!stable) pass = false;
        // timings T=16: pgemm vs gemv
        auto time_it = [&](int which, int T) {
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) {
                if (which == 0) c3_pgemm(sp.ty, dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY1, T, 0);
                else c3_dense_gemv(sp.ty, dW, sp.row_stride, 0, sp.n_out, sp.n_in, dX, dY2, T, 0);
            }
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            return ms * 1000.0 / iters;
        };
        const double tp = time_it(0, 16), tg = time_it(1, 16);
        std::printf("%-11s ty=%2u %5dx%-4d | fp64 T16 %.2e T32 %.2e | pgemm-vs-gemv %.2e | chk16 %016llx stable %d | T=16 pgemm %7.1f us gemv %7.1f us (x%.1f)\n",
                    sp.name, sp.ty, sp.n_out, sp.n_in, err16, err32, dvg, (unsigned long long) fnv(y1.data(), y1.size()), (int) stable,
                    tp, tg, tg / tp);
        // pgemm16 (16x16) vs pgemm32 (32x32) at T=64 and T=256: bitwise equality + timing
        float* dY3;
        CK(cudaMalloc(&dY3, (size_t) 256 * sp.n_out * 4));
        for (int T : {64, 256}) {
            const dim3 g16((unsigned) ((sp.n_out + 15) / 16), (unsigned) ((T + 15) / 16));
            const dim3 g32((unsigned) ((sp.n_out + 31) / 32), (unsigned) ((T + 31) / 32));
#define L16(TYPE) k_c3_pgemm16<TYPE, 0><<<g16, 256, 0, 0>>>(dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY1, T, 0)
#define L32(TYPE) k_c3_pgemm32<TYPE, 0><<<g32, 256, 0, 0>>>(dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY3, T, 0)
            auto launch1 = [&]() { switch (sp.ty) { case T_Q5_1: L16(T_Q5_1); break; case T_Q8_0: L16(T_Q8_0); break; case T_Q4_K: L16(T_Q4_K); break; case T_Q5_K: L16(T_Q5_K); break; default: break; } };
            auto launch2 = [&]() { switch (sp.ty) { case T_Q5_1: L32(T_Q5_1); break; case T_Q8_0: L32(T_Q8_0); break; case T_Q4_K: L32(T_Q4_K); break; case T_Q5_K: L32(T_Q5_K); break; default: break; } };
            launch1(); launch2(); CK(cudaDeviceSynchronize());
            std::vector<float> ya((size_t) T * sp.n_out), yb((size_t) T * sp.n_out);
            CK(cudaMemcpy(ya.data(), dY1, ya.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yb.data(), dY3, yb.size() * 4, cudaMemcpyDeviceToHost));
            const bool same = fnv(ya.data(), ya.size()) == fnv(yb.data(), yb.size());
            double mx = 0; for (size_t i = 0; i < ya.size(); ++i) mx = std::fmax(mx, std::fabs((double) ya[i] - yb[i]));
            auto tlaunch = [&](auto& fn, int it) {
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                for (int q = 0; q < 2; ++q) fn();
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0)); for (int q = 0; q < it; ++q) fn(); CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1)); float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                return ms * 1000.0 / it;
            };
            const int it2 = T >= 256 ? 4 : 8;
            const double t1 = tlaunch(launch1, it2), t2 = tlaunch(launch2, it2);
            std::printf("    T=%3d pgemm16 %8.1f us  pgemm32 %8.1f us  x%.2f  bitwise=%s maxdiff=%.3g\n", T, t1, t2, t1 / t2, same ? "yes" : "NO", mx);
            if (!same && mx != 0.0) pass = false;
            {
                const dim3 g2b((unsigned) ((sp.n_out + 31) / 32), (unsigned) ((T + 31) / 32));
#define L32B(TYPE) k_c3_pgemm32b<TYPE, 0><<<g2b, 256, 0, 0>>>(dW, sp.row_stride, sp.n_out, sp.n_in, dX, dY1, T, 0)
                auto launch2b = [&]() { switch (sp.ty) { case T_Q5_1: L32B(T_Q5_1); break; case T_Q8_0: L32B(T_Q8_0); break; case T_Q4_K: L32B(T_Q4_K); break; case T_Q5_K: L32B(T_Q5_K); break; default: break; } };
                launch2(); launch2b(); CK(cudaDeviceSynchronize());
                std::vector<float> y2o((size_t) T * sp.n_out), y2b((size_t) T * sp.n_out);
                CK(cudaMemcpy(y2b.data(), dY1, y2b.size() * 4, cudaMemcpyDeviceToHost));
                // dY3 still holds pgemm32 output? launch2b wrote dY1 only; launch2 wrote dY3
                CK(cudaMemcpy(y2o.data(), dY3, y2o.size() * 4, cudaMemcpyDeviceToHost));
                const bool same2b = fnv(y2o.data(), y2o.size()) == fnv(y2b.data(), y2b.size());
                double mx2b = 0;
                for (size_t i = 0; i < y2o.size(); ++i) mx2b = std::fmax(mx2b, std::fabs((double) y2o[i] - y2b[i]));
                const double t2b = tlaunch(launch2b, it2);
                std::printf("    T=%3d pgemm32b %8.1f us (x%.2f vs pgemm32) bitwise_p32=%s maxdiff=%.3g\n", T, t2b, t2 / t2b, same2b ? "yes" : "NO", mx2b);
                if (!same2b && mx2b > 0) pass = false;
#undef L32B
            }
        }
        CK(cudaFree(dY3));
#undef L16
#undef L32
        CK(cudaFree(dW)); CK(cudaFree(dY1)); CK(cudaFree(dY2));
    }
    // F32 pgemm (router logits shape 128 x 2688)
    {
        const int n_out = 128, n_in = 2688;
        std::vector<float> W((size_t) n_out * n_in);
        for (auto& v : W) v = rng.gauss();
        float* dW; CK(cudaMalloc(&dW, W.size() * 4)); CK(cudaMemcpy(dW, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dY1, (size_t) 32 * n_out * 4));
        c3_pgemm(T_F32, (const uint8_t*) dW, (size_t) n_in * 4, n_out, n_in, dX, dY1, 16, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t) 16 * n_out);
        CK(cudaMemcpy(y.data(), dY1, y.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0, nrm = 0;
        for (int t = 0; t < 16; ++t)
            for (int r = 0; r < n_out; ++r) {
                double s = 0;
                for (int i = 0; i < n_in; ++i) s += (double) W[(size_t) r * n_in + i] * (double) hX[(size_t) t * n_in + i];
                nrm = std::fmax(nrm, std::fabs(s));
                worst = std::fmax(worst, std::fabs((double) y[(size_t) t * n_out + r] - s));
            }
        std::printf("router F32 128x2688 T=16: fp64 %.2e\n", worst / nrm);
        if (worst / nrm > 2e-5) pass = false;
        CK(cudaFree(dW));
    }
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
