// c3_dense_bench.hip — the dense mixed-quant decode matvec of the Cascade-3 path on its own (C3-8).
//
//   bash engine/tools/build-c3-dense-bench.sh
//   ./c3_dense_bench <ref/dense dir> [iters]
//
// Real card-0 slices (mk_c3_dense_weights.py): Q5_1 ssm_in / attn_q, Q8_0 ssm_out / attn_k / attn_v / sh_up / sh_down /
// output, Q4_K ssm_out (blk.4), Q5_K attn_output (blk.5; both card column slices: col_off 0 and 1408 B). For each:
// T=1..16 checksums + bit-stability, normwise error vs fp64 (dequantized weights, T=1 and T=4), timings at T=1/T=16,
// then the per-token dense cost accounting (23 ssm_in + 12/11 ssm_out + 6 attention + 23 shared + 1 output head).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "c3_dense.cuh"

using namespace fnx;

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    uint64_t s = 0x5EED5EEDD3D3D3D3ull;
    uint64_t next() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    float gauss() { float a = 0; for (int i = 0; i < 4; ++i) a += (float) ((next() >> 40) * (1.0 / 16777216.0)); return (a - 2.0f) * 0.8f; }
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_dense_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float h2f(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }
static void scale_min_k4(int j, const uint8_t* q, double* dsc, double* dmn) {
    int d, m;
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
    *dsc = (double) d; *dmn = (double) m;
}
// dequantize a row slice (col_off bytes into each row, n_in values) to double
static void deq_slice(uint32_t ty, const uint8_t* W, size_t row_stride, size_t col_off, int n_out, int n_in, std::vector<double>& out) {
    out.assign((size_t) n_out * n_in, 0.0);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* row = W + (size_t) r * row_stride + col_off;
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

struct Spec {
    const char* name;
    const char* file;
    uint32_t ty;
    int n_out, n_in;
    size_t row_stride, col_off;
    bool do_ref;
    bool counted;      // part of the per-token dense accounting
    double per_token;  // how many times a token reads it
};
static const Spec SPECS[] = {
    {"ssm_in", "ssm_in.bin", T_Q5_1, 5152, 2688, 2016, 0, true, true, 23},
    {"ssm_out_q8", "ssm_out_q8.bin", T_Q8_0, 2688, 2048, 4352, 0, true, true, 11},
    {"ssm_out_q4", "ssm_out_q4.bin", T_Q4_K, 2688, 2048, 2304, 0, true, true, 12},
    {"attn_q", "attn_q.bin", T_Q5_1, 2048, 2688, 2016, 0, true, true, 6},
    {"attn_k", "attn_k.bin", T_Q8_0, 128, 2688, 2856, 0, true, true, 6},
    {"attn_v", "attn_v.bin", T_Q8_0, 128, 2688, 2856, 0, true, true, 6},
    {"attn_out_c0", "attn_out.bin", T_Q5_K, 2688, 2048, 2816, 0, true, true, 6},
    {"attn_out_c1", "attn_out.bin", T_Q5_K, 2688, 2048, 2816, 1408, true, false, 0},
    {"sh_up", "sh_up.bin", T_Q8_0, 1856, 2688, 2856, 0, true, true, 23},
    {"sh_down", "sh_down.bin", T_Q8_0, 2688, 1856, 3944, 0, true, true, 23},
    {"output", "output.bin", T_Q8_0, 65536, 2688, 2856, 0, false, true, 1},
};

static std::vector<uint8_t> read_file(const std::string& path, size_t want) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::vector<uint8_t> v(want);
    if (std::fread(v.data(), 1, want, f) != want) { std::fprintf(stderr, "short file %s\n", path.c_str()); std::exit(2); }
    std::fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s ref/dense [iters]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int iters = argc > 2 ? std::atoi(argv[2]) : 50;
    const int TMAX = 16;
    Rng rng;
    bool pass = true;
    std::vector<float> hX((size_t) TMAX * N);
    for (auto& v : hX) v = rng.gauss();
    float *dX, *dY;
    CK(cudaMalloc(&dX, hX.size() * 4)); CK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));

    std::vector<double> us_of_spec;
    for (const Spec& sp : SPECS) {
        const size_t bytes = (size_t) sp.n_out * sp.row_stride;
        std::vector<uint8_t> hW = read_file(dir + "/" + sp.file, bytes);
        uint8_t* dW;
        CK(cudaMalloc(&dW, bytes)); CK(cudaMemcpy(dW, hW.data(), bytes, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dY, (size_t) TMAX * sp.n_out * 4));
        std::vector<double> Wd;
        if (sp.do_ref) deq_slice(sp.ty, hW.data(), sp.row_stride, sp.col_off, sp.n_out, sp.n_in, Wd);

        // T=1..16: checksums + stability
        bool stable = true;
        std::vector<uint64_t> chk((size_t) TMAX);
        std::vector<float> hy;
        for (int T = 1; T <= TMAX; ++T) {
            c3_dense_gemv(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaDeviceSynchronize());
            hy.resize((size_t) T * sp.n_out);
            CK(cudaMemcpy(hy.data(), dY, hy.size() * 4, cudaMemcpyDeviceToHost));
            chk[(size_t) (T - 1)] = fnv(hy.data(), hy.size());
            c3_dense_gemv(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hy2((size_t) T * sp.n_out);
            CK(cudaMemcpy(hy2.data(), dY, hy2.size() * 4, cudaMemcpyDeviceToHost));
            if (fnv(hy2.data(), hy2.size()) != chk[(size_t) (T - 1)]) stable = false;
        }
        if (!stable) pass = false;

        // fp64 at T=1 and T=4
        double e1 = 0, e4 = 0;
        if (sp.do_ref) {
            for (int T : {1, 4}) {
                c3_dense_gemv(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> yg((size_t) T * sp.n_out);
                CK(cudaMemcpy(yg.data(), dY, yg.size() * 4, cudaMemcpyDeviceToHost));
                double worst = 0, nrm = 0;
                for (int t = 0; t < T; ++t) {
                    const float* x = &hX[(size_t) t * sp.n_in];   // the kernel's [T][n_in] x layout
                    std::vector<double> yr((size_t) sp.n_out, 0.0);
                    for (int r = 0; r < sp.n_out; ++r) {
                        const double* wr = &Wd[(size_t) r * sp.n_in];
                        double s = 0.0;
                        for (int i = 0; i < sp.n_in; ++i) s += wr[i] * (double) x[i];
                        yr[(size_t) r] = s;
                        nrm = std::fmax(nrm, std::fabs(s));
                        worst = std::fmax(worst, std::fabs((double) yg[(size_t) t * sp.n_out + r] - s));
                    }
                }
                const double e = worst / std::fmax(nrm, 1e-30);
                if (T == 1) e1 = e; else e4 = e;
                if (e > 2e-5) pass = false;
            }
        }
        // timings
        auto time_it = [&](int T, int it) {
            c3_dense_gemv(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaDeviceSynchronize());
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < it; ++i) c3_dense_gemv(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            return ms * 1000.0 / it;
        };
        const double t1 = time_it(1, iters), t16 = time_it(TMAX, iters / 4 + 1);
        us_of_spec.push_back(t1);
        std::printf("%-12s ty=%2u %6dx%-4d stride %5zu off %4zu | chk T1 %016llx T16 %016llx all-stable %d | fp64 T1 %.2e T4 %.2e | T=1 %8.1f us  T=16 %8.1f us (%.1f us/tok)\n",
                    sp.name, sp.ty, sp.n_out, sp.n_in, sp.row_stride, sp.col_off,
                    (unsigned long long) chk[0], (unsigned long long) chk[TMAX - 1], (int) stable, e1, e4, t1, t16, t16 / TMAX);
        // weight-shared dense gemv (2..8 rows): bitwise match vs the per-token kernel and T=8 timing
        bool sh_eq = true;
        for (int T : {2, 3, 4, 5, 6, 7, 8}) {
            c3_dense_gemv_shared(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> hy((size_t) T * sp.n_out);
            CK(cudaMemcpy(hy.data(), dY, hy.size() * 4, cudaMemcpyDeviceToHost));
            if (fnv(hy.data(), hy.size()) != chk[(size_t) (T - 1)]) sh_eq = false;
        }
        if (!sh_eq) pass = false;
        auto time_shared = [&](int T, int it) {
            c3_dense_gemv_shared(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaDeviceSynchronize());
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < it; ++i) c3_dense_gemv_shared(sp.ty, dW, sp.row_stride, sp.col_off, sp.n_out, sp.n_in, dX, dY, T, 0);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            return ms * 1000.0 / it;
        };
        const double tb8 = time_it(8, iters / 2 + 1), ts8 = time_shared(8, iters / 2 + 1);
        std::printf("  shared T=8: base %8.1f us  shared %8.1f us  (%.2fx) bitwise=%s\n", tb8, ts8, tb8 / ts8,
                    sh_eq ? "yes" : "NO");
        CK(cudaFree(dW)); CK(cudaFree(dY));
    }
    // per-token dense accounting (T=1 call cost x reads a token)
    double ms_tok = 0, gb_tok = 0;
    for (size_t i = 0; i < sizeof(SPECS) / sizeof(SPECS[0]); ++i) {
        const Spec& sp = SPECS[i];
        if (!sp.counted) continue;
        ms_tok += sp.per_token * us_of_spec[i] / 1000.0;
        gb_tok += sp.per_token * (double) sp.n_out * (double) (sp.n_in / 32) * (sp.ty == T_Q4_K || sp.ty == T_Q5_K ? 0.0 : 0.0);
    }
    // bytes: exact block accounting
    double bytes_tok = 0;
    for (size_t i = 0; i < sizeof(SPECS) / sizeof(SPECS[0]); ++i) {
        const Spec& sp = SPECS[i];
        if (!sp.counted) continue;
        const double bpb = (sp.ty == T_Q5_1) ? 24.0 / 32 : (sp.ty == T_Q8_0) ? 34.0 / 32 : (sp.ty == T_Q4_K) ? 144.0 / 256 : 176.0 / 256;
        bytes_tok += sp.per_token * (double) sp.n_out * (double) sp.n_in * bpb;
    }
    (void) gb_tok;
    std::printf("per token (card 0): dense matvec cost %.2f ms over %.3f GB read (%.0f GB/s effective)\n", ms_tok, bytes_tok / 1e9,
                bytes_tok / (ms_tok * 1e-3) / 1e9);
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
