// hc_bench.hip — k_hc on its own, through the engine's own entry point (hc_read in
// kernels.cu's part 3), so the launch geometry, the barrier grid and the scratch layout
// are the engine's rather than a copy of them.
//
//   hipcc <the build's -D flags, plus -DFNX_KPART=3> hc_bench.hip -o hc_bench
//   ./hc_bench [T] [iters] [q8]
//
// Prints the per-call time and a checksum of every output, so a rewritten kernel can be proved
// bit-identical to this one without reloading a 36 GB model. `q8` = 1 asks for the q8_1 twin the
// engine always passes (a.q8/a.tq/a.td, checksummed as `q8:`): the default arm passes none, so
// before this flag the arm that writes them was never exercised here.
#define FNX_KPART 3
#include "kernels.cu"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

// part 0 owns the q8_1 twin registry; this TU fills it for the q8 arm (empty otherwise)
namespace fnx {
std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> t;
    return t;
}
}  // namespace fnx

static uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char** argv) {
    using namespace fnx;
    const int T = argc > 1 ? atoi(argv[1]) : 3;
    const int iters = argc > 2 ? atoi(argv[2]) : 200;
    const bool with_q8 = argc > 3 && atoi(argv[3]) != 0;   // the q8_1 twin the engine always passes
    const bool with_bo = argc > 4 && atoi(argv[4]) != 0;   // the residual term the engine passes: R becomes an output
    const bool no_winj = argc > 5 && atoi(argv[5]) != 0;   // the head/mix projections pass w_inj=nullptr: no inject rows, no inject output
    if (T < 1 || T > MAXT) { fprintf(stderr, "T 1..%d\n", MAXT); return 2; }

    // deterministic inputs: R, w_norm, inj_prev, the q8_0 down and up weights, the bf16 inject rows
    std::vector<float> hR((size_t) T * D), hinj((size_t) T * HC), hwn(D);
    std::vector<int8_t> hwq1((size_t) LR * D), hwq2((size_t) D * LR);
    std::vector<uint16_t> hwd1((size_t) LR * (D / 32)), hwd2((size_t) D * (LR / 32)), hwinj((size_t) HC * D);
    // splitmix64. The old s*1664525+1013904223 LCG returned bits 8..14, so it repeated every
    // 32768 values while hwq2 is 2,097,152 int8 = 64 periods: weight row urow equalled urow+128,
    // and every cc*N+dc row (2048 apart) was bit-identical. A harness whose weights repeat cannot
    // detect a wrong-row read at a multiple of 128 rows, and cannot tell the four streams apart.
    // Same distribution as before (uniform in [-63, 63]), no short period.
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        return (int) ((z >> 33) & 0x7f) - 63;
    };
    for (auto& v : hR) v = (float) rnd() / 64.f;
    for (auto& v : hinj) v = (float) rnd() / 64.f;
    for (auto& v : hwn) v = 1.f + 0.05f * (float) rnd() / 64.f;
    for (auto& v : hwq1) v = (int8_t) rnd() * 2;
    for (auto& v : hwq2) v = (int8_t) rnd() * 2;
    auto to_f16 = [](float f) { __half h = __float2half(f); return *(uint16_t*) &h; };
    for (auto& v : hwd1) v = to_f16(0.004f);
    for (auto& v : hwd2) v = to_f16(0.004f);
    for (auto& v : hwinj) v = to_f16(0.25f + 0.02f * (float) rnd() / 64.f);
    // Guard, one line: the old LCG repeated every 32768 values, so weight row urow was bit-identical to
    // urow+128 and a wrong-row read at a multiple of 128 rows could not be seen. Refuse to run if that
    // (or plain adjacency) comes back -- a harness that cannot tell the rows apart proves nothing.
    if (hwq2.size() < (size_t) 129 * LR || !memcmp(hwq2.data(), hwq2.data() + (size_t) 128 * LR, LR) ||
        !memcmp(hwq2.data(), hwq2.data() + LR, LR)) {
        fprintf(stderr, "hc_bench: input generator repeats (weight rows identical), refusing to run\n");
        return 1;
    }

    float *dR, *d_ip, *d_wn, *d_mix, *d_inj, *d_scratch;
    int8_t *dq1, *dq2;
    uint16_t *dd1, *dd2, *dwinj;
    unsigned* d_err;
    block_q8_1* dq8 = nullptr;   // the q8 arm's twin: a.q8, a.tq, a.td
    int8_t* dtq = nullptr;
    float* dtd = nullptr;
    float* dbo = nullptr;        // the bo arm's residual term: R is written back
    const size_t q8_blocks = (size_t) T * (N / 32);
    const size_t sf = hc_scratch_floats(MAXT);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "alloc: %s\n", cudaGetErrorString(e_)); return 1; } } while (0)
    CK(cudaMalloc((void**) &dR, sizeof(float) * T * D));
    CK(cudaMalloc((void**) &d_ip, sizeof(float) * T * HC));
    CK(cudaMalloc((void**) &d_wn, sizeof(float) * D));
    CK(cudaMalloc((void**) &d_mix, sizeof(float) * T * N));
    CK(cudaMalloc((void**) &d_inj, sizeof(float) * T * HC));
    CK(cudaMalloc((void**) &d_scratch, sizeof(float) * sf));
    CK(cudaMalloc((void**) &dq1, hwq1.size()));
    CK(cudaMalloc((void**) &dq2, hwq2.size()));
    CK(cudaMalloc((void**) &dd1, hwd1.size() * 2));
    CK(cudaMalloc((void**) &dd2, hwd2.size() * 2));
    CK(cudaMalloc((void**) &dwinj, hwinj.size() * 2));
    CK(cudaMalloc((void**) &d_err, 4));
    cudaMemcpy(dR, hR.data(), sizeof(float) * T * D, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ip, hinj.data(), sizeof(float) * T * HC, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wn, hwn.data(), sizeof(float) * D, cudaMemcpyHostToDevice);
    cudaMemcpy(dq1, hwq1.data(), hwq1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dq2, hwq2.data(), hwq2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dd1, hwd1.data(), hwd1.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dd2, hwd2.data(), hwd2.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwinj, hwinj.data(), hwinj.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_scratch, 0, sizeof(float) * sf);
    cudaMemset(d_err, 0, 4);
    {
        // a NaN poison instead of 0: `mixed` is a sum of finite floats, so a NaN can only come from
        // the poison -- an unwritten slot is then countable rather than indistinguishable from 0
        const unsigned pat = 0x7fc00000u; float nanv; memcpy(&nanv, &pat, 4);
        std::vector<float> hp((size_t) T * N, nanv);
        cudaMemcpy(d_mix, hp.data(), sizeof(float) * T * N, cudaMemcpyHostToDevice);
    }
    if (with_bo) {
        CK(cudaMalloc((void**) &dbo, sizeof(float) * T * N));
        std::vector<float> hbo((size_t) T * N);
        for (auto& v : hbo) v = 0.5f + 0.02f * (float) rnd() / 64.f;
        cudaMemcpy(dbo, hbo.data(), sizeof(float) * T * N, cudaMemcpyHostToDevice);
    }
    if (with_q8) {
        CK(cudaMalloc((void**) &dq8, sizeof(block_q8_1) * q8_blocks));
        CK(cudaMalloc((void**) &dtq, (size_t) T * N));
        CK(cudaMalloc((void**) &dtd, sizeof(float) * q8_blocks));
        // a poison value, so a row the kernel never writes shows up in the checksum rather than reading as zero
        cudaMemset(dq8, 0xa5, sizeof(block_q8_1) * q8_blocks);
        cudaMemset(dtq, 0xa5, (size_t) T * N);
        for (size_t i = 0; i < q8_blocks; ++i) { const float p = -1.f; cudaMemcpy(dtd + i, &p, 4, cudaMemcpyHostToDevice); }
        fnx::q8_twins().push_back({(const char*) dq8, sizeof(block_q8_1) * q8_blocks, dtq, dtd});
    }

    const int grid = hc_prepare(d_scratch, 0);   // the engine's own choice: min(CUs, H_BLOCKS)
    printf("T=%d iters=%d grid=%d H_DT=%d H_BLOCKS=%d H_NS=%d H_ROWS=%d  D=%d N=%d HC=%d LR=%d\n",
           T, iters, grid, H_DT, H_BLOCKS, H_NS, H_ROWS, D, N, HC, LR);

    Q8S wd{dq1, dd1}, wu{dq2, dd2};
    for (int i = 0; i < 3; ++i)
        hc_read(dR, dbo, d_ip, d_wn, wd, wu, (no_winj ? nullptr : dwinj), 1e-6f, d_mix, d_inj, d_scratch, d_err, T, (void*) 0, dq8);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "warm-up: %s\n", cudaGetErrorString(e)); return 1; }

    // HC_REPS=n: run the same call n times from identical inputs and compare `mixed` element-wise.
    // An FNV hash of mixed is not a determinism oracle -- the buffer carries values near 1e-13 where
    // one ulp flips the hash -- so the verdict has to be per element, and it has to say where.
    const int reps = getenv("HC_REPS") ? atoi(getenv("HC_REPS")) : 0;
    if (reps > 1) {
        if (with_bo) printf("reps: NOTE bo=1 rewrites R every call, so these calls are not identical inputs\n");
        std::vector<float> ref((size_t) T * N), cur((size_t) T * N);
        int ndiff_calls = 0, worst_j = -1; float worst = 0.f;
        for (int r = 0; r < reps; ++r) {
            hc_read(dR, dbo, d_ip, d_wn, wd, wu, (no_winj ? nullptr : dwinj), 1e-6f, d_mix, d_inj, d_scratch, d_err, T, (void*) 0, dq8);
            CK(cudaDeviceSynchronize());
            cudaMemcpy(cur.data(), d_mix, sizeof(float) * T * N, cudaMemcpyDeviceToHost);
            if (r == 0) { ref = cur; continue; }
            int nd = 0;
            for (size_t j = 0; j < (size_t) T * N; ++j) {
                if (cur[j] != ref[j]) {
                    ++nd;
                    const float d = cur[j] - ref[j] < 0 ? ref[j] - cur[j] : cur[j] - ref[j];
                    if (d > worst) { worst = d; worst_j = (int) j; }
                }
            }
            if (nd) ++ndiff_calls;
            printf("reps: call %d vs 1: %d of %d mixed floats differ\n", r + 1, nd, T * N);
        }
        if (worst_j >= 0)
            printf("reps: worst |diff| %.6g at k=%d col=%d (col%%32=%d)\n",
                   worst, worst_j / N, worst_j % N, worst_j % 32);
        printf("reps: VERDICT %s -- %d of %d calls differ from the first\n",
               ndiff_calls ? "NON-DETERMINISTIC" : "deterministic", ndiff_calls, reps - 1);
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i)
        hc_read(dR, dbo, d_ip, d_wn, wd, wu, (no_winj ? nullptr : dwinj), 1e-6f, d_mix, d_inj, d_scratch, d_err, T, (void*) 0, dq8);
    cudaEventRecord(e1);
    e = cudaEventSynchronize(e1);
    if (e != cudaSuccess) { fprintf(stderr, "run: %s\n", cudaGetErrorString(e)); return 1; }
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    printf("per call: %.1f us   (%d calls in %.3f ms)\n", ms * 1000.f / iters, iters, ms);

#ifdef HC_DBG_RED
    // one more call with the debug buffer attached, so r[] and red[] reflect the same state the checksums do
    float* d_dbg = nullptr;
    {
        const size_t n = (size_t) H_BLOCKS * T * H_DT + (size_t) H_BLOCKS * T * (H_DT / 32);
        CK(cudaMalloc((void**) &d_dbg, sizeof(float) * n));
        cudaMemset(d_dbg, 0, sizeof(float) * n);
        CK(cudaMemcpyToSymbol(g_hc_dbg, &d_dbg, sizeof(float*)));
        hc_read(dR, dbo, d_ip, d_wn, wd, wu, (no_winj ? nullptr : dwinj), 1e-6f, d_mix, d_inj, d_scratch, d_err, T, (void*) 0, dq8);
        CK(cudaDeviceSynchronize());
        if (const char* dp = getenv("HC_DUMP_RED")) {
            std::vector<float> dbg(n);
            cudaMemcpy(dbg.data(), d_dbg, sizeof(float) * n, cudaMemcpyDeviceToHost);
            if (FILE* f = fopen(dp, "wb")) { fwrite(dbg.data(), 4, n, f); fclose(f); }
            printf("dbg: %zu floats of r+red -> %s (H_BLOCKS %d T %d H_DT %d)\n", n, dp, H_BLOCKS, T, H_DT);
        }
    }
#endif
    std::vector<float> om((size_t) T * N), oR((size_t) T * D), oi((size_t) T * HC), op((size_t) H_NS * T * H_ROWS);
    // the whole used scratch (part, ssp, loq, lod), not only part: ssp is what rs and therefore lo/inject/mixed come from,
    // and it was the one output this harness could not see
    const size_t used = hc_scratch_floats(T) - 1;   // the last float is the barrier counter, which moves
    std::vector<float> osc(used);
    cudaMemcpy(om.data(), d_mix, sizeof(float) * T * N, cudaMemcpyDeviceToHost);
    {
        size_t never = 0;
        for (float v : om) { unsigned b; memcpy(&b, &v, 4); never += (b == 0x7fc00000u); }
        if (never) printf("mixed: %zu of %zu slots NEVER WRITTEN (NaN poison survived)\n", never, om.size());
    }
    cudaMemcpy(oR.data(), dR, sizeof(float) * T * D, cudaMemcpyDeviceToHost);
    cudaMemcpy(oi.data(), d_inj, sizeof(float) * T * HC, cudaMemcpyDeviceToHost);
    cudaMemcpy(osc.data(), d_scratch, sizeof(float) * used, cudaMemcpyDeviceToHost);
    std::copy(osc.begin(), osc.begin() + (size_t) H_NS * T * H_ROWS, op.begin());
    double s2 = 0; for (float v : om) s2 += (double) v * v;
    unsigned err = 0; cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost);
    printf("checksums: mixed %016llx  R %016llx  inject %016llx  part %016llx\n",
           (unsigned long long) fnv(om.data(), om.size() * 4), (unsigned long long) fnv(oR.data(), oR.size() * 4),
           (unsigned long long) fnv(oi.data(), oi.size() * 4), (unsigned long long) fnv(op.data(), op.size() * 4));
    if (with_q8) {   // the twin the engine consumes: a row the kernel never wrote keeps its poison
        std::vector<block_q8_1> oq(q8_blocks);
        std::vector<int8_t> otq((size_t) T * N);
        std::vector<float> otd(q8_blocks);
        cudaMemcpy(oq.data(), dq8, sizeof(block_q8_1) * q8_blocks, cudaMemcpyDeviceToHost);
        cudaMemcpy(otq.data(), dtq, (size_t) T * N, cudaMemcpyDeviceToHost);
        cudaMemcpy(otd.data(), dtd, sizeof(float) * q8_blocks, cudaMemcpyDeviceToHost);
        size_t unwritten = 0;
        for (size_t i = 0; i < q8_blocks; ++i) {
            const unsigned char* p = (const unsigned char*) &oq[i];
            bool all = true;
            for (size_t j = 0; j < sizeof(block_q8_1); ++j) all &= p[j] == 0xa5;
            unwritten += all;
        }
        printf("q8: %016llx  tq %016llx  td %016llx  blocks never written %zu of %zu\n",
               (unsigned long long) fnv(oq.data(), oq.size() * sizeof(block_q8_1)),
               (unsigned long long) fnv(otq.data(), otq.size()), (unsigned long long) fnv(otd.data(), otd.size() * 4),
               unwritten, q8_blocks);
    }
    {
        const size_t np = (size_t) H_NS * T * H_ROWS, ns = (size_t) T * H_NS;
        const size_t nq = (size_t) T * LR / 4, nloq = (size_t) T * LR / 2, nd = (size_t) T * LR / 32;   // loq int8 = T*LR/4 floats; the f16 reserve is T*LR/2; lod starts after it
        printf("scratch: %016llx  (part %016llx  ssp %016llx  loq %016llx  lod %016llx)\n",
               (unsigned long long) fnv(osc.data(), used * 4), (unsigned long long) fnv(osc.data(), np * 4),
               (unsigned long long) fnv(osc.data() + np, ns * 4),
               (unsigned long long) fnv(osc.data() + np + ns, nq * 4),
               (unsigned long long) fnv(osc.data() + np + ns + nloq, nd * 4));
    }
    if (const char* dp = getenv("HC_DUMP_ALL")) {   // every output, for the CPU reference A/B
        char f[512];
        snprintf(f, sizeof f, "%s.mixed", dp);   if (FILE* g = fopen(f, "wb")) { fwrite(om.data(), 4, om.size(), g); fclose(g); }
        snprintf(f, sizeof f, "%s.inject", dp);  if (FILE* g = fopen(f, "wb")) { fwrite(oi.data(), 4, oi.size(), g); fclose(g); }
        snprintf(f, sizeof f, "%s.R", dp);       if (FILE* g = fopen(f, "wb")) { fwrite(oR.data(), 4, oR.size(), g); fclose(g); }
        snprintf(f, sizeof f, "%s.scratch", dp); if (FILE* g = fopen(f, "wb")) { fwrite(osc.data(), 4, osc.size(), g); fclose(g); }
        snprintf(f, sizeof f, "%s.meta", dp);
        if (FILE* g = fopen(f, "w")) {
            fprintf(g, "T %d\ngrid %d\nH_DT %d\nH_BLOCKS %d\nH_NS %d\nH_ROWS %d\nD %d\nN %d\nHC %d\nLR %d\n"
                       "iters %d\nq8 %d\nbo %d\npart_floats %zu\nssp_floats %zu\nused_floats %zu\n",
                    T, grid, H_DT, H_BLOCKS, H_NS, H_ROWS, D, N, HC, LR, iters, (int) with_q8, (int) with_bo,
                    (size_t) H_NS * T * H_ROWS, (size_t) T * H_NS, used);
            fclose(g);
        }
        printf("dump: %s.{mixed,inject,R,scratch,meta}\n", dp);
    }
    if (const char* dp = getenv("HC_DUMP_MIX")) {   // the kernel's own output, for a binary-to-binary diff
        char f1[512], f2[512];
        snprintf(f1, sizeof f1, "%s.mixed", dp); snprintf(f2, sizeof f2, "%s.inject", dp);
        if (FILE* f = fopen(f1, "wb")) { fwrite(om.data(), 4, om.size(), f); fclose(f); }
        if (FILE* f = fopen(f2, "wb")) { fwrite(oi.data(), 4, oi.size(), f); fclose(f); }
    }
    if (getenv("HC_DUMP_SSP")) {
        const size_t np = (size_t) H_NS * T * H_ROWS;
        printf("ssp:");
        for (size_t i = 0; i < (size_t) T * H_NS; ++i) printf(" %.9g", osc[np + i]);
        printf("\n");
    }
    printf("sanity: |mixed|^2 %.6g   err bits 0x%x\n", s2, err);
    if (err) { fprintf(stderr, "ERR 0x%x: a grid barrier timed out; the outputs above are NOT trustworthy\n", err); return 1; }
    return 0;
}
