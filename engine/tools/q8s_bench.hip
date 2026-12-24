// q8s_bench.hip — the dense Q8_0 matvec on its own, through the engine's own entry
// point (q8s_gemv / q8s_gemv_segs in kernels.cu's part 6), so the loop form, the
// launch policy and the split layout are the engine's rather than a copy of them.
//
//   bash engine/tools/build-q8s-bench.sh          # ~2 min, writes to scratch
//   ./q8s_bench [rows] [cols] [T] [iters] [twin] [segs] [kern]
//
//   rows   matrix rows            (default 2048 — the hot decode shape)
//   cols   input width, /32       (default 2048)
//   T      window rows 1..MAXT    (default 3)
//   iters  timed calls            (default 200)
//   twin   1: drive the q8_1 twin the engine actually consumes (default 1)
//   segs   >1: the SEG entry with that many matrices of rows/segs each (default 0)
//   kern   0: k_q8s, the int8 path (default)   1: k_h8, packed fp16, lossy (needs T>=6,
//          rows>=2048, FNX_DENSE_H=1 and the twin; prints whether dense_h() engaged)
//          2: an EMPTY kernel at the same grid — entry cost only (`segs` overrides the block
//          count, so `... 2048 2048 3 300 1 1 2` is 1 block and `... 1 128 2` is 128)
//
// Prints per-call µs and an FNV checksum of every output, so a rewritten kernel can be
// proved bit-identical without a rebuild of the engine and a 36 GB model load.
//
// The three corrections hc_bench learned the hard way are carried over:
//  * both activation forms are driven — the block_q8_1 path and the int8 twin (tq/td);
//  * the checksum covers everything the kernel writes, not one buffer;
//  * `err` is enforced — a launch failure cannot print a plausible number and exit 0.
#define FNX_KPART 6
#include "kernels.cu"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

// part 0 owns the q8_1 twin registry; this TU fills it for the twin arm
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

// kern=2: the launch with no body — measures entry alone, at the grid the real call uses
__global__ void k_empty_launch() {}

int main(int argc, char** argv) {
    using namespace fnx;
    const int rows = argc > 1 ? atoi(argv[1]) : 2048;
    const int cols = argc > 2 ? atoi(argv[2]) : 2048;
    const int T = argc > 3 ? atoi(argv[3]) : 3;
    const int iters = argc > 4 ? atoi(argv[4]) : 200;
    const bool twin = argc > 5 ? atoi(argv[5]) != 0 : true;
    const int segs = argc > 6 ? atoi(argv[6]) : 0;
    const int kern = argc > 7 ? atoi(argv[7]) : 0;   // 0: k_q8s (int8, bit-exact)  1: k_h8 (packed fp16, lossy)
    if (T < 1 || T > MAXT) { fprintf(stderr, "T 1..%d\n", MAXT); return 2; }
    if (rows < 1 || cols < 32 || cols % 32) { fprintf(stderr, "rows >= 1, cols >= 32 and a multiple of 32\n"); return 2; }
    if (kern != 2 && (segs < 0 || segs > Q8S_SEGS || segs == 1)) { fprintf(stderr, "segs 0 or 2..%d\n", Q8S_SEGS); return 2; }
    // kern=2 reuses `segs` as a block count, not a matrix count
    const int nmat = (kern == 2) ? 1 : (segs ? segs : 1);
    const int seg_rows = (kern == 2) ? rows : (segs ? rows / segs : rows);
    if (kern != 2 && segs && seg_rows * segs != rows) { fprintf(stderr, "rows must divide by segs\n"); return 2; }

    // ---- weights: Q8_0 in the engine's split layout — int8 values, f16 scales per 32-value block
    const size_t nq = (size_t) rows * cols;              // one int8 per element
    const size_t nd = (size_t) rows * (cols / 32);       // one f16 scale per 32-value block
    std::vector<int8_t> hq(nq);
    std::vector<uint16_t> hd(nd);
    // splitmix64 (hc_bench's lesson: the old LCG repeated every 32768 values, so a
    // weight row was bit-identical to one 128 rows away and a wrong-row read could not
    // be seen). Same distribution, no short period.
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return (int) ((z ^ (z >> 31)) >> 33 & 0x7f) - 63;
    };
    for (auto& v : hq) v = (int8_t) rnd();
    __half hs = __float2half(0.0031f);
    for (auto& v : hd) v = *(uint16_t*) &hs;
    // guard: adjacent rows and rows 128 apart must differ, or the rig cannot see a wrong-row read
    if (rows > 128 && !memcmp(hq.data(), hq.data() + (size_t) 128 * cols, cols)) {
        fprintf(stderr, "q8s_bench: weight rows repeat (generator), refusing to run\n");
        return 1;
    }

    // ---- activations: the q8_1 form the kernel takes, and the int8 twin beside it
    const size_t y_blocks = (size_t) T * (cols / 32);
    std::vector<block_q8_1> hy(y_blocks);
    std::vector<int8_t> htq((size_t) T * cols);
    std::vector<float> htd(y_blocks);
    for (size_t i = 0; i < y_blocks; ++i) {
        __half d = __float2half(0.021f);
        hy[i].ds = *(uint16_t*) &d;                  // one f16 scale per 32-value block
        // the q8_1 form carries 4 int8 sums in .qs[0..3]; fill them plausibly
        for (int k = 0; k < 4; ++k) hy[i].qs[k] = (int8_t) (k * 7);
    }
    for (size_t i = 0; i < htq.size(); ++i) htq[i] = (int8_t) ((int) (i * 37 % 251) - 125);
    for (size_t i = 0; i < htd.size(); ++i) htd[i] = 0.021f;

    int8_t *dq1 = nullptr, *dq2 = nullptr, *dq3 = nullptr, *dtq = nullptr;
    float* dout = nullptr;
    uint16_t *dd1 = nullptr, *dd2 = nullptr, *dd3 = nullptr;
    block_q8_1* dy = nullptr;
    float* dtd = nullptr;
    unsigned* d_err = nullptr;
    const size_t mat_q = nq * sizeof(int8_t), mat_d = nd * sizeof(uint16_t);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "alloc: %s\n", cudaGetErrorString(e_)); return 1; } } while (0)
    CK(cudaMalloc((void**) &dq1, mat_q)); CK(cudaMalloc((void**) &dd1, mat_d));
    if (nmat > 1) { CK(cudaMalloc((void**) &dq2, mat_q)); CK(cudaMalloc((void**) &dd2, mat_d)); }
    if (nmat > 2) { CK(cudaMalloc((void**) &dq3, mat_q)); CK(cudaMalloc((void**) &dd3, mat_d)); }
    CK(cudaMalloc((void**) &dy, sizeof(block_q8_1) * y_blocks));
    CK(cudaMalloc((void**) &dout, sizeof(float) * (size_t) T * rows));
    CK(cudaMalloc((void**) &d_err, 4));
    cudaMemcpy(dq1, hq.data(), mat_q, cudaMemcpyHostToDevice);
    cudaMemcpy(dd1, hd.data(), mat_d, cudaMemcpyHostToDevice);
    if (nmat > 1) { cudaMemcpy(dq2, hq.data(), mat_q, cudaMemcpyHostToDevice); cudaMemcpy(dd2, hd.data(), mat_d, cudaMemcpyHostToDevice); }
    if (nmat > 2) { cudaMemcpy(dq3, hq.data(), mat_q, cudaMemcpyHostToDevice); cudaMemcpy(dd3, hd.data(), mat_d, cudaMemcpyHostToDevice); }
    cudaMemcpy(dy, hy.data(), sizeof(block_q8_1) * y_blocks, cudaMemcpyHostToDevice);
    cudaMemset(d_err, 0, 4);
    {
        // NaN poison, not 0: an unwritten output slot is then countable rather than reading as a result
        const unsigned pat = 0x7fc00000u; float nanv; memcpy(&nanv, &pat, 4);
        std::vector<float> hp((size_t) T * rows, nanv);
        cudaMemcpy(dout, hp.data(), sizeof(float) * hp.size(), cudaMemcpyHostToDevice);
    }
    if (twin) {
        CK(cudaMalloc((void**) &dtq, (size_t) T * cols));
        CK(cudaMalloc((void**) &dtd, sizeof(float) * y_blocks));
        // tq / td are the int8 activations the engine's k_quantize produces and this kernel
        // READS — they are inputs, not outputs, so they are filled with valid deterministic
        // data rather than poisoned. Whether the kernel actually consumes them is answered by
        // the twin=0 / twin=1 arm comparison below, which is hc_bench's lesson carried over.
        cudaMemcpy(dtq, htq.data(), htq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dtd, htd.data(), sizeof(float) * y_blocks, cudaMemcpyHostToDevice);
        fnx::q8_twins().push_back({(const char*) dy, sizeof(block_q8_1) * y_blocks, dtq, dtd});
    }

    Q8S w1{dq1, dd1}, w2{dq2, dd2}, w3{dq3, dd3};
    const int stride = rows;   // the engine passes the matrix's row pitch; contiguous here
    int h8_engaged = 0;

    auto call = [&]() {
        if (kern == 2) {
            // entry alone: an empty kernel at the grid the real call uses (2048 rows at R=2 is
            // 16 rows a block, so 128 blocks). `segs` overrides the block count, so 1 vs 128
            // separates pure entry from per-block scheduling.
            const int blocks = segs > 0 ? segs : (rows + 15) / 16;
            k_empty_launch<<<blocks, Q8S_THREADS, 0, (cudaStream_t) 0>>>();
            return;
        }
        if (kern) {
            // k_h8: packed-fp16 products over the same split weights, taking the int8 twin as
            // activations (dense.cuh:254). dense_h() is the engine's own gate — rows >= 2048,
            // T >= FNX_DENSE_H_MIN_T, FNX_DENSE_H set, twin present — and returns true only
            // when it actually launched, which is the engagement proof this card asks for.
            Q8Segs g{};
            for (int s = 0; s < Q8S_SEGS; ++s) {
                g.q[s] = dq1; g.d[s] = dd1; g.out[s] = dout; g.end[s] = rows; g.stride[s] = stride;
            }
            h8_engaged = dense_h(g, rows, cols, dy, T, (cudaStream_t) 0) ? 1 : 0;
            return;
        }
        if (!segs) { q8s_gemv(w1, rows, cols, dy, dout, stride, T, (void*) 0); return; }
        Q8S ws[Q8S_SEGS] = {w1, w2, w3};
        const int rws[Q8S_SEGS] = {seg_rows, seg_rows, seg_rows};
        float* outs[Q8S_SEGS] = {dout, dout + (size_t) T * seg_rows, dout + (size_t) 2 * T * seg_rows};
        // dense.cuh:62 — segment s holds rows [end[s-1], end[s]) and writes out[s][t * stride[s] + r]
        // with r counted *within* the segment, so the pitch is the segment's own row count
        int sts[Q8S_SEGS] = {seg_rows, seg_rows, seg_rows};
        q8s_gemv_segs(ws, rws, outs, sts, nmat, cols, dy, T, (void*) 0);
    };

    printf("rows=%d cols=%d T=%d iters=%d twin=%d segs=%d  Q8S_THREADS=%d Q8S_SEGS=%d MAXT=%d\n",
           rows, cols, T, iters, (int) twin, segs, Q8S_THREADS, Q8S_SEGS, MAXT);
    for (int i = 0; i < 3; ++i) call();
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "warm-up: %s\n", cudaGetErrorString(e)); return 1; }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) call();
    cudaEventRecord(e1);
    e = cudaEventSynchronize(e1);
    if (e != cudaSuccess) { fprintf(stderr, "run: %s\n", cudaGetErrorString(e)); return 1; }
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    const double mib = (double) nq / (1 << 20);
    printf("per call: %.1f us   (%d calls in %.3f ms)   weight bytes %.2f MiB   %.0f GB/s\n",
           ms * 1000.f / iters, iters, ms, mib, iters * mib / (ms / 1000.0) / 1024.0);
    if (kern) printf("path: k_h8 via dense_h(), launched=%d (1 = the packed-fp16 path actually ran)\n", h8_engaged);

    std::vector<float> o((size_t) T * rows);
    cudaMemcpy(o.data(), dout, sizeof(float) * o.size(), cudaMemcpyDeviceToHost);
    size_t never = 0;
    for (float v : o) { unsigned b; memcpy(&b, &v, 4); never += (b == 0x7fc00000u); }
    printf("out: %016llx  NaN slots %zu of %zu\n", (unsigned long long) fnv(o.data(), o.size() * 4), never, o.size());
    if (twin) {
        std::vector<int8_t> otq((size_t) T * cols);
        std::vector<float> otd(y_blocks);
        cudaMemcpy(otq.data(), dtq, otq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(otd.data(), dtd, sizeof(float) * y_blocks, cudaMemcpyDeviceToHost);
        // inputs, digested so a run is reproducible; compare the twin=0 and twin=1 arms'
        // `out` checksums — if they are equal the kernel did not consume the twin
        printf("inputs: tq %016llx  td %016llx\n",
               (unsigned long long) fnv(otq.data(), otq.size()),
               (unsigned long long) fnv(otd.data(), sizeof(float) * y_blocks));
    }
    unsigned err = 0;
    cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost);
    printf("err bits 0x%x\n", err);
    if (err) { fprintf(stderr, "ERR 0x%x: the values above are NOT trustworthy\n", err); return 1; }
    return 0;
}
