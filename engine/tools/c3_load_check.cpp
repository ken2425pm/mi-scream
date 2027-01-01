// c3_load_check — host-only check of the FNX_C3 loader: validates the nemotron_h_moe GGUF against the geometry, prints
// the placement plan, and runs the Q5_0 -> Q5_1 block repack test (C3-4) on real blocks of the file. Built with g++
// and no CUDA (links c3_load.cpp + gguf.cpp):
//   g++ -std=c++17 -O1 -DFNX_NCARD=2 -DFNX_27B=0 -DFNX_Q35=0 -DFNX_C3=1 -I engine/src \
//       engine/tools/c3_load_check.cpp engine/src/c3_load.cpp engine/src/gguf.cpp -o build/c3_load_check
//   build/c3_load_check MODEL.gguf [--scan]      (--scan: read every Q5_0 block for the -16*d exactness test)
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "c3_load.hpp"

using namespace fnx;

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s MODEL.gguf [--scan]\n", argv[0]); return 2; }
    bool scan = false;
    for (int i = 2; i < argc; ++i) scan = scan || std::strcmp(argv[i], "--scan") == 0;
    try {
        Gguf g(argv[1]);
        c3_validate(g);
        const C3Plan plan = c3_plan(g);
        c3_print_plan(plan, stdout);

        // Q5_0 -> Q5_1 repack: dequantize 64 sampled fresh blocks of every Q5_0 tensor both ways and compare bitwise
        uint64_t blocks = 0, differed = 0, zerodiff = 0;
        double worst = 0;
        for (const auto& kvp : g.tensors()) {
            const Tensor& t = kvp.second;
            if (t.type != T_Q5_0) continue;
            const uint64_t nb = t.nbytes / 22;
            for (int k = 0; k < 64; ++k) {
                const uint64_t i = nb <= 64 ? (uint64_t) k : (uint64_t) ((double) k / 64.0 * (double) (nb - 1));
                const uint8_t* src = t.data + i * 22;
                uint8_t dst[24];
                c3_q5_0_block_to_q5_1(src, dst);
                float a[32], b[32];
                c3_q5_0_block_dequant(src, a);
                c3_q5_1_block_dequant(dst, b);
                ++blocks;
                for (int j = 0; j < 32; ++j) {
                    if (a[j] != b[j]) ++differed;   // numeric equality: -0.0 == +0.0 counts as equal
                    if (std::memcmp(&a[j], &b[j], 4) != 0 && a[j] == b[j]) ++zerodiff;   // only the zero sign differed
                    const double d = a[j] > b[j] ? (double) a[j] - b[j] : (double) b[j] - a[j];
                    if (d > worst) worst = d;
                }
            }
        }
        std::printf("c3_load_check: Q5_0 -> Q5_1 repack: %llu sampled blocks, %llu of %llu values differ (max |a-b| %.3g; %llu are ±0 sign-only)\n",
                    (unsigned long long) blocks, (unsigned long long) differed, (unsigned long long) blocks * 32, worst,
                    (unsigned long long) zerodiff);
        if (differed) { std::printf("c3_load_check: FAILED: the Q5_0 -> Q5_1 repack is not value-exact\n"); return 1; }
        if (scan) {
            const C3Q5Scan s = c3_q5_0_scan(g);
            std::printf("c3_load_check: Q5_0 scan: %llu blocks, max |d| %.6g, blocks whose -16*d is not exact in f16: %llu\n",
                        (unsigned long long) s.blocks, s.max_abs_d, (unsigned long long) s.inexact);
            if (s.inexact) { std::printf("c3_load_check: FAILED: %llu Q5_0 blocks cannot be repacked exactly\n", (unsigned long long) s.inexact); return 1; }
        }
        std::printf("c3_load_check: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("c3_load_check: FAILED: %s\n", e.what());
        return 1;
    }
}
