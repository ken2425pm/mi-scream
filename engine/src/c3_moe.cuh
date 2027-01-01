// c3_moe.cuh — the MoE FFN of the Cascade-3 path (FNX_C3, C3-7): decode window over the card's FF slice (928 of the
// 1856 routed width, 1856 of the 3712 shared width).
//
// Per MoE block (blocks 1,3,6,...): the block input x (after RMSNorm, [T][N] f32):
//   router : logits = W_gate_inp (F32 [NEXP][N]) . x   (replicated on both cards: same input, same top-6)
//            probs = sigmoid(logits); select top-6 of probs + exp_probs_b (score space; ties lower index first);
//            weights = probs[sel] / max(sum, 6.103515625e-5) * 2.5
//   routed : for each selected expert e: u = relu2(W_up[e] . x)  [FF=928 rows a card, Q5_1 (repacked Q5_0)]
//            d_e = W_down[e] . u  [N=2688 rows, input columns = this card's 928; Q5_1 or Q8_0 per block]
//   shared : u_s = relu2(W_up_sh . x) [1856 rows a card, Q8_0], d_s = W_down_sh . u_s [N rows, 1856 input cols]
//   out    : y_partial[t] = sum_{s<6} wt[s] * d_{e_s}[t] + d_s[t]     (the two cards' partials ring-summed later)
// All formulas follow llama.cpp fb64e15 llama-graph.cpp build_moe_ffn / build_ffn (relu_clamp 0 -> relu(x)^2,
// sigmoid gating, score-space bias, weights_sum clamp 6.103515625e-5, w_scale 2.5).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "c3_attn.cuh"   // c3_h2f / c3_f2h
#include "model.hpp"

namespace fnx {

constexpr int C3_MO_FF = FF / NCARD;               // 928 routed width a card
constexpr int C3_MO_SH = FF_SH / NCARD;            // 1856 shared width a card
constexpr int C3_MO_NB_UP = N / 32;                // 84 Q5_1 blocks a routed up row (N inputs)
constexpr int C3_MO_NB_DN = C3_MO_FF / 32;         // 29 blocks a routed down row slice
constexpr int C3_MO_UP_ROW = C3_MO_NB_UP * 24;     // 2016 B a Q5_1 up row
constexpr int C3_MO_DN_ROW = C3_MO_NB_DN * 34;     // 986 B a Q8_0 down row slice (Q5_1 slice: 29*24 = 696)
constexpr int C3_MO_SHUP_ROW = N / 32 * 34;        // 2856 B a Q8_0 shared-up row (84 blocks)
constexpr int C3_MO_SHDN_ROW = C3_MO_SH / 32 * 34; // 1972 B a Q8_0 shared-down row (58 blocks)

static_assert(C3_MO_FF == 928 && C3_MO_SH == 1856 && C3_MO_NB_UP == 84 && C3_MO_NB_DN == 29 && C3_MO_UP_ROW == 2016 &&
              C3_MO_DN_ROW == 986 && C3_MO_SHUP_ROW == 2856 && C3_MO_SHDN_ROW == 1972, "c3 moe card layout");
static_assert(NEXP == 128 && TOPK == 6 && N == 2688, "c3 moe geometry");

// ---- repacked SoA expert rows (t_71b32e2b stage 3: 16-byte aligned pieces for the decode gemv) ----------------
// A row of nb 32-value quant sub-blocks is grouped into chunks of up to 32 blocks (one warp's lanes):
//   Q5_1 (24 B a block): chunk c: [A: n*8 B (d f16, m f16, qh u32), padded to 16 B][Q: n*16 B, qs[0..15] as uint4]
//   Q8_0 (34 B a block): chunk c: [D: n*2 B (d f16), padded to 16 B][Q: n*32 B, qs[0..31] as 2x uint4]
// A full chunk (n=32) is 768 B (Q5_1) / 1088 B (Q8_0); the tail chunk (n<32) follows at 768*c / 1088*c. Total bytes
// equal the row-major blocks plus <=16 B pad a chunk. Every warp load is then a coalesced uint2/uint4 (Q5_1) or a
// pair of uint4 plus one f16 (Q8_0) instead of 34-byte-stride scalar reads. The old row-major sizes (C3_MO_UP_ROW,
// C3_MO_DN_ROW, ...) stay defined as the GGUF-source / bench-file sizes.
constexpr int c3_pad16(int x) { return ((x + 15) / 16) * 16; }
constexpr int c3_soa_q5_row(int nb) {
    int t = 0;
    for (int c = 0; c * 32 < nb; ++c) {
        const int r = nb - 32 * c;
        const int n = r < 32 ? r : 32;
        t += c3_pad16(8 * n) + 16 * n;
    }
    return t;
}
constexpr int c3_soa_q8_row(int nb) {
    int t = 0;
    for (int c = 0; c * 32 < nb; ++c) {
        const int r = nb - 32 * c;
        const int n = r < 32 ? r : 32;
        t += c3_pad16(2 * n) + 32 * n;
    }
    return t;
}
constexpr int C3_MO_UP_ROW_SOA = c3_soa_q5_row(C3_MO_NB_UP);      // 2016
constexpr int C3_MO_DN_ROW_Q5_SOA = c3_soa_q5_row(C3_MO_NB_DN);   // 704
constexpr int C3_MO_DN_ROW_Q8_SOA = c3_soa_q8_row(C3_MO_NB_DN);   // 992
constexpr int C3_MO_SHUP_ROW_SOA = c3_soa_q8_row(N / 32);         // 2864
constexpr int C3_MO_SHDN_ROW_SOA = c3_soa_q8_row(C3_MO_SH / 32);  // 1984
static_assert(C3_MO_UP_ROW_SOA == 2016 && C3_MO_DN_ROW_Q5_SOA == 704 && C3_MO_DN_ROW_Q8_SOA == 992 &&
              C3_MO_SHUP_ROW_SOA == 2864 && C3_MO_SHDN_ROW_SOA == 1984, "c3 moe soa layout");
// host: place one 24 B Q5_1 block / one 34 B Q8_0 block at its SoA position in a row (row = the row's SoA bytes)
inline void c3_soa_q5_put(uint8_t* row, int nb, int b, const uint8_t* blk) {
    const int c = b >> 5, i = b & 31;
    const int r = nb - 32 * c;
    const int n = r < 32 ? r : 32;
    const int base = 768 * c;
    std::memcpy(row + base + 8 * i, blk, 8);
    std::memcpy(row + base + c3_pad16(8 * n) + 16 * i, blk + 8, 16);
}
inline void c3_soa_q8_put(uint8_t* row, int nb, int b, const uint8_t* blk) {
    const int c = b >> 5, i = b & 31;
    const int r = nb - 32 * c;
    const int n = r < 32 ? r : 32;
    const int base = 1088 * c;
    std::memcpy(row + base + 2 * i, blk, 2);
    std::memcpy(row + base + c3_pad16(2 * n) + 32 * i, blk + 2, 32);
}

// router logits: grid (NEXP, T), block 256; W [NEXP][N] f32, x [T][N], logits [T][NEXP]
__global__ void __launch_bounds__(256) k_c3_router_logits(
        const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ logits, int T) {
    __shared__ float red[8];
    const int e = (int) blockIdx.x, t = (int) blockIdx.y;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const float* we = W + (size_t) e * N;
    const float* xr = x + (size_t) t * N;
    float s = 0.0f;
    for (int i = tid; i < N; i += 256) s += we[i] * xr[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) tot += red[k];
        logits[t * NEXP + e] = tot;
    }
}

// router top-k: grid (T), block 128 (= NEXP). probs = sigmoid(logits) (stored to probs_out if non-null); select the
// top-6 of probs + bias (ties: lower expert index first) by a parallel argmax over the 128 threads (warp shuffles
// + 4-way shared combine) x 6 rounds; weights = probs[sel] / max(sum, 6.103515625e-5) * 2.5. sel [T][TOPK] int,
// wt [T][TOPK] f32. Same picks, order and float expressions as the C3-7 serial scan (28.5 -> ~4 us a call).
__global__ void __launch_bounds__(128) k_c3_router_topk(
        const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ sel, float* __restrict__ wt,
        float* __restrict__ probs_out, int T) {
    __shared__ float sh_p[NEXP], sh_s[NEXP];
    __shared__ float sh_wv[4];
    __shared__ int sh_wi[4];
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const float l = logits[t * NEXP + tid];
    const float p = 1.0f / (1.0f + expf(-l));
    if (probs_out) probs_out[t * NEXP + tid] = p;
    sh_p[tid] = p;
    sh_s[tid] = p + bias[tid];
    __syncthreads();
    int chosen[TOPK];
    float pv[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        float v = sh_s[tid];
        int i = tid;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if ((tid & 31) == 0) { sh_wv[tid >> 5] = v; sh_wi[tid >> 5] = i; }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_wv[0];
            int bi = sh_wi[0];
            for (int w = 1; w < 4; ++w)
                if (sh_wv[w] > bv || (sh_wv[w] == bv && sh_wi[w] < bi)) { bv = sh_wv[w]; bi = sh_wi[w]; }
            chosen[k] = bi;
            pv[k] = sh_p[bi];
            sh_s[bi] = -INFINITY;                      // mask it for the next pick
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k) sum += pv[k];
        const float denom = sum < 6.103515625e-5f ? 6.103515625e-5f : sum;
        for (int k = 0; k < TOPK; ++k) {
            sel[t * TOPK + k] = chosen[k];
            wt[t * TOPK + k] = (pv[k] / denom) * 2.5f;
        }
    }
}

// decode GEMV (t_71b32e2b stage 3, over the SoA expert rows above): RB warps, one output row a warp, 4/8 rows a
// block; the token's x row staged in shared once (float4 loads); lane l owns blocks l, 32+l, ... in the same order
// as the C3-7 kernel, so the float expressions and outputs are bit-identical (bench checksums unchanged). Loads are
// coalesced uint2/uint4 from the SoA chunks, f16->f32 is the hardware convert (__low2float / __half2float) instead
// of software c3_h2f, relu2=1 folds relu(x)^2 into the store.
#ifndef C3_GEMV_RB
#define C3_GEMV_RB 8
#endif

template <int TY, int RB>
__global__ void __launch_bounds__(RB * 32) k_c3_gemv_v2(
        const uint8_t* __restrict__ W, size_t expert_stride, const int* __restrict__ sel, const float* __restrict__ x,
        float* __restrict__ y, int n_out, int n_in, int T, int x_by_slot, int relu2) {
    extern __shared__ float sx[];                      // [nb][33] the token's x row, padded (lane = block: no bank clash)
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = (int) blockIdx.y, ss = (int) blockIdx.z;
    const int r = (int) blockIdx.x * RB + warp;
    const int e = sel ? sel[t * TOPK + ss] : 0;
    const float* xr = x + (((size_t) (x_by_slot ? ss : 0) * T + t) * (size_t) n_in);
    {
        const int nb4 = n_in >> 2;
        for (int i = tid; i < nb4; i += RB * 32) {
            const float4 v = ((const float4*) xr)[i];
            const int e0 = i * 4, b = e0 >> 5, k = e0 & 31;
            float* o = sx + b * 33 + k;
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
    }
    __syncthreads();
    if (r >= n_out) return;
    const int nb = n_in >> 5;
    float acc = 0.0f;
    if constexpr (TY == T_Q5_1) {
        const uint8_t* row = W + (size_t) e * expert_stride + (size_t) r * (size_t) c3_soa_q5_row(nb);
        for (int c = 0; 32 * c + lane < nb; ++c) {
            const int r_ = nb - 32 * c;
            const int n = r_ < 32 ? r_ : 32;
            const int base = 768 * c;
            uint2 a, q0, q1;
            __builtin_memcpy(&a, row + base + 8 * lane, 8);            // d, m (f16), qh
            const int qoff = base + c3_pad16(8 * n) + 16 * lane;
            __builtin_memcpy(&q0, row + qoff, 8);                      // qs[0..7]
            __builtin_memcpy(&q1, row + qoff + 8, 8);                  // qs[8..15]
            const __half2 hdm = *reinterpret_cast<const __half2*>(&a.x);
            const float dd = __low2float(hdm), mm = __high2float(hdm);
            const uint32_t qh = a.y;
            const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
            const float* xb = sx + (32 * c + lane) * 33;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned byte = (qw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                const int qv0 = (int) ((byte & 0x0Fu) | (((qh >> j) & 1u) << 4));
                const int qv1 = (int) ((byte >> 4) | (((qh >> (j + 16)) & 1u) << 4));
                acc += (dd * (float) qv0 + mm) * xb[j] + (dd * (float) qv1 + mm) * xb[j + 16];
            }
        }
    } else {
        const uint8_t* row = W + (size_t) e * expert_stride + (size_t) r * (size_t) c3_soa_q8_row(nb);
        for (int c = 0; 32 * c + lane < nb; ++c) {
            const int r_ = nb - 32 * c;
            const int n = r_ < 32 ? r_ : 32;
            const int base = 1088 * c;
            const float dd = __half2float(*reinterpret_cast<const __half*>(row + base + 2 * lane));
            const int qoff = base + c3_pad16(2 * n) + 32 * lane;
            uint4 qa, qb;
            __builtin_memcpy(&qa, row + qoff, 16);                     // qs[0..15]
            __builtin_memcpy(&qb, row + qoff + 16, 16);                // qs[16..31]
            const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            const float* xb = sx + (32 * c + lane) * 33;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t w = (qw[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
                const int q0 = (int) (int8_t) (w & 0xFFu), q1 = (int) (int8_t) (w >> 8);
                acc += (dd * (float) q0) * xb[2 * j];
                acc += (dd * (float) q1) * xb[2 * j + 1];
            }
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if (relu2) { const float v = acc > 0.0f ? acc : 0.0f; acc = v * v; }
        y[((size_t) ss * T + t) * n_out + r] = acc;
    }
}

template <int TY>
inline void c3_gemv_v2(const uint8_t* W, size_t expert_stride, const int* sel, const float* x, float* y, int n_out,
                       int n_in, int T, int x_by_slot, int relu2, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    constexpr int RB = C3_GEMV_RB;
    const dim3 g((unsigned) ((n_out + RB - 1) / RB), (unsigned) T, (unsigned) (sel ? TOPK : 1));
    k_c3_gemv_v2<TY, RB><<<g, RB * 32, (size_t) (n_in / 32) * 33 * 4, s>>>(W, expert_stride, sel, x, y, n_out, n_in, T,
                                                                           x_by_slot, relu2);
}

// weight-shared variant for the dense (sel == nullptr) projections at 2 <= T <= 8 (speculative verify batch):
// same warp-per-row layout, block-bit order, per-token accumulation order and shfl reduction as k_c3_gemv_v2
// (bitwise equal per token), but each row's weight bytes are decoded once and applied to up to 4 tokens; the
// input rows are staged in shared in 32-block chunks (chunk c = blocks 32c..32c+31), one barrier per chunk.
// A T > 4 batch is launched as ceil(T/4) tiles (2 weight reads instead of 8 at T=8).
template <int TY, int RB>
__global__ void __launch_bounds__(RB * 32) k_c3_gemv_v2_t(
        const uint8_t* __restrict__ W, size_t expert_stride, const float* __restrict__ x, float* __restrict__ y,
        int n_out, int n_in, int T, int relu2) {
    constexpr int TT = 4;
    extern __shared__ float sx[];   // [4][32][33] padded x chunk
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x * RB + warp;
    const int nb = n_in >> 5;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    const uint8_t* row = W + (size_t) r * (TY == T_Q5_1 ? (size_t) c3_soa_q5_row(nb) : (size_t) c3_soa_q8_row(nb));
    for (int c0 = 0; c0 * 32 < nb; ++c0) {   // chunk of 32 blocks
        const int c = c0;
        const int n = (nb - 32 * c) < 32 ? (nb - 32 * c) : 32;
        // stage x[t][32c..32c+n-1 blocks] into sx[t][0..n-1][0..31], padded stride 33
        {
            const int nf4 = n * 8;
            const int tot = TT * nf4;
            for (int i = tid; i < tot; i += RB * 32) {
                const int t = i / nf4, ri = i - t * nf4;
                const float4 v = ((const float4*) (x + (size_t) t * n_in + (size_t) c * 1024))[ri];
                const int e0 = ri * 4, b = e0 >> 5, k = e0 & 31;
                float* o = sx + (t * 32 + b) * 33 + k;
                o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
            }
        }
        __syncthreads();
        if (r < n_out && 32 * c + lane < nb) {
            if constexpr (TY == T_Q5_1) {
                const int r_ = nb - 32 * c;
                const int nn = r_ < 32 ? r_ : 32;
                const int base = 768 * c;
                uint2 a, q0, q1;
                __builtin_memcpy(&a, row + base + 8 * lane, 8);
                const int qoff = base + c3_pad16(8 * nn) + 16 * lane;
                __builtin_memcpy(&q0, row + qoff, 8);
                __builtin_memcpy(&q1, row + qoff + 8, 8);
                const __half2 hdm = *reinterpret_cast<const __half2*>(&a.x);
                const float dd = __low2float(hdm), mm = __high2float(hdm);
                const uint32_t qh = a.y;
                const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const unsigned byte = (qw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                    const int qv0 = (int) ((byte & 0x0Fu) | (((qh >> j) & 1u) << 4));
                    const int qv1 = (int) ((byte >> 4) | (((qh >> (j + 16)) & 1u) << 4));
                    const float w0 = dd * (float) qv0 + mm, w1 = dd * (float) qv1 + mm;
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        if (t < T) {
                            const float* xb = sx + (t * 32 + lane) * 33;
                            acc[t] += w0 * xb[j] + w1 * xb[j + 16];
                        }
                }
            } else {
                const int r_ = nb - 32 * c;
                const int nn = r_ < 32 ? r_ : 32;
                const int base = 1088 * c;
                const float dd = __half2float(*reinterpret_cast<const __half*>(row + base + 2 * lane));
                const int qoff = base + c3_pad16(2 * nn) + 32 * lane;
                uint4 qa, qb;
                __builtin_memcpy(&qa, row + qoff, 16);
                __builtin_memcpy(&qb, row + qoff + 16, 16);
                const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t wv = (qw[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
                    const int q0 = (int) (int8_t) (wv & 0xFFu), q1 = (int) (int8_t) (wv >> 8);
                    const float w0 = dd * (float) q0, w1 = dd * (float) q1;
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        if (t < T) {
                            const float* xb = sx + (t * 32 + lane) * 33;
                            acc[t] += w0 * xb[2 * j];
                            acc[t] += w1 * xb[2 * j + 1];
                        }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < TT; ++t)
        if (t < T) {
#pragma unroll
            for (int o = 16; o; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
        }
    if (lane == 0 && r < n_out) {
#pragma unroll
        for (int t = 0; t < TT; ++t)
            if (t < T) {
                float v2 = acc[t];
                if (relu2) { const float v = v2 > 0.0f ? v2 : 0.0f; v2 = v * v; }
                y[(size_t) t * n_out + r] = v2;
            }
    }
}

template <int TY>
inline void c3_gemv_v2_shared(const uint8_t* W, const float* x, float* y, int n_out, int n_in, int T, int relu2, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    constexpr int RB = C3_GEMV_RB;
    const dim3 g((unsigned) ((n_out + RB - 1) / RB));
    const size_t shmem = (size_t) 4 * 32 * 33 * 4;   // 4-token tile staging (17 KB)
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int tn = (T - t0) < 4 ? (T - t0) : 4;
        k_c3_gemv_v2_t<TY, RB><<<g, RB * 32, shmem, s>>>(W, 0, x + (size_t) t0 * n_in, y + (size_t) t0 * n_out,
                                                         n_out, n_in, tn, relu2);
    }
}

// relu(x)^2, in place over n floats
__global__ void __launch_bounds__(256) k_c3_relu2(float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + (size_t) threadIdx.x;
    if (i < n) {
        const float v = y[i] > 0.0f ? y[i] : 0.0f;
        y[i] = v * v;
    }
}

// y[t][n] = sum_{s<TOPK} wt[t*TOPK + s] * dn[(s*T + t)*N + n] + sh[t*N + n]; grid (ceil(N/256), T), block 256
__global__ void __launch_bounds__(256) k_c3_moe_sum(
        const float* __restrict__ wt, const float* __restrict__ dn, const float* __restrict__ sh, float* __restrict__ y, int T) {
    const int n = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (n >= N || t >= T) return;
    float acc = sh[(size_t) t * N + n];
    for (int s = 0; s < TOPK; ++s) acc += wt[t * TOPK + s] * dn[((size_t) s * T + t) * N + n];
    y[(size_t) t * N + n] = acc;
}

// device weight pointers of one MoE block, card slice
struct C3MoeW {
    const float* router = nullptr;     // [NEXP][N] f32 (replicated)
    const float* bias = nullptr;       // [NEXP] f32
    const uint8_t* up = nullptr;       // [NEXP][C3_MO_FF rows][C3_MO_UP_ROW] Q5_1
    const uint8_t* down = nullptr;     // [NEXP][N rows][down_row_bytes] (Q8_0 or Q5_1 per block)
    uint32_t down_type = T_Q5_1;       // T_Q8_0 or T_Q5_1
    size_t down_row_bytes = C3_MO_DN_ROW;
    const uint8_t* sh_up = nullptr;    // [C3_MO_SH rows][C3_MO_SHUP_ROW] Q8_0
    const uint8_t* sh_down = nullptr;  // [N rows][C3_MO_SHDN_ROW] Q8_0
};
// device workspaces for a T-token window
struct C3MoeWs {
    float* logits = nullptr;    // [T][NEXP]
    float* probs = nullptr;     // [T][NEXP] (nullable: diagnostics)
    int* sel = nullptr;         // [T][TOPK]
    float* wt = nullptr;        // [T][TOPK]
    float* up_out = nullptr;    // [TOPK][T][C3_MO_FF]
    float* dn_out = nullptr;    // [TOPK][T][N]
    float* sh_up_out = nullptr; // [T][C3_MO_SH]
    float* sh_out = nullptr;    // [T][N]
    size_t expert_up_stride = 0;   // C3_MO_FF rows * C3_MO_UP_ROW
    size_t expert_dn_stride = 0;   // N rows * down_row_bytes
};

// one MoE block: router -> top-6 -> 6 experts (up, relu2, down) + shared expert -> weighted sum. y is the card's
// partial output [T][N] (the ring sum with the other card and the residual add are the engine's).
// st_sh/ev0/ev1 (optional, t_71b32e2b): the shared expert runs on a second stream beside the routed path:
// ev0 (recorded on st) orders x before the shared work, ev1 (recorded on st_sh after sh_down) gates moe_sum.
inline void c3_moe(const C3MoeW& w, const C3MoeWs& ws, const float* x, float* y, int T, void* st,
                   void* st_sh = nullptr, void* ev0 = nullptr, void* ev1 = nullptr, bool wsh = false) {
    cudaStream_t s = (cudaStream_t) st;
    const bool sev = st_sh != nullptr && ev0 != nullptr && ev1 != nullptr;
    // wsh: speculative verify batch (2..8 rows) -> weight-shared shared-expert path (bitwise equal per token)
    if (sev) {
        cudaStream_t s2 = (cudaStream_t) st_sh;
        cudaEventRecord((cudaEvent_t) ev0, s);
        cudaStreamWaitEvent(s2, (cudaEvent_t) ev0, 0);
        if (wsh && T >= 2 && T <= 8) {
            c3_gemv_v2_shared<T_Q8_0>(w.sh_up, x, ws.sh_up_out, C3_MO_SH, N, T, 1, st_sh);
            c3_gemv_v2_shared<T_Q8_0>(w.sh_down, ws.sh_up_out, ws.sh_out, N, C3_MO_SH, T, 0, st_sh);
        } else {
            c3_gemv_v2<T_Q8_0>(w.sh_up, 0, nullptr, x, ws.sh_up_out, C3_MO_SH, N, T, 0, 1, st_sh);
            c3_gemv_v2<T_Q8_0>(w.sh_down, 0, nullptr, ws.sh_up_out, ws.sh_out, N, C3_MO_SH, T, 0, 0, st_sh);
        }
        cudaEventRecord((cudaEvent_t) ev1, s2);
    }
    k_c3_router_logits<<<dim3(NEXP, (unsigned) T), 256, 0, s>>>(w.router, x, ws.logits, T);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    // routed experts: up (Q5_1, relu2 folded) over nsel = TOPK slots
    c3_gemv_v2<T_Q5_1>(w.up, ws.expert_up_stride, ws.sel, x, ws.up_out, C3_MO_FF, N, T, 0, 1, s);
    if (w.down_type == T_Q8_0)
        c3_gemv_v2<T_Q8_0>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out, N, C3_MO_FF, T, 1, 0, s);
    else
        c3_gemv_v2<T_Q5_1>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out, N, C3_MO_FF, T, 1, 0, s);
    if (sev) {
        cudaStreamWaitEvent(s, (cudaEvent_t) ev1, 0);
    } else {
        // shared expert: Q8_0 up (1856 rows a card, relu2 folded) -> Q8_0 down (1856 input columns)
        if (wsh && T >= 2 && T <= 8) {
            c3_gemv_v2_shared<T_Q8_0>(w.sh_up, x, ws.sh_up_out, C3_MO_SH, N, T, 1, s);
            c3_gemv_v2_shared<T_Q8_0>(w.sh_down, ws.sh_up_out, ws.sh_out, N, C3_MO_SH, T, 0, s);
        } else {
            c3_gemv_v2<T_Q8_0>(w.sh_up, 0, nullptr, x, ws.sh_up_out, C3_MO_SH, N, T, 0, 1, s);
            c3_gemv_v2<T_Q8_0>(w.sh_down, 0, nullptr, ws.sh_up_out, ws.sh_out, N, C3_MO_SH, T, 0, 0, s);
        }
    }
    k_c3_moe_sum<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, ws.dn_out, ws.sh_out, y, T);
}

}  // namespace fnx
