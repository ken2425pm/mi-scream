// c3_prompt.cuh — the Cascade-3 prompt path (FNX_C3, C3-9): prompt GEMMs that read each weight block once per chunk
// of T tokens (up to 32) instead of once per token — the dense projections, the MoE router logits and the shared
// expert.
//
// One warp per output row and per 32-token tile: each lane owns one value of every 32-value quant sub-block; the
// lane's sub-block value is dotted against the same lane's column of x for up to 32 tokens (32 accumulators in
// registers), then the 32 lanes reduce each token's sum with a shuffle. Weight traffic drops by the token count in
// the tile (T=16: 16x fewer bytes read than the decode gemv); x is re-read per row and lives in L2.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "c3_attn.cuh"   // c3_h2f
#include "c3_dense.cuh"   // c3_scale_min_k4
#include "c3_moe.cuh"
#include "model.hpp"

namespace fnx {

// lane l's weight value of the 32-value sub-block b of a quantized row (Q5_1, Q8_0, Q4_K, Q5_K, and F32 rows)
template <int TY>
__device__ __forceinline__ float c3_wval(const uint8_t* row, int b, int lane) {
    if constexpr (TY == T_Q5_1) {
        const uint8_t* p = row + (size_t) b * 24;
        const float d = c3_h2f(*(const uint16_t*) p), m = c3_h2f(*(const uint16_t*) (p + 2));
        uint32_t qh;
        __builtin_memcpy(&qh, p + 4, 4);
        const uint8_t* qs = p + 8;
        int q;
        if (lane < 16) q = (int) ((qs[lane] & 0x0Fu) | (((qh >> lane) << 4) & 0x10u));
        else {
            const int j = lane - 16;
            q = (int) ((qs[j] >> 4) | ((qh >> (j + 12)) & 0x10u));
        }
        return d * (float) q + m;
    } else if constexpr (TY == T_Q8_0) {
        const uint8_t* p = row + (size_t) b * 34;
        return c3_h2f(*(const uint16_t*) p) * (float) (int8_t) p[2 + lane];
    } else if constexpr (TY == T_F32) {
        return ((const float*) row)[(size_t) b * 32 + lane];
    } else {
        const int bb = b >> 3, u = b & 7;
        const int bs = (TY == T_Q4_K) ? 144 : 176;
        const uint8_t* p = row + (size_t) bb * bs;
        const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
        float sc, sm;
        c3_scale_min_k4(u, p + 4, &sc, &sm);
        const uint8_t* qs = p + ((TY == T_Q4_K) ? 16 : 48) + 32 * (u >> 1);
        int q = (u & 1) ? (qs[lane] >> 4) : (qs[lane] & 0xF);
        if constexpr (TY == T_Q5_K) q += (((p[16 + lane] >> u) & 1) << 4);
        return d * sc * (float) q - dmn * sm;
    }
}

// prompt GEMM: block 64 threads = 4 output rows x 16 tokens; grid (ceil(n_out/4), ceil(T/16)). Each k-step of 32
// values: the 64 threads load the x tile (16 tokens x 32) and the w tile (4 rows x 32, dequantized via c3_wval) into
// shared (padded strides: xs[kk][t], ws[r][kk]), then each thread does 32 FMAs for its (row, token) pair.
template <int TY>
__global__ void __launch_bounds__(64) k_c3_pgemm(const uint8_t* __restrict__ W, size_t row_stride, int n_out, int n_in,
                                                 const float* __restrict__ x, float* __restrict__ y, int T) {
    __shared__ float xs[32][17];
    __shared__ float ws[4][33];
    const int r0 = (int) blockIdx.x * 4, t0 = (int) blockIdx.y * 16;
    const int tid = (int) threadIdx.x;
    const int r = tid >> 4, t = tid & 15;
    const int nb = n_in / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 64;          // 0..511 = token x k
            const int tt = idx >> 5, kk = idx & 31;
            const size_t row = (size_t) (t0 + tt);
            xs[kk][tt] = (t0 + tt < T) ? x[row * (size_t) n_in + (size_t) b * 32 + kk] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 64;          // 0..127 = row x k
            const int rr = idx >> 5, kk = idx & 31;
            const int gr = r0 + rr;
            ws[rr][kk] = (gr < n_out) ? c3_wval<TY>(W + (size_t) gr * row_stride, b, kk) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) acc += ws[r][kk] * xs[kk][t];
        __syncthreads();
    }
    if (r0 + r < n_out && t0 + t < T) y[(size_t) (t0 + t) * n_out + (r0 + r)] = acc;
}

inline void c3_pgemm(uint32_t ty, const uint8_t* W, size_t row_stride, int n_out, int n_in, const float* x, float* y,
                     int T, void* st) {
    if (n_in % 32 != 0) return;
    const dim3 g((unsigned) ((n_out + 3) / 4), (unsigned) ((T + 15) / 16));
    cudaStream_t s = (cudaStream_t) st;
    switch (ty) {
        case T_Q5_1: k_c3_pgemm<T_Q5_1><<<g, 64, 0, s>>>(W, row_stride, n_out, n_in, x, y, T); break;
        case T_Q8_0: k_c3_pgemm<T_Q8_0><<<g, 64, 0, s>>>(W, row_stride, n_out, n_in, x, y, T); break;
        case T_Q4_K: k_c3_pgemm<T_Q4_K><<<g, 64, 0, s>>>(W, row_stride, n_out, n_in, x, y, T); break;
        case T_Q5_K: k_c3_pgemm<T_Q5_K><<<g, 64, 0, s>>>(W, row_stride, n_out, n_in, x, y, T); break;
        case T_F32: k_c3_pgemm<T_F32><<<g, 64, 0, s>>>(W, row_stride, n_out, n_in, x, y, T); break;
        default: break;
    }
}

// the MoE block on the prompt path: router logits and the shared expert as prompt GEMMs (c3_pgemm), the routed
// experts through the decode gemv across slots (grouped prompt expert GEMMs are a later step: the card's item 3)
inline void c3_moe_prompt(const C3MoeW& w, const C3MoeWs& ws, const float* x, float* y, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    c3_pgemm(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    k_c3_gemv_q5_1<<<dim3(C3_MO_FF, (unsigned) T, TOPK), 32, 0, s>>>(w.up, ws.expert_up_stride, ws.sel, x, ws.up_out,
                                                                    C3_MO_FF, N, T, 0);
    k_c3_relu2<<<(unsigned) ((TOPK * (size_t) T * C3_MO_FF + 255) / 256), 256, 0, s>>>(ws.up_out, (size_t) TOPK * T * C3_MO_FF);
    if (w.down_type == T_Q8_0)
        k_c3_gemv_q8_0<<<dim3(N, (unsigned) T, TOPK), 32, 0, s>>>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out,
                                                                  N, C3_MO_FF, T, 1);
    else
        k_c3_gemv_q5_1<<<dim3(N, (unsigned) T, TOPK), 32, 0, s>>>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out,
                                                                  N, C3_MO_FF, T, 1);
    c3_pgemm(T_Q8_0, w.sh_up, (size_t) N / 32 * 34, C3_MO_SH, N, x, ws.sh_up_out, T, st);
    k_c3_relu2<<<(unsigned) (((size_t) T * C3_MO_SH + 255) / 256), 256, 0, s>>>(ws.sh_up_out, (size_t) T * C3_MO_SH);
    c3_pgemm(T_Q8_0, w.sh_down, (size_t) C3_MO_SH / 32 * 34, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, st);
    k_c3_moe_sum<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, ws.dn_out, ws.sh_out, y, T);
}

}  // namespace fnx
