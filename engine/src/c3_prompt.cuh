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

// SoA expert-row value (repacked MoE rows, c3_moe.cuh): lane l of 32-value block b of a row with nb blocks
template <int TY>
__device__ __forceinline__ float c3_wval_soa(const uint8_t* row, int nb, int b, int lane) {
    const int c = b >> 5, i = b & 31;
    const int r_ = nb - 32 * c;
    const int n = r_ < 32 ? r_ : 32;
    if constexpr (TY == T_Q5_1) {
        const int base = 768 * c;
        const uint8_t* pa = row + base + 8 * i;
        const __half2 hdm = *reinterpret_cast<const __half2*>(pa);
        const float d = __low2float(hdm), m = __high2float(hdm);
        uint32_t qh;
        __builtin_memcpy(&qh, pa + 4, 4);
        const uint8_t* qs = row + base + c3_pad16(8 * n) + 16 * i;
        int q;
        if (lane < 16) q = (int) ((qs[lane] & 0x0Fu) | (((qh >> lane) << 4) & 0x10u));
        else {
            const int j = lane - 16;
            q = (int) ((qs[j] >> 4) | ((qh >> (j + 12)) & 0x10u));
        }
        return d * (float) q + m;
    } else {
        const int base = 1088 * c;
        const float d = __half2float(*reinterpret_cast<const __half*>(row + base + 2 * i));
        return d * (float) (int8_t) row[base + c3_pad16(2 * n) + 32 * i + lane];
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

// ---- dense prompt GEMM v2 (t_71b32e2b stage 2b, shared expert + dense projections): 16 output rows x 16 tokens a
// block (256 threads), x tile and dequantized w tile in shared (padded float4 rows), one (row, token) a thread:
// 4x less x traffic than c3_pgemm's 4x16 tile (x read once per 16-row block instead of once per 4-row block).
template <int TY, int SOA>
__global__ void __launch_bounds__(256) k_c3_pgemm16(const uint8_t* __restrict__ W, size_t row_stride, int n_out,
                                                    int n_in, const float* __restrict__ x, float* __restrict__ y,
                                                    int T, int relu2) {
    __shared__ __align__(16) float xs[16][36];   // [token in tile][kk]
    __shared__ __align__(16) float ws[16][36];   // [row in tile][kk]
    const int r0 = (int) blockIdx.x * 16, t0 = (int) blockIdx.y * 16;
    const int tid = (int) threadIdx.x;
    const int r = tid >> 4, t = tid & 15;
    const int nb = n_in >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int iw = tid + u * 256;
            const int wr = iw >> 5, wk = iw & 31;
            const int gr = r0 + wr;
            ws[wr][wk] = (gr < n_out) ? (SOA ? c3_wval_soa<TY>(W + (size_t) gr * row_stride, nb, b, wk)
                                                    : c3_wval<TY>(W + (size_t) gr * row_stride, b, wk))
                                          : 0.0f;
            const int xt = iw >> 5, xk = iw & 31;
            xs[xt][xk] = (t0 + xt < T) ? x[(size_t) (t0 + xt) * n_in + (size_t) b * 32 + xk] : 0.0f;
        }
        __syncthreads();
        const float* wrp = (const float*) ws + r * 36;
        const float* xrp = (const float*) xs + t * 36;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
            const float4 w4 = *(const float4*) (wrp + kk);
            const float4 x4 = *(const float4*) (xrp + kk);
            acc += w4.x * x4.x;
            acc += w4.y * x4.y;
            acc += w4.z * x4.z;
            acc += w4.w * x4.w;
        }
    }
    if (r0 + r < n_out && t0 + t < T) {
        if (relu2) { const float v = acc > 0.0f ? acc : 0.0f; acc = v * v; }
        y[(size_t) (t0 + t) * n_out + (r0 + r)] = acc;
    }
}

inline void c3_pgemm16(uint32_t ty, const uint8_t* W, size_t row_stride, int n_out, int n_in, const float* x,
                       float* y, int T, int relu2, void* st, int soa = 0) {
    if (n_in % 32 != 0) return;
    const dim3 g((unsigned) ((n_out + 15) / 16), (unsigned) ((T + 15) / 16));
    cudaStream_t s = (cudaStream_t) st;
#define C3_PG16(TYPE)                                                                                           \
    case TYPE:                                                                                                  \
        if (soa) k_c3_pgemm16<TYPE, 1><<<g, 256, 0, s>>>(W, row_stride, n_out, n_in, x, y, T, relu2);           \
        else k_c3_pgemm16<TYPE, 0><<<g, 256, 0, s>>>(W, row_stride, n_out, n_in, x, y, T, relu2);               \
        break;
    switch (ty) {
        C3_PG16(T_Q5_1)
        C3_PG16(T_Q8_0)
        C3_PG16(T_Q4_K)
        C3_PG16(T_Q5_K)
        C3_PG16(T_F32)
        default: break;
    }
#undef C3_PG16
}

// the MoE block on the prompt path: router logits and the shared expert as prompt GEMMs (c3_pgemm), the routed
// experts through the decode gemv across slots (grouped prompt expert GEMMs are a later step: the card's item 3)
inline void c3_moe_prompt(const C3MoeW& w, const C3MoeWs& ws, const float* x, float* y, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, 0, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    c3_gemv_v2<T_Q5_1>(w.up, ws.expert_up_stride, ws.sel, x, ws.up_out, C3_MO_FF, N, T, 0, 1, st);
    if (w.down_type == T_Q8_0)
        c3_gemv_v2<T_Q8_0>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out, N, C3_MO_FF, T, 1, 0, st);
    else
        c3_gemv_v2<T_Q5_1>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out, N, C3_MO_FF, T, 1, 0, st);
    c3_pgemm16(T_Q8_0, w.sh_up, C3_MO_SHUP_ROW_SOA, C3_MO_SH, N, x, ws.sh_up_out, T, 1, st, 1);
    c3_pgemm16(T_Q8_0, w.sh_down, C3_MO_SHDN_ROW_SOA, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, st, 1);
    k_c3_moe_sum<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, ws.dn_out, ws.sh_out, y, T);
}

}  // namespace fnx
