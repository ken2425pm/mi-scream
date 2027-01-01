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

// ---- t_6abfc5e4 prefill round 2: 32x32 tile prompt GEMM (256 threads, 2 rows x 2 tokens a thread): half the shared
// loads per cell of k_c3_pgemm16 (8 vs 16 LDS.128 a cell-k-step), 4-value fill with a float4 shared store and one
// quant-block header read a thread. Same per-cell accumulation order and dequant expressions as k_c3_pgemm16 ->
// bitwise identical outputs (bench check).
template <int TY>
__device__ __forceinline__ void c3_w4_rm(const uint8_t* row, int b, int k0, float* out) {
    if constexpr (TY == T_Q5_1) {
        const uint8_t* p = row + (size_t) b * 24;
        const __half2 hdm = *reinterpret_cast<const __half2*>(p);
        const float d = __low2float(hdm), mm = __high2float(hdm);
        uint32_t qh;
        __builtin_memcpy(&qh, p + 4, 4);
        const bool hi = (k0 >= 16);
        const int j0 = hi ? (k0 - 16) : k0;
        uint32_t wd;
        __builtin_memcpy(&wd, p + 8 + j0, 4);
        const uint32_t sh = qh >> k0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const unsigned byte = (unsigned) ((wd >> (8 * u)) & 0xFFu);
            const int nib = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            const int qv = nib | (int) ((sh >> u) & 1u) << 4;
            out[u] = d * (float) qv + mm;
        }
    } else if constexpr (TY == T_Q8_0) {
        const uint8_t* p = row + (size_t) b * 34;
        const float d = c3_h2f(*(const uint16_t*) p);
        uint32_t wd;
        __builtin_memcpy(&wd, p + 2 + k0, 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int8_t qb = (int8_t) ((wd >> (8 * u)) & 0xFFu);
            out[u] = d * (float) qb;
        }
    } else if constexpr (TY == T_F32) {
        const float* p = ((const float*) row) + (size_t) b * 32 + k0;
#pragma unroll
        for (int u = 0; u < 4; ++u) out[u] = p[u];
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        // t_5ba5cab2 r4c: K-quant fast path: one superblock header + scale/min read a thread (c3_wval recomputed
        // them 4x). Same expression d*sc*(float)q - dmn*sm -> bitwise equal to the c3_wval loop (bench check).
        const int bb = b >> 3, u = b & 7;
        const int bs = (TY == T_Q4_K) ? 144 : 176;
        const uint8_t* p = row + (size_t) bb * bs;
        const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
        float sc, sm;
        c3_scale_min_k4(u, p + 4, &sc, &sm);
        const uint8_t* qs = p + ((TY == T_Q4_K) ? 16 : 48) + 32 * (u >> 1);
        uint32_t wd;
        __builtin_memcpy(&wd, qs + k0, 4);
        uint32_t hw = 0;
        if constexpr (TY == T_Q5_K) __builtin_memcpy(&hw, p + 16 + k0, 4);
        const bool hi = (u & 1) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned byte = (unsigned) ((wd >> (8 * j)) & 0xFFu);
            int q = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            if constexpr (TY == T_Q5_K) q += (int) (((hw >> (8 * j)) >> u) & 1u) << 4;
            out[j] = d * sc * (float) q - dmn * sm;
        }
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) out[u] = c3_wval<TY>(row, b, k0 + u);
    }
}

template <int TY>
__device__ __forceinline__ void c3_w4_soa(const uint8_t* row, int nb, int b, int k0, float* out) {
    if constexpr (TY == T_Q8_0) {
        const int c = b >> 5, i = b & 31;
        const int r_ = nb - 32 * c;
        const int n = r_ < 32 ? r_ : 32;
        const int base = 1088 * c;
        const float d = __half2float(*reinterpret_cast<const __half*>(row + base + 2 * i));
        uint32_t wd;
        __builtin_memcpy(&wd, row + base + c3_pad16(2 * n) + 32 * i + k0, 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int8_t qb = (int8_t) ((wd >> (8 * u)) & 0xFFu);
            out[u] = d * (float) qb;
        }
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) out[u] = c3_wval_soa<TY>(row, nb, b, k0 + u);
    }
}

template <int TY, int SOA>
__global__ void __launch_bounds__(256) k_c3_pgemm32(const uint8_t* __restrict__ W, size_t row_stride, int n_out,
                                                    int n_in, const float* __restrict__ x, float* __restrict__ y,
                                                    int T, int relu2) {
    __shared__ __align__(16) float xs[32][36];
    __shared__ __align__(16) float ws[32][36];
    const int r0 = (int) blockIdx.x * 32, t0 = (int) blockIdx.y * 32;
    const int tid = (int) threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15;          // compute: rows {tr, tr+16}, tokens {tc, tc+16}
    const int fr = tid >> 3, fk0 = (tid & 7) * 4;     // fill: 32 lanes x 4 contiguous kk
    const int nb = n_in >> 5;
    const uint8_t* wrow = (r0 + fr < n_out) ? W + (size_t) (r0 + fr) * row_stride : nullptr;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        {
            float wv[4];
            if (wrow) {
                if constexpr (SOA) c3_w4_soa<TY>(wrow, nb, b, fk0, wv);
                else c3_w4_rm<TY>(wrow, b, fk0, wv);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) wv[u] = 0.0f;
            }
            *(float4*) (ws[fr] + fk0) = make_float4(wv[0], wv[1], wv[2], wv[3]);
        }
        {
            const int gt = t0 + fr;
            float xv[4];
            if (gt < T) {
                const float* xp_ = x + (size_t) gt * n_in + (size_t) b * 32 + fk0;
                xv[0] = xp_[0]; xv[1] = xp_[1]; xv[2] = xp_[2]; xv[3] = xp_[3];
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) xv[u] = 0.0f;
            }
            *(float4*) (xs[fr] + fk0) = make_float4(xv[0], xv[1], xv[2], xv[3]);
        }
        __syncthreads();
        const float* wA = ws[tr];
        const float* wB = ws[tr + 16];
        const float* xA = xs[tc];
        const float* xB = xs[tc + 16];
#pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
            const float4 wa = *(const float4*) (wA + kk);
            const float4 wb = *(const float4*) (wB + kk);
            const float4 xa = *(const float4*) (xA + kk);
            const float4 xb = *(const float4*) (xB + kk);
            a00 += wa.x * xa.x; a00 += wa.y * xa.y; a00 += wa.z * xa.z; a00 += wa.w * xa.w;
            a01 += wa.x * xb.x; a01 += wa.y * xb.y; a01 += wa.z * xb.z; a01 += wa.w * xb.w;
            a10 += wb.x * xa.x; a10 += wb.y * xa.y; a10 += wb.z * xa.z; a10 += wb.w * xa.w;
            a11 += wb.x * xb.x; a11 += wb.y * xb.y; a11 += wb.z * xb.z; a11 += wb.w * xb.w;
        }
    }
    const int rA = r0 + tr, rB = rA + 16, tA = t0 + tc, tB = tA + 16;
    if (rA < n_out) {
        if (tA < T) { float v = a00; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tA * n_out + rA] = v; }
        if (tB < T) { float v = a01; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tB * n_out + rA] = v; }
    }
    if (rB < n_out) {
        if (tA < T) { float v = a10; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tA * n_out + rB] = v; }
        if (tB < T) { float v = a11; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tB * n_out + rB] = v; }
    }
}

// ---- t_5ba5cab2 r3f: pipelined 32x32 tile (double-buffered ws/xs, weights + x prefetched into registers, ONE
// syncthreads a k-step). Same per-cell accumulation order and dequant expressions as k_c3_pgemm32 -> bitwise equal.
template <int TY>
__device__ __forceinline__ void c3_pg32_load(const uint8_t* row, int b, int k0, uint4& rw) {
    if constexpr (TY == T_Q5_1) {
        const uint8_t* p = row + (size_t) b * 24;
        uint2 a;
        __builtin_memcpy(&a, p, 8);
        const int j0 = (k0 >= 16) ? (k0 - 16) : k0;
        uint32_t wd;
        __builtin_memcpy(&wd, p + 8 + j0, 4);
        rw = make_uint4(a.x, a.y, wd, 0);
    } else if constexpr (TY == T_Q8_0) {
        const uint8_t* p = row + (size_t) b * 34;
        uint32_t d = 0;
        __builtin_memcpy(&d, p, 2);
        uint32_t wd;
        __builtin_memcpy(&wd, p + 2 + k0, 4);
        rw = make_uint4(d, wd, 0, 0);
    } else {   // F32
        const float* p = ((const float*) row) + (size_t) b * 32 + k0;
        const float4 f = *(const float4*) p;
        __builtin_memcpy(&rw.x, &f.x, 4);
        __builtin_memcpy(&rw.y, &f.y, 4);
        __builtin_memcpy(&rw.z, &f.z, 4);
        __builtin_memcpy(&rw.w, &f.w, 4);
    }
}

template <int TY, int SOA>
__device__ __forceinline__ void c3_pg32_load_soa(const uint8_t* row, int nb, int b, int k0, uint4& rw) {
    const int c = b >> 5, i = b & 31;
    const int r_ = nb - 32 * c;
    const int n = r_ < 32 ? r_ : 32;
    const int base = 1088 * c;
    uint32_t d = 0;
    __builtin_memcpy(&d, row + base + 2 * i, 2);
    uint32_t wd;
    __builtin_memcpy(&wd, row + base + c3_pad16(2 * n) + 32 * i + k0, 4);
    rw = make_uint4(d, wd, 0, 0);
}

template <int TY>
__device__ __forceinline__ void c3_pg32_deq_raw(const uint4& rw, int k0, float* out) {
    if constexpr (TY == T_Q5_1) {
        const float d = __half2float(__ushort_as_half((unsigned short) (rw.x & 0xFFFFu)));
        const float mm = __half2float(__ushort_as_half((unsigned short) (rw.x >> 16)));
        const uint32_t sh = rw.y >> k0;
        const bool hi = (k0 >= 16);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const unsigned byte = (unsigned) ((rw.z >> (8 * u)) & 0xFFu);
            const int nib = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            const int qv = nib | (int) ((sh >> u) & 1u) << 4;
            out[u] = d * (float) qv + mm;
        }
    } else if constexpr (TY == T_Q8_0) {
        const float d = __half2float(__ushort_as_half((unsigned short) (rw.x & 0xFFFFu)));
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int8_t qb = (int8_t) ((rw.y >> (8 * u)) & 0xFFu);
            out[u] = d * (float) qb;
        }
    } else {
        float f[4];
        __builtin_memcpy(&f[0], &rw.x, 4); __builtin_memcpy(&f[1], &rw.y, 4);
        __builtin_memcpy(&f[2], &rw.z, 4); __builtin_memcpy(&f[3], &rw.w, 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) out[u] = f[u];
    }
}

template <int TY, int SOA>
__global__ void __launch_bounds__(256) k_c3_pgemm32b(const uint8_t* __restrict__ W, size_t row_stride, int n_out,
                                                     int n_in, const float* __restrict__ x, float* __restrict__ y,
                                                     int T, int relu2) {
    __shared__ __align__(16) float xs[2][32][36];
    __shared__ __align__(16) float ws[2][32][36];
    constexpr bool FAST = (TY == T_Q5_1 || TY == T_Q8_0 || TY == T_F32) && (!SOA || TY == T_Q8_0);
    const int r0 = (int) blockIdx.x * 32, t0 = (int) blockIdx.y * 32;
    const int tid = (int) threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15;
    const int fr = tid >> 3, fk0 = (tid & 7) * 4;
    const int nb = n_in >> 5;
    const uint8_t* wrow = (r0 + fr < n_out) ? W + (size_t) (r0 + fr) * row_stride : nullptr;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    {
        uint4 rw = make_uint4(0, 0, 0, 0);
        if constexpr (FAST) {
            if (wrow) {
                if constexpr (SOA) c3_pg32_load_soa<TY, SOA>(wrow, nb, 0, fk0, rw);
                else c3_pg32_load<TY>(wrow, 0, fk0, rw);
            }
        }
        float wv[4];
        if constexpr (FAST) {
            if (wrow) c3_pg32_deq_raw<TY>(rw, fk0, wv);
            else {
#pragma unroll
                for (int u = 0; u < 4; ++u) wv[u] = 0.0f;
            }
        } else {
            if (wrow) {
                if constexpr (SOA) c3_w4_soa<TY>(wrow, nb, 0, fk0, wv);
                else c3_w4_rm<TY>(wrow, 0, fk0, wv);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) wv[u] = 0.0f;
            }
        }
        *(float4*) (ws[0][fr] + fk0) = make_float4(wv[0], wv[1], wv[2], wv[3]);
        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (t0 + fr < T) {
            const float* xp_ = x + (size_t) (t0 + fr) * n_in + fk0;
            xv[0] = xp_[0]; xv[1] = xp_[1]; xv[2] = xp_[2]; xv[3] = xp_[3];
        }
        *(float4*) (xs[0][fr] + fk0) = make_float4(xv[0], xv[1], xv[2], xv[3]);
    }
    __syncthreads();
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1, nxtb = 1 - cur;
        uint4 rwn = make_uint4(0, 0, 0, 0);
        float xvn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (b + 1 < nb) {
            if constexpr (FAST) {
                if (wrow) {
                    if constexpr (SOA) c3_pg32_load_soa<TY, SOA>(wrow, nb, b + 1, fk0, rwn);
                    else c3_pg32_load<TY>(wrow, b + 1, fk0, rwn);
                }
            }
            if (t0 + fr < T) {
                const float* xp_ = x + (size_t) (t0 + fr) * n_in + (size_t) (b + 1) * 32 + fk0;
                xvn[0] = xp_[0]; xvn[1] = xp_[1]; xvn[2] = xp_[2]; xvn[3] = xp_[3];
            }
        }
        {
            const float* wA = ws[cur][tr];
            const float* wB = ws[cur][tr + 16];
            const float* xA = xs[cur][tc];
            const float* xB = xs[cur][tc + 16];
#pragma unroll
            for (int kk = 0; kk < 32; kk += 4) {
                const float4 wa = *(const float4*) (wA + kk);
                const float4 wb = *(const float4*) (wB + kk);
                const float4 xa = *(const float4*) (xA + kk);
                const float4 xb = *(const float4*) (xB + kk);
                a00 += wa.x * xa.x; a00 += wa.y * xa.y; a00 += wa.z * xa.z; a00 += wa.w * xa.w;
                a01 += wa.x * xb.x; a01 += wa.y * xb.y; a01 += wa.z * xb.z; a01 += wa.w * xb.w;
                a10 += wb.x * xa.x; a10 += wb.y * xa.y; a10 += wb.z * xa.z; a10 += wb.w * xa.w;
                a11 += wb.x * xb.x; a11 += wb.y * xb.y; a11 += wb.z * xb.z; a11 += wb.w * xb.w;
            }
        }
        if (b + 1 < nb) {
            float wv[4];
            if constexpr (FAST) {
                if (wrow) c3_pg32_deq_raw<TY>(rwn, fk0, wv);
                else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) wv[u] = 0.0f;
                }
            } else {
                if (wrow) {
                    if constexpr (SOA) c3_w4_soa<TY>(wrow, nb, b + 1, fk0, wv);
                    else c3_w4_rm<TY>(wrow, b + 1, fk0, wv);
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) wv[u] = 0.0f;
                }
            }
            *(float4*) (ws[nxtb][fr] + fk0) = make_float4(wv[0], wv[1], wv[2], wv[3]);
            *(float4*) (xs[nxtb][fr] + fk0) = make_float4(xvn[0], xvn[1], xvn[2], xvn[3]);
        }
        __syncthreads();
    }
    const int rA = r0 + tr, rB = rA + 16, tA = t0 + tc, tB = tA + 16;
    if (rA < n_out) {
        if (tA < T) { float v = a00; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tA * n_out + rA] = v; }
        if (tB < T) { float v = a01; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tB * n_out + rA] = v; }
    }
    if (rB < n_out) {
        if (tA < T) { float v = a10; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tA * n_out + rB] = v; }
        if (tB < T) { float v = a11; if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; } y[(size_t) tB * n_out + rB] = v; }
    }
}

inline void c3_pgemm16(uint32_t ty, const uint8_t* W, size_t row_stride, int n_out, int n_in, const float* x,
                       float* y, int T, int relu2, void* st, int soa = 0) {
    if (n_in % 32 != 0) return;
    cudaStream_t s = (cudaStream_t) st;
    if (T >= 32) {
        const dim3 g2((unsigned) ((n_out + 31) / 32), (unsigned) ((T + 31) / 32));
#define C3_PG32(TYPE)                                                                                             \
    case TYPE:                                                                                                    \
        if (soa) k_c3_pgemm32<TYPE, 1><<<g2, 256, 0, s>>>(W, row_stride, n_out, n_in, x, y, T, relu2);           \
        else k_c3_pgemm32<TYPE, 0><<<g2, 256, 0, s>>>(W, row_stride, n_out, n_in, x, y, T, relu2);               \
        break;
        switch (ty) {
            C3_PG32(T_Q5_1)
            C3_PG32(T_Q8_0)
            C3_PG32(T_Q4_K)
            C3_PG32(T_Q5_K)
            C3_PG32(T_F32)
            default: break;
        }
#undef C3_PG32
        return;
    }
    const dim3 g((unsigned) ((n_out + 15) / 16), (unsigned) ((T + 15) / 16));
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
