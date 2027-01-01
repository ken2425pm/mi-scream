// c3_dense.cuh — the dense-projection decode matvec of the Cascade-3 path (FNX_C3, C3-8): the mixed-quant projections
// every other family calls — Q5_1 (the Q5_0 tensors after the C3-4 repack), Q8_0, Q4_K and Q5_K.
//
// One warp a row: grid (n_out, T), block 32; lane l takes the 32-value sub-blocks s = l, l+32, ... of the row's n_in
// values (ns = n_in/32). W points at the tensor base; the row r starts at W + r*row_stride + col_off (a column slice
// is a whole number of blocks: Q4_K/Q5_K blocks are 256 values, Q5_1/Q8_0 blocks 32). y[t*n_out + r] = row . x[t].
//
// Block layouts (ggml): Q5_1 {f16 d, f16 m, qh[4], qs[16]} 24 B/32, value d*q + m (q = nibble | qh bit);
// Q8_0 {f16 d, qs[32] i8} 34 B/32, d*q; Q4_K {f16 d, f16 dmin, scales[12], qs[128]} 144 B/256, per-sub-block scale/min
// by get_scale_min_k4; Q5_K the same + qh[32] (high bit = bit u of qh[l]) 176 B/256.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "c3_attn.cuh"   // c3_h2f
#include "model.hpp"

namespace fnx {

__device__ __forceinline__ void c3_scale_min_k4(int j, const uint8_t* q, float* dsc, float* dmn) {
    int d, m;
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    *dsc = (float) d;
    *dmn = (float) m;
}

__device__ __forceinline__ float c3_sub_q5_1(const uint8_t* row, int s, const float* xb) {
    const uint8_t* p = row + (size_t) s * 24;
    const float d = c3_h2f(*(const uint16_t*) p), m = c3_h2f(*(const uint16_t*) (p + 2));
    uint32_t qh;
    __builtin_memcpy(&qh, p + 4, 4);
    const uint8_t* qs = p + 8;
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t xbyte = qs[j];
        const int q0 = (int) ((xbyte & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
        const int q1 = (int) ((xbyte >> 4) | ((qh >> (j + 12)) & 0x10u));
        a += (d * (float) q0 + m) * xb[j] + (d * (float) q1 + m) * xb[j + 16];
    }
    return a;
}

__device__ __forceinline__ float c3_sub_q8_0(const uint8_t* row, int s, const float* xb) {
    const uint8_t* p = row + (size_t) s * 34;
    const float d = c3_h2f(*(const uint16_t*) p);
    const int8_t* qs = (const int8_t*) (p + 2);
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) a += (d * (float) qs[j]) * xb[j];
    return a;
}

__device__ __forceinline__ float c3_sub_q4_k(const uint8_t* row, int s, const float* xb) {
    const int b = s >> 3, u = s & 7;
    const uint8_t* p = row + (size_t) b * 144;
    const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* qs = p + 16 + 32 * (u >> 1);
    float sc, sm;
    c3_scale_min_k4(u, scales, &sc, &sm);
    const float d1 = d * sc, m1 = dmn * sm;
    const bool hi = (u & 1) != 0;
    float a = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int q = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
        a += (d1 * (float) q - m1) * xb[l];
    }
    return a;
}

__device__ __forceinline__ float c3_sub_q5_k(const uint8_t* row, int s, const float* xb) {
    const int b = s >> 3, u = s & 7;
    const uint8_t* p = row + (size_t) b * 176;
    const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* qh = p + 16;
    const uint8_t* qs = p + 48 + 32 * (u >> 1);
    float sc, sm;
    c3_scale_min_k4(u, scales, &sc, &sm);
    const float d1 = d * sc, m1 = dmn * sm;
    const bool hi = (u & 1) != 0;
    float a = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int lo = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
        const int q = lo + (((qh[l] >> u) & 1) << 4);
        a += (d1 * (float) q - m1) * xb[l];
    }
    return a;
}

template <int TY>
__device__ __forceinline__ float c3_sub_block(const uint8_t* row, int s, const float* xb) {
    if constexpr (TY == T_Q5_1) return c3_sub_q5_1(row, s, xb);
    else if constexpr (TY == T_Q8_0) return c3_sub_q8_0(row, s, xb);
    else if constexpr (TY == T_Q4_K) return c3_sub_q4_k(row, s, xb);
    else return c3_sub_q5_k(row, s, xb);
}

template <int TY>
__global__ void __launch_bounds__(32) k_c3_dense_gemv(const uint8_t* __restrict__ W, size_t row_stride, size_t col_off,
                                                       int n_out, int n_in, const float* __restrict__ x,
                                                       float* __restrict__ y, int T) {
    const int r = (int) blockIdx.x, t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= T) return;
    const int ns = n_in / 32;
    const uint8_t* row = W + (size_t) r * row_stride + col_off;
    const float* xr = x + (size_t) t * n_in;
    float acc = 0.0f;
    for (int s = lane; s < ns; s += 32) acc += c3_sub_block<TY>(row, s, xr + (size_t) s * 32);
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(size_t) t * n_out + r] = acc;
}

// weight-shared variant for small T (2..8, the speculative verify batch): one warp a row, lane l takes the same
// sub-blocks s = l, l+32, ... and each token's terms are accumulated in exactly the same order as
// k_c3_dense_gemv (per-sub-block local a, then acc += a, then the same shfl_xor tree) -> bitwise equal per token,
// but the row's weight bytes are read and decoded once for all T tokens instead of once per token.
template <int TY, int TT, int RB>
__global__ void __launch_bounds__(RB * 32) k_c3_dense_gemv_t(const uint8_t* __restrict__ W, size_t row_stride, size_t col_off,
                                                             int n_out, int n_in, const float* __restrict__ x,
                                                             float* __restrict__ y, int T) {
    const int r = (int) blockIdx.x * RB + (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (r >= n_out) return;
    const int ns = n_in / 32;
    const uint8_t* row = W + (size_t) r * row_stride + col_off;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (int s = lane; s < ns; s += 32) {
        const float* xp[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) xp[t] = x + (size_t) (t < T ? t : 0) * n_in + (size_t) s * 32;
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.0f;
        if constexpr (TY == T_Q5_1) {
            const uint8_t* p = row + (size_t) s * 24;
            const float d = c3_h2f(*(const uint16_t*) p), m = c3_h2f(*(const uint16_t*) (p + 2));
            uint32_t qh;
            __builtin_memcpy(&qh, p + 4, 4);
            const uint8_t* qs = p + 8;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t xbyte = qs[j];
                const int q0 = (int) ((xbyte & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                const int q1 = (int) ((xbyte >> 4) | ((qh >> (j + 12)) & 0x10u));
                const float w0 = d * (float) q0 + m;
                const float w1 = d * (float) q1 + m;
#pragma unroll
                for (int t = 0; t < TT; ++t) a[t] += w0 * xp[t][j] + w1 * xp[t][j + 16];
            }
        } else if constexpr (TY == T_Q8_0) {
            const uint8_t* p = row + (size_t) s * 34;
            const float d = c3_h2f(*(const uint16_t*) p);
            const int8_t* qs = (const int8_t*) (p + 2);
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float w = d * (float) qs[j];
#pragma unroll
                for (int t = 0; t < TT; ++t) a[t] += w * xp[t][j];
            }
        } else if constexpr (TY == T_Q4_K) {
            const int b = s >> 3, u = s & 7;
            const uint8_t* p = row + (size_t) b * 144;
            const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
            const uint8_t* scales = p + 4;
            const uint8_t* qs = p + 16 + 32 * (u >> 1);
            float sc, sm;
            c3_scale_min_k4(u, scales, &sc, &sm);
            const float d1 = d * sc, m1 = dmn * sm;
            const bool hi = (u & 1) != 0;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int q = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
                const float w = d1 * (float) q - m1;
#pragma unroll
                for (int t = 0; t < TT; ++t) a[t] += w * xp[t][l];
            }
        } else {
            const int b = s >> 3, u = s & 7;
            const uint8_t* p = row + (size_t) b * 176;
            const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
            const uint8_t* scales = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48 + 32 * (u >> 1);
            float sc, sm;
            c3_scale_min_k4(u, scales, &sc, &sm);
            const float d1 = d * sc, m1 = dmn * sm;
            const bool hi = (u & 1) != 0;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int lo = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
                const int q = lo + (((qh[l] >> u) & 1) << 4);
                const float w = d1 * (float) q - m1;
#pragma unroll
                for (int t = 0; t < TT; ++t) a[t] += w * xp[t][l];
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] += a[t];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TT; ++t)
            if (t < T) y[(size_t) t * n_out + r] = acc[t];
    }
}

// shared-x variant for the 4-token tile: block = RB warps (one row a warp), the tile's x is staged in
// shared in 32-block chunks (17 KB, padded 33), each weight block decoded once for the 4 tokens; same per-token
// arithmetic order as c3_dense_gemv (lane block sequence, local a per block, acc += a, same shfl tree).
template <int TY, int RB>
__global__ void __launch_bounds__(RB * 32) k_c3_dense_gemv_s(const uint8_t* __restrict__ W, size_t row_stride, size_t col_off,
                                                              int n_out, int n_in, const float* __restrict__ x,
                                                              float* __restrict__ y, int T) {
    constexpr int TT = 4;
    extern __shared__ float sx[];   // [4][32][33]
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x * RB + warp;
    const int ns = n_in / 32;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    const uint8_t* row = W + (size_t) r * row_stride + col_off;
    for (int c = 0; c * 32 < ns; ++c) {
        const int n = (ns - 32 * c) < 32 ? (ns - 32 * c) : 32;
        {
            const int nf4 = n * 8, tot = T * nf4;
            for (int i = tid; i < tot; i += RB * 32) {
                const int t = i / nf4, ri = i - t * nf4;
                const float4 v = ((const float4*) (x + (size_t) t * n_in + (size_t) c * 1024))[ri];
                const int e0 = ri * 4, b = e0 >> 5, k = e0 & 31;
                float* o = sx + (t * 32 + b) * 33 + k;
                o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
            }
        }
        __syncthreads();
        if (r < n_out && 32 * c + lane < ns) {
            const int s = 32 * c + lane;
            float a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = 0.0f;
            if constexpr (TY == T_Q5_1) {
                const uint8_t* p = row + (size_t) s * 24;
                const float d = c3_h2f(*(const uint16_t*) p), m = c3_h2f(*(const uint16_t*) (p + 2));
                uint32_t qh;
                __builtin_memcpy(&qh, p + 4, 4);
                const uint8_t* qs = p + 8;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xbyte = qs[j];
                    const int q0 = (int) ((xbyte & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                    const int q1 = (int) ((xbyte >> 4) | ((qh >> (j + 12)) & 0x10u));
                    const float w0 = d * (float) q0 + m, w1 = d * (float) q1 + m;
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        if (t < T) {
                            const float* xb = sx + (t * 32 + lane) * 33;
                            a[t] += w0 * xb[j] + w1 * xb[j + 16];
                        }
                }
            } else if constexpr (TY == T_Q8_0) {
                const uint8_t* p = row + (size_t) s * 34;
                const float d = c3_h2f(*(const uint16_t*) p);
                const int8_t* qs = (const int8_t*) (p + 2);
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float w = d * (float) qs[j];
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        if (t < T) a[t] += w * sx[(t * 32 + lane) * 33 + j];
                }
            } else if constexpr (TY == T_Q4_K) {
                const int b = s >> 3, u = s & 7;
                const uint8_t* p = row + (size_t) b * 144;
                const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
                const uint8_t* scales = p + 4;
                const uint8_t* qs = p + 16 + 32 * (u >> 1);
                float sc, sm;
                c3_scale_min_k4(u, scales, &sc, &sm);
                const float d1 = d * sc, m1 = dmn * sm;
                const bool hi = (u & 1) != 0;
#pragma unroll
                for (int l = 0; l < 32; ++l) {
                    const int q = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
                    const float w = d1 * (float) q - m1;
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        if (t < T) a[t] += w * sx[(t * 32 + lane) * 33 + l];
                }
            } else {
                const int b = s >> 3, u = s & 7;
                const uint8_t* p = row + (size_t) b * 176;
                const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
                const uint8_t* scales = p + 4;
                const uint8_t* qh = p + 16;
                const uint8_t* qs = p + 48 + 32 * (u >> 1);
                float sc, sm;
                c3_scale_min_k4(u, scales, &sc, &sm);
                const float d1 = d * sc, m1 = dmn * sm;
                const bool hi = (u & 1) != 0;
#pragma unroll
                for (int l = 0; l < 32; ++l) {
                    const int lo = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
                    const int q = lo + (((qh[l] >> u) & 1) << 4);
                    const float w = d1 * (float) q - m1;
#pragma unroll
                    for (int t = 0; t < TT; ++t)
                        if (t < T) a[t] += w * sx[(t * 32 + lane) * 33 + l];
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) acc[t] += a[t];
        }
        __syncthreads();
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
    }
    if (lane == 0 && r < n_out) {
#pragma unroll
        for (int t = 0; t < TT; ++t)
            if (t < T) y[(size_t) t * n_out + r] = acc[t];
    }
}

// host launcher: y [T][n_out] = W_slice . x [T][n_in]; ty one of T_Q5_1, T_Q8_0, T_Q4_K, T_Q5_K
inline void c3_dense_gemv(uint32_t ty, const uint8_t* W, size_t row_stride, size_t col_off, int n_out, int n_in,
                          const float* x, float* y, int T, void* st) {
    if (n_in % 32 != 0) return;
    const dim3 g((unsigned) n_out, (unsigned) T);
    cudaStream_t s = (cudaStream_t) st;
    switch (ty) {
        case T_Q5_1: k_c3_dense_gemv<T_Q5_1><<<g, 32, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T); break;
        case T_Q8_0: k_c3_dense_gemv<T_Q8_0><<<g, 32, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T); break;
        case T_Q4_K: k_c3_dense_gemv<T_Q4_K><<<g, 32, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T); break;
        case T_Q5_K: k_c3_dense_gemv<T_Q5_K><<<g, 32, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T); break;
        default: break;
    }
}

// weight-shared launcher for 2 <= T <= 8 (falls back to c3_dense_gemv otherwise); bitwise equal per token
inline void c3_dense_gemv_shared(uint32_t ty, const uint8_t* W, size_t row_stride, size_t col_off, int n_out, int n_in,
                                 const float* x, float* y, int T, void* st) {
    if (T < 2 || T > 8 || n_in % 32 != 0) { c3_dense_gemv(ty, W, row_stride, col_off, n_out, n_in, x, y, T, st); return; }
    cudaStream_t s = (cudaStream_t) st;
    if (ty == T_Q8_0) {
        // Q8_0: the hoisted-pointer weight-shared kernel (bench3: 1.6-1.8x at T=8 on the large shapes)
        constexpr int RB = 4;
        const dim3 g((unsigned) ((n_out + RB - 1) / RB));
        const int tt = T <= 2 ? 2 : (T <= 4 ? 4 : 8);
        const int threads = RB * 32;
        if (tt == 2) k_c3_dense_gemv_t<T_Q8_0, 2, RB><<<g, threads, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T);
        else if (tt == 4) k_c3_dense_gemv_t<T_Q8_0, 4, RB><<<g, threads, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T);
        else k_c3_dense_gemv_t<T_Q8_0, 8, RB><<<g, threads, 0, s>>>(W, row_stride, col_off, n_out, n_in, x, y, T);
        return;
    }
    // Q5_1 / Q4_K / Q5_K: the shared-x 4-token-tile kernel (bench4: 1.4-1.5x on ssm_in / ssm_out_q4)
    constexpr int RB = 8;
    const dim3 g((unsigned) ((n_out + RB - 1) / RB));
    const size_t shmem = (size_t) 4 * 32 * 33 * 4;   // 17 KB
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int tn = (T - t0) < 4 ? (T - t0) : 4;
        const float* xt = x + (size_t) t0 * n_in;
        float* yt = y + (size_t) t0 * n_out;
        switch (ty) {
            case T_Q5_1: k_c3_dense_gemv_s<T_Q5_1, RB><<<g, RB * 32, shmem, s>>>(W, row_stride, col_off, n_out, n_in, xt, yt, tn); break;
            case T_Q4_K: k_c3_dense_gemv_s<T_Q4_K, RB><<<g, RB * 32, shmem, s>>>(W, row_stride, col_off, n_out, n_in, xt, yt, tn); break;
            case T_Q5_K: k_c3_dense_gemv_s<T_Q5_K, RB><<<g, RB * 32, shmem, s>>>(W, row_stride, col_off, n_out, n_in, xt, yt, tn); break;
            default: break;
        }
    }
}

}  // namespace fnx
