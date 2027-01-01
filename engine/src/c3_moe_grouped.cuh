// c3_moe_grouped.cuh — the grouped MoE expert prompt GEMM for the Cascade-3 path (FNX_C3, C3-9 item 3).
//
// On a prompt chunk of T tokens each token picks TOPK experts; instead of reading an expert's weights once per
// (token, expert) pair, the pairs are bucketed by expert on the device (histogram -> offsets -> pairs; atomic
// scatter inside one block, order inside a bucket does not matter because every pair's output is independent) and
// then one prompt GEMM per expert runs over all its pairs (weights read once per expert per chunk).
// Per-pair buffers: xp[np][N] = x rows gathered by ptok; upg[np][C3_MO_FF] (relu2); dng[np][N]; the final sum is
// back in slot order through ppos[t*TOPK + s] (deterministic).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "c3_prompt.cuh"   // c3_pgemm, c3_wval; pulls c3_moe.cuh

namespace fnx {

// routing tables from sel[T][TOPK] (device): off[NEXP+1] bucket starts, ptok[pos] token of pair pos, ppos[p] the
// bucket position of pair p = t*TOPK + s; cursor[NEXP] scratch. One block, 128 threads (NEXP).
__global__ void __launch_bounds__(128) k_c3_route_tables(const int* __restrict__ sel, int T, int* __restrict__ off,
                                                          int* __restrict__ cursor, int* __restrict__ ptok,
                                                          int* __restrict__ ppos) {
    const int tid = (int) threadIdx.x;
    const int np = T * TOPK;
    if (tid < NEXP) cursor[tid] = 0;
    __syncthreads();
    for (int p = tid; p < np; p += 128) atomicAdd(&cursor[sel[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < NEXP; ++e) {
            off[e] = acc;
            const int c = cursor[e];
            cursor[e] = acc;
            acc += c;
        }
        off[NEXP] = acc;
    }
    __syncthreads();
    for (int p = tid; p < np; p += 128) {
        const int e = sel[p];
        const int pos = atomicAdd(&cursor[e], 1);
        ptok[pos] = p / TOPK;
        ppos[p] = pos;
    }
}

// gather the x rows of the pairs: xp[pos][i] = x[ptok[pos]][i]; grid (np, ceil(n/256)), block 256
__global__ void __launch_bounds__(256) k_c3_gather_rows(const float* __restrict__ x, const int* __restrict__ ptok,
                                                         float* __restrict__ xp, int n) {
    const int pos = (int) blockIdx.x, i = (int) blockIdx.y * 256 + (int) threadIdx.x;
    if (i < n) xp[(size_t) pos * n + i] = x[(size_t) ptok[pos] * n + i];
}

// grouped expert prompt GEMM: for expert e = blockIdx.y over its bucket [off[e], off[e+1)), a 4-row tile
// (blockIdx.x) against up to 16 pairs a pass, k-step 32 values in padded shared (the c3_pgemm body).
// W is expert-major [NEXP][n_out rows][row_stride]; y[pos][n_out] (pos = bucket position).
template <int TY>
__global__ void __launch_bounds__(64) k_c3_moe_pgemm(const uint8_t* __restrict__ W, size_t exp_stride, size_t row_stride,
                                                     const int* __restrict__ off, const float* __restrict__ xp,
                                                     float* __restrict__ y, int n_out, int n_in) {
    __shared__ float xs[32][17];
    __shared__ float ws[4][33];
    const int e = (int) blockIdx.y;
    const int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    const int r0 = (int) blockIdx.x * 4;
    const int tid = (int) threadIdx.x;
    const int r = tid >> 4, t = tid & 15;
    const int nb = n_in / 32;
    const uint8_t* We = W + (size_t) e * exp_stride;
    for (int p = p0; p < p1; p += 16) {
        const int m = p1 - p < 16 ? p1 - p : 16;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * 64;
                const int tt = idx >> 5, kk = idx & 31;
                xs[kk][tt] = (tt < m) ? xp[(size_t) (p + tt) * n_in + (size_t) b * 32 + kk] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 64;
                const int rr = idx >> 5, kk = idx & 31;
                const int gr = r0 + rr;
                ws[rr][kk] = (gr < n_out) ? c3_wval_soa<TY>(We + (size_t) gr * row_stride, nb, b, kk) : 0.0f;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < 32; ++kk) acc += ws[r][kk] * xs[kk][t];
            __syncthreads();
        }
        if (r0 + r < n_out && t < m) y[(size_t) (p + t) * n_out + (r0 + r)] = acc;
    }
}

// y[t][n] = shared[t][n] + sum_s wt[t*TOPK+s] * dng[ppos[t*TOPK+s]][n]   (slot order: deterministic)
__global__ void __launch_bounds__(256) k_c3_moe_sum_ppos(const float* __restrict__ wt, const float* __restrict__ dng,
                                                          const float* __restrict__ sh, const int* __restrict__ ppos,
                                                          float* __restrict__ y, int T) {
    const int n = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (n >= N || t >= T) return;
    float acc = sh[(size_t) t * N + n];
    for (int s = 0; s < TOPK; ++s) acc += wt[t * TOPK + s] * dng[(size_t) ppos[t * TOPK + s] * N + n];
    y[(size_t) t * N + n] = acc;
}

// device workspaces of the grouped prompt path (np = T * TOPK pairs)
struct C3MoeG {
    int* off = nullptr;      // [NEXP + 1]
    int* cursor = nullptr;   // [NEXP]
    int* ptok = nullptr;     // [np]
    int* ppos = nullptr;     // [np]
    float* xp = nullptr;     // [np][N]
    float* upg = nullptr;    // [np][C3_MO_FF]
    float* dng = nullptr;    // [np][N]
};

// grouped MoE block for a prompt chunk of T tokens: router (pgemm<F32>) -> topk -> tables -> gather -> grouped up
// (Q5_1) -> relu2 -> grouped down (Q8_0 or Q5_1) + shared expert (pgemm<Q8_0>) -> slot-order sum
inline void c3_moe_prompt_grouped(const C3MoeW& w, const C3MoeWs& ws, const C3MoeG& g, const float* x, float* y,
                                  int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int np = T * TOPK;
    c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, 0, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    k_c3_route_tables<<<1, 128, 0, s>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos);
    k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, s>>>(x, g.ptok, g.xp, N);
    k_c3_moe_pgemm<T_Q5_1><<<dim3(C3_MO_FF / 4, NEXP), 64, 0, s>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp,
                                                                    g.upg, C3_MO_FF, N);
    k_c3_relu2<<<(unsigned) (((size_t) np * C3_MO_FF + 255) / 256), 256, 0, s>>>(g.upg, (size_t) np * C3_MO_FF);
    if (w.down_type == T_Q8_0)
        k_c3_moe_pgemm<T_Q8_0><<<dim3(N / 4, NEXP), 64, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                g.dng, N, C3_MO_FF);
    else
        k_c3_moe_pgemm<T_Q5_1><<<dim3(N / 4, NEXP), 64, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                g.dng, N, C3_MO_FF);
    c3_pgemm16(T_Q8_0, w.sh_up, C3_MO_SHUP_ROW_SOA, C3_MO_SH, N, x, ws.sh_up_out, T, 1, st, 1);
    c3_pgemm16(T_Q8_0, w.sh_down, C3_MO_SHDN_ROW_SOA, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, st, 1);
    k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, g.dng, ws.sh_out, g.ppos, y, T);
}

// ---- warp-per-row grouped expert GEMM (the fast body: no shared memory, no syncthreads) ------------------------
// one warp per (row, expert): grid (n_out, NEXP), block 32. The warp walks the expert's bucket in 8-pair passes;
// each lane dequantizes the 32 values of its sub-blocks s = lane, lane+32, ... once into registers and dots them
// against the same 32 columns of every pair row in the pass (weights read once per pass, x from L2).
template <int TY>
__device__ __forceinline__ void c3_wsub(const uint8_t* row, int s, float* w) {
    if constexpr (TY == T_Q5_1) {
        const uint8_t* p = row + (size_t) s * 24;
        uint2 a, c, d2;
        __builtin_memcpy(&a, p, 8);                // d, m (f16), qh
        __builtin_memcpy(&c, p + 8, 8);            // qs[0..7]
        __builtin_memcpy(&d2, p + 16, 8);          // qs[8..15]
        const float d = c3_h2f((uint16_t) a.x), m = c3_h2f((uint16_t) (a.x >> 16));
        const uint32_t qh = a.y;
        const uint32_t qw[4] = {c.x, c.y, d2.x, d2.y};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned byte = (qw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
            const int q0 = (int) ((byte & 0x0Fu) | (((qh >> j) & 1u) << 4));
            const int q1 = (int) ((byte >> 4) | (((qh >> (j + 16)) & 1u) << 4));
            w[j] = d * (float) q0 + m;
            w[j + 16] = d * (float) q1 + m;
        }
    } else if constexpr (TY == T_Q8_0) {
        const uint8_t* p = row + (size_t) s * 34;
        const uint16_t* h = (const uint16_t*) p;
        const float d = c3_h2f(h[0]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t wv = h[1 + j];
            w[2 * j] = d * (float) (int8_t) (wv & 0xFFu);
            w[2 * j + 1] = d * (float) (int8_t) (wv >> 8);
        }
    } else {
        const int bb = s >> 3, u = s & 7;
        const int bs = (TY == T_Q4_K) ? 144 : 176;
        const uint8_t* p = row + (size_t) bb * bs;
        const float d = c3_h2f(*(const uint16_t*) p), dmn = c3_h2f(*(const uint16_t*) (p + 2));
        float sc, sm;
        c3_scale_min_k4(u, p + 4, &sc, &sm);
        const uint8_t* qs = p + ((TY == T_Q4_K) ? 16 : 48) + 32 * (u >> 1);
        const bool hi = (u & 1) != 0;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            int q = hi ? (qs[l] >> 4) : (qs[l] & 0xF);
            if constexpr (TY == T_Q5_K) q += (((p[16 + l] >> u) & 1) << 4);
            w[l] = d * sc * (float) q - dmn * sm;
        }
    }
}

template <int TY>
__global__ void __launch_bounds__(256) k_c3_moe_grow(const uint8_t* __restrict__ W, size_t exp_stride, size_t row_stride,
                                                     const int* __restrict__ off, const float* __restrict__ xp,
                                                     float* __restrict__ y, int n_out, int n_in, int relu2) {
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp, e = (int) blockIdx.y;
    if (r >= n_out) return;
    const int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    const int ns = n_in / 32;
    const uint8_t* row = W + (size_t) e * exp_stride + (size_t) r * row_stride;
    for (int pb = p0; pb < p1; pb += 8) {
        const int m = p1 - pb < 8 ? p1 - pb : 8;
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
        for (int s = lane; s < ns; s += 32) {
            float w[32];
            c3_wsub<TY>(row, s, w);
            const size_t so = (size_t) s * 32;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < m) {
                    const float* xr = xp + (size_t) (pb + i) * n_in + so;
                    float dd = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) dd += w[j] * xr[j];
                    acc[i] += dd;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < m) {
                float v = acc[i];
#pragma unroll
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; }
                    y[(size_t) (pb + i) * n_out + r] = v;
                }
            }
        }
    }
    (void) n_out;
}

// ---- row/pair tiled grouped prompt GEMM (t_71b32e2b stage 2): 32 output rows x 4 pairs a block (128 threads), the
// bucket's x rows staged in shared per 32-value k-step (xs[pair][kk]) and the tile's dequantized weights in shared
// (ws[row][kk], padded, filled once by 4 threads a row — dequant not repeated per pair); weights read from the SoA
// expert rows (stage 3: chunk-of-32 blocks layout, uint2/uint4 pieces). Bucket pairs go in passes of 4 (bucket mean
// ~3 at T=64). relu2 fold on the up; per-pair outputs gathered by ppos in sum_ppos. Arithmetic order differs from
// grow (gate: agreement vs decode <= 2e-5, stable; checksum equals the pre-SoA p4's).
template <int TY>
__global__ void __launch_bounds__(128) k_c3_moe_p4(const uint8_t* __restrict__ W, size_t exp_stride, size_t row_stride,
                                                   const int* __restrict__ off, const float* __restrict__ xp,
                                                   float* __restrict__ y, int n_out, int n_in, int relu2) {
    __shared__ __align__(16) float xs[4][36];   // [pair][kk], padded float4-aligned
    __shared__ __align__(16) float ws[32][36];  // [row][kk], padded float4-aligned
    const int e = (int) blockIdx.y;
    const int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    const int r0 = (int) blockIdx.x * 32;
    const int tid = (int) threadIdx.x;
    const int r = tid >> 2, t = tid & 3;        // compute: row in tile, pair
    const int wr = tid >> 2, wk0 = (tid & 3) * 8;   // ws fill: row, first kk of 8 (0/8/16/24)
    const int row = r0 + r;
    const int nb = n_in >> 5;
    const uint8_t* We = W + (size_t) e * exp_stride;
    const uint8_t* wrow = (r0 + wr < n_out) ? We + (size_t) (r0 + wr) * row_stride : nullptr;
    const int xpp = tid >> 5, xkk = tid & 31;
    for (int pb = p0; pb < p1; pb += 4) {
        const int m = p1 - pb < 4 ? p1 - pb : 4;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            __syncthreads();                    // previous k-step's reads done
            xs[xpp][xkk] = (xpp < m) ? xp[(size_t) (pb + xpp) * n_in + (size_t) b * 32 + xkk] : 0.0f;
            if (wrow) {
                const int c = b >> 5, i = b & 31;
                const int r_ = nb - 32 * c;
                const int nc = r_ < 32 ? r_ : 32;
                if constexpr (TY == T_Q5_1) {
                    const int base = 768 * c;
                    const uint8_t* pa = wrow + base + 8 * i;
                    const __half2 hdm = *reinterpret_cast<const __half2*>(pa);
                    const float d = __low2float(hdm), mm = __high2float(hdm);
                    uint32_t qh;
                    __builtin_memcpy(&qh, pa + 4, 4);
                    uint4 q;
                    __builtin_memcpy(&q, wrow + base + c3_pad16(8 * nc) + 16 * i, 16);
                    const int j0 = (wk0 < 16) ? wk0 : (wk0 - 16);
                    const uint32_t w0 = (j0 == 0) ? q.x : q.z, w1 = (j0 == 0) ? q.y : q.w;
                    const bool hi = (wk0 >= 16);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const unsigned byte = (unsigned) (((u < 4 ? w0 : w1) >> (8 * (u & 3))) & 0xFFu);
                        const int kk = wk0 + u;
                        const int qv = (int) ((hi ? (byte >> 4) : (byte & 0x0Fu)) | (((qh >> kk) & 1u) << 4));
                        ws[wr][kk] = d * (float) qv + mm;
                    }
                } else {
                    const int base = 1088 * c;
                    const float d = __half2float(*reinterpret_cast<const __half*>(wrow + base + 2 * i));
                    uint4 qa, qb;
                    const int qoff = base + c3_pad16(2 * nc) + 32 * i;
                    __builtin_memcpy(&qa, wrow + qoff, 16);
                    __builtin_memcpy(&qb, wrow + qoff + 16, 16);
                    const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
                    const uint32_t w0 = qw[wk0 >> 2], w1 = qw[(wk0 >> 2) + 1];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int8_t qb_ = (int8_t) (((u < 4 ? w0 : w1) >> (8 * (u & 3))) & 0xFFu);
                        ws[wr][wk0 + u] = d * (float) qb_;
                    }
                }
            } else {
#pragma unroll
                for (int u = 0; u < 8; ++u) ws[wr][wk0 + u] = 0.0f;
            }
            __syncthreads();
            if (row < n_out) {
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
        }
        if (row < n_out && t < m) {
            if (relu2) { const float v = acc > 0.0f ? acc : 0.0f; acc = v * v; }
            y[(size_t) (pb + t) * n_out + row] = acc;
        }
    }
}

// grouped MoE block with the warp-per-row expert GEMM (same tables/gather/shared/sum as c3_moe_prompt_grouped)
inline void c3_moe_prompt_grouped_w(const C3MoeW& w, const C3MoeWs& ws, const C3MoeG& g, const float* x, float* y,
                                    int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int np = T * TOPK;
    c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, 0, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    k_c3_route_tables<<<1, 128, 0, s>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos);
    k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, s>>>(x, g.ptok, g.xp, N);
    k_c3_moe_p4<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, s>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp,
                                                                    g.upg, C3_MO_FF, N, 1);
    if (w.down_type == T_Q8_0)
        k_c3_moe_p4<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                 g.dng, N, C3_MO_FF, 0);
    else
        k_c3_moe_p4<T_Q5_1><<<dim3(N / 32, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                 g.dng, N, C3_MO_FF, 0);
    c3_pgemm16(T_Q8_0, w.sh_up, C3_MO_SHUP_ROW_SOA, C3_MO_SH, N, x, ws.sh_up_out, T, 1, st, 1);
    c3_pgemm16(T_Q8_0, w.sh_down, C3_MO_SHDN_ROW_SOA, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, st, 1);
    k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, g.dng, ws.sh_out, g.ppos, y, T);
}


// ---- t_6abfc5e4 prefill: adaptive 4/8-pair grouped pass, 8-value dequant helper, float4 shared stores -----------------
// Same per-cell accumulation order as k_c3_moe_p4 (kk ascending inside each 32-value block, blocks ascending): the
// outputs are bitwise identical to p4 (bench checksum equal). Buckets > 4 pairs take an 8-pair pass (each thread
// holds row r and two pairs, sharing the row's ws loads across both); buckets <= 4 keep the 4-pair pass.
template <int TY>
__device__ __forceinline__ void c3_moe_deq8(const uint8_t* wrow, int nb, int b, int sub, float* out) {
    const int c = b >> 5, i = b & 31;
    const int r_ = nb - 32 * c;
    const int nc = r_ < 32 ? r_ : 32;
    const int wk0 = sub * 8;
    if constexpr (TY == T_Q5_1) {
        const int base = 768 * c;
        const uint8_t* pa = wrow + base + 8 * i;
        const __half2 hdm = *reinterpret_cast<const __half2*>(pa);
        const float d = __low2float(hdm), mm = __high2float(hdm);
        uint32_t qh;
        __builtin_memcpy(&qh, pa + 4, 4);
        const uint8_t* qs = wrow + base + c3_pad16(8 * nc) + 16 * i;
        const bool hi = (wk0 >= 16);
        const int j0 = hi ? (wk0 - 16) : wk0;
        uint2 ww;
        __builtin_memcpy(&ww, qs + j0, 8);
        const uint32_t sh = qh >> wk0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const unsigned byte = (unsigned) (((u < 4 ? ww.x : ww.y) >> (8 * (u & 3))) & 0xFFu);
            const int nib = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            const int qv = nib | (int) ((sh >> u) & 1u) << 4;
            out[u] = d * (float) qv + mm;
        }
    } else {
        const int base = 1088 * c;
        const float d = __half2float(*reinterpret_cast<const __half*>(wrow + base + 2 * i));
        const uint8_t* qs = wrow + base + c3_pad16(2 * nc) + 32 * i + wk0;
        uint2 ww;
        __builtin_memcpy(&ww, qs, 8);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t word = (u < 4) ? ww.x : ww.y;
            const int qb = (int) (int8_t) ((word >> (8 * (u & 3))) & 0xFFu);
            out[u] = d * (float) qb;
        }
    }
}

template <int TY, int P>
__device__ __forceinline__ void c3_moe_pass(const uint8_t* wrow, int nb, const float* xp, float* y, int n_out,
                                            int pb, int m, float (*xs)[36], float (*ws)[36], int tid, int row, int sub,
                                            int relu2) {
    constexpr int NP = P / 4;              // pairs a thread (sub = 0..3 -> pairs NP*sub + i)
    const int r = tid >> 2;
    const int wk0 = sub * 8;
    float acc[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) acc[i] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < NP; ++u) {
            const int idx = tid + u * 128;
            const int p_ = idx >> 5, k_ = idx & 31;
            xs[p_][k_] = (p_ < m) ? xp[(size_t) (pb + p_) * (size_t) (nb * 32) + (size_t) b * 32 + k_] : 0.0f;
        }
        float wv[8];
        if (wrow) c3_moe_deq8<TY>(wrow, nb, b, sub, wv);
        else {
#pragma unroll
            for (int u = 0; u < 8; ++u) wv[u] = 0.0f;
        }
        {
            float* wdst = ws[r] + wk0;
            *(float4*) (wdst) = make_float4(wv[0], wv[1], wv[2], wv[3]);
            *(float4*) (wdst + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
        }
        __syncthreads();
        if (row < n_out) {
            const float* wrp = ws[r];
#pragma unroll
            for (int kk = 0; kk < 32; kk += 4) {
                const float4 w4 = *(const float4*) (wrp + kk);
#pragma unroll
                for (int i = 0; i < NP; ++i) {
                    const float4 x4 = *(const float4*) (xs[NP * sub + i] + kk);
                    acc[i] += w4.x * x4.x;
                    acc[i] += w4.y * x4.y;
                    acc[i] += w4.z * x4.z;
                    acc[i] += w4.w * x4.w;
                }
            }
        }
    }
    if (row < n_out) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int p_ = NP * sub + i;
            if (p_ < m) {
                float v = acc[i];
                if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; }
                y[(size_t) (pb + p_) * n_out + row] = v;
            }
        }
    }
}

template <int TY>
__global__ void __launch_bounds__(128) k_c3_moe_p8(const uint8_t* __restrict__ W, size_t exp_stride, size_t row_stride,
                                                   const int* __restrict__ off, const float* __restrict__ xp,
                                                   float* __restrict__ y, int n_out, int n_in, int relu2) {
    __shared__ __align__(16) float xs[16][36];
    __shared__ __align__(16) float ws[32][36];
    const int e = (int) blockIdx.y;
    const int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    const int r0 = (int) blockIdx.x * 32;
    const int tid = (int) threadIdx.x;
    const int r = tid >> 2, sub = tid & 3;
    const int row = r0 + r;
    const int nb = n_in >> 5;
    const uint8_t* We = W + (size_t) e * exp_stride;
    const uint8_t* wrow = (row < n_out) ? We + (size_t) row * row_stride : nullptr;
    int pb = p0;
    while (pb < p1) {
        const int rem = p1 - pb;
        if (rem > 12) {
            const int m = rem < 16 ? rem : 16;
            c3_moe_pass<TY, 16>(wrow, nb, xp, y, n_out, pb, m, xs, ws, tid, row, sub, relu2);
            pb += m;
        } else if (rem > 8) {
            c3_moe_pass<TY, 12>(wrow, nb, xp, y, n_out, pb, rem, xs, ws, tid, row, sub, relu2);
            pb += rem;
        } else if (rem > 4) {
            const int m = rem < 8 ? rem : 8;
            c3_moe_pass<TY, 8>(wrow, nb, xp, y, n_out, pb, m, xs, ws, tid, row, sub, relu2);
            pb += m;
        } else {
            c3_moe_pass<TY, 4>(wrow, nb, xp, y, n_out, pb, rem, xs, ws, tid, row, sub, relu2);
            pb += rem;
        }
    }
}

// ---- t_5ba5cab2 prefill round 2: software-pipelined pass (double-buffered shared ws/xs, next-block weight and x
// loads issued into registers before the dot, ONE syncthreads a k-step). Same per-cell kk-ascending accumulation
// order and dequant expressions as c3_moe_pass -> bitwise identical.
template <int TY>
__device__ __forceinline__ void c3_moe_load8(const uint8_t* wrow, int nb, int b, int sub, uint4& rw) {
    if (!wrow) { rw = make_uint4(0, 0, 0, 0); return; }
    const int c = b >> 5, i = b & 31;
    const int r_ = nb - 32 * c;
    const int nc = r_ < 32 ? r_ : 32;
    const int wk0 = sub * 8;
    if constexpr (TY == T_Q5_1) {
        const int base = 768 * c;
        const uint8_t* pa = wrow + base + 8 * i;
        uint2 a, q;
        __builtin_memcpy(&a, pa, 8);
        __builtin_memcpy(&q, wrow + base + c3_pad16(8 * nc) + 16 * i + (sub & 1) * 8, 8);
        rw = make_uint4(a.x, a.y, q.x, q.y);
    } else {
        const int base = 1088 * c;
        uint32_t d = 0;
        __builtin_memcpy(&d, wrow + base + 2 * i, 2);
        uint2 q;
        __builtin_memcpy(&q, wrow + base + c3_pad16(2 * nc) + 32 * i + wk0, 8);
        rw = make_uint4(d, 0, q.x, q.y);
    }
}

template <int TY>
__device__ __forceinline__ void c3_moe_deq8_raw(const uint4& rw, int sub, float* out) {
    const int wk0 = sub * 8;
    if constexpr (TY == T_Q5_1) {
        const float d = __half2float(__ushort_as_half((unsigned short) (rw.x & 0xFFFFu)));
        const float mm = __half2float(__ushort_as_half((unsigned short) (rw.x >> 16)));
        const uint32_t qh = rw.y;
        const uint32_t sh = qh >> wk0;
        const bool hi = (wk0 >= 16);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const unsigned byte = (unsigned) (((u < 4 ? rw.z : rw.w) >> (8 * (u & 3))) & 0xFFu);
            const int nib = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            const int qv = nib | (int) ((sh >> u) & 1u) << 4;
            out[u] = d * (float) qv + mm;
        }
    } else {
        const float d = __half2float(__ushort_as_half((unsigned short) (rw.x & 0xFFFFu)));
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t word = (u < 4) ? rw.z : rw.w;
            const int qb = (int) (int8_t) ((word >> (8 * (u & 3))) & 0xFFu);
            out[u] = d * (float) qb;
        }
    }
}

template <int TY, int P>
__device__ __forceinline__ void c3_moe_pass2(const uint8_t* wrow, int nb, const float* xp, float* y, int n_out,
                                             int pb, int m, float (*xs)[16][36], float (*ws)[32][36], int tid,
                                             int row, int sub, int relu2) {
    constexpr int NP = P / 4;
    const int r = tid >> 2;
    const int wk0 = sub * 8;
    const size_t n_in = (size_t) nb * 32;
    float acc[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) acc[i] = 0.0f;
    {
        uint4 rw0;
        c3_moe_load8<TY>(wrow, nb, 0, sub, rw0);
        float wv[8];
        c3_moe_deq8_raw<TY>(rw0, sub, wv);
        float* wdst = ws[0][r] + wk0;
        *(float4*) (wdst) = make_float4(wv[0], wv[1], wv[2], wv[3]);
        *(float4*) (wdst + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
        for (int u = 0; u < NP; ++u) {
            const int idx = tid + u * 128;
            const int p_ = idx >> 5, k_ = idx & 31;
            xs[0][p_][k_] = (p_ < m) ? xp[(size_t) (pb + p_) * n_in + k_] : 0.0f;
        }
    }
    __syncthreads();
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1, nxtb = 1 - cur;
        uint4 rwn = make_uint4(0, 0, 0, 0);
        float xvn[NP];
        if (b + 1 < nb) {
            c3_moe_load8<TY>(wrow, nb, b + 1, sub, rwn);
#pragma unroll
            for (int u = 0; u < NP; ++u) {
                const int idx = tid + u * 128;
                const int p_ = idx >> 5, k_ = idx & 31;
                xvn[u] = (p_ < m) ? xp[(size_t) (pb + p_) * n_in + (size_t) (b + 1) * 32 + k_] : 0.0f;
            }
        }
        if (row < n_out) {
            const float* wrp = ws[cur][r];
#pragma unroll
            for (int kk = 0; kk < 32; kk += 4) {
                const float4 w4 = *(const float4*) (wrp + kk);
#pragma unroll
                for (int i = 0; i < NP; ++i) {
                    const float4 x4 = *(const float4*) (xs[cur][NP * sub + i] + kk);
                    acc[i] += w4.x * x4.x;
                    acc[i] += w4.y * x4.y;
                    acc[i] += w4.z * x4.z;
                    acc[i] += w4.w * x4.w;
                }
            }
        }
        if (b + 1 < nb) {
            float wv[8];
            c3_moe_deq8_raw<TY>(rwn, sub, wv);
            float* wdst = ws[nxtb][r] + wk0;
            *(float4*) (wdst) = make_float4(wv[0], wv[1], wv[2], wv[3]);
            *(float4*) (wdst + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int u = 0; u < NP; ++u) {
                const int idx = tid + u * 128;
                const int p_ = idx >> 5, k_ = idx & 31;
                xs[nxtb][p_][k_] = xvn[u];
            }
        }
        __syncthreads();
    }
    if (row < n_out) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int p_ = NP * sub + i;
            if (p_ < m) {
                float v = acc[i];
                if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; }
                y[(size_t) (pb + p_) * n_out + row] = v;
            }
        }
    }
}

template <int TY>
__global__ void __launch_bounds__(128) k_c3_moe_p8b(const uint8_t* __restrict__ W, size_t exp_stride, size_t row_stride,
                                                    const int* __restrict__ off, const float* __restrict__ xp,
                                                    float* __restrict__ y, int n_out, int n_in, int relu2) {
    __shared__ __align__(16) float xs[2][16][36];
    __shared__ __align__(16) float ws[2][32][36];
    const int e = (int) blockIdx.y;
    const int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    const int r0 = (int) blockIdx.x * 32;
    const int tid = (int) threadIdx.x;
    const int r = tid >> 2, sub = tid & 3;
    const int row = r0 + r;
    const int nb = n_in >> 5;
    const uint8_t* We = W + (size_t) e * exp_stride;
    const uint8_t* wrow = (row < n_out) ? We + (size_t) row * row_stride : nullptr;
    int pb = p0;
    while (pb < p1) {
        const int rem = p1 - pb;
        if (rem > 12) {
            const int m = rem < 16 ? rem : 16;
            c3_moe_pass2<TY, 16>(wrow, nb, xp, y, n_out, pb, m, xs, ws, tid, row, sub, relu2);
            pb += m;
        } else if (rem > 8) {
            c3_moe_pass2<TY, 12>(wrow, nb, xp, y, n_out, pb, rem, xs, ws, tid, row, sub, relu2);
            pb += rem;
        } else if (rem > 4) {
            const int m = rem < 8 ? rem : 8;
            c3_moe_pass2<TY, 8>(wrow, nb, xp, y, n_out, pb, m, xs, ws, tid, row, sub, relu2);
            pb += m;
        } else {
            c3_moe_pass2<TY, 4>(wrow, nb, xp, y, n_out, pb, rem, xs, ws, tid, row, sub, relu2);
            pb += rem;
        }
    }
}

// grouped MoE block with the adaptive p8 kernel (same router/tables/gather/shared/sum as grouped_w)
inline void c3_moe_prompt_grouped_w8(const C3MoeW& w, const C3MoeWs& ws, const C3MoeG& g, const float* x, float* y,
                                     int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int np = T * TOPK;
    c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, 0, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    k_c3_route_tables<<<1, 128, 0, s>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos);
    k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, s>>>(x, g.ptok, g.xp, N);
    k_c3_moe_p8<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, s>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp,
                                                                 g.upg, C3_MO_FF, N, 1);
    if (w.down_type == T_Q8_0)
        k_c3_moe_p8<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                               g.dng, N, C3_MO_FF, 0);
    else
        k_c3_moe_p8<T_Q5_1><<<dim3(N / 32, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                               g.dng, N, C3_MO_FF, 0);
    c3_pgemm16(T_Q8_0, w.sh_up, C3_MO_SHUP_ROW_SOA, C3_MO_SH, N, x, ws.sh_up_out, T, 1, st, 1);
    c3_pgemm16(T_Q8_0, w.sh_down, C3_MO_SHDN_ROW_SOA, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, st, 1);
    k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, g.dng, ws.sh_out, g.ppos, y, T);
}

// grouped MoE block with the pipelined p8b kernel
inline void c3_moe_prompt_grouped_w8b(const C3MoeW& w, const C3MoeWs& ws, const C3MoeG& g, const float* x, float* y,
                                      int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int np = T * TOPK;
    c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, 0, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    k_c3_route_tables<<<1, 128, 0, s>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos);
    k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, s>>>(x, g.ptok, g.xp, N);
    k_c3_moe_p8b<T_Q5_1><<<dim3(C3_MO_FF / 32, NEXP), 128, 0, s>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp,
                                                                  g.upg, C3_MO_FF, N, 1);
    if (w.down_type == T_Q8_0)
        k_c3_moe_p8b<T_Q8_0><<<dim3(N / 32, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                g.dng, N, C3_MO_FF, 0);
    else
        k_c3_moe_p8b<T_Q5_1><<<dim3(N / 32, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                g.dng, N, C3_MO_FF, 0);
    c3_pgemm16(T_Q8_0, w.sh_up, C3_MO_SHUP_ROW_SOA, C3_MO_SH, N, x, ws.sh_up_out, T, 1, st, 1);
    c3_pgemm16(T_Q8_0, w.sh_down, C3_MO_SHDN_ROW_SOA, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, st, 1);
    k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, g.dng, ws.sh_out, g.ppos, y, T);
}

// ---- t_5ba5cab2 r3b: 64-row tile, 2 rows a thread (register-blocked over rows too): a thread computes its NP
// pairs for rows tr and tr+32 with the same x loads -> per-cell shared bytes drop (LDS ws 2 rows + NP pairs of x).
// Pipelined as pass2; same per-cell kk-ascending order and dequant -> bitwise identical.
template <int TY, int P>
__device__ __forceinline__ void c3_moe_pass3(const uint8_t* wArow, const uint8_t* wBrow, int nb, const float* xp,
                                             float* y, int n_out, int pb, int m, float (*xs)[16][36],
                                             float (*ws)[64][36], int tid, int rA, int rB, int sub, int relu2) {
    constexpr int NP = P / 4;
    const int tr = tid >> 2;
    const int wk0 = sub * 8;
    const size_t n_in = (size_t) nb * 32;
    float accA[NP], accB[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) { accA[i] = 0.0f; accB[i] = 0.0f; }
    {
        uint4 ra, rb;
        c3_moe_load8<TY>(wArow, nb, 0, sub, ra);
        c3_moe_load8<TY>(wBrow, nb, 0, sub, rb);
        float wv[8];
        c3_moe_deq8_raw<TY>(ra, sub, wv);
        float* da = ws[0][tr] + wk0;
        *(float4*) (da) = make_float4(wv[0], wv[1], wv[2], wv[3]);
        *(float4*) (da + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
        c3_moe_deq8_raw<TY>(rb, sub, wv);
        float* db = ws[0][tr + 32] + wk0;
        *(float4*) (db) = make_float4(wv[0], wv[1], wv[2], wv[3]);
        *(float4*) (db + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
        for (int u = 0; u < NP; ++u) {
            const int idx = tid + u * 128;
            const int p_ = idx >> 5, k_ = idx & 31;
            xs[0][p_][k_] = (p_ < m) ? xp[(size_t) (pb + p_) * n_in + k_] : 0.0f;
        }
    }
    __syncthreads();
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1, nxtb = 1 - cur;
        uint4 ran = make_uint4(0, 0, 0, 0), rbn = make_uint4(0, 0, 0, 0);
        float xvn[NP];
        if (b + 1 < nb) {
            c3_moe_load8<TY>(wArow, nb, b + 1, sub, ran);
            c3_moe_load8<TY>(wBrow, nb, b + 1, sub, rbn);
#pragma unroll
            for (int u = 0; u < NP; ++u) {
                const int idx = tid + u * 128;
                const int p_ = idx >> 5, k_ = idx & 31;
                xvn[u] = (p_ < m) ? xp[(size_t) (pb + p_) * n_in + (size_t) (b + 1) * 32 + k_] : 0.0f;
            }
        }
        if (rA < n_out || rB < n_out) {
            const float* wAp = ws[cur][tr];
            const float* wBp = ws[cur][tr + 32];
#pragma unroll
            for (int kk = 0; kk < 32; kk += 4) {
                const float4 wa4 = *(const float4*) (wAp + kk);
                const float4 wb4 = *(const float4*) (wBp + kk);
#pragma unroll
                for (int i = 0; i < NP; ++i) {
                    const float4 x4 = *(const float4*) (xs[cur][NP * sub + i] + kk);
                    accA[i] += wa4.x * x4.x;
                    accA[i] += wa4.y * x4.y;
                    accA[i] += wa4.z * x4.z;
                    accA[i] += wa4.w * x4.w;
                    accB[i] += wb4.x * x4.x;
                    accB[i] += wb4.y * x4.y;
                    accB[i] += wb4.z * x4.z;
                    accB[i] += wb4.w * x4.w;
                }
            }
        }
        if (b + 1 < nb) {
            float wv[8];
            c3_moe_deq8_raw<TY>(ran, sub, wv);
            float* da = ws[nxtb][tr] + wk0;
            *(float4*) (da) = make_float4(wv[0], wv[1], wv[2], wv[3]);
            *(float4*) (da + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
            c3_moe_deq8_raw<TY>(rbn, sub, wv);
            float* db = ws[nxtb][tr + 32] + wk0;
            *(float4*) (db) = make_float4(wv[0], wv[1], wv[2], wv[3]);
            *(float4*) (db + 4) = make_float4(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int u = 0; u < NP; ++u) {
                const int idx = tid + u * 128;
                const int p_ = idx >> 5, k_ = idx & 31;
                xs[nxtb][p_][k_] = xvn[u];
            }
        }
        __syncthreads();
    }
    if (rA < n_out) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int p_ = NP * sub + i;
            if (p_ < m) {
                float v = accA[i];
                if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; }
                y[(size_t) (pb + p_) * n_out + rA] = v;
            }
        }
    }
    if (rB < n_out) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int p_ = NP * sub + i;
            if (p_ < m) {
                float v = accB[i];
                if (relu2) { const float t = v > 0.0f ? v : 0.0f; v = t * t; }
                y[(size_t) (pb + p_) * n_out + rB] = v;
            }
        }
    }
}

template <int TY>
__global__ void __launch_bounds__(128) k_c3_moe_p8c(const uint8_t* __restrict__ W, size_t exp_stride, size_t row_stride,
                                                    const int* __restrict__ off, const float* __restrict__ xp,
                                                    float* __restrict__ y, int n_out, int n_in, int relu2) {
    __shared__ __align__(16) float xs[2][16][36];
    __shared__ __align__(16) float ws[2][64][36];
    const int e = (int) blockIdx.y;
    const int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    const int r0 = (int) blockIdx.x * 64;
    const int tid = (int) threadIdx.x;
    const int tr = tid >> 2, sub = tid & 3;
    const int rA = r0 + tr, rB = rA + 32;
    const int nb = n_in >> 5;
    const uint8_t* We = W + (size_t) e * exp_stride;
    const uint8_t* wArow = (rA < n_out) ? We + (size_t) rA * row_stride : nullptr;
    const uint8_t* wBrow = (rB < n_out) ? We + (size_t) rB * row_stride : nullptr;
    int pb = p0;
    while (pb < p1) {
        const int rem = p1 - pb;
        if (rem > 12) {
            const int m = rem < 16 ? rem : 16;
            c3_moe_pass3<TY, 16>(wArow, wBrow, nb, xp, y, n_out, pb, m, xs, ws, tid, rA, rB, sub, relu2);
            pb += m;
        } else if (rem > 8) {
            c3_moe_pass3<TY, 12>(wArow, wBrow, nb, xp, y, n_out, pb, rem, xs, ws, tid, rA, rB, sub, relu2);
            pb += rem;
        } else if (rem > 4) {
            const int m = rem < 8 ? rem : 8;
            c3_moe_pass3<TY, 8>(wArow, wBrow, nb, xp, y, n_out, pb, m, xs, ws, tid, rA, rB, sub, relu2);
            pb += m;
        } else {
            c3_moe_pass3<TY, 4>(wArow, wBrow, nb, xp, y, n_out, pb, rem, xs, ws, tid, rA, rB, sub, relu2);
            pb += rem;
        }
    }
}

inline void c3_moe_prompt_grouped_w8c(const C3MoeW& w, const C3MoeWs& ws, const C3MoeG& g, const float* x, float* y,
                                      int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int np = T * TOPK;
    c3_pgemm16(T_F32, (const uint8_t*) w.router, (size_t) N * 4, NEXP, N, x, ws.logits, T, 0, st);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    k_c3_route_tables<<<1, 128, 0, s>>>(ws.sel, T, g.off, g.cursor, g.ptok, g.ppos);
    k_c3_gather_rows<<<dim3((unsigned) np, (N + 255) / 256), 256, 0, s>>>(x, g.ptok, g.xp, N);
    k_c3_moe_p8c<T_Q5_1><<<dim3((C3_MO_FF + 63) / 64, NEXP), 128, 0, s>>>(w.up, ws.expert_up_stride, C3_MO_UP_ROW, g.off, g.xp,
                                                                          g.upg, C3_MO_FF, N, 1);
    if (w.down_type == T_Q8_0)
        k_c3_moe_p8c<T_Q8_0><<<dim3((N + 63) / 64, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                      g.dng, N, C3_MO_FF, 0);
    else
        k_c3_moe_p8c<T_Q5_1><<<dim3((N + 63) / 64, NEXP), 128, 0, s>>>(w.down, ws.expert_dn_stride, w.down_row_bytes, g.off, g.upg,
                                                                      g.dng, N, C3_MO_FF, 0);
    c3_pgemm16(T_Q8_0, w.sh_up, C3_MO_SHUP_ROW_SOA, C3_MO_SH, N, x, ws.sh_up_out, T, 1, st, 1);
    c3_pgemm16(T_Q8_0, w.sh_down, C3_MO_SHDN_ROW_SOA, N, C3_MO_SH, ws.sh_up_out, ws.sh_out, T, 0, st, 1);
    k_c3_moe_sum_ppos<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, g.dng, ws.sh_out, g.ppos, y, T);
}

}  // namespace fnx
