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

#include <cuda_runtime.h>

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
// top-6 of probs + bias (ties: lower expert index first — the scan keeps the first strict maximum); weights =
// probs[sel] / max(sum, 6.103515625e-5) * 2.5. sel [T][TOPK] int, wt [T][TOPK] f32.
__global__ void __launch_bounds__(128) k_c3_router_topk(
        const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ sel, float* __restrict__ wt,
        float* __restrict__ probs_out, int T) {
    __shared__ float sh_p[NEXP], sh_s[NEXP];
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const float l = logits[t * NEXP + tid];
    const float p = 1.0f / (1.0f + expf(-l));
    if (probs_out) probs_out[t * NEXP + tid] = p;
    sh_p[tid] = p;
    sh_s[tid] = p + bias[tid];
    __syncthreads();
    if (tid == 0) {
        int chosen[TOPK];
        float pv[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            int best = -1;
            float bv = -INFINITY;
            for (int e = 0; e < NEXP; ++e) {
                const float v = sh_s[e];
                if (v > bv) { bv = v; best = e; }      // strict >: ties keep the lower index
            }
            chosen[k] = best;
            pv[k] = sh_p[best];
            sh_s[best] = -INFINITY;                    // mask it for the next pick
        }
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k) sum += pv[k];
        const float denom = sum < 6.103515625e-5f ? 6.103515625e-5f : sum;
        for (int k = 0; k < TOPK; ++k) {
            sel[t * TOPK + k] = chosen[k];
            wt[t * TOPK + k] = (pv[k] / denom) * 2.5f;
        }
    }
}

// Q5_1 GEMV, one warp a row: grid (n_out, T, nsel), block 32. W = expert-major [nsel experts][n_out rows][n_in/32 Q5_1
// blocks of 24 B], expert e = sel ? sel[ss] : 0 (stride expert_stride); y[(ss*T + t)*n_out + r]. x: [T][n_in] when
// x_by_slot == 0, [nsel][T][n_in] when 1 (the down projection reads the up outputs).
__global__ void __launch_bounds__(32) k_c3_gemv_q5_1(
        const uint8_t* __restrict__ W, size_t expert_stride, const int* __restrict__ sel, const float* __restrict__ x,
        float* __restrict__ y, int n_out, int n_in, int T, int x_by_slot) {
    const int r = (int) blockIdx.x, t = (int) blockIdx.y, ss = (int) blockIdx.z;
    const int lane = (int) threadIdx.x;
    const int e = sel ? sel[t * TOPK + ss] : 0;
    const int nb = n_in / 32;
    const uint8_t* row = W + (size_t) e * expert_stride + (size_t) r * (size_t) nb * 24;
    const float* xr = x + (((size_t) (x_by_slot ? ss : 0) * T + t) * (size_t) n_in);
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* p = row + (size_t) b * 24;
        const float d = c3_h2f(*(const uint16_t*) p);
        const float m = c3_h2f(*(const uint16_t*) (p + 2));
        uint32_t qh;
        __builtin_memcpy(&qh, p + 4, 4);
        const uint8_t* qs = p + 8;
        const float* xb = xr + (size_t) b * 32;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t xbyte = qs[j];
            const int q0 = (int) ((xbyte & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
            const int q1 = (int) ((xbyte >> 4) | ((qh >> (j + 12)) & 0x10u));
            acc += (d * (float) q0 + m) * xb[j] + (d * (float) q1 + m) * xb[j + 16];
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[((size_t) ss * T + t) * n_out + r] = acc;
}

// Q8_0 GEMV, one warp a row (blocks of 34 B: f16 d + 32 int8). Same contract as the Q5_1 kernel.
__global__ void __launch_bounds__(32) k_c3_gemv_q8_0(
        const uint8_t* __restrict__ W, size_t expert_stride, const int* __restrict__ sel, const float* __restrict__ x,
        float* __restrict__ y, int n_out, int n_in, int T, int x_by_slot) {
    const int r = (int) blockIdx.x, t = (int) blockIdx.y, ss = (int) blockIdx.z;
    const int lane = (int) threadIdx.x;
    const int e = sel ? sel[t * TOPK + ss] : 0;
    const int nb = n_in / 32;
    const uint8_t* row = W + (size_t) e * expert_stride + (size_t) r * (size_t) nb * 34;
    const float* xr = x + (((size_t) (x_by_slot ? ss : 0) * T + t) * (size_t) n_in);
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* p = row + (size_t) b * 34;
        const float d = c3_h2f(*(const uint16_t*) p);
        const int8_t* qs = (const int8_t*) (p + 2);
        const float* xb = xr + (size_t) b * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) acc += (d * (float) qs[j]) * xb[j];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[((size_t) ss * T + t) * n_out + r] = acc;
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
inline void c3_moe(const C3MoeW& w, const C3MoeWs& ws, const float* x, float* y, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_router_logits<<<dim3(NEXP, (unsigned) T), 256, 0, s>>>(w.router, x, ws.logits, T);
    k_c3_router_topk<<<(unsigned) T, 128, 0, s>>>(ws.logits, w.bias, ws.sel, ws.wt, ws.probs, T);
    // routed experts: up (Q5_1) over nsel = TOPK slots
    k_c3_gemv_q5_1<<<dim3(C3_MO_FF, (unsigned) T, TOPK), 32, 0, s>>>(w.up, ws.expert_up_stride, ws.sel, x, ws.up_out,
                                                                    C3_MO_FF, N, T, 0);
    k_c3_relu2<<<(unsigned) ((TOPK * (size_t) T * C3_MO_FF + 255) / 256), 256, 0, s>>>(ws.up_out, (size_t) TOPK * T * C3_MO_FF);
    if (w.down_type == T_Q8_0)
        k_c3_gemv_q8_0<<<dim3(N, (unsigned) T, TOPK), 32, 0, s>>>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out,
                                                                  N, C3_MO_FF, T, 1);
    else
        k_c3_gemv_q5_1<<<dim3(N, (unsigned) T, TOPK), 32, 0, s>>>(w.down, ws.expert_dn_stride, ws.sel, ws.up_out, ws.dn_out,
                                                                  N, C3_MO_FF, T, 1);
    // shared expert: Q8_0 up (1856 rows a card) -> relu2 -> Q8_0 down (1856 input columns)
    k_c3_gemv_q8_0<<<dim3(C3_MO_SH, (unsigned) T, 1), 32, 0, s>>>(w.sh_up, 0, nullptr, x, ws.sh_up_out, C3_MO_SH, N, T, 0);
    k_c3_relu2<<<(unsigned) (((size_t) T * C3_MO_SH + 255) / 256), 256, 0, s>>>(ws.sh_up_out, (size_t) T * C3_MO_SH);
    k_c3_gemv_q8_0<<<dim3(N, (unsigned) T, 1), 32, 0, s>>>(w.sh_down, 0, nullptr, ws.sh_up_out, ws.sh_out, N, C3_MO_SH, T, 0);
    k_c3_moe_sum<<<dim3((N + 255) / 256, (unsigned) T), 256, 0, s>>>(ws.wt, ws.dn_out, ws.sh_out, y, T);
}

}  // namespace fnx
