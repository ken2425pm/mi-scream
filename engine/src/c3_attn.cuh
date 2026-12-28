// c3_attn.cuh — the NoPE GQA attention of the Cascade-3 path (FNX_C3, C3-6): decode window (T tokens a call) over the
// card's one KV head, dense causal, int8 K/V with a f16 scale per 32.
//
// Layout (KV-head-per-card, C3-2): card c owns Q heads [16c, 16c+15] and KV head c (Q head h attends KV head h/16).
// The card keeps the whole KV cache of its head: per position j, K[j][128] int8 + KS[j][4] f16 scales, V[j][128] +
// VS[j][4]; a position's 272 B a layer, 6 layers = 1632 B/token a card. Quant: scale = amax/127 per 32-value block,
// int8 = rintf(x/scale) clamped to [-127, 127] (round to nearest even). Value = int8 * f32(scale).
// Attention: o[t][h] = softmax_j( (q[t][h] . K[j]) / sqrt(128) ) . V[j], j <= pos0 + t (dense causal, no rotary).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "model.hpp"

namespace fnx {

constexpr int C3_AT_HEADS = NQH / NCARD;     // 16 Q heads a card
constexpr int C3_AT_HD = HD;                 // 128
constexpr int C3_AT_VG = HD / 32;            // 4 f16 scales (32-value blocks) a K/V row
constexpr int C3_AT_QW = C3_AT_HEADS * HD;   // 2048 q values (and attn_output input columns) a card

static_assert(C3_AT_HEADS == 16 && C3_AT_HD == 128 && C3_AT_VG == 4 && C3_AT_QW == 2048, "c3 attention card layout");

__device__ __forceinline__ float c3_h2f(uint16_t u) {
    const uint32_t s = ((uint32_t) u & 0x8000u) << 16;
    uint32_t e = (u >> 10) & 0x1fu, m = u & 0x3ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else { int k = 0; while (!(m & 0x400u)) { m <<= 1; ++k; } m &= 0x3ffu; bits = s | ((uint32_t) (113 - k) << 23) | (m << 13); }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112u) << 23) | (m << 13);
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint16_t c3_f2h(float f) {
    const uint32_t x = __float_as_uint(f);
    const uint32_t sgn = (x >> 16) & 0x8000u;
    const uint32_t ex = (x >> 23) & 0xffu, mant = x & 0x7fffffu;
    if (ex == 0xffu) return (uint16_t) (sgn | 0x7c00u | (mant ? (0x200u | (mant >> 13)) : 0u));
    int32_t e = (int32_t) ex - 127 + 15;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sgn;
        const uint32_t mm = mant | 0x800000u;
        const int sh = 14 - e;
        uint32_t hs = mm >> sh;
        const uint32_t rem = mm & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hs & 1u))) ++hs;
        return (uint16_t) (sgn | hs);          // hs can reach 0x400: the smallest normal
    }
    uint32_t hs = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hs & 1u))) {
        if (++hs == 0x400u) { hs = 0u; ++e; }
    }
    if (e >= 31) return (uint16_t) (sgn | 0x7c00u);
    return (uint16_t) (sgn | ((uint32_t) e << 10) | hs);
}

// the KV write: kf/vf [T][128] f32 (this card's KV head) at positions pos0..pos0+T-1; quantize each 32-value block.
// grid (T, 2): blockIdx.y 0 = K, 1 = V; block 128 threads = the 128 dims; warp w is the 32-value block w.
__global__ void __launch_bounds__(128) k_c3_kv_write(
        const float* __restrict__ kf, const float* __restrict__ vf,
        int8_t* __restrict__ K, uint16_t* __restrict__ KS, int8_t* __restrict__ V, uint16_t* __restrict__ VS,
        int pos0, int T) {
    const int t = (int) blockIdx.x, which = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int warp = d >> 5, lane = d & 31;
    const float x = (which == 0 ? kf : vf)[(size_t) t * C3_AT_HD + d];
    float am = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float scale = am / 127.0f;
    const uint16_t hsc = c3_f2h(scale);
    const float sc = c3_h2f(hsc);                 // quantize against the stored f16 scale (so dequant round-trips)
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    float q = rintf(x * inv);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    const size_t pos = (size_t) (pos0 + t);
    if (which == 0) K[pos * C3_AT_HD + d] = (int8_t) q;
    else V[pos * C3_AT_HD + d] = (int8_t) q;
    if (lane == 0) {
        if (which == 0) KS[pos * C3_AT_VG + warp] = hsc;
        else VS[pos * C3_AT_VG + warp] = hsc;
    }
    (void) T;
}

// the decode attention: grid (T, C3_AT_HEADS); block 256 = 8 warps; warp w takes keys j = w, w+8, ... (stride 8) of
// 0..pos0+t (causal). Each lane holds 4 of the 128 dims (d0 = 4*lane) for the score dot (32-lane shuffle) and the
// value accumulate; the 8 warps' (m, l, acc[128]) partials merge in shared. out [T][2048] f32.
__global__ void __launch_bounds__(256) k_c3_attn_decode(
        const float* __restrict__ q, const int8_t* __restrict__ K, const uint16_t* __restrict__ KS,
        const int8_t* __restrict__ V, const uint16_t* __restrict__ VS, float* __restrict__ out, int pos0, int T) {
    __shared__ float sacc[8][C3_AT_HD];   // 4 KB
    __shared__ float sm[8], sl[8];
    const int t = (int) blockIdx.x, h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nkv = pos0 + t + 1;                    // keys 0..pos0+t inclusive
    const int d0 = 4 * lane;                         // this lane's 4 dims
    const int vg = lane >> 3;                        // the 32-value block of those 4 dims (4*lane/32)
    const float* qh = q + ((size_t) t * C3_AT_HEADS + h) * C3_AT_HD;
    float qv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) qv[k] = qh[d0 + k];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;
    for (int j = warp; j < nkv; j += 8) {
        const int8_t* kj = K + (size_t) j * C3_AT_HD;
        const uint16_t* ksj = KS + (size_t) j * C3_AT_VG;
        const float ks = c3_h2f(ksj[vg]);
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) dot += qv[k] * ((float) kj[d0 + k] * ks);
#pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float score = dot * (1.0f / sqrtf((float) C3_AT_HD));
        const int8_t* vj = V + (size_t) j * C3_AT_HD;
        const uint16_t* vsj = VS + (size_t) j * C3_AT_VG;
        const float vs = c3_h2f(vsj[vg]);
        if (score > m) {
            const float corr = expf(m - score);      // 0 when m = -inf
            m = score;
            l = l * corr + 1.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] = acc[k] * corr + (float) vj[d0 + k] * vs;
        } else {
            const float p = expf(score - m);
            l += p;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[k] += p * ((float) vj[d0 + k] * vs);
        }
    }
    // each warp writes its partial: acc[128] distributed 4 dims a lane; m, l a warp
    sacc[warp][d0 + 0] = acc[0]; sacc[warp][d0 + 1] = acc[1]; sacc[warp][d0 + 2] = acc[2]; sacc[warp][d0 + 3] = acc[3];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (tid < C3_AT_HD) {
        float mx = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, sm[w]);
        float a = 0.0f, ll = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float e = expf(sm[w] - mx);          // 0 for an empty warp (-inf)
            a += sacc[w][tid] * e;
            ll += sl[w] * e;
        }
        out[((size_t) t * C3_AT_HEADS + h) * C3_AT_HD + tid] = a / ll;
    }
}

// write the T new K/V rows, then attend: T tokens (positions pos0..pos0+T-1) over the card's one KV head
inline void c3_attn(const float* q, const float* kf, const float* vf, int8_t* K, uint16_t* KS, int8_t* V,
                    uint16_t* VS, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_kv_write<<<dim3((unsigned) T, 2), 128, 0, s>>>(kf, vf, K, KS, V, VS, pos0, T);
    k_c3_attn_decode<<<dim3((unsigned) T, C3_AT_HEADS), 256, 0, s>>>(q, K, KS, V, VS, out, pos0, T);
}

}  // namespace fnx
