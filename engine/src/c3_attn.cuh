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

// ---- C3-6 follow-up (t_eae20767): the depth-capable decode attention (v2) ------------------------------------------
// Split-K over the key list + 4 keys in flight per warp + 32-bit word loads of the int8 K/V (one lane = 4 dims,
// unchanged). grid (T, C3_AT_HEADS, split), block 256 (8 warps); each block covers a contiguous slice of the keys,
// keeps its online-softmax partial (m, l, acc[128]) in work[split][T][C3_AT_HEADS][C3_AT_PLEN]; the merge kernel
// reduces the splits in s order (deterministic).
constexpr int C3_AT_SPLIT = 8;     // max split-K blocks per (token, head)
constexpr int C3_AT_PLEN = 130;    // floats per partial: m, l, acc[128]... (2 + 128)

__device__ __forceinline__ float c3_s8(uint32_t w, int k) {
    return (float) (int) (int8_t) ((w >> (8 * k)) & 0xffu);
}

__global__ void __launch_bounds__(256) k_c3_attn_decode2(
        const float* __restrict__ q, const int8_t* __restrict__ K, const uint16_t* __restrict__ KS,
        const int8_t* __restrict__ V, const uint16_t* __restrict__ VS, float* __restrict__ work,
        int pos0, int T, int split) {
    __shared__ float sacc[8][C3_AT_HD];
    __shared__ float sm[8], sl[8];
    const int t = (int) blockIdx.x, h = (int) blockIdx.y, sp = (int) blockIdx.z;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nkv = pos0 + t + 1;
    const int kc = (nkv + split - 1) / split;
    const int j0 = sp * kc;
    const int j1 = j0 + kc < nkv ? j0 + kc : nkv;
    const int d0 = 4 * lane, vg = lane >> 3;
    const float* qh = q + ((size_t) t * C3_AT_HEADS + h) * C3_AT_HD;
    float qv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) qv[k] = qh[d0 + k];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;
    for (int jb = j0 + warp; jb < j1; jb += 32) {
        int key[4];
        bool ok[4];
        uint32_t wk[4], wv[4];
        float ksc[4], vsc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            key[k] = jb + 8 * k;
            ok[k] = key[k] < j1;
            if (ok[k]) {
                wk[k] = *(const uint32_t*) (K + (size_t) key[k] * C3_AT_HD + d0);
                ksc[k] = c3_h2f(KS[(size_t) key[k] * C3_AT_VG + vg]);
                wv[k] = *(const uint32_t*) (V + (size_t) key[k] * C3_AT_HD + d0);
                vsc[k] = c3_h2f(VS[(size_t) key[k] * C3_AT_VG + vg]);
            } else {
                wk[k] = 0; wv[k] = 0; ksc[k] = 0.0f; vsc[k] = 0.0f;
            }
        }
        float sc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            sc[k] = (qv[0] * c3_s8(wk[k], 0) + qv[1] * c3_s8(wk[k], 1) + qv[2] * c3_s8(wk[k], 2) + qv[3] * c3_s8(wk[k], 3)) * ksc[k];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
            for (int k = 0; k < 4; ++k) sc[k] += __shfl_xor_sync(0xffffffffu, sc[k], o);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) sc[k] = ok[k] ? sc[k] * (1.0f / sqrtf((float) C3_AT_HD)) : -INFINITY;
        float mx = m;
#pragma unroll
        for (int k = 0; k < 4; ++k) mx = fmaxf(mx, sc[k]);
        if (mx > m) {
            const float corr = expf(m - mx);
            l *= corr;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] *= corr;
            m = mx;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (ok[k]) {
                const float p = expf(sc[k] - m);
                l += p;
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] += p * c3_s8(wv[k], j) * vsc[k];
            }
        }
    }
    sacc[warp][d0 + 0] = acc[0];
    sacc[warp][d0 + 1] = acc[1];
    sacc[warp][d0 + 2] = acc[2];
    sacc[warp][d0 + 3] = acc[3];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    if (tid < C3_AT_HD) {
        float mx = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, sm[w]);
        float a = 0.0f, ll = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float e = expf(sm[w] - mx);
            a += sacc[w][tid] * e;
            ll += sl[w] * e;
        }
        float* wp = work + (((size_t) sp * T + t) * C3_AT_HEADS + h) * C3_AT_PLEN;
        if (tid == 0) { wp[0] = mx; wp[1] = ll; }
        wp[2 + tid] = a;
    }
}

// merge the split partials in split order (deterministic): grid (T, C3_AT_HEADS), block 128
__global__ void __launch_bounds__(128) k_c3_attn_merge(const float* __restrict__ work, float* __restrict__ out,
                                                       int T, int split) {
    const int t = (int) blockIdx.x, h = (int) blockIdx.y, d = (int) threadIdx.x;
    float mx = -INFINITY;
    for (int s = 0; s < split; ++s) {
        const float* wp = work + (((size_t) s * T + t) * C3_AT_HEADS + h) * C3_AT_PLEN;
        mx = fmaxf(mx, wp[0]);
    }
    float a = 0.0f, ll = 0.0f;
    for (int s = 0; s < split; ++s) {
        const float* wp = work + (((size_t) s * T + t) * C3_AT_HEADS + h) * C3_AT_PLEN;
        const float e = expf(wp[0] - mx);
        a += wp[2 + d] * e;
        ll += wp[1] * e;
    }
    out[((size_t) t * C3_AT_HEADS + h) * C3_AT_HD + d] = a / ll;
}

// v2 call: kv write, then split-K decode + merge. work: [C3_AT_SPLIT][T][C3_AT_HEADS][C3_AT_PLEN] f32
// (4.3 MB for T=64). split fills ~128 blocks when T is small and keeps >= 256 keys a block.
inline void c3_attn2(const float* q, const float* kf, const float* vf, int8_t* K, uint16_t* KS, int8_t* V,
                     uint16_t* VS, float* work, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_kv_write<<<dim3((unsigned) T, 2), 128, 0, s>>>(kf, vf, K, KS, V, VS, pos0, T);
    const int nkv = pos0 + T;
    int split = 128 / (T * C3_AT_HEADS);
    if (split < 1) split = 1;
    if (split > C3_AT_SPLIT) split = C3_AT_SPLIT;
    const int cap = nkv / 256;
    if (split > cap) split = cap < 1 ? 1 : cap;
    k_c3_attn_decode2<<<dim3((unsigned) T, C3_AT_HEADS, (unsigned) split), 256, 0, s>>>(q, K, KS, V, VS, work, pos0, T, split);
    k_c3_attn_merge<<<dim3((unsigned) T, C3_AT_HEADS), 128, 0, s>>>(work, out, T, split);
}

// verify-batch call (t_04818eee): kv write for T rows, then the T=1 decode attention (split-K decode + merge) once
// per row at its own position — per-row arithmetic identical to the single-token decode step (byte-identical tokens)
inline void c3_attn2_rows(const float* q, const float* kf, const float* vf, int8_t* K, uint16_t* KS, int8_t* V,
                          uint16_t* VS, float* work, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_kv_write<<<dim3((unsigned) T, 2), 128, 0, s>>>(kf, vf, K, KS, V, VS, pos0, T);
    for (int r = 0; r < T; ++r) {
        const int nkv = pos0 + r + 1;
        int split = 128 / C3_AT_HEADS;
        if (split < 1) split = 1;
        if (split > C3_AT_SPLIT) split = C3_AT_SPLIT;
        const int cap = nkv / 256;
        if (split > cap) split = cap < 1 ? 1 : cap;
        k_c3_attn_decode2<<<dim3(1, C3_AT_HEADS, (unsigned) split), 256, 0, s>>>(
            q + (size_t) r * C3_AT_QW, K, KS, V, VS, work, pos0 + r, 1, split);
        k_c3_attn_merge<<<dim3(1, C3_AT_HEADS), 128, 0, s>>>(work, out + (size_t) r * C3_AT_QW, 1, split);
    }
}

// ---- t_9d5f19bd: query-tiled prompt attention (v3) --------------------------------------------------------------
// Flash-style tile for prompt chunks: a block owns ONE head and a tile of TQ query rows (tokens); the K rows of a
// 32-key tile are staged in shared as [32][132] f32 (dequantized once, padded row stride 132 floats = 528 B =
// 16 B aligned, 4-float lane stride so each 8-lane LDS.128 phase hits distinct banks) and reused by all TQ query
// rows; lane = key for the dot (each lane holds its key's 128-dim row, four float4 reads a dim-group, 4
// accumulators), the 32-lane half-wave = one query row. Online softmax per query row (fixed tile order ->
// deterministic), dense causal: keys >= pos0 + t are -inf. V uses the same buffer/layout; lane owns dims
// 4*lane..4*lane+3. out [T][16][128]. Two instantiations: TQ=16 / 512 threads (T >= 48: 64 blocks at T=64) and
// TQ=8 / 256 threads (smaller T, more blocks).
constexpr int C3_ATP_TK = 32;
constexpr int C3_ATP_LD = 132;                                 // staged K/V row stride (floats; 4-aligned, bank-friendly)

template <int E>
__device__ __forceinline__ void c3_atp_stage(const int8_t* __restrict__ src, const uint16_t* __restrict__ sc,
                                             float* __restrict__ ts, int k0, int nkv_max, int tid) {
    const int key = (tid * E) / C3_AT_HD;                      // 0..31: this thread's key of the tile
    const int d0 = (tid * E) % C3_AT_HD;                       // E dims a thread
    const int j = k0 + key;
    constexpr int WORDS = E / 4;                               // 4 (256 threads), 2 (512), 1 (1024)
    uint32_t wv[WORDS];
    float fs = 0.0f;
    const bool ok = j < nkv_max;
    if (ok) {
        if (WORDS == 4) {
            const uint4 u = *(const uint4*) (src + (size_t) j * C3_AT_HD + d0);
            wv[0] = u.x; wv[1] = u.y; wv[2] = u.z; wv[3] = u.w;
        } else if (WORDS == 2) {
            const uint2 u = *(const uint2*) (src + (size_t) j * C3_AT_HD + d0);
            wv[0] = u.x; wv[1] = u.y;
        } else {
            wv[0] = *(const uint32_t*) (src + (size_t) j * C3_AT_HD + d0);
        }
        fs = c3_h2f(sc[(size_t) j * C3_AT_VG + d0 / 32]);
    }
#pragma unroll
    for (int b = 0; b < WORDS; ++b) {
        const float4 f = ok ? make_float4(c3_s8(wv[b], 0) * fs, c3_s8(wv[b], 1) * fs,
                                          c3_s8(wv[b], 2) * fs, c3_s8(wv[b], 3) * fs)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *(float4*) (ts + key * C3_ATP_LD + d0 + 4 * b) = f;
    }
}

template <int TQ, int NTH>
__global__ void __launch_bounds__(NTH) k_c3_attn_prompt(
        const float* __restrict__ q, const int8_t* __restrict__ K, const uint16_t* __restrict__ KS,
        const int8_t* __restrict__ V, const uint16_t* __restrict__ VS, float* __restrict__ out, int pos0, int T) {
    constexpr int E = (C3_ATP_TK * C3_AT_HD) / NTH;
    extern __shared__ float sm[];
    float* qs = sm;                                          // [TQ][128]
    float* ts = sm + TQ * C3_AT_HD;                          // [32][132]: staged K, then V
    const int tid = (int) threadIdx.x, hw = tid >> 5, lane = tid & 31;
    const int h = (int) blockIdx.y;
    const int t0 = (int) blockIdx.x * TQ;
    const int t = t0 + hw;
    const int nkv = t < T ? pos0 + t + 1 : 0;
    const int tmax = t0 + TQ < T ? t0 + TQ : T;
    const int nkv_max = pos0 + tmax;
    {   // stage the q tile (4 floats a thread)
        const int idx = tid * 4, r = idx / C3_AT_HD, d = idx % C3_AT_HD;
        if (r < tmax - t0)
            *(float4*) (qs + r * C3_AT_HD + d) =
                *(const float4*) (q + (((size_t) (t0 + r)) * C3_AT_HEADS + h) * C3_AT_HD + d);
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;
    for (int k0 = 0; k0 < nkv_max; k0 += C3_ATP_TK) {
        c3_atp_stage<E>(K, KS, ts, k0, nkv_max, tid);
        __syncthreads();
        const float* qr = qs + hw * C3_AT_HD;
        const float* kr = ts + lane * C3_ATP_LD;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 8
        for (int d = 0; d < C3_AT_HD; d += 4) {
            const float4 kv = *(const float4*) (kr + d);
            const float4 qv = *(const float4*) (qr + d);
            s0 += qv.x * kv.x;
            s1 += qv.y * kv.y;
            s2 += qv.z * kv.z;
            s3 += qv.w * kv.w;
        }
        float s = (s0 + s1) + (s2 + s3);
        s = (k0 + lane < nkv) ? s * (1.0f / sqrtf((float) C3_AT_HD)) : -INFINITY;
        float mx = s;
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float m_new = fmaxf(m, mx);
        float p = 0.0f, corr = 0.0f;
        if (m_new > -INFINITY) {
            corr = (m > -INFINITY) ? expf(m - m_new) : 0.0f;
            p = (s > -INFINITY) ? expf(s - m_new) : 0.0f;
        }
        float psum = p;
#pragma unroll
        for (int o = 16; o; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
        l = l * corr + psum;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] *= corr;
        m = m_new;
        __syncthreads();
        c3_atp_stage<E>(V, VS, ts, k0, nkv_max, tid);
        __syncthreads();
        float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float* vr = ts + 4 * lane;
#pragma unroll 4
        for (int k = 0; k < C3_ATP_TK; ++k) {
            const float pk = __shfl(p, k, 32);
            const float4 vv = *(const float4*) (vr + k * C3_ATP_LD);
            pv[0] += pk * vv.x;
            pv[1] += pk * vv.y;
            pv[2] += pk * vv.z;
            pv[3] += pk * vv.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += pv[j];
        __syncthreads();
    }
    if (t < T) {
        float4 o4 = make_float4(acc[0] / l, acc[1] / l, acc[2] / l, acc[3] / l);
        *(float4*) (out + (((size_t) t) * C3_AT_HEADS + h) * C3_AT_HD + 4 * lane) = o4;
    }
}

// ---- t_5ba5cab2 r3c: 2 query rows a warp (TQ=16, 256 threads = 8 warps; hw = row A 0..7, hw+8 = row B). The
// key tile's float4 reads in the dot and the V-tile reads in the value pass are shared by the two rows; per-row
// arithmetic keeps the exact v3 order (same tile sequence, same dot/softmax/shuffle expressions) -> bitwise equal.
template <int TQ, int NTH>
__global__ void __launch_bounds__(NTH) k_c3_attn_prompt2(
        const float* __restrict__ q, const int8_t* __restrict__ K, const uint16_t* __restrict__ KS,
        const int8_t* __restrict__ V, const uint16_t* __restrict__ VS, float* __restrict__ out, int pos0, int T) {
    constexpr int E = (C3_ATP_TK * C3_AT_HD) / NTH;
    extern __shared__ float sm[];
    float* qs = sm;                                          // [TQ][128]
    float* ts = sm + TQ * C3_AT_HD;                          // [32][132]
    const int tid = (int) threadIdx.x, hw = tid >> 5, lane = tid & 31;
    const int h = (int) blockIdx.y;
    const int t0 = (int) blockIdx.x * TQ;
    const int rA = hw, rB = hw + (TQ / 2);
    const int tA = t0 + rA, tB = t0 + rB;
    const int nkvA = tA < T ? pos0 + tA + 1 : 0;
    const int nkvB = tB < T ? pos0 + tB + 1 : 0;
    const int tmax = t0 + TQ < T ? t0 + TQ : T;
    const int nkv_max = pos0 + tmax;
    {   // stage the q tile: 2 float4 a thread (NTH=256, TQ=16)
        for (int i = 0; i < (TQ * C3_AT_HD) / (NTH * 4); ++i) {
            const int idx = (tid + i * NTH) * 4, r = idx / C3_AT_HD, d = idx % C3_AT_HD;
            if (r < tmax - t0)
                *(float4*) (qs + r * C3_AT_HD + d) =
                    *(const float4*) (q + (((size_t) (t0 + r)) * C3_AT_HEADS + h) * C3_AT_HD + d);
        }
    }
    __syncthreads();
    float accA[4] = {0.0f, 0.0f, 0.0f, 0.0f}, accB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mA = -INFINITY, lA = 0.0f, mB = -INFINITY, lB = 0.0f;
    for (int k0 = 0; k0 < nkv_max; k0 += C3_ATP_TK) {
        c3_atp_stage<E>(K, KS, ts, k0, nkv_max, tid);
        __syncthreads();
        const float* qrA = qs + rA * C3_AT_HD;
        const float* qrB = qs + rB * C3_AT_HD;
        const float* kr = ts + lane * C3_ATP_LD;
        float sA0 = 0.0f, sA1 = 0.0f, sA2 = 0.0f, sA3 = 0.0f;
        float sB0 = 0.0f, sB1 = 0.0f, sB2 = 0.0f, sB3 = 0.0f;
#pragma unroll 8
        for (int d = 0; d < C3_AT_HD; d += 4) {
            const float4 kv = *(const float4*) (kr + d);
            const float4 qvA = *(const float4*) (qrA + d);
            const float4 qvB = *(const float4*) (qrB + d);
            sA0 += qvA.x * kv.x; sA1 += qvA.y * kv.y; sA2 += qvA.z * kv.z; sA3 += qvA.w * kv.w;
            sB0 += qvB.x * kv.x; sB1 += qvB.y * kv.y; sB2 += qvB.z * kv.z; sB3 += qvB.w * kv.w;
        }
        float sA = (sA0 + sA1) + (sA2 + sA3);
        float sB = (sB0 + sB1) + (sB2 + sB3);
        sA = (k0 + lane < nkvA) ? sA * (1.0f / sqrtf((float) C3_AT_HD)) : -INFINITY;
        sB = (k0 + lane < nkvB) ? sB * (1.0f / sqrtf((float) C3_AT_HD)) : -INFINITY;
        float mxA = sA, mxB = sB;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, o));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, o));
        }
        const float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
        float pA = 0.0f, corrA = 0.0f, pB = 0.0f, corrB = 0.0f;
        if (mnA > -INFINITY) {
            corrA = (mA > -INFINITY) ? expf(mA - mnA) : 0.0f;
            pA = (sA > -INFINITY) ? expf(sA - mnA) : 0.0f;
        }
        if (mnB > -INFINITY) {
            corrB = (mB > -INFINITY) ? expf(mB - mnB) : 0.0f;
            pB = (sB > -INFINITY) ? expf(sB - mnB) : 0.0f;
        }
        float psumA = pA, psumB = pB;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            psumA += __shfl_xor_sync(0xffffffffu, psumA, o);
            psumB += __shfl_xor_sync(0xffffffffu, psumB, o);
        }
        lA = lA * corrA + psumA;
        lB = lB * corrB + psumB;
#pragma unroll
        for (int j = 0; j < 4; ++j) { accA[j] *= corrA; accB[j] *= corrB; }
        mA = mnA; mB = mnB;
        __syncthreads();
        c3_atp_stage<E>(V, VS, ts, k0, nkv_max, tid);
        __syncthreads();
        float pvA[4] = {0.0f, 0.0f, 0.0f, 0.0f}, pvB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float* vr = ts + 4 * lane;
#pragma unroll 4
        for (int k = 0; k < C3_ATP_TK; ++k) {
            const float pkA = __shfl(pA, k, 32);
            const float pkB = __shfl(pB, k, 32);
            const float4 vv = *(const float4*) (vr + k * C3_ATP_LD);
            pvA[0] += pkA * vv.x; pvA[1] += pkA * vv.y; pvA[2] += pkA * vv.z; pvA[3] += pkA * vv.w;
            pvB[0] += pkB * vv.x; pvB[1] += pkB * vv.y; pvB[2] += pkB * vv.z; pvB[3] += pkB * vv.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { accA[j] += pvA[j]; accB[j] += pvB[j]; }
        __syncthreads();
    }
    if (tA < T) {
        *(float4*) (out + (((size_t) tA) * C3_AT_HEADS + h) * C3_AT_HD + 4 * lane) =
            make_float4(accA[0] / lA, accA[1] / lA, accA[2] / lA, accA[3] / lA);
    }
    if (tB < T) {
        *(float4*) (out + (((size_t) tB) * C3_AT_HEADS + h) * C3_AT_HD + 4 * lane) =
            make_float4(accB[0] / lB, accB[1] / lB, accB[2] / lB, accB[3] / lB);
    }
}

inline void c3_attn3_prompt(const float* q, const int8_t* K, const uint16_t* KS, const int8_t* V,
                            const uint16_t* VS, float* out, int pos0, int T, void* st);

// v4 prompt launcher (T >= 48: TQ=16 / 256 threads, 2 rows a warp); smaller T stays on the TQ=8 v3 kernel
inline void c3_attn3_prompt2(const float* q, const int8_t* K, const uint16_t* KS, const int8_t* V,
                             const uint16_t* VS, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    constexpr int TQ = 16, NTH = 256;
    constexpr int SHM = (TQ * C3_AT_HD + C3_ATP_TK * C3_ATP_LD) * 4;
    k_c3_attn_prompt2<TQ, NTH><<<dim3((unsigned) ((T + TQ - 1) / TQ), C3_AT_HEADS), NTH, SHM, s>>>(q, K, KS, V, VS, out, pos0, T);
}

inline void c3_attn4(const float* q, const float* kf, const float* vf, int8_t* K, uint16_t* KS, int8_t* V,
                     uint16_t* VS, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_kv_write<<<dim3((unsigned) T, 2), 128, 0, s>>>(kf, vf, K, KS, V, VS, pos0, T);
    if (T >= 48) c3_attn3_prompt2(q, K, KS, V, VS, out, pos0, T, st);
    else c3_attn3_prompt(q, K, KS, V, VS, out, pos0, T, st);
}

// launch only the prompt kernel, choosing the instantiation by T (T >= 48: TQ=16 / 512 threads)
inline void c3_attn3_prompt(const float* q, const int8_t* K, const uint16_t* KS, const int8_t* V,
                            const uint16_t* VS, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (T >= 48) {
        constexpr int TQ = 16, NTH = 512;
        constexpr int SHM = (TQ * C3_AT_HD + C3_ATP_TK * C3_ATP_LD) * 4;
        k_c3_attn_prompt<TQ, NTH><<<dim3((unsigned) ((T + TQ - 1) / TQ), C3_AT_HEADS), NTH, SHM, s>>>(q, K, KS, V, VS, out, pos0, T);
    } else {
        constexpr int TQ = 8, NTH = 256;
        constexpr int SHM = (TQ * C3_AT_HD + C3_ATP_TK * C3_ATP_LD) * 4;
        k_c3_attn_prompt<TQ, NTH><<<dim3((unsigned) ((T + TQ - 1) / TQ), C3_AT_HEADS), NTH, SHM, s>>>(q, K, KS, V, VS, out, pos0, T);
    }
}

// v3 call: kv write, then the query-tiled prompt kernel.
inline void c3_attn3(const float* q, const float* kf, const float* vf, int8_t* K, uint16_t* KS, int8_t* V,
                     uint16_t* VS, float* out, int pos0, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_kv_write<<<dim3((unsigned) T, 2), 128, 0, s>>>(kf, vf, K, KS, V, VS, pos0, T);
    c3_attn3_prompt(q, K, KS, V, VS, out, pos0, T, st);
}

}  // namespace fnx
