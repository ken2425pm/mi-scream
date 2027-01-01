// c3_dflash2.cuh — the Cascade-3 DFlash2 drafter kernels, loader pieces and block pass (t_04818eee).
// Ported from engine/src/dflash2.{hpp,cu} (the Qwen4-35B-A3B drafter) with the Cascade-3 dims
// (docs/DFLASH2_C3_PORT_PLAN.md): N 2688, 32 Q heads / 2 KV heads of 128 (D2Q 4096 != N), FF 7168,
// NG 168 (D2DYN 672), 5 layers, window 2048, block 8, selector rank 256 top_k 16.
// Fixes vs the Qwen4 code: k_d2_rms tiles (N+255)/256 (N is not a multiple of 256), k_d2_attn maps
// blockIdx.y -> KV head * D2QG + quarter (DQPK/4 = 4 blocks per KV head), the hyper-connection tap
// kernel is dropped (the Cascade taps are the layer's residual input rows, copied by the engine).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "model.hpp"

namespace fnx {
namespace c3d {

constexpr int D2L = 5, D2HD = 128, D2H = 32, D2KVH = 2, D2QPK = D2H / D2KVH, D2Q = D2H * D2HD, D2KVD = D2KVH * D2HD,
              D2FF = 7168;
constexpr int D2TAPS = 5, D2G = 16, D2NG = N / D2G, D2DYN = 4 * D2NG, D2K = 16, D2RANK = 256, D2BLK = 8;
constexpr int D2WIN = 2048, D2RING = 2560, D2KC = 32;
constexpr int D2NP = (D2WIN + D2BLK + D2KC - 1) / D2KC;
constexpr int D2TS = 32;
constexpr int D2QKV = D2Q + 2 * D2KVD;
constexpr int D2QG = D2QPK / 4;
static_assert(N == 2688 && D2Q == 4096 && D2QPK == 16 && D2KVD == 256 && D2FF == 7168 && D2NG == 168 && D2DYN == 672 &&
              D2QKV == 4608 && D2QG == 4 && D2NP == 65, "c3_dflash2: the Cascade-3 drafter dims");

struct D2Mat {
    Q8S s;
    int rows = 0, cols = 0;
};
struct D2Conf {
    float eps = 1e-5f, rope_base = 1e7f;
};
// one card's copy of the drafter: the weights (split Q8_0 layout), rings and block buffers
struct D2Card {
    int dev = 0;
    D2Mat fck[D2TAPS];
    D2Mat kv_all;
    D2Mat qkv[D2L];
    D2Mat wo[D2L], gu[D2L], down[D2L], aproj[D2L], mproj[D2L], selh;
    D2Mat head;   // the target's output head rows (draft vocabulary part of this card) when given
    float *tv1 = nullptr, *tv = nullptr;   // head top-16 outputs (gout, logits are in the block buffers above)
    int *ti1 = nullptr, *ti = nullptr;
    float *hnorm = nullptr, *onorm = nullptr, *anorm[D2L] = {}, *fnorm[D2L] = {}, *qn[D2L] = {}, *kn_all = nullptr,
          *abase[D2L] = {}, *mbase[D2L] = {};
    uint16_t *kc = nullptr, *vc = nullptr;
    float *cx = nullptr, *xin = nullptr, *kvb = nullptr;
    float *emb = nullptr, *x = nullptr, *xn = nullptr, *c = nullptr, *dyn = nullptr, *qkvb = nullptr, *ao = nullptr, *o = nullptr,
          *gub = nullptr, *h = nullptr, *part = nullptr, *hid = nullptr, *gout = nullptr, *logits = nullptr;
    int *ctl = nullptr, *pos1 = nullptr;
    float* gpart = nullptr;
    std::vector<void*> allocs;
};

namespace det {
inline cudaStream_t S(void* st) { return (cudaStream_t) st; }
inline unsigned grid(size_t n, int per = 256) { return (unsigned) ((n + per - 1) / per); }
}  // namespace det
using det::S;
using det::grid;

static inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("c3d: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float d2_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float d2_wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__global__ void k_d2_acc(float* __restrict__ y, const float* __restrict__ x, size_t n, int add) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = add ? y[i] + x[i] : x[i];
}

// y[t] = x[t] / sqrt(mean(x[t]^2) + eps) * w (N values a row, a block a row); tiled for N not a multiple of 256
__global__ void __launch_bounds__(256) k_d2_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t) t * N;
    constexpr int NC = (N + 255) / 256;
    float v[NC], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int i = tid + 256 * k;
        v[k] = i < N ? xr[i] : 0.0f;
        ss += v[k] * v[k];
    }
    ss = d2_wsum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float kk = 1.0f / sqrtf(tot / (float) N + eps);
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int i = tid + 256 * k;
        if (i < N) y[(size_t) t * N + i] = v[k] * kk * w[i];
    }
}

// the block's input rows: the anchor's embedding row, then the mask token's
__global__ void k_d2_block_in(const float* __restrict__ emb, float* __restrict__ x, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R * N) x[i] = emb[(i < N ? 0 : N) + i % N];
}

// the two-tap grouped dynamic convolution of R rows: out[t][e] = (b[0][e] + d[t][side][0][e / 16]) y[t][e] + (t >= 1: (b[1][e] +
// d[t][side][1][e / 16]) y[t - 1][e]); d = the rows' projections [R][2 sides][2 taps][N / 16], b = the base kernels [2 sides][2 taps][N]
// (llama.cpp build_dflash2_conv). acc: out += it (the residual stream) instead of out = it
__global__ void k_d2_conv(const float* __restrict__ y, const float* __restrict__ d, const float* __restrict__ b, int side, float* __restrict__ out,
                          int acc) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;
    const float* dt = d + (size_t) t * D2DYN + side * 2 * D2NG;
    const float* bs = b + (size_t) side * 2 * N;
    float o = (bs[e] + dt[e / D2G]) * y[(size_t) t * N + e];
    if (t > 0) o += (bs[N + e] + dt[D2NG + e / D2G]) * y[(size_t) (t - 1) * N + e];
    out[(size_t) t * N + e] = acc ? out[(size_t) t * N + e] + o : o;
}

// per head (D2HD values) of row t at x + t * ldx: rms * w, then NeoX RoPE at *pos0 + t (pairs i, i + 64), in place
__global__ void __launch_bounds__(D2HD) k_d2_headrope(float* x, int ldx, const float* __restrict__ w, float eps, const int* __restrict__ pos0,
                                                      float base) {
    __shared__ float red[4];
    __shared__ float hv[D2HD];
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    float* xr = x + (size_t) t * ldx + h * D2HD;
    float a = xr[i];
    const float ss = d2_wsum(a * a);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    a = a * (1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / (float) D2HD + eps)) * w[i];
    hv[i] = a;
    __syncthreads();
    const float p = (float) (pos0[0] + t);
    const int j = i & 63;
    const float th = p * powf(base, -2.0f * (float) j / (float) D2HD);
    float c, s;
    sincosf(th, &s, &c);
    xr[i] = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
}
// k | v rows of nl layers ([T] rows at kv + t * ldkv, layer il's k at il * 2 * D2KVD, its v D2KVD after) into the rings at
// (*pos0 + t) % D2RING: K = rope(rms_head(k) * k_norm), V as it is. A block per (layer, KV head, row)
__global__ void __launch_bounds__(D2HD) k_d2_kvstore(const float* __restrict__ kv, int ldkv, const float* __restrict__ kn, float eps,
                                                     const int* __restrict__ pos0, float base, __half* __restrict__ kc, __half* __restrict__ vc) {
    __shared__ float red[4];
    __shared__ float hv[D2HD];
    const int il = blockIdx.x / D2KVH, h = blockIdx.x % D2KVH, t = blockIdx.y, i = threadIdx.x;
    const float* kr = kv + (size_t) t * ldkv + il * 2 * D2KVD + h * D2HD;
    float a = kr[i];
    const float ss = d2_wsum(a * a);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    a = a * (1.0f / sqrtf((red[0] + red[1] + red[2] + red[3]) / (float) D2HD + eps)) * kn[il * D2HD + i];
    hv[i] = a;
    __syncthreads();
    const int pos = pos0[0] + t;
    const int j = i & 63;
    const float th = (float) pos * powf(base, -2.0f * (float) j / (float) D2HD);
    float c, s;
    sincosf(th, &s, &c);
    const float o = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
    const size_t at = ((size_t) il * D2RING + pos % D2RING) * D2KVD + h * D2HD + i;
    kc[at] = __float2half(o);
    vc[at] = __float2half(kr[D2KVD + i]);
}

// the block's attention, a part of D2KC keys of one KV head for R rows x 4 query heads (blockIdx.y = KV head * D2QG + quarter):
// keys j in [j0, j0 + D2KC) of the ring; row t sees max(P - (D2WIN - 1) + t, vlo) <= j <= P + t (causal; P = ctl[0], vlo = ctl[1]: the
// oldest position the ring holds). q: row t's head h at q + t * ldq + h * D2HD. Out (m, l, acc[D2HD]) per (t, head, part)
__global__ void __launch_bounds__(256) k_d2_attn(const float* __restrict__ q, int ldq, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                 const int* __restrict__ ctl, int R, float* __restrict__ part) {
    __shared__ __align__(16) float qs[D2BLK * 4][D2HD];   // 16 KB
    __shared__ __align__(16) __half ks[D2KC][D2HD + 2];
    __shared__ __align__(16) __half vs[D2KC][D2HD];
    __shared__ float ps[D2BLK * 4][D2KC];
    const int p = blockIdx.x, g = blockIdx.y / D2QG, hb = g * D2QPK + (blockIdx.y % D2QG) * 4, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int P = ctl[0], vlo = ctl[1], lo = P - (D2WIN - 1);
    const int jb = max(max(0, lo), vlo), j0 = jb + p * D2KC, hi = P + R, j1 = min(hi, j0 + D2KC), nq = R * 4;
    for (int i = tid; i < nq * D2HD; i += 256) {   // query qi = t * 4 + k: row t, head hb + k
        const int qi = i / D2HD, dd = i % D2HD;
        qs[qi][dd] = q[(size_t) (qi >> 2) * ldq + (hb + (qi & 3)) * D2HD + dd];
    }
    for (int i = tid; i < D2KC * D2HD / 2; i += 256) {
        const int jj = i / (D2HD / 2), dd = (i % (D2HD / 2)) * 2, j = j0 + jj;
        __half2 kv = __float2half2_rn(0.0f), vv = kv;
        if (j < j1) {
            const size_t r = (size_t) (j % D2RING) * D2KVD + g * D2HD + dd;
            kv = *(const __half2*) (kc + r);
            vv = *(const __half2*) (vc + r);
        }
        *(__half2*) &ks[jj][dd] = kv;
        *(__half2*) &vs[jj][dd] = vv;
    }
    __syncthreads();
    const float sc = 1.0f / sqrtf((float) D2HD);
    for (int qq = 0; qq < 4; ++qq) {
        const int qi = w * 4 + qq;
        if (qi >= nq) break;
        const int j = j0 + l, t = qi >> 2;
        float s = -INFINITY;
        if (j < j1 && j >= lo + t && j <= P + t) {
            float a = 0.0f;
#pragma unroll 8
            for (int dd = 0; dd < D2HD; dd += 2) {
                const float2 kf = __half22float2(*(const __half2*) &ks[l][dd]);
                a += qs[qi][dd] * kf.x + qs[qi][dd + 1] * kf.y;
            }
            s = a * sc;
        }
        const float m = d2_wmax(s);
        const float e = m == -INFINITY ? 0.0f : expf(s - m);
        const float sum = d2_wsum(e);
        ps[qi][l] = e;
        float* o = part + (((size_t) t * D2H + hb + (qi & 3)) * D2NP + p) * (D2HD + 2);
        if (l == 0) { o[0] = m; o[1] = sum; }
    }
    __syncthreads();
    for (int qq = 0; qq < 4; ++qq) {
        const int qi = w * 4 + qq;
        if (qi >= nq) break;
        const int t = qi >> 2;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int jj = 0; jj < D2KC; ++jj) {
            const float pj = ps[qi][jj];
            const uint2 vw = *(const uint2*) &vs[jj][l * 4];
            const float2 v01 = __half22float2(*(const __half2*) &vw.x), v23 = __half22float2(*(const __half2*) &vw.y);
            a0 += pj * v01.x; a1 += pj * v01.y; a2 += pj * v23.x; a3 += pj * v23.y;
        }
        float* o = part + (((size_t) t * D2H + hb + (qi & 3)) * D2NP + p) * (D2HD + 2) + 2 + l * 4;
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
    }
}
__global__ void __launch_bounds__(D2HD) k_d2_comb(const float* __restrict__ part, float* __restrict__ out) {   // out [R][D2H][D2HD]
    const int t = blockIdx.y, h = blockIdx.x;
    const float* p = part + ((size_t) t * D2H + h) * D2NP * (D2HD + 2);
    float M = -INFINITY;
    for (int i = 0; i < D2NP; ++i) M = fmaxf(M, p[(size_t) i * (D2HD + 2)]);
    float L = 0.0f, acc = 0.0f;
    for (int i = 0; i < D2NP; ++i) {
        const float* pi = p + (size_t) i * (D2HD + 2);
        if (pi[1] == 0.0f) continue;
        const float f = expf(pi[0] - M);
        L += pi[1] * f;
        acc += pi[2 + threadIdx.x] * f;
    }
    out[((size_t) t * D2H + h) * D2HD + threadIdx.x] = L > 0.0f ? acc / L : 0.0f;
}
// h = silu(gate) * up, gu: [R][gate | up]
__global__ void k_d2_swiglu(const float* __restrict__ gu, float* __restrict__ h, int R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * D2FF) return;
    const int t = i / D2FF, e = i % D2FF;
    const float g = gu[(size_t) t * 2 * D2FF + e];
    h[i] = g / (1.0f + expf(-g)) * gu[(size_t) t * 2 * D2FF + D2FF + e];
}

// the drafter's GEMV for T <= TT rows of float x: y[t][r] = sum_c q[r][c] d[r][c / 32] x[t][c] (the split Q8_0 layout). After Megla's
// k_d2_gemv3 (engine-inkling2): 128 threads a block, a lane takes 4 rows (r, r + 128, r + 256, r + 384 of the block's 512), x's
// 512-column piece staged in shared memory as [column][8]; the weight is scaled once and used for the TT rows. A block is 512 rows x
// the columns [ch * cch, (ch + 1) * cch); with one column chunk it writes y, else part[ch][t][rows], which k_d2_sum adds in order
constexpr int D2PC = 512;
template <int TT>
__global__ void __launch_bounds__(128) k_d2_gemv(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows, int cols,
                                                 const float* __restrict__ x, int ldx, int T, int cch, float* __restrict__ y, int ldy,
                                                 float* __restrict__ part) {
    __shared__ float4 xs[D2PC * 2];   // 16 KB
    const int ch = blockIdx.y, cb = ch * cch, ce = min(cols, cb + cch);
    int rr[4];
    bool lv[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        rr[a] = blockIdx.x * 512 + a * 128 + threadIdx.x;
        lv[a] = rr[a] < rows;
    }
    float acc[4][TT];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[a][t] = 0.0f;
    for (int p0 = cb; p0 < ce; p0 += D2PC) {
        const int nc = min(D2PC, ce - p0);
        __syncthreads();
        for (int i = threadIdx.x; i < nc * 8; i += 128) {
            const int c = i >> 3, t = i & 7;
            ((float*) xs)[i] = t < T ? x[(size_t) t * ldx + p0 + c] : 0.0f;
        }
        __syncthreads();
        for (int b = 0; b < nc / 32; ++b) {
            const int c = p0 + b * 32;
            int4 w[4][2];
            float sc[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                const int8_t* qr = q + (size_t) (lv[a] ? rr[a] : 0) * cols + c;
                w[a][0] = lv[a] ? __ldg((const int4*) qr) : make_int4(0, 0, 0, 0);
                w[a][1] = lv[a] ? __ldg((const int4*) (qr + 16)) : make_int4(0, 0, 0, 0);
                sc[a] = lv[a] ? __half2float(__ushort_as_half(d[(size_t) rr[a] * (cols / 32) + c / 32])) : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float4 xa = xs[(b * 32 + j) * 2], xb = xs[(b * 32 + j) * 2 + 1];
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const float wf = sc[a] * (float) ((const int8_t*) &w[a][j >> 4])[j & 15];
#pragma unroll
                    for (int t = 0; t < TT; ++t) acc[a][t] += wf * xv[t];
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        if (!lv[a]) continue;
        if (gridDim.y == 1) {
#pragma unroll
            for (int t = 0; t < TT; ++t)
                if (t < T) y[(size_t) t * ldy + rr[a]] = acc[a][t];
        } else {
#pragma unroll
            for (int t = 0; t < TT; ++t)
                if (t < T) part[((size_t) ch * 8 + t) * rows + rr[a]] = acc[a][t];
        }
    }
}
__global__ void k_d2_sum(const float* __restrict__ part, int nch, int rows, int T, float* __restrict__ y, int ldy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * T) return;
    const int t = i / rows, r = i % rows;
    float s = 0.0f;
    for (int ch = 0; ch < nch; ++ch) s += part[((size_t) ch * 8 + t) * rows + r];
    y[(size_t) t * ldy + r] = s;
}

// a top-D2K (values descending, ties: the smaller index first) of the entries [p * span, min(n, (p + 1) * span)) of row r (r =
// blockIdx.x, p = blockIdx.y; row r's entries at v + r * ldv); the ids are the entry's index, or ids_in[] at the same place.
// Out [rows][gridDim.y][D2K]. Two passes make a row's top D2K (D2TS parts, then the D2TS x D2K kept). After Megla's k_d2_top16
__device__ __forceinline__ bool d2_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__global__ void __launch_bounds__(128) k_d2_top16(const float* __restrict__ v, const int* __restrict__ ids_in, int ldv, int n, int span,
                                                  float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float sv[128 * D2K];
    __shared__ int si[128 * D2K];
    __shared__ float rv[4];
    __shared__ int ri[4], rp[4];
    const int tid = threadIdx.x, row = blockIdx.x, p = blockIdx.y;
    const float* x = v + (size_t) row * ldv;
    const int* xi = ids_in ? ids_in + (size_t) row * ldv : nullptr;
    const int e0 = p * span, e1 = min(n, e0 + span);
    float tv[D2K];
    int ti[D2K];
#pragma unroll
    for (int k = 0; k < D2K; ++k) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    for (int i = e0 + tid; i < e1; i += 128) {
        const float a = x[i];
        const int id = xi ? xi[i] : i;
        if (id >= 0 && d2_better(a, id, tv[D2K - 1], ti[D2K - 1])) {
            float ca = a;
            int ci = id;
#pragma unroll
            for (int k = 0; k < D2K; ++k)
                if (d2_better(ca, ci, tv[k], ti[k])) {
                    const float sa = tv[k];
                    const int sj = ti[k];
                    tv[k] = ca;
                    ti[k] = ci;
                    ca = sa;
                    ci = sj;
                }
        }
    }
#pragma unroll
    for (int k = 0; k < D2K; ++k) { sv[tid * D2K + k] = tv[k]; si[tid * D2K + k] = ti[k]; }
    __syncthreads();
    int head = 0;
    float* o = ov + ((size_t) row * gridDim.y + p) * D2K;
    int* oid = oi + ((size_t) row * gridDim.y + p) * D2K;
    for (int r = 0; r < D2K; ++r) {
        float bv = head < D2K ? sv[tid * D2K + head] : -INFINITY;
        int bi = head < D2K ? si[tid * D2K + head] : 0x7fffffff, bp = tid;
        for (int s = 16; s; s >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, s);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, s), p2 = __shfl_xor_sync(0xffffffffu, bp, s);
            if (d2_better(v2, i2, bv, bi)) { bv = v2; bi = i2; bp = p2; }
        }
        if ((tid & 31) == 0) { rv[tid >> 5] = bv; ri[tid >> 5] = bi; rp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            for (int k = 1; k < 4; ++k)
                if (d2_better(rv[k], ri[k], rv[0], ri[0])) { rv[0] = rv[k]; ri[0] = ri[k]; rp[0] = rp[k]; }
            o[r] = rv[0];
            oid[r] = ri[0] == 0x7fffffff ? -1 : ri[0];
        }
        __syncthreads();
        if (tid == rp[0]) ++head;
        __syncthreads();
    }
}

size_t gemv_part_floats(int rows, int cols, int* nch_out = nullptr, int* cch_out = nullptr) {
    const int rb = (rows + 511) / 512;
    int nch = std::max(1, std::min((224 + rb - 1) / rb, cols / 128));
    const int cch = ((cols + nch - 1) / nch + 31) / 32 * 32;
    nch = (cols + cch - 1) / cch;
    if (nch_out) *nch_out = nch;
    if (cch_out) *cch_out = cch;
    return nch > 1 ? (size_t) nch * 8 * rows : 0;
}
void gemv(const D2Mat& m, const float* x, int ldx, float* y, int ldy, int T, float* part, cudaStream_t st) {
    int nch = 1, cch = m.cols;
    gemv_part_floats(m.rows, m.cols, &nch, &cch);
    const dim3 g((unsigned) ((m.rows + 511) / 512), (unsigned) nch);
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int n = std::min(8, T - t0);
        const float* xt = x + (size_t) t0 * ldx;
        float* yt = y + (size_t) t0 * ldy;
        if (n <= 2) k_d2_gemv<2><<<g, 128, 0, st>>>(m.s.q, m.s.d, m.rows, m.cols, xt, ldx, n, cch, yt, ldy, part);
        else if (n <= 4) k_d2_gemv<4><<<g, 128, 0, st>>>(m.s.q, m.s.d, m.rows, m.cols, xt, ldx, n, cch, yt, ldy, part);
        else k_d2_gemv<8><<<g, 128, 0, st>>>(m.s.q, m.s.d, m.rows, m.cols, xt, ldx, n, cch, yt, ldy, part);
        if (nch > 1) k_d2_sum<<<grid((size_t) m.rows * n), 256, 0, st>>>(part, nch, m.rows, n, yt, ldy);
    }
}

void* dmalloc(D2Card& d, size_t bytes, bool zero = false) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        cudaGetLastError();
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        throw std::runtime_error("dflash2: cudaMalloc of " + std::to_string(bytes >> 20) + " MiB on card " + std::to_string(d.dev) + ": " +
                                 cudaGetErrorString(e) + " (" + std::to_string(fr >> 20) + " MiB free)");
    }
    if (zero) ck(cudaMemset(p, 0, bytes), "dflash2: memset");
    d.allocs.push_back(p);
    return p;
}
template <typename T> T* dnew(D2Card& d, size_t n) { return (T*) dmalloc(d, n * sizeof(T), true); }

// Q8_0 tensors (rows of 34-byte blocks: f16 scale, 32 int8) stacked into one split matrix on the card; col0, ncols: a column block
D2Mat upload(D2Card& d, const std::vector<const Tensor*>& ts, int col0 = 0, int ncols = -1) {
    D2Mat m;
    const int cols_all = (int) ts[0]->ne[0];
    m.cols = ncols < 0 ? cols_all : ncols;
    if (cols_all % 32 || m.cols % 32 || col0 % 32 || col0 + m.cols > cols_all) throw std::runtime_error("dflash2: " + ts[0]->name + ": columns not whole blocks");
    for (const Tensor* t : ts) {
        if (t->type != T_Q8_0) throw std::runtime_error("dflash2: " + t->name + " is not Q8_0 (the Q8_0 file of the drafter is the one supported)");
        if ((int) t->ne[0] != cols_all) throw std::runtime_error("dflash2: " + t->name + ": stacked matrices of different widths");
        m.rows += (int) t->nrows();
    }
    std::vector<int8_t> q((size_t) m.rows * m.cols);
    std::vector<uint16_t> sc((size_t) m.rows * (m.cols / 32));
    size_t r = 0;
    for (const Tensor* t : ts)
        for (int64_t i = 0; i < t->nrows(); ++i, ++r) {
            const uint8_t* row = t->data + (size_t) i * t->row_bytes();
            for (int b = 0; b < m.cols / 32; ++b) {
                const uint8_t* blk = row + (size_t) (col0 / 32 + b) * 34;
                std::memcpy(&sc[r * (m.cols / 32) + b], blk, 2);
                std::memcpy(&q[r * m.cols + (size_t) b * 32], blk + 2, 32);
            }
        }
    m.s.q = (int8_t*) dmalloc(d, q.size());
    m.s.d = (uint16_t*) dmalloc(d, sc.size() * 2);
    ck(cudaMemcpy(m.s.q, q.data(), q.size(), cudaMemcpyHostToDevice), "dflash2: weights");
    ck(cudaMemcpy(m.s.d, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice), "dflash2: scales");
    return m;
}
float* upload_f32(D2Card& d, const std::vector<const Tensor*>& ts, size_t each) {
    std::vector<float> v;
    for (const Tensor* t : ts) {
        if (t->type != T_F32 || t->nbytes != each * 4) throw std::runtime_error("dflash2: " + t->name + ": not " + std::to_string(each) + " f32 values");
        const float* f = (const float*) t->data;
        v.insert(v.end(), f, f + each);
    }
    float* p = (float*) dmalloc(d, v.size() * 4);
    ck(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "dflash2: norms");
    return p;
}

// ---- the kernels' host wrappers
void d2_fc(const D2Card& d, const D2Mat& fck, const float* taps, int T, bool add, void* st) {
    gemv(fck, taps, N, d.kvb, N, T, d.gpart, S(st));
    k_d2_acc<<<grid((size_t) T * N), 256, 0, S(st)>>>(d.cx, d.kvb, (size_t) T * N, add ? 1 : 0);
}
void d2_acc(float* y, const float* x, size_t n, bool add, void* st) {
    k_d2_acc<<<std::min<unsigned>(grid(n), 4096u), 256, 0, S(st)>>>(y, x, n, add ? 1 : 0);
}
void d2_ingest(const D2Conf& d2, const D2Card& d, const float* cx, int T, const int* pos0, void* st) {
    k_d2_rms<<<T, 256, 0, S(st)>>>(cx, d.hnorm, d.xin, d2.eps);
    gemv(d.kv_all, d.xin, N, d.kvb, D2L * 2 * D2KVD, T, d.gpart, S(st));
    k_d2_kvstore<<<dim3(D2L * D2KVH, T), D2HD, 0, S(st)>>>(d.kvb, D2L * 2 * D2KVD, d.kn_all, d2.eps, pos0, d2.rope_base, (__half*) d.kc,
                                                          (__half*) d.vc);
}

#include "c3_dflash2_loader.inc"

}  // namespace c3d

}  // namespace fnx
