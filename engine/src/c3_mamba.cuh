// c3_mamba.cuh — the Mamba-2 mixer of the Cascade-3 path (FNX_C3, C3-5): decode window (T tokens a call) and the
// three kernels it is made of: conv1d+SiLU, the selective SSM step with the group RMSNorm, all per-card.
//
// Per-card layout (NCARD = 2, card c: 32 of 64 heads, 4 of 8 groups, 3072 of 6144 conv channels):
//   U[T][DPROJ_CARD] (the ssm_in matvec's output, compacted row order): z [0, 2048) | x [2048, 4096) |
//       B [4096, 4608) | C [4608, 5120) | dt [5120, 5152)   (DPROJ_CARD = 5152)
//   conv channels c (0..3071) = x | B | C: x[c] = U[2048 + c] for c < 2048, B = U[4096 + (c-2048)],
//       C = U[4608 + (c-2560)]; the conv kernel works on the contiguous [2048, 5120) slice as 3072 channels.
//   Y[t][h][i] = C_g · S_h + D_h · x, gated by silu(z) and group-RMSNormed (512 = 8 heads), eps 1e-5:
//       out[t][g*512 + j] = rmsnorm_512( silu(z[t][g*512+j]) * Y[t][g*512+j] ) * ssm_norm[g*512 + j]
//   S: [CARD_HEADS][64][128] f32 (23 MiB a card over the 23 layers); conv history CS: [CONVCH][3] f32.
//
// Formulas follow llama.cpp fb64e15 src/models/mamba-base.cpp build_mamba2_layer + ggml_ssm_scan (C3-1 MANIFEST):
//   dt_sp = softplus(dt + ssm_dt.bias)   (no clamp: the HF config default mamba_dt_limit is (0, inf))
//   dA = expf(dt_sp * A_h)                 (A = ssm_a, already -exp(A_log), used directly)
//   S = dA*S + (x * dt_sp) ⊗ B_g;  y = C_g · S;  y += D_h * x
//   out = group_rmsnorm(silu(z) * y) * ssm_norm
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "model.hpp"

namespace fnx {

constexpr int C3_MB_HEADS = NVH / NCARD;              // 32 heads a card
constexpr int C3_MB_GROUPS = SSM_GROUPS / NCARD;      // 4 groups a card
constexpr int C3_MB_GRP_HEADS = NVH / SSM_GROUPS;     // 8 heads a group
constexpr int C3_MB_X = C3_MB_HEADS * HS;             // 2048 x channels a card
constexpr int C3_MB_BC = C3_MB_GROUPS * SSM_STATE;    // 512 B (or C) channels a card
constexpr int C3_MB_CONVCH = C3_MB_X + 2 * C3_MB_BC;  // 3072 conv channels a card
constexpr int C3_MB_DPROJ = C3_MB_X + C3_MB_CONVCH + C3_MB_HEADS;   // 5152 ssm_in rows a card (z|x|B|C|dt)

static_assert(C3_MB_X == 2048 && C3_MB_BC == 512 && C3_MB_CONVCH == 3072 && C3_MB_DPROJ == 5152, "c3 mamba card layout");
static_assert(HS == 64 && SSM_STATE == 128 && SSM_CONV == 4, "c3 mamba shapes");

// conv1d (kernel 4, taps w[0] oldest .. w[3] newest) + bias + SiLU over the card's 3072 channels; one thread a
// channel, the token loop inside (T rows a call). CS: [CONVCH][3] f32, oldest first; updated to the last 3 inputs.
__global__ void __launch_bounds__(256) k_c3_mamba_conv(
        const float* __restrict__ U, const float* __restrict__ cw, const float* __restrict__ cb,
        float* __restrict__ CS, float* __restrict__ XBC, int T, float* __restrict__ CSn) {
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (c >= C3_MB_CONVCH) return;
    const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
    const float b = cb[c];
    float h0 = CS[c * 3 + 0], h1 = CS[c * 3 + 1], h2 = CS[c * 3 + 2];
    for (int t = 0; t < T; ++t) {
        const float u = U[(size_t) t * C3_MB_DPROJ + C3_MB_X + c];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * u + b;
        XBC[(size_t) t * C3_MB_CONVCH + c] = y / (1.0f + expf(-y));
        h0 = h1; h1 = h2; h2 = u;
        if (CSn) {
            float* o = CSn + ((size_t) t * C3_MB_CONVCH + c) * 3;
            o[0] = h0; o[1] = h1; o[2] = h2;
        }
    }
    CS[c * 3 + 0] = h0; CS[c * 3 + 1] = h1; CS[c * 3 + 2] = h2;
}

// the selective SSM step: one 256-thread block per head; thread tid owns head-dim row i = tid >> 2 and the 32
// state columns jseg*32 .. jseg*32+31 (4 threads a row, quad shuffles for the C dot). State stays in registers
// over the T tokens; S: [C3_MB_HEADS][64][128] f32 in and out; Y: [T][C3_MB_X] f32 (pre-gate; y + D*x).
__global__ void __launch_bounds__(256) k_c3_mamba_scan(
        const float* __restrict__ U, const float* __restrict__ XBC,
        const float* __restrict__ A, const float* __restrict__ D, const float* __restrict__ dtb,
        float* __restrict__ S, float* __restrict__ Y, int T, float* __restrict__ Sn) {
    __shared__ float xs[HS];          // x of this head (64)
    __shared__ float Bs[SSM_STATE];   // B of this head's group (128)
    __shared__ float Cs[SSM_STATE];   // C of this head's group (128)
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int i = tid >> 2;           // 0..63
    const int js = tid & 3;           // column segment
    const int g = h / C3_MB_GRP_HEADS;
    float* sh = S + (size_t) h * HS * SSM_STATE;
    float s[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) s[k] = sh[i * SSM_STATE + js * 32 + k];
    const float Ah = A[h], Dh = D[h], dth = dtb[h];
    for (int t = 0; t < T; ++t) {
        const float* xbc = XBC + (size_t) t * C3_MB_CONVCH;
        if (tid < HS) xs[tid] = xbc[h * HS + tid];
        if (tid < SSM_STATE) {
            Bs[tid] = xbc[C3_MB_X + g * SSM_STATE + tid];
            Cs[tid] = xbc[C3_MB_X + C3_MB_BC + g * SSM_STATE + tid];
        }
        __syncthreads();
        const float dt_raw = U[(size_t) t * C3_MB_DPROJ + C3_MB_X + C3_MB_CONVCH + h];
        const float dtz = dt_raw + dth;
        const float dtp = dtz > 20.0f ? dtz : log1pf(expf(dtz));   // softplus (numerically safe above 20)
        const float dA = expf(dtp * Ah);
        const float xdt = dtp * xs[i];
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int j = js * 32 + k;
            s[k] = s[k] * dA + xdt * Bs[j];
            acc += s[k] * Cs[j];
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);   // 4-lane reduce within the 32-lane warp (shim's shuffle is width 32)
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (js == 0) Y[(size_t) t * C3_MB_X + h * HS + i] = acc + Dh * xs[i];
        if (Sn) {
            float* so = Sn + (size_t) t * C3_MB_HEADS * HS * SSM_STATE + (size_t) h * HS * SSM_STATE;
#pragma unroll
            for (int k = 0; k < 32; ++k) so[i * SSM_STATE + js * 32 + k] = s[k];
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 32; ++k) sh[i * SSM_STATE + js * 32 + k] = s[k];
}

// the gate + grouped RMSNorm: y_out = rmsnorm_512( silu(z) * y ) * ssm_norm; grid (T, C3_MB_GROUPS), 256 threads
__global__ void __launch_bounds__(256) k_c3_mamba_norm(
        const float* __restrict__ U, const float* __restrict__ Y, const float* __restrict__ nw,
        float* __restrict__ out, int T, float eps) {
    __shared__ float red[8];
    const int t = (int) blockIdx.x, g = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const float* yrow = Y + (size_t) t * C3_MB_X + g * (C3_MB_GRP_HEADS * HS);
    const float* zrow = U + (size_t) t * C3_MB_DPROJ + g * (C3_MB_GRP_HEADS * HS);
    const float* wrow = nw + g * (C3_MB_GRP_HEADS * HS);
    float v[2], sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j = tid + k * 256;
        const float zv = zrow[j];
        const float gv = yrow[j] * (zv / (1.0f + expf(-zv)));
        v[k] = gv;
        sq += gv * gv;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) (C3_MB_GRP_HEADS * HS) + eps);
    float* orow = out + (size_t) t * C3_MB_X + g * (C3_MB_GRP_HEADS * HS);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j = tid + k * 256;
        orow[j] = v[k] * inv * wrow[j];
    }
}

// one call: T tokens through the card's Mamba-2 mixer (conv, scan, norm). eps = attention.layer_norm_rms_epsilon
// (1e-5). Workspaces: xbc [T][C3_MB_CONVCH], ypre [T][C3_MB_X] (device).
inline void c3_mamba(const float* U, const float* convw, const float* convb, const float* A, const float* D,
                     const float* dtb, const float* normw, float* S, float* CS, float* xbc, float* ypre, float* out,
                     int T, float eps, void* st, float* Sn = nullptr, float* CSn = nullptr) {
    cudaStream_t s = (cudaStream_t) st;
    k_c3_mamba_conv<<<(C3_MB_CONVCH + 255) / 256, 256, 0, s>>>(U, convw, convb, CS, xbc, T, CSn);
    k_c3_mamba_scan<<<C3_MB_HEADS, 256, 0, s>>>(U, xbc, A, D, dtb, S, ypre, T, Sn);
    k_c3_mamba_norm<<<dim3((unsigned) T, C3_MB_GROUPS), 256, 0, s>>>(U, ypre, normw, out, T, eps);
}

}  // namespace fnx
