// c3_common.cuh — the small shared pieces of the Cascade-3 path (FNX_C3, C3-10): the pre-norm RMSNorm kernel the
// assembled forward calls before every block (and for the output head).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "model.hpp"

namespace fnx {

// RMSNorm over the N model dims: out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i]; grid (T), block 256.
__global__ void __launch_bounds__(256) k_c3_rmsnorm(
        const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int T, float eps) {
    __shared__ float red[8];
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x;
    if (t >= T) return;
    const float* xr = x + (size_t) t * N;
    float* orow = out + (size_t) t * N;
    float sq = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = xr[i];
        sq += v * v;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float inv = rsqrtf(tot / (float) N + eps);
    for (int i = tid; i < N; i += 256) orow[i] = xr[i] * inv * w[i];
}

inline void c3_rmsnorm(const float* x, const float* w, float* out, int T, float eps, void* st) {
    k_c3_rmsnorm<<<(unsigned) T, 256, 0, (cudaStream_t) st>>>(x, w, out, T, eps);
}

}  // namespace fnx
