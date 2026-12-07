// gfx900 (MI25) extras for Scream's split engine, force-included after fnx_hip.h
#pragma once
#include <hip/hip_runtime.h>
#ifndef cublasGemmAlgo_t
#define cublasGemmAlgo_t hipblasGemmAlgo_t
#endif
#define CUBLAS_GEMM_DEFAULT  HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO0    HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO3    HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO6    HIPBLAS_GEMM_DEFAULT
#define cudaStreamCreateWithPriority     hipStreamCreateWithPriority
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
// __match_any_sync as on a 32-lane warp: the lanes of MY 32-lane half whose v equals mine (bit l = lane l of the half)
__device__ inline unsigned fnx_match_any32(unsigned mask, unsigned v) {
    unsigned r = 0;
    for (int l = 0; l < 32; ++l) if ((unsigned) __shfl((int) v, l, 32) == v) r |= 1u << l;
    return r & mask;
}
#define __match_any_sync(m, v) fnx_match_any32((unsigned) (m), (unsigned) (v))
#ifndef CUDART_CB
#define CUDART_CB
#endif
#define CUBLAS_GEMM_ALGO1 HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO2 HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO4 HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO5 HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_ALGO7 HIPBLAS_GEMM_DEFAULT
// 16-byte cache-global load (the P100 row kernel streams expert blocks as uint4); non-template, so it wins over fnx_hip.h's template
__device__ inline uint4 __ldcg(const uint4* p) { return *p; }   // plain 16-byte load (cg = cache hint only)
#define cudaMemcpy2D          hipMemcpy2D
#define cudaMemcpy2DAsync     hipMemcpy2DAsync
#define cudaStreamAddCallback hipStreamAddCallback
