// Telluda: device fallbacks for intrinsics that CUDA 11.8 headers only define for newer architectures.
#pragma once
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
static __device__ __forceinline__ __nv_bfloat162 __float22bfloat162_rn(const float2 a) {
    __nv_bfloat162 r; r.x = __float2bfloat16_rn(a.x); r.y = __float2bfloat16_rn(a.y); return r;
}
static __device__ __forceinline__ float2 __bfloat1622float2(const __nv_bfloat162 a) {
    return make_float2(__bfloat162float(a.x), __bfloat162float(a.y));
}
#endif
