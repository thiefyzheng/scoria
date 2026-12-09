// Dense decode GEMV on the pack's i8g{G} layout: y[n] = sum_k codes[n,k] * scales[n, k/G] * x[k].
// One wave per RPW rows; lanes take 16-byte slices along K (lane-contiguous 512 B per wave step).
// x is staged in LDS as f32 (K <= 8192). NT loads keep streamed weights out of the MALL.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace scoria::gemv {

typedef int v4i_t __attribute__((ext_vector_type(4)));
template <bool NT> __device__ __forceinline__ v4i_t ld(const v4i_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

constexpr int KMAX = 8192;

// grid ceil(N / (8*RPW)), block 256.
template <int G, int RPW, bool NT>
__global__ void __launch_bounds__(256) i8g(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                           const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    static_assert(G % 16 == 0, "group must cover whole 16-byte slices");
    __shared__ float xs[KMAX];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RPW;
    if (row0 >= N) return;
    float acc[RPW] = {};
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (row0 + r >= N) break;
        const v4i_t* wr = reinterpret_cast<const v4i_t*>(W + (size_t)(row0 + r) * K);
        const __half* sr = S + (size_t)(row0 + r) * (K / G);
        for (int k16 = lane; k16 < K / 16; k16 += 32) {
            const v4i_t v = ld<NT>(wr + k16);
            const int8_t* b = reinterpret_cast<const int8_t*>(&v);
            const float* xp = xs + k16 * 16;
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) a += (float)b[j] * xp[j];
            acc[r] += a * __half2float(sr[(k16 * 16) / G]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = acc[r];
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

}  // namespace scoria::gemv
