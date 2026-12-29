// Top-64 candidates per logits row (value desc, id asc on ties), for host-side sampling and draft verification.
// Two passes: topk_part splits a row into TK_PARTS chunks and bitonic-sorts each in LDS, keeping its top 64;
// topk_merge sorts the TK_PARTS * 64 survivors. Exact: the global top 64 is inside the union of the chunk top 64s.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace scoria::sample {

constexpr int TK = 64, TK_PARTS = 64, TK_SORT = 4096;

// key order: larger value first, then smaller id
__device__ __forceinline__ bool before(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// bitonic sort of n (power of two) (value, id) pairs in LDS into `before` order; all threads of the block call it
__device__ __forceinline__ void bitonic(float* v, int* id, int n) {
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const bool up = (i & k) == 0;   // this half sorts in `before` order, the other reversed
                    const bool sw = up ? before(v[l], id[l], v[i], id[i]) : before(v[i], id[i], v[l], id[l]);
                    if (sw) {
                        const float tv = v[i]; v[i] = v[l]; v[l] = tv;
                        const int ti = id[i]; id[i] = id[l]; id[l] = ti;
                    }
                }
            }
        }
    __syncthreads();
}

// grid (TK_PARTS, M), block 1024. Row m at x + m * xs, n values; out[m][part][TK].
static __global__ void __launch_bounds__(1024) topk_part(const float* __restrict__ x, size_t xs, int n,
                                                  float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ float v[TK_SORT];
    __shared__ int id[TK_SORT];
    const float* row = x + blockIdx.y * xs;
    const int chunk = (n + TK_PARTS - 1) / TK_PARTS, b0 = blockIdx.x * chunk, b1 = min(n, b0 + chunk);
    for (int i = threadIdx.x; i < TK_SORT; i += blockDim.x) {
        const int g = b0 + i;
        const bool ok = i < chunk && g < b1;
        v[i] = ok ? row[g] : -INFINITY;
        id[i] = ok ? g : 0x7fffffff;
    }
    bitonic(v, id, TK_SORT);
    if (threadIdx.x < TK) {
        const size_t o = ((size_t)blockIdx.y * TK_PARTS + blockIdx.x) * TK + threadIdx.x;
        pv[o] = v[threadIdx.x];
        pi[o] = id[threadIdx.x];
    }
}

// grid M, block 1024: merge a row's TK_PARTS * TK candidates into its top TK (sorted).
static __global__ void __launch_bounds__(1024) topk_merge(const float* __restrict__ pv, const int* __restrict__ pi,
                                                   float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float v[TK_PARTS * TK];
    __shared__ int id[TK_PARTS * TK];
    const size_t base = (size_t)blockIdx.x * TK_PARTS * TK;
    for (int i = threadIdx.x; i < TK_PARTS * TK; i += blockDim.x) { v[i] = pv[base + i]; id[i] = pi[base + i]; }
    bitonic(v, id, TK_PARTS * TK);
    if (threadIdx.x < TK) { ov[blockIdx.x * TK + threadIdx.x] = v[threadIdx.x]; oi[blockIdx.x * TK + threadIdx.x] = id[threadIdx.x]; }
}

static_assert(TK_PARTS * TK == TK_SORT, "merge sorts TK_SORT pairs");

}  // namespace scoria::sample
