// Dense decode GEMV on the pack's i8g{G} layout: y[n] = sum_k codes[n,k] * scales[n, k/G] * x[k].
// One wave per RPW rows; lanes take 16-byte slices along K (lane-contiguous 512 B per wave step).
// x is staged in LDS as f32 (K <= 8192). NT loads keep streamed weights out of the MALL.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace scoria::gemv {

typedef int v4i_t __attribute__((ext_vector_type(4)));
typedef unsigned int v2u_t __attribute__((ext_vector_type(2)));
template <bool NT> __device__ __forceinline__ v4i_t ld(const v4i_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}
template <bool NT> __device__ __forceinline__ v2u_t ld2(const v2u_t* p) {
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

// i8g64 GEMV with compile-time K (multiple of 512): each wave owns RPW rows and walks K in 512-element chunks,
// lane l taking bytes [16l, 16l+16) of each chunk. The chunk loop is fully unrolled so every weight load of the wave
// is in flight at once (K/512 * RPW 16-byte loads per lane); x comes straight from global (L1/L2-resident) into
// registers and is reused across the RPW rows. grid ceil(N / (WPB*RPW)), block 32*WPB.
// device body: the wave computes rows [row0, row0+RPW) (callers fuse this into larger kernels)
template <int K, int RPW, bool NT = true>
__device__ __forceinline__ void i8k_rows(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                         const float* __restrict__ x, float* __restrict__ y, int N, int row0) {
    static_assert(K % 512 == 0 || K == 256, "K must be a multiple of 512 (or 256)");
    constexpr int NC = (K + 511) / 512, G = 64, NG = K / G;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    float acc[RPW] = {};
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const bool live = K % 512 == 0 || lane < 16;   // K == 256: half the wave idles
        const int k0 = c * 512 + (K % 512 == 0 ? lane : (lane & 15)) * 16;
        v4i_t w[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = min(row0 + r, N - 1);
            w[r] = live ? ld<NT>(reinterpret_cast<const v4i_t*>(W + (size_t)row * K + k0)) : v4i_t{0, 0, 0, 0};
        }
        float xv[16];
        const float4* xp = reinterpret_cast<const float4*>(x + k0);
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float4 t = xp[j]; xv[4*j] = t.x; xv[4*j+1] = t.y; xv[4*j+2] = t.z; xv[4*j+3] = t.w; }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = min(row0 + r, N - 1);
            const int8_t* b = reinterpret_cast<const int8_t*>(&w[r]);
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) a += (float)b[j] * xv[j];
            acc[r] += a * __half2float(S[(size_t)row * NG + k0 / G]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = acc[r];
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

template <int K, int RPW, int WPB = 8, bool NT = true>
__global__ void __launch_bounds__(32 * WPB) i8k(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                                const float* __restrict__ x, float* __restrict__ y, int N) {
    i8k_rows<K, RPW, NT>(W, S, x, y, N, (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW);
}

// i8g64 GEMV, split-K across the block's waves: block = K/512 waves and R rows; wave w covers k in
// [512w, 512w + 512) of all R rows (R 16-byte loads per lane in flight), so each wave loads its x slice once and
// reuses it R times (x traffic R/2 bytes per weight byte smaller than one-wave-per-row). Partials meet in LDS.
// grid ceil(N / R), block 32 * K / 512.
template <int K, int R, bool NT = true>
__global__ void __launch_bounds__(32 * (K / 512)) i8s(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                                      const float* __restrict__ x, float* __restrict__ y, int N) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    constexpr int NW = K / 512, G = 64, NG = K / G;
    __shared__ float red[NW][R];
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int row0 = blockIdx.x * R, k0 = wv * 512 + lane * 16;
    v4i_t w[R];
    __half sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, N - 1);
        w[r] = ld<NT>(reinterpret_cast<const v4i_t*>(W + (size_t)row * K + k0));
        sc[r] = S[(size_t)row * NG + k0 / G];
    }
    float xv[16];
    const float4* xp = reinterpret_cast<const float4*>(x + k0);
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float4 t = xp[j]; xv[4*j] = t.x; xv[4*j+1] = t.y; xv[4*j+2] = t.z; xv[4*j+3] = t.w; }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int8_t* b = reinterpret_cast<const int8_t*>(&w[r]);
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) a += (float)b[j] * xv[j];
        a *= __half2float(sc[r]);
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) red[wv][r] = a;
    }
    __syncthreads();
    if ((int)threadIdx.x < R && row0 + (int)threadIdx.x < N) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < NW; ++i) a += red[i][threadIdx.x];
        y[row0 + threadIdx.x] = a;
    }
}

// q6g32 GEMV: symmetric 6-bit per group of 32 along K (q in [-31, 31], u = q + 32 in [1, 63]).
// codes: low 4 bits packed 2/byte; hbits: top 2 bits packed 4/byte; scales: f16 per 32 elements.
// General K (multiple of 32, K <= KMAX). grid ceil(N / (8*RPW)), block 256.
template <int RPW, bool NT = true>
__global__ void __launch_bounds__(256) q6g(const uint8_t* __restrict__ W, const uint8_t* __restrict__ H,
                                           const __half* __restrict__ S, const float* __restrict__ x,
                                           float* __restrict__ y, int N, int K) {
    __shared__ float xs[KMAX];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RPW;
    if (row0 >= N) return;
    const int NG = K / 32;
    float acc[RPW] = {};
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (row0 + r >= N) break;
        const v4i_t* wr = reinterpret_cast<const v4i_t*>(W + (size_t)(row0 + r) * (K / 2));
        const v2u_t* hr = reinterpret_cast<const v2u_t*>(H + (size_t)(row0 + r) * (K / 4));
        const __half* sr = S + (size_t)(row0 + r) * NG;
        for (int g = lane; g < NG; g += 32) {
            const v4i_t wc = ld<NT>(wr + g);
            const v2u_t wh = ld2<NT>(hr + g);
            const float* xp = xs + g * 32;
            float a = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t cw = static_cast<uint32_t>(wc[q]);
                const uint32_t hw = wh[q >> 1] >> ((q & 1) * 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int u = (int)((cw >> (4 * j)) & 15u) | (int)(((hw >> (2 * j)) & 3u) << 4);
                    a += (float)(u - 32) * xp[q * 8 + j];
                }
            }
            acc[r] += a * __half2float(sr[g]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = acc[r];
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// q6g32 GEMV with compile-time K (multiple of 1024, e.g. lm_head K=2048): each wave owns RPW rows and walks K in
// 1024-element chunks; lane l takes group g = 32*c + l (16B codes + 8B hbits + 2B scale). NT loads bypass MALL.
// grid ceil(N / (WPB*RPW)), block 32*WPB.
template <int K, int RPW, bool NT = true>
__device__ __forceinline__ void q6k_rows(const uint8_t* __restrict__ W, const uint8_t* __restrict__ H,
                                         const __half* __restrict__ S, const float* __restrict__ x,
                                         float* __restrict__ y, int N, int row0) {
    static_assert(K % 1024 == 0, "K must be a multiple of 1024");
    constexpr int NC = K / 1024, G = 32, NG = K / G;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    float acc[RPW] = {};
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int g = c * 32 + lane;
        const int k0 = g * 32;
        v4i_t wc[RPW];
        v2u_t wh[RPW];
        float sc[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = min(row0 + r, N - 1);
            wc[r] = ld<NT>(reinterpret_cast<const v4i_t*>(W + (size_t)row * (K / 2) + g * 16));
            wh[r] = ld2<NT>(reinterpret_cast<const v2u_t*>(H + (size_t)row * (K / 4) + g * 8));
            sc[r] = __half2float(S[(size_t)row * NG + g]);
        }
        float a[RPW] = {};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 t0 = *reinterpret_cast<const float4*>(x + k0 + q * 8);
            const float4 t1 = *reinterpret_cast<const float4*>(x + k0 + q * 8 + 4);
            const float xv[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t cw = static_cast<uint32_t>(wc[r][q]);
                const uint32_t hw = wh[r][q >> 1] >> ((q & 1) * 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int u = (int)((cw >> (4 * j)) & 15u) | (int)(((hw >> (2 * j)) & 3u) << 4);
                    a[r] += (float)(u - 32) * xv[j];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) acc[r] += a[r] * sc[r];
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = acc[r];
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

template <int K, int RPW, int WPB = 8, bool NT = true>
__global__ void __launch_bounds__(32 * WPB) q6k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ H,
                                                const __half* __restrict__ S, const float* __restrict__ x,
                                                float* __restrict__ y, int N) {
    q6k_rows<K, RPW, NT>(W, H, S, x, y, N, (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW);
}

// Small bf16 GEMV: y[n] = W[n] . x, wave per row, K % 256 == 0. grid ceil(N/8), block 256.
static __global__ void __launch_bounds__(256) bf16(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                            float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= N) return;
    const uint16_t* w = W + (size_t)row * K;
    float a = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + k);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a += __uint_as_float(u[j] << 16) * x[k + 2 * j];
            a += __uint_as_float(u[j] & 0xffff0000u) * x[k + 2 * j + 1];
        }
    }
    for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0) y[row] = a;
}

// argmax over n floats, one block of 1024 (two-pass not needed for 248k: strided scan)
static __global__ void __launch_bounds__(1024) argmax(const float* __restrict__ x, int n, int* __restrict__ out,
                                               float* __restrict__ outv) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float m = -INFINITY;
    int mi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > m) { m = x[i]; mi = i; }
    for (int o = 16; o; o >>= 1) {
        const float om = __shfl_xor(m, o, 32);
        const int oi = __shfl_xor(mi, o, 32);
        if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = m; bi[threadIdx.x >> 5] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 32; ++i)
            if (bv[i] > bv[0] || (bv[i] == bv[0] && bi[i] < bi[0])) { bv[0] = bv[i]; bi[0] = bi[i]; }
        *out = bi[0];
        if (outv) *outv = bv[0];
    }
}

}  // namespace scoria::gemv
