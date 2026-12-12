// Multi-token (M = 1..8) versions of the i8g64 decode GEMVs: the weights are loaded once and dotted against M
// activation vectors (x + m * xs), writing y + m * ys. Per token the arithmetic (product order, scale multiply,
// shuffle reduction, split-K sum order) is exactly that of the single-token kernels in gemv.h, so a batched step is
// bit-identical to M single steps.
#pragma once
#include "gemv.h"

namespace scoria::gemv {

// as i8k_rows, M tokens: the wave's weights (K/512 x RPW 16-byte slices) are loaded once into registers, then the
// tokens run one after another (not unrolled, to stay well under 128 VGPRs). grid ceil(N / (WPB*RPW)), block 32*WPB.
template <int K, int RPW, int M, bool NT = true>
__device__ __forceinline__ void i8k_m_rows(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                           const float* __restrict__ x, int xs, float* __restrict__ y, int ys, int N,
                                           int row0) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    constexpr int NC = K / 512, G = 64, NG = K / G;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    v4i_t w[NC][RPW];
    float sc[NC][RPW];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = min(row0 + r, N - 1), k0 = c * 512 + lane * 16;
            w[c][r] = ld<NT>(reinterpret_cast<const v4i_t*>(W + (size_t)row * K + k0));
            sc[c][r] = __half2float(S[(size_t)row * NG + k0 / G]);
        }
#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        float acc[RPW] = {};
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float xv[16];
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t)m * xs + c * 512 + lane * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float4 t = xp[j]; xv[4*j] = t.x; xv[4*j+1] = t.y; xv[4*j+2] = t.z; xv[4*j+3] = t.w; }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int8_t* b = reinterpret_cast<const int8_t*>(&w[c][r]);
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) a += (float)b[j] * xv[j];
                acc[r] += a * sc[c][r];
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float a = acc[r];
            for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
            if (lane == 0 && row0 + r < N) y[(size_t)m * ys + row0 + r] = a;
        }
    }
}

template <int K, int RPW, int M, int WPB = 8, bool NT = true>
__global__ void __launch_bounds__(32 * WPB) i8k_m(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                                  const float* __restrict__ x, int xs, float* __restrict__ y, int ys,
                                                  int N) {
    i8k_m_rows<K, RPW, M, NT>(W, S, x, xs, y, ys, N, (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW);
}

// as i8s (split-K over the block's K/512 waves), M tokens. grid ceil(N / R), block 32 * K / 512.
template <int K, int R, int M, bool NT = true>
__global__ void __launch_bounds__(32 * (K / 512)) i8s_m(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                                        const float* __restrict__ x, int xs, float* __restrict__ y,
                                                        int ys, int N) {
    static_assert(K % 512 == 0, "K must be a multiple of 512");
    constexpr int NW = K / 512, G = 64, NG = K / G;
    __shared__ float red[NW][R][M];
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
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float xv[16];
        const float4* xp = reinterpret_cast<const float4*>(x + (size_t)m * xs + k0);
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
            if (lane == 0) red[wv][r][m] = a;
        }
    }
    __syncthreads();
    if ((int)threadIdx.x < R * M) {
        const int r = threadIdx.x % R, m = threadIdx.x / R;
        if (row0 + r < N) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < NW; ++i) a += red[i][r][m];
            y[(size_t)m * ys + row0 + r] = a;
        }
    }
}

// as q6k_rows, M tokens: weights (K/1024 x RPW groups of 32) are loaded once into registers, then tokens run one
// after another (bit-identical to M single q6k steps). grid ceil(N / (WPB*RPW)), block 32*WPB.
template <int K, int RPW, int M, bool NT = true>
__device__ __forceinline__ void q6k_m_rows(const uint8_t* __restrict__ W, const uint8_t* __restrict__ H,
                                           const __half* __restrict__ S, const float* __restrict__ x, int xs,
                                           float* __restrict__ y, int ys, int N, int row0) {
    static_assert(K % 1024 == 0, "K must be a multiple of 1024");
    constexpr int NC = K / 1024, G = 32, NG = K / G;
    const int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    v4i_t wc[NC][RPW];
    v2u_t wh[NC][RPW];
    float sc[NC][RPW];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = min(row0 + r, N - 1), g = c * 32 + lane;
            wc[c][r] = ld<NT>(reinterpret_cast<const v4i_t*>(W + (size_t)row * (K / 2) + g * 16));
            wh[c][r] = ld2<NT>(reinterpret_cast<const v2u_t*>(H + (size_t)row * (K / 4) + g * 8));
            sc[c][r] = __half2float(S[(size_t)row * NG + g]);
        }
#pragma unroll 1
    for (int m = 0; m < M; ++m) {
        float acc[RPW] = {};
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int k0 = (c * 32 + lane) * 32;
            float a[RPW] = {};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 t0 = *reinterpret_cast<const float4*>(x + (size_t)m * xs + k0 + q * 8);
                const float4 t1 = *reinterpret_cast<const float4*>(x + (size_t)m * xs + k0 + q * 8 + 4);
                const float xv[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t cw = static_cast<uint32_t>(wc[c][r][q]);
                    const uint32_t hw = wh[c][r][q >> 1] >> ((q & 1) * 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int u = (int)((cw >> (4 * j)) & 15u) | (int)(((hw >> (2 * j)) & 3u) << 4);
                        a[r] += (float)(u - 32) * xv[j];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) acc[r] += a[r] * sc[c][r];
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float a = acc[r];
            for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
            if (lane == 0 && row0 + r < N) y[(size_t)m * ys + row0 + r] = a;
        }
    }
}

template <int K, int RPW, int M, int WPB = 8, bool NT = true>
__global__ void __launch_bounds__(32 * WPB) q6k_m(const uint8_t* __restrict__ W, const uint8_t* __restrict__ H,
                                                  const __half* __restrict__ S, const float* __restrict__ x, int xs,
                                                  float* __restrict__ y, int ys, int N) {
    q6k_m_rows<K, RPW, M, NT>(W, H, S, x, xs, y, ys, N, (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW);
}

// argmax over M rows of n floats (row m at x + m * xs): grid M, block 1024. Same tie rule as argmax.
static __global__ void __launch_bounds__(1024) argmax_m(const float* __restrict__ x, size_t xs, int n, int* __restrict__ out) {
    const float* xr = x + blockIdx.x * xs;
    __shared__ float bv[32];
    __shared__ int bi[32];
    float m = -INFINITY;
    int mi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (xr[i] > m) { m = xr[i]; mi = i; }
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
        out[blockIdx.x] = bi[0];
    }
}

}  // namespace scoria::gemv
