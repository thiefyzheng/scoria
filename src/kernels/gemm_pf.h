// Prefill WMMA GEMM kernels for gfx1100 (RDNA 3, wave32, v_wmma_f32_16x16x16_f16).
//   i8g64   : Y[M, N] = X[M, K] * W[N, K]^T   (W: codes int8 [N, K], scales f16 [N, K/64])
//   i8g64_t : Y[M, N] = X[M, K] * Wt[K, Np]   (Wt: codes int8 [K, Np], scales f16 [K/64, Np])
//   bf16    : Y[M, N] = X[M, K] * W[N, K]^T   (W: bf16 [N, K])
// Deterministic: fixed K-loop order, no atomics.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace scoria::pf {

using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8  = float    __attribute__((ext_vector_type(8)));

// Dequantize i8g64 W[N, K] and multiply: Y[M, N] = X[M, K] * W[N, K]^T.
// Block tile: BM=64, BN=64, BK=64. 128 threads = 4 waves (2x2), each wave computes 32x32 (2x2 WMMA tiles).
// Grid: ((N + 63) / 64, (M + 63) / 64), Block: 128.
__global__ void __launch_bounds__(128) gemm_i8g64(
    const int8_t* __restrict__ W, const __half* __restrict__ S,
    const float* __restrict__ X, int xs,
    float* __restrict__ Y, int ys,
    int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64, PAD = 8;
    __shared__ _Float16 As[BM][BK + PAD];
    __shared__ _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;
    const int wn = (wave & 1) * 32;

    f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
    const int k_groups = K >> 6;

    // Thread mapping for loading As (64x64 f32 -> f16): 128 threads, 4 rows per thread (stride 32? no: 2 threads/row)
    // Better: 16 threads per 4 rows -> row = tid / 2 (0..63), col = (tid & 1) * 32 (32 elements per thread = 8 float4)
    const int a_row = tid >> 1;          // 0..63
    const int a_col = (tid & 1) << 5;    // 0 or 32
    // For Bs (64x64 int8 -> f16): 2 threads per row, each loads 32 bytes (2 int4)
    const int b_row = tid >> 1;          // 0..63
    const int b_col = (tid & 1) << 5;    // 0 or 32

    const int gm = m0 + a_row;
    const int gn = n0 + b_row;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;

    for (int kg = 0; kg < k_groups; ++kg) {
        const int k0 = kg << 6;
        // Load As tile [64, 64]
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)gm * xs + k0 + a_col);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = xp[i];
                As[a_row][a_col + i * 4 + 0] = (_Float16)v.x;
                As[a_row][a_col + i * 4 + 1] = (_Float16)v.y;
                As[a_row][a_col + i * 4 + 2] = (_Float16)v.z;
                As[a_row][a_col + i * 4 + 3] = (_Float16)v.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) As[a_row][a_col + i] = (_Float16)0.f;
        }
        // Load & dequant Bs tile [64, 64]
        if (n_ok) {
            const float sc = __half2float(S[(size_t)gn * k_groups + kg]);
            const int4* wp = reinterpret_cast<const int4*>(W + (size_t)gn * K + k0 + b_col);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int4 wv = wp[q];
                const int words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int w = words[c];
                    Bs[b_row][b_col + q * 16 + c * 4 + 0] = (_Float16)((float)(int8_t)(w) * sc);
                    Bs[b_row][b_col + q * 16 + c * 4 + 1] = (_Float16)((float)(int8_t)(w >> 8) * sc);
                    Bs[b_row][b_col + q * 16 + c * 4 + 2] = (_Float16)((float)(int8_t)(w >> 16) * sc);
                    Bs[b_row][b_col + q * 16 + c * 4 + 3] = (_Float16)((float)(int8_t)(w >> 24) * sc);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) Bs[b_row][b_col + i] = (_Float16)0.f;
        }
        __syncthreads();

        // 4 WMMA K-steps of 16
        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            f16x16 a0, a1, b0, b1;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a0[i] = As[wm + lr][ks + i];
                a1[i] = As[wm + 16 + lr][ks + i];
                b0[i] = Bs[wn + lr][ks + i];
                b1[i] = Bs[wn + 16 + lr][ks + i];
            }
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
        __syncthreads();
    }

    // Store C: lane l owns col = l & 15, rows = 2*i + (l >> 4) for i = 0..7
    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn0 = n0 + wn + lc;
    const int cn1 = n0 + wn + 16 + lc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm0 = m0 + wm + 2 * i + lh;
        const int rm1 = m0 + wm + 16 + 2 * i + lh;
        if (rm0 < M) {
            if (cn0 < N) Y[(size_t)rm0 * ys + cn0] = c00[i];
            if (cn1 < N) Y[(size_t)rm0 * ys + cn1] = c01[i];
        }
        if (rm1 < M) {
            if (cn0 < N) Y[(size_t)rm1 * ys + cn0] = c10[i];
            if (cn1 < N) Y[(size_t)rm1 * ys + cn1] = c11[i];
        }
    }
}

// Transposed i8g64_t GEMM: Y[M, N] = X[M, K] * Wt[K, Np] (where Wt is [K, Np] int8, St is [K/64, Np] f16).
// Block tile: BM=32, BN=32, BK=64. 128 threads = 4 waves (2x2), each wave computes 16x16 (1 WMMA tile).
// Grid: ((N + 31) / 32, (M + 31) / 32), Block: 128.
// Optional epilogue scale `alpha` (e.g. 0.25f for hc down_inject).
__global__ void __launch_bounds__(128) gemm_i8g64_t(
    const int8_t* __restrict__ Wt, const __half* __restrict__ St, int Np,
    const float* __restrict__ X, int xs,
    float* __restrict__ Y, int ys,
    int M, int N, int K, float alpha = 1.f) {
    constexpr int BM = 32, BN = 32, BK = 64, PAD = 8;
    __shared__ _Float16 As[BM][BK + PAD];
    __shared__ _Float16 Bs[BN][BK + PAD];   // stored transposed [n][k] for WMMA

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 16;
    const int wn = (wave & 1) * 16;

    f32x8 c = {};
    const int k_groups = K >> 6;

    // As load: 32x64 = 2048 floats, 128 threads -> 16 floats/thread = 4 float4
    const int a_row = tid >> 2;          // 0..31
    const int a_col = (tid & 3) << 4;    // 0, 16, 32, 48
    const int gm = m0 + a_row;
    const bool m_ok = gm < M;

    // Bs load: Wt is [K, Np], tile [64, 32] = 2048 bytes, 128 threads -> 16 bytes/thread
    // Map tid -> k_off = tid >> 1 (0..63), n_off = (tid & 1) * 16 (0 or 16)
    const int b_k = tid >> 1;            // 0..63
    const int b_n = (tid & 1) << 4;      // 0 or 16

    for (int kg = 0; kg < k_groups; ++kg) {
        const int k0 = kg << 6;
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)gm * xs + k0 + a_col);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = xp[i];
                As[a_row][a_col + i * 4 + 0] = (_Float16)v.x;
                As[a_row][a_col + i * 4 + 1] = (_Float16)v.y;
                As[a_row][a_col + i * 4 + 2] = (_Float16)v.z;
                As[a_row][a_col + i * 4 + 3] = (_Float16)v.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[a_row][a_col + i] = (_Float16)0.f;
        }
        // Load 16 consecutive n-elements at (k0 + b_k, n0 + b_n..+15) and transpose into Bs[n][k]
        const int gn0 = n0 + b_n;
        if (gn0 + 15 < Np) {
            const int4 wv = *reinterpret_cast<const int4*>(Wt + (size_t)(k0 + b_k) * Np + gn0);
            const int words[4] = {wv.x, wv.y, wv.z, wv.w};
            const __half* sp = St + (size_t)kg * Np + gn0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int w = words[q];
                Bs[b_n + q * 4 + 0][b_k] = (_Float16)((float)(int8_t)(w) * __half2float(sp[q * 4 + 0]));
                Bs[b_n + q * 4 + 1][b_k] = (_Float16)((float)(int8_t)(w >> 8) * __half2float(sp[q * 4 + 1]));
                Bs[b_n + q * 4 + 2][b_k] = (_Float16)((float)(int8_t)(w >> 16) * __half2float(sp[q * 4 + 2]));
                Bs[b_n + q * 4 + 3][b_k] = (_Float16)((float)(int8_t)(w >> 24) * __half2float(sp[q * 4 + 3]));
            }
        } else {
            for (int j = 0; j < 16; ++j) {
                const int gn = gn0 + j;
                Bs[b_n + j][b_k] = (gn < Np)
                    ? (_Float16)((float)Wt[(size_t)(k0 + b_k) * Np + gn] * __half2float(St[(size_t)kg * Np + gn]))
                    : (_Float16)0.f;
            }
        }
        __syncthreads();

        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            f16x16 a, b;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a[i] = As[wm + lr][ks + i];
                b[i] = Bs[wn + lr][ks + i];
            }
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
    if (cn < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = m0 + wm + 2 * i + lh;
            if (rm < M) Y[(size_t)rm * ys + cn] = c[i] * alpha;
        }
    }
}

// BF16 weight GEMM: Y[M, N] = X[M, K] * W[N, K]^T (W: uint16_t bf16 [N, K]).
// Block tile: BM=32, BN=32, BK=64. Grid: ((N + 31) / 32, (M + 31) / 32), Block: 128.
__global__ void __launch_bounds__(128) gemm_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X, int xs,
    float* __restrict__ Y, int ys,
    int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 64, PAD = 8;
    __shared__ _Float16 As[BM][BK + PAD];
    __shared__ _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 16;
    const int wn = (wave & 1) * 16;

    f32x8 c = {};
    const int row = tid >> 2;          // 0..31
    const int col = (tid & 3) << 4;    // 0, 16, 32, 48
    const int gm = m0 + row;
    const int gn = n0 + row;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)gm * xs + k0 + col);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = xp[i];
                As[row][col + i * 4 + 0] = (_Float16)v.x;
                As[row][col + i * 4 + 1] = (_Float16)v.y;
                As[row][col + i * 4 + 2] = (_Float16)v.z;
                As[row][col + i * 4 + 3] = (_Float16)v.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[row][col + i] = (_Float16)0.f;
        }
        if (n_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)gn * K + k0 + col);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 v = wp[q];
                const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    Bs[row][col + q * 8 + j * 2 + 0] = (_Float16)__uint_as_float(u[j] << 16);
                    Bs[row][col + q * 8 + j * 2 + 1] = (_Float16)__uint_as_float(u[j] & 0xffff0000u);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) Bs[row][col + i] = (_Float16)0.f;
        }
        __syncthreads();

        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            f16x16 a, b;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a[i] = As[wm + lr][ks + i];
                b[i] = Bs[wn + lr][ks + i];
            }
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
    if (cn < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = m0 + wm + 2 * i + lh;
            if (rm < M) Y[(size_t)rm * ys + cn] = c[i];
        }
    }
}

}  // namespace scoria::pf
