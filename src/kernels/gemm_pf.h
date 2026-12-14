// Prefill WMMA GEMM kernels for gfx1100 (RDNA 3, wave32, v_wmma_f32_16x16x16_f16).
//   i8g64          : Y[M, N] = X[M, K] * W[N, K]^T   (BM=128, BN=64, BK=64, 256 threads, 1-pass coalesced W, 128b LDS)
//   i8g64_t        : Y[M, N] = X[M, K] * Wt[K, Np]   (BM=64, BN=32, BK=64)
//   hc_down_pf     : fused i8g64_t (0.25x) + silu(0..255) -> lo + 2*sigmoid(256..259) -> inject
//   hc_up_mix_pf   : fused i8g64 (Wu * lo -> gate) + mixed = 0.25 * sum_s xn_s * sigmoid(gate_s) (zero 16MB gate traffic!)
//   bf16           : Y[M, N] = X[M, K] * W[N, K]^T   (BM=32, BN=32, BK=64)
// Deterministic: fixed K-loop order, no atomics.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace scoria::pf {

using f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8  = float    __attribute__((ext_vector_type(8)));

// Load 16 contiguous _Float16 from 16-byte-aligned LDS pointer using two 128-bit ds_read_b128.
__device__ __forceinline__ f16x16 ld_f16x16(const _Float16* p) {
    const f16x8 lo = *reinterpret_cast<const f16x8*>(p);
    const f16x8 hi = *reinterpret_cast<const f16x8*>(p + 8);
    return f16x16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                  hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

// Store 8 _Float16 to 16-byte-aligned LDS pointer using one 128-bit ds_write_b128.
__device__ __forceinline__ void st_f16x8(_Float16* p, f16x8 v) {
    *reinterpret_cast<f16x8*>(p) = v;
}

// Dequantize i8g64 W[N, K] and multiply: Y[M, N] = X[M, K] * W[N, K]^T.
// Block tile: BM=128, BN=64, BK=64. 256 threads = 8 waves (4x2), each wave computes 32x32 (2x2 WMMA tiles).
// Single-buffered LDS (27.6 KB = 2 WGs/CU) + software-pipelined W/S global loads overlapped with WMMA (5 VGPRs).
// Grid: ((N + 63) / 64, (M + 127) / 128), Block: 256.
__global__ void __launch_bounds__(256) gemm_i8g64(
    const int8_t* __restrict__ W, const __half* __restrict__ S,
    const float* __restrict__ X, int xs,
    float* __restrict__ Y, int ys,
    int M, int N, int K) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 8;
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;     // 0, 32, 64, 96
    const int wn = (wave & 1) * 32;      // 0, 32

    f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
    const int k_groups = K >> 6;

    const int a_row = tid >> 1;          // 0..127
    const int a_col = (tid & 1) << 5;    // 0 or 32
    const int gm = m0 + a_row;
    const bool m_ok = gm < M;

    const int b_row = tid >> 2;          // 0..63
    const int b_col = (tid & 3) << 4;    // 0, 16, 32, 48
    const int gn = n0 + b_row;
    const bool n_ok = gn < N;

    using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
    const f16x2 off128 = {(_Float16)1152.f, (_Float16)1152.f};

    uint4 wv = {};
    _Float16 sch = (_Float16)0.f;
    if (n_ok) {
        sch = *reinterpret_cast<const _Float16*>(&S[(size_t)gn * k_groups]);
        wv = *reinterpret_cast<const uint4*>(W + (size_t)gn * K + b_col);
    }

    const int lr = lane & 15;
    for (int kg = 0; kg < k_groups; ++kg) {
        const int k0 = kg << 6;
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)gm * xs + k0 + a_col);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v0 = xp[2 * q], v1 = xp[2 * q + 1];
                const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                uint4 pk;
                __builtin_memcpy(&pk.x, &h0, 4); __builtin_memcpy(&pk.y, &h1, 4);
                __builtin_memcpy(&pk.z, &h2, 4); __builtin_memcpy(&pk.w, &h3, 4);
                *reinterpret_cast<uint4*>(&As[a_row][a_col + q * 8]) = pk;
            }
        } else {
            const f16x8 z = {};
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&As[a_row][a_col + q * 8], z);
        }

        if (n_ok) {
            const f16x2 sc2 = {sch, sch};
            auto deq4 = [&](uint32_t u, _Float16* dst) {
                const uint32_t ux = u ^ 0x80808080u;
                const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
                const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
                f16x2 p0, p1;
                __builtin_memcpy(&p0, &b0, 4);
                __builtin_memcpy(&p1, &b1, 4);
                p0 = (p0 - off128) * sc2;
                p1 = (p1 - off128) * sc2;
                *reinterpret_cast<f16x2*>(dst) = p0;
                *reinterpret_cast<f16x2*>(dst + 2) = p1;
            };
            f16x8 r0, r1;
            deq4(wv.x, reinterpret_cast<_Float16*>(&r0));
            deq4(wv.y, reinterpret_cast<_Float16*>(&r0) + 4);
            deq4(wv.z, reinterpret_cast<_Float16*>(&r1));
            deq4(wv.w, reinterpret_cast<_Float16*>(&r1) + 4);
            st_f16x8(&Bs[b_row][b_col], r0);
            st_f16x8(&Bs[b_row][b_col + 8], r1);
        } else {
            st_f16x8(&Bs[b_row][b_col], f16x8{});
            st_f16x8(&Bs[b_row][b_col + 8], f16x8{});
        }
        __syncthreads();

        // Prefetch next K-group weights while WMMA executes on current LDS tile
        uint4 nwv = {};
        _Float16 nsch = (_Float16)0.f;
        if (kg + 1 < k_groups && n_ok) {
            nsch = *reinterpret_cast<const _Float16*>(&S[(size_t)gn * k_groups + (kg + 1)]);
            nwv = *reinterpret_cast<const uint4*>(W + (size_t)gn * K + ((kg + 1) << 6) + b_col);
        }

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 a0 = ld_f16x16(&As[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&As[wm + 16 + lr][ks]);
            const f16x16 b0 = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 b1 = ld_f16x16(&Bs[wn + 16 + lr][ks]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
        wv = nwv;
        sch = nsch;
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn0 = n0 + wn + lc;
    const int cn1 = cn0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm0 = m0 + wm + 2 * i + lh;
        const int rm1 = rm0 + 16;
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

// Fused hc_down + silu/inject: computes v = 0.25 * (xn_f16 * Wt[8192, 272]).
// Writes silu(v) to lo[M, 256] for cn < 256, and 2*sigmoid(v) to inject[M, 4] for 256 <= cn < 260.
// Reads fp16 xn directly via 128-bit loads (zero f32->f16 conversion, 2x less xn traffic!).
// BM=32, BN=32, BK=64: 288 blocks at M=1024 (= 3.0 x 96 CUs, zero wave tail), double-buffered LDS (18.4 KB, 1 barrier/K).
// Grid: ((260 + 31) / 32 = 9, (M + 31) / 32), Block: 128.
__global__ void __launch_bounds__(128) hc_down_pf(
    const int8_t* __restrict__ Wt, const __half* __restrict__ St,
    const __half* __restrict__ xn,
    float* __restrict__ lo, float* __restrict__ inject,
    int M, bool do_inject = true) {
    constexpr int BM = 32, BN = 32, BK = 64, PAD = 8, Np = 272, K = 8192;
    __shared__ alignas(16) _Float16 As[2][BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[2][BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 16;     // 0 or 16
    const int wn = (wave & 1) * 16;      // 0 or 16

    f32x8 c0 = {};
    constexpr int k_groups = K >> 6;

    const int a_row = tid >> 2;          // 0..31
    const int a_col = (tid & 3) << 4;    // 0, 16, 32, 48
    const int gm = m0 + a_row;
    const bool m_ok = gm < M;

    const int b_k = tid >> 1;            // 0..63
    const int b_n = (tid & 1) << 4;      // 0 or 16
    const int gn0 = n0 + b_n;

    using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
    const f16x2 off128 = {(_Float16)1152.f, (_Float16)1152.f};

    const bool wf16 = St == nullptr;   // f16 weights [8192][272] (see hc.h)
    auto store_tile = [&](int buf, int kg, const f16x8 xv[2], const uint4* wv2) {
        const uint4 wv = wv2[0];
        if (m_ok) {
            st_f16x8(&As[buf][a_row][a_col], xv[0]);
            st_f16x8(&As[buf][a_row][a_col + 8], xv[1]);
        } else {
            const f16x8 z = {};
            st_f16x8(&As[buf][a_row][a_col], z);
            st_f16x8(&As[buf][a_row][a_col + 8], z);
        }
        if (wf16) {
            const _Float16* wh = reinterpret_cast<const _Float16*>(wv2);
            for (int j = 0; j < 16; ++j) Bs[buf][b_n + j][b_k] = wh[j];
        } else if (gn0 + 15 < Np) {
            const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            const f16x2* sp2 = reinterpret_cast<const f16x2*>(St + (size_t)kg * Np + gn0);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t ux = words[q] ^ 0x80808080u;
                const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
                const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
                f16x2 p0, p1;
                __builtin_memcpy(&p0, &b0, 4); __builtin_memcpy(&p1, &b1, 4);
                p0 = (p0 - off128) * sp2[2 * q];
                p1 = (p1 - off128) * sp2[2 * q + 1];
                Bs[buf][b_n + q * 4 + 0][b_k] = p0[0];
                Bs[buf][b_n + q * 4 + 1][b_k] = p0[1];
                Bs[buf][b_n + q * 4 + 2][b_k] = p1[0];
                Bs[buf][b_n + q * 4 + 3][b_k] = p1[1];
            }
        } else {
            const int k0 = kg << 6;
            for (int j = 0; j < 16; ++j) {
                const int gn = gn0 + j;
                Bs[buf][b_n + j][b_k] = (gn < Np)
                    ? (_Float16)((float)Wt[(size_t)(k0 + b_k) * Np + gn] * __half2float(St[(size_t)kg * Np + gn]))
                    : (_Float16)0.f;
            }
        }
    };

    auto load_global = [&](int kg, f16x8 xv[2], uint4* wv) {
        const int k0 = kg << 6;
        if (m_ok) {
            const f16x8* xp = reinterpret_cast<const f16x8*>(xn + (size_t)gm * K + k0 + a_col);
            xv[0] = xp[0];
            xv[1] = xp[1];
        }
        if (wf16) {   // 16 columns from gn0 (a multiple of 16; Np = 272 is too): all present, or none
            if (gn0 < Np) {
                const uint4* wp = reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(Wt) + (size_t)(k0 + b_k) * Np + gn0);
                wv[0] = wp[0]; wv[1] = wp[1];
            } else {
                wv[0] = wv[1] = uint4{0u, 0u, 0u, 0u};
            }
        } else if (gn0 + 15 < Np) {
            wv[0] = *reinterpret_cast<const uint4*>(Wt + (size_t)(k0 + b_k) * Np + gn0);
        } else {
            wv[0] = uint4{0u, 0u, 0u, 0u};   // tail columns: not used by store_tile, but never read uninitialized
        }
    };

    {
        f16x8 xv[2]; uint4 wv[2];
        load_global(0, xv, wv);
        store_tile(0, 0, xv, wv);
    }
    __syncthreads();

    const int lr = lane & 15;
    for (int kg = 0; kg < k_groups; ++kg) {
        const int cur = kg & 1;
        const int nxt = cur ^ 1;
        f16x8 nxv[2]; uint4 nwv[2];
        if (kg + 1 < k_groups) load_global(kg + 1, nxv, nwv);

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 b  = ld_f16x16(&Bs[cur][wn + lr][ks]);
            const f16x16 a0 = ld_f16x16(&As[cur][wm + lr][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c0);
        }

        if (kg + 1 < k_groups) {
            store_tile(nxt, kg + 1, nxv, nwv);
            __syncthreads();
        }
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm0 = m0 + wm + 2 * i + lh;
        if (rm0 < M) {
            const float v = c0[i] * 0.25f;
            if (cn < 256) lo[(size_t)rm0 * 256 + cn] = v / (1.f + __expf(-v));
            else if (do_inject && cn < 260) inject[(size_t)rm0 * 4 + (cn - 256)] = 2.f / (1.f + __expf(-v));
        }
    }
}

// Fused hc_up + gate_mix: computes gate_s = Wu[s*2048 + i, :] . lo, then
// mixed[m, i] = 0.25 * sum_{s=0..3} xn[m, s*2048 + i] * sigmoid(gate_s).
// Eliminates the 16 MB gate buffer write + 16 MB gate read + hc_gate_mix_pf launch (80x per chunk!).
// Tile: BM=128, BN=64 (64 dims of NE=2048), K=256 (4 groups of 64). 256 threads = 8 waves (4x2).
// Grid: (2048 / 64 = 32, (M + 127) / 128), Block: 256.
__global__ void __launch_bounds__(256) hc_up_mix_pf(
    const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
    const float* __restrict__ lo, const __half* __restrict__ xn,
    float* __restrict__ mixed, int M) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 8, K = 256, NE = 2048, HD = 8192;
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];   // 18.4 KB
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];   // 9.2 KB -> total 27.6 KB

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;     // 0, 32, 64, 96
    const int wn = (wave & 1) * 32;      // 0, 32
    const int lr = lane & 15, lc = lane & 15, lh = lane >> 4;

    const int a_row = tid >> 1;          // 0..127
    const int a_col = (tid & 1) << 5;    // 0 or 32
    const int gm = m0 + a_row;
    const bool m_ok = gm < M;

    const int b_row = tid >> 2;          // 0..63
    const int b_col = (tid & 3) << 4;    // 0, 16, 32, 48

    f32x8 mix00 = {}, mix01 = {}, mix10 = {}, mix11 = {};
    const int cn0 = n0 + wn + lc;
    const int cn1 = cn0 + 16;

    using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
    const f16x2 off128 = {(_Float16)1152.f, (_Float16)1152.f};

    // Outer loop over streams s = 0..3 so gate_s is complete in registers before sigmoid.
    for (int s = 0; s < 4; ++s) {
        f32x8 g00 = {}, g01 = {}, g10 = {}, g11 = {};
        const int gn = s * NE + n0 + b_row;
        for (int kg = 0; kg < 4; ++kg) {
            const int k0 = kg << 6;
            if (m_ok) {
                const float4* xp = reinterpret_cast<const float4*>(lo + (size_t)gm * K + k0 + a_col);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v0 = xp[2 * q], v1 = xp[2 * q + 1];
                    const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                    const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                    const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                    const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                    uint4 pk;
                    __builtin_memcpy(&pk.x, &h0, 4); __builtin_memcpy(&pk.y, &h1, 4);
                    __builtin_memcpy(&pk.z, &h2, 4); __builtin_memcpy(&pk.w, &h3, 4);
                    *reinterpret_cast<uint4*>(&As[a_row][a_col + q * 8]) = pk;
                }
            } else {
                const f16x8 z = {};
#pragma unroll
                for (int q = 0; q < 4; ++q) st_f16x8(&As[a_row][a_col + q * 8], z);
            }
            if (Su == nullptr) {   // f16 weights (see hc.h): straight to LDS
                const uint4* wp = reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(Wu) + (size_t)gn * K + k0 + b_col);
                *reinterpret_cast<uint4*>(&Bs[b_row][b_col]) = wp[0];
                *reinterpret_cast<uint4*>(&Bs[b_row][b_col + 8]) = wp[1];
            } else {
            const _Float16 sch = *reinterpret_cast<const _Float16*>(&Su[(size_t)gn * 4 + kg]);
            const f16x2 sc2 = {sch, sch};
            const uint4 wv = *reinterpret_cast<const uint4*>(Wu + (size_t)gn * K + k0 + b_col);
            auto deq4 = [&](uint32_t u, _Float16* dst) {
                const uint32_t ux = u ^ 0x80808080u;
                const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
                const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
                f16x2 p0, p1;
                __builtin_memcpy(&p0, &b0, 4); __builtin_memcpy(&p1, &b1, 4);
                p0 = (p0 - off128) * sc2;
                p1 = (p1 - off128) * sc2;
                *reinterpret_cast<f16x2*>(dst) = p0;
                *reinterpret_cast<f16x2*>(dst + 2) = p1;
            };
            f16x8 r0, r1;
            deq4(wv.x, reinterpret_cast<_Float16*>(&r0));
            deq4(wv.y, reinterpret_cast<_Float16*>(&r0) + 4);
            deq4(wv.z, reinterpret_cast<_Float16*>(&r1));
            deq4(wv.w, reinterpret_cast<_Float16*>(&r1) + 4);
            st_f16x8(&Bs[b_row][b_col], r0);
            st_f16x8(&Bs[b_row][b_col + 8], r1);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a0 = ld_f16x16(&As[wm + lr][ks]);
                const f16x16 a1 = ld_f16x16(&As[wm + 16 + lr][ks]);
                const f16x16 b0 = ld_f16x16(&Bs[wn + lr][ks]);
                const f16x16 b1 = ld_f16x16(&Bs[wn + 16 + lr][ks]);
                g00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, g00);
                g01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, g01);
                g10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, g10);
                g11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, g11);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm0 = m0 + wm + 2 * i + lh;
            const int rm1 = rm0 + 16;
            if (rm0 < M) {
                const __half* x0 = xn + (size_t)rm0 * HD + s * NE;
                mix00[i] += __half2float(x0[cn0]) / (1.f + __expf(-g00[i]));
                mix01[i] += __half2float(x0[cn1]) / (1.f + __expf(-g01[i]));
            }
            if (rm1 < M) {
                const __half* x1 = xn + (size_t)rm1 * HD + s * NE;
                mix10[i] += __half2float(x1[cn0]) / (1.f + __expf(-g10[i]));
                mix11[i] += __half2float(x1[cn1]) / (1.f + __expf(-g11[i]));
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm0 = m0 + wm + 2 * i + lh;
        const int rm1 = rm0 + 16;
        if (rm0 < M) {
            mixed[(size_t)rm0 * NE + cn0] = mix00[i] * 0.25f;
            mixed[(size_t)rm0 * NE + cn1] = mix01[i] * 0.25f;
        }
        if (rm1 < M) {
            mixed[(size_t)rm1 * NE + cn0] = mix10[i] * 0.25f;
            mixed[(size_t)rm1 * NE + cn1] = mix11[i] * 0.25f;
        }
    }
}

// Generic transposed i8g64_t GEMM (kept for unit test): Y[M, N] = X[M, K] * Wt[K, Np] * alpha.
__global__ void __launch_bounds__(128) gemm_i8g64_t(
    const int8_t* __restrict__ Wt, const __half* __restrict__ St, int Np,
    const float* __restrict__ X, int xs,
    float* __restrict__ Y, int ys,
    int M, int N, int K, float alpha = 1.f) {
    constexpr int BM = 64, BN = 32, BK = 64, PAD = 8;
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;
    const int wn = (wave & 1) * 16;

    f32x8 c0 = {}, c1 = {};
    const int k_groups = K >> 6;
    const int a_row = tid >> 1, a_col = (tid & 1) << 5;
    const int gm = m0 + a_row;
    const bool m_ok = gm < M;
    const int b_k = tid >> 1, b_n = (tid & 1) << 4;

    for (int kg = 0; kg < k_groups; ++kg) {
        const int k0 = kg << 6;
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)gm * xs + k0 + a_col);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v0 = xp[2 * q], v1 = xp[2 * q + 1];
                st_f16x8(&As[a_row][a_col + q * 8],
                         f16x8{(_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                               (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w});
            }
        } else {
            const f16x8 z = {};
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&As[a_row][a_col + q * 8], z);
        }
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
            const f16x16 b  = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 a0 = ld_f16x16(&As[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&As[wm + 16 + lr][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, c1);
        }
        __syncthreads();
    }
    const int lc = lane & 15, lh = lane >> 4, cn = n0 + wn + lc;
    if (cn < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm0 = m0 + wm + 2 * i + lh;
            if (rm0 < M) Y[(size_t)rm0 * ys + cn] = c0[i] * alpha;
            if (rm0 + 16 < M) Y[(size_t)(rm0 + 16) * ys + cn] = c1[i] * alpha;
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
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 16;
    const int wn = (wave & 1) * 16;

    f32x8 c = {};
    const int row = tid >> 2, col = (tid & 3) << 4;
    const int gm = m0 + row, gn = n0 + row;
    const bool m_ok = gm < M, n_ok = gn < N;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)gm * xs + k0 + col);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float4 v0 = xp[2 * q], v1 = xp[2 * q + 1];
                st_f16x8(&As[row][col + q * 8],
                         f16x8{(_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                               (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w});
            }
        } else {
            const f16x8 z = {};
            st_f16x8(&As[row][col], z); st_f16x8(&As[row][col + 8], z);
        }
        if (n_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)gn * K + k0 + col);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 v = wp[q];
                st_f16x8(&Bs[row][col + q * 8],
                         f16x8{(_Float16)__uint_as_float(v.x << 16), (_Float16)__uint_as_float(v.x & 0xffff0000u),
                               (_Float16)__uint_as_float(v.y << 16), (_Float16)__uint_as_float(v.y & 0xffff0000u),
                               (_Float16)__uint_as_float(v.z << 16), (_Float16)__uint_as_float(v.z & 0xffff0000u),
                               (_Float16)__uint_as_float(v.w << 16), (_Float16)__uint_as_float(v.w & 0xffff0000u)});
            }
        } else {
            const f16x8 z = {};
            st_f16x8(&Bs[row][col], z); st_f16x8(&Bs[row][col + 8], z);
        }
        __syncthreads();
        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 a = ld_f16x16(&As[wm + lr][ks]);
            const f16x16 b = ld_f16x16(&Bs[wn + lr][ks]);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        __syncthreads();
    }
    const int lc = lane & 15, lh = lane >> 4, cn = n0 + wn + lc;
    if (cn < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = m0 + wm + 2 * i + lh;
            if (rm < M) Y[(size_t)rm * ys + cn] = c[i];
        }
    }
}

}  // namespace scoria::pf
