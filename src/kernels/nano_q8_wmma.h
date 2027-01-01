#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace scoria::nano {

struct DecodeProjection {
    const int4* codes;
    const _Float16* scales;
    float* dest;
    int rows, stride;
};

template<int Count> struct ProjectionGroup {
    DecodeProjection matrices[Count];
};

__device__ __forceinline__ float d_act(float v) {
    if (v <= 0.0f) return 0.0f;
    float t = 16.0f * tanhf(v * 0.0625f);
    return t * t;
}

// gfx1100 wave32 WMMA prefill. Same input precision as q8_rows but a
// different FP32 reduction order; not bit-identical to scalar decode.
//   - Q8_0 int8_t codes in [-128, 127] are converted bit-exactly to _Float16 integers
//     via XOR 0x80 + v_perm_b32(0x64) - 1152.0h (no scale multiplication in FP16, so
//     weights never lose mantissa bits or underflow FP16 subnormals).
//   - Input activations X are rounded to _Float16 with __float22half2_rn.
//   - Each 32-element Q8_0 block runs two wave32 FP16->FP32 WMMAs into a fresh FP32
//     block accumulator, then scales by the exact promoted FP32 block scale and
//     accumulates into the persistent FP32 output accumulator with fmaf.
//   - Deterministic fixed K-block order, no atomics.

using q8_f16x2  = _Float16 __attribute__((ext_vector_type(2)));
using q8_f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using q8_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using q8_f32x8  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q8_f16x16 q8_ld_f16x16(const _Float16* p) {
    const q8_f16x8 lo = *reinterpret_cast<const q8_f16x8*>(p);
    const q8_f16x8 hi = *reinterpret_cast<const q8_f16x8*>(p + 8);
    return q8_f16x16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                     hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

// Bit-exact int8_t[8] -> _Float16[8] (all integers in [-128, 127] are exact in FP16).
__device__ __forceinline__ q8_f16x8 q8_dequant_exact_8(uint32_t u0, uint32_t u1) {
    constexpr q8_f16x2 kOff = {(_Float16)1152.0f, (_Float16)1152.0f};
    const uint32_t x0 = u0 ^ 0x80808080u;
    const uint32_t x1 = u1 ^ 0x80808080u;
    const uint32_t b0 = __builtin_amdgcn_perm(0x64646464u, x0, 0x04010400u);
    const uint32_t b1 = __builtin_amdgcn_perm(0x64646464u, x0, 0x04030402u);
    const uint32_t b2 = __builtin_amdgcn_perm(0x64646464u, x1, 0x04010400u);
    const uint32_t b3 = __builtin_amdgcn_perm(0x64646464u, x1, 0x04030402u);
    q8_f16x2 p0, p1, p2, p3;
    __builtin_memcpy(&p0, &b0, 4);
    __builtin_memcpy(&p1, &b1, 4);
    __builtin_memcpy(&p2, &b2, 4);
    __builtin_memcpy(&p3, &b3, 4);
    p0 -= kOff;
    p1 -= kOff;
    p2 -= kOff;
    p3 -= kOff;
    return q8_f16x8{p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]};
}

// Computes Y[m0:m0+BM, n0:n0+BN] = X[m0:m0+BM, K] * W[n0:n0+BN, K]^T.
// Preconditions (enforced by host launchers):
//   - K > 0, (K & 63) == 0, N > 0, M > 0, (stride == 0 || stride >= N)
//   - codes 16B-aligned, scales 4B-aligned, x 16B-aligned
//   - non-null codes/scales/x/y (and res if ADD_RES, y_copy if COPY_OUT)
template <int BM, int BN, int WM_TILES, int WN_TILES,
          bool APPLY_ACT, bool ADD_RES, bool COPY_OUT>
__device__ __forceinline__ void q8_wmma_tile(
    int n0, int m0,
    const int4* __restrict__ codes,
    const _Float16* __restrict__ scales,
    const float* __restrict__ x,
    int M, int N, int K,
    const float* __restrict__ res,
    float* __restrict__ y,
    float* __restrict__ y_copy,
    int stride) {
#if defined(__gfx1100__)
    constexpr int BK = 64;
    constexpr int PAD = 8; // 72 _Float16 = 144 B (16B-aligned rows, conflict-free 8-lane ds_read_b128)
    constexpr int NBLK_TILE = BK / 32; // 2 Q8_0 blocks per K-tile
    constexpr int WAVES_M = BM / (WM_TILES * 16);
    constexpr int WAVES_N = BN / (WN_TILES * 16);
    constexpr int THREADS = WAVES_M * WAVES_N * 32;

    constexpr int A_THREADS_PER_ROW = 8; // 8 * 8 floats = 64 floats = BK
    constexpr int A_ROW_STEP = THREADS / A_THREADS_PER_ROW;
    constexpr int A_ITERS = BM / A_ROW_STEP;

    constexpr int B_THREADS_PER_ROW = 4; // 4 * 16 B = 64 B = BK int8 codes
    constexpr int B_ROW_STEP = THREADS / B_THREADS_PER_ROW;
    constexpr int B_ITERS = BN / B_ROW_STEP;

    static_assert(BM % (WM_TILES * 16) == 0);
    static_assert(BN % (WN_TILES * 16) == 0);
    static_assert((WM_TILES == 1 && WN_TILES == 1) || (WM_TILES == 2 && WN_TILES == 2));
    static_assert(THREADS % A_THREADS_PER_ROW == 0 && BM % A_ROW_STEP == 0);
    static_assert(THREADS % B_THREADS_PER_ROW == 0 && BN % B_ROW_STEP == 0);
    static_assert(BN <= THREADS);

    __shared__ __align__(16) _Float16 As[BM][BK + PAD];
    __shared__ __align__(16) _Float16 Bs[BN][BK + PAD];
    __shared__ __align__(16) float    Ss[BN][NBLK_TILE];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane & 15;
    const int wm = (wave / WAVES_N) * (WM_TILES * 16);
    const int wn = (wave % WAVES_N) * (WN_TILES * 16);

    const int a_row0 = tid >> 3;
    const int a_col = (tid & 7) << 3;
    const int b_row0 = tid >> 2;
    const int b_col = (tid & 3) << 4;

    const size_t n_half = (size_t)(K >> 4);
    const size_t n_blk = (size_t)(K >> 5);
    const int k_passes = K >> 6;

    q8_f32x8 c[WM_TILES][WN_TILES];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c[mi][ni] = q8_f32x8{};
        }
    }

    auto prefetch_b = [&](int kg, uint4 (&wv)[B_ITERS], uint32_t& s2) {
        const size_t k_int4 = (size_t)kg << 2;
        const size_t blk0 = (size_t)kg << 1;
        #pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            const int gn = n0 + b_row0 + bi * B_ROW_STEP;
            if (gn < N) {
                const int4 iv = codes[(size_t)gn * n_half + k_int4 + (size_t)(tid & 3)];
                __builtin_memcpy(&wv[bi], &iv, 16);
            } else {
                wv[bi] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < BN && (n0 + tid) < N) {
            s2 = *reinterpret_cast<const uint32_t*>(scales + (size_t)(n0 + tid) * n_blk + blk0);
        } else {
            s2 = 0u;
        }
    };

    uint4 wv[B_ITERS];
    uint32_t s2 = 0u;
    if (k_passes > 0) prefetch_b(0, wv, s2);

    for (int kg = 0; kg < k_passes; ++kg) {
        const int k0 = kg << 6;

        #pragma unroll
        for (int ai = 0; ai < A_ITERS; ++ai) {
            const int ar = a_row0 + ai * A_ROW_STEP;
            const int gm = m0 + ar;
            if (gm < M) {
                const float4* xp = reinterpret_cast<const float4*>(
                    x + (size_t)gm * (size_t)K + (size_t)(k0 + a_col));
                const float4 v0 = xp[0];
                const float4 v1 = xp[1];
                const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                uint4 pk;
                __builtin_memcpy(&pk.x, &h0, 4);
                __builtin_memcpy(&pk.y, &h1, 4);
                __builtin_memcpy(&pk.z, &h2, 4);
                __builtin_memcpy(&pk.w, &h3, 4);
                *reinterpret_cast<uint4*>(&As[ar][a_col]) = pk;
            } else {
                *reinterpret_cast<uint4*>(&As[ar][a_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int bi = 0; bi < B_ITERS; ++bi) {
            const int br = b_row0 + bi * B_ROW_STEP;
            const uint4 v = wv[bi];
            *reinterpret_cast<q8_f16x8*>(&Bs[br][b_col])     = q8_dequant_exact_8(v.x, v.y);
            *reinterpret_cast<q8_f16x8*>(&Bs[br][b_col + 8]) = q8_dequant_exact_8(v.z, v.w);
        }

        if (tid < BN) {
            __half2 h2;
            __builtin_memcpy(&h2, &s2, 4);
            const float2 f2 = __half22float2(h2);
            Ss[tid][0] = f2.x;
            Ss[tid][1] = f2.y;
        }
        __syncthreads();

        uint4 nwv[B_ITERS];
        uint32_t ns2 = 0u;
        if (kg + 1 < k_passes) prefetch_b(kg + 1, nwv, ns2);

        #pragma unroll
        for (int b = 0; b < NBLK_TILE; ++b) {
            const int ks = b * 32;
            if constexpr (WM_TILES == 1 && WN_TILES == 1) {
                const float s0 = Ss[wn + lr][b];
                const q8_f16x16 a0 = q8_ld_f16x16(&As[wm + lr][ks]);
                const q8_f16x16 a1 = q8_ld_f16x16(&As[wm + lr][ks + 16]);
                const q8_f16x16 b0 = q8_ld_f16x16(&Bs[wn + lr][ks]);
                const q8_f16x16 b1 = q8_ld_f16x16(&Bs[wn + lr][ks + 16]);
                q8_f32x8 t = {};
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, t);
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, t);
                #pragma unroll
                for (int i = 0; i < 8; ++i) c[0][0][i] = fmaf(t[i], s0, c[0][0][i]);
            } else {
                // 2x2 snake order: (0,0) -> (0,1) -> (1,1) -> (1,0), reusing loaded A/B fragments.
                const float s0 = Ss[wn + lr][b];
                const float s1 = Ss[wn + 16 + lr][b];
                const q8_f16x16 a00 = q8_ld_f16x16(&As[wm + lr][ks]);
                const q8_f16x16 a01 = q8_ld_f16x16(&As[wm + lr][ks + 16]);
                const q8_f16x16 b00 = q8_ld_f16x16(&Bs[wn + lr][ks]);
                const q8_f16x16 b01 = q8_ld_f16x16(&Bs[wn + lr][ks + 16]);
                q8_f32x8 t = {};
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a00, b00, t);
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a01, b01, t);
                #pragma unroll
                for (int i = 0; i < 8; ++i) c[0][0][i] = fmaf(t[i], s0, c[0][0][i]);

                const q8_f16x16 b10 = q8_ld_f16x16(&Bs[wn + 16 + lr][ks]);
                const q8_f16x16 b11 = q8_ld_f16x16(&Bs[wn + 16 + lr][ks + 16]);
                t = q8_f32x8{};
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a00, b10, t);
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a01, b11, t);
                #pragma unroll
                for (int i = 0; i < 8; ++i) c[0][1][i] = fmaf(t[i], s1, c[0][1][i]);

                const q8_f16x16 a10 = q8_ld_f16x16(&As[wm + 16 + lr][ks]);
                const q8_f16x16 a11 = q8_ld_f16x16(&As[wm + 16 + lr][ks + 16]);
                t = q8_f32x8{};
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a10, b10, t);
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a11, b11, t);
                #pragma unroll
                for (int i = 0; i < 8; ++i) c[1][1][i] = fmaf(t[i], s1, c[1][1][i]);

                t = q8_f32x8{};
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a10, b00, t);
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a11, b01, t);
                #pragma unroll
                for (int i = 0; i < 8; ++i) c[1][0][i] = fmaf(t[i], s0, c[1][0][i]);
            }
        }

        if (kg + 1 < k_passes) {
            #pragma unroll
            for (int bi = 0; bi < B_ITERS; ++bi) wv[bi] = nwv[bi];
            s2 = ns2;
            __syncthreads();
        }
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const size_t out_stride = (size_t)(stride ? stride : N);
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int cn = n0 + wn + ni * 16 + lc;
        if (cn >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rm = m0 + wm + mi * 16 + 2 * i + lh;
                if (rm >= M) continue;
                const size_t idx = (size_t)rm * out_stride + (size_t)cn;
                float v = c[mi][ni][i];
                if constexpr (APPLY_ACT) v = d_act(v);
                if constexpr (ADD_RES) v += res[idx];
                y[idx] = v;
                if constexpr (COPY_OUT) y_copy[idx] = v;
            }
        }
    }
#else
    (void)n0; (void)m0; (void)codes; (void)scales; (void)x;
    (void)M; (void)N; (void)K; (void)res; (void)y; (void)y_copy; (void)stride;
#endif
}

template <int BM, int BN, int WM_TILES, int WN_TILES,
          bool APPLY_ACT, bool ADD_RES, bool COPY_OUT>
__global__ void __launch_bounds__((BM / (WM_TILES * 16)) * (BN / (WN_TILES * 16)) * 32)
k_q8_wmma(
    const int4* __restrict__ codes,
    const _Float16* __restrict__ scales,
    const float* __restrict__ x,
    int M, int N, int K,
    const float* __restrict__ res,
    float* __restrict__ y,
    float* __restrict__ y_copy,
    int stride) {
    q8_wmma_tile<BM, BN, WM_TILES, WN_TILES, APPLY_ACT, ADD_RES, COPY_OUT>(
        (int)blockIdx.x * BN, (int)blockIdx.y * BM,
        codes, scales, x, M, N, K, res, y, y_copy, stride);
}

// Grouped input projection kernel: each matrix receives ceil(m.rows / BN) dedicated
// X-blocks so a workgroup never crosses a matrix boundary (safe for non-multiples of BN,
// such as ssm_alpha=24 and ssm_beta=72).
template <int BM, int BN, int WM_TILES, int WN_TILES, int Count>
__global__ void __launch_bounds__((BM / (WM_TILES * 16)) * (BN / (WN_TILES * 16)) * 32)
k_q8_wmma_group(const float* __restrict__ x, int M, int K, ProjectionGroup<Count> group) {
    int bx = (int)blockIdx.x;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const auto m = group.matrices[i];
        const int nb = (m.rows + BN - 1) / BN;
        if (bx < nb) {
            q8_wmma_tile<BM, BN, WM_TILES, WN_TILES, false, false, false>(
                bx * BN, (int)blockIdx.y * BM,
                m.codes, m.scales, x, M, m.rows, K,
                nullptr, m.dest, nullptr, m.stride);
            return;
        }
        bx -= nb;
    }
}

template <bool APPLY_ACT, bool ADD_RES, bool COPY_OUT>
inline bool can_use_q8_wmma(const int4* codes, const _Float16* scales,
                            const float* x, const float* res,
                            const float* y, const float* y_copy,
                            int N, int K, int rows, int stride) {
    if (rows < 16 || N <= 0 || K <= 0 || (K & 63) != 0) return false;
    if (stride != 0 && stride < N) return false;
    if (!codes || !scales || !x || !y) return false;
    if (((uintptr_t)codes & 15u) != 0 || ((uintptr_t)scales & 3u) != 0 ||
        ((uintptr_t)x & 15u) != 0 || ((uintptr_t)y & 3u) != 0) return false;
    if constexpr (ADD_RES) {
        if (!res || ((uintptr_t)res & 3u) != 0) return false;
    }
    if constexpr (COPY_OUT) {
        if (!y_copy || ((uintptr_t)y_copy & 3u) != 0) return false;
    }
    return true;
}

template <int Count>
inline bool can_use_q8_wmma_group(const ProjectionGroup<Count>& group,
                                  const float* x, int rows, int K) {
    if (rows < 16 || K <= 0 || (K & 63) != 0 || !x || ((uintptr_t)x & 15u) != 0)
        return false;
    for (int i = 0; i < Count; ++i) {
        const auto& m = group.matrices[i];
        if (m.rows <= 0 || !m.codes || !m.scales || !m.dest) return false;
        if (m.stride != 0 && m.stride < m.rows) return false;
        if (((uintptr_t)m.codes & 15u) != 0 || ((uintptr_t)m.scales & 3u) != 0 ||
            ((uintptr_t)m.dest & 3u) != 0) return false;
    }
    return true;
}

template <bool APPLY_ACT, bool ADD_RES, bool COPY_OUT>
inline bool launch_q8_wmma(const int4* codes, const _Float16* scales,
                           const float* x, int N, int K, int rows,
                           const float* res, float* y, float* y_copy,
                           int stride, hipStream_t st) {
    if (!can_use_q8_wmma<APPLY_ACT, ADD_RES, COPY_OUT>(
            codes, scales, x, res, y, y_copy, N, K, rows, stride))
        return false;
    if (rows < 32) {
        constexpr int BM = 16, BN = 32;
        k_q8_wmma<BM, BN, 1, 1, APPLY_ACT, ADD_RES, COPY_OUT>
            <<<dim3((N + BN - 1) / BN, (rows + BM - 1) / BM), 64, 0, st>>>(
                codes, scales, x, rows, N, K, res, y, y_copy, stride);
    } else if ((rows >= 64 && N >= 8192) ||
               (rows >= 128 && N >= 4096) ||
               (rows >= 256 && N >= 3072)) {
        constexpr int BM = 64, BN = 64;
        k_q8_wmma<BM, BN, 2, 2, APPLY_ACT, ADD_RES, COPY_OUT>
            <<<dim3((N + BN - 1) / BN, (rows + BM - 1) / BM), 128, 0, st>>>(
                codes, scales, x, rows, N, K, res, y, y_copy, stride);
    } else {
        constexpr int BM = 32, BN = 32;
        k_q8_wmma<BM, BN, 1, 1, APPLY_ACT, ADD_RES, COPY_OUT>
            <<<dim3((N + BN - 1) / BN, (rows + BM - 1) / BM), 128, 0, st>>>(
                codes, scales, x, rows, N, K, res, y, y_copy, stride);
    }
    return true;
}

template <int Count>
inline bool launch_q8_wmma_group(const ProjectionGroup<Count>& group,
                                 const float* x, int rows, hipStream_t st) {
    constexpr int kEmb = 3072;
    if (!can_use_q8_wmma_group(group, x, rows, kEmb)) return false;
    constexpr int BN = 32;
    int blocks_n = 0;
    for (int i = 0; i < Count; ++i)
        blocks_n += (group.matrices[i].rows + BN - 1) / BN;
    if (blocks_n <= 0) return false;
    if (rows < 32) {
        constexpr int BM = 16;
        k_q8_wmma_group<BM, BN, 1, 1, Count>
            <<<dim3(blocks_n, (rows + BM - 1) / BM), 64, 0, st>>>(
                x, rows, kEmb, group);
    } else {
        constexpr int BM = 32;
        k_q8_wmma_group<BM, BN, 1, 1, Count>
            <<<dim3(blocks_n, (rows + BM - 1) / BM), 128, 0, st>>>(
                x, rows, kEmb, group);
    }
    return true;
}

} // namespace scoria::nano
