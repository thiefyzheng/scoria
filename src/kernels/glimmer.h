// Hand-tuned gfx1100 (RDNA 3) HIP kernels for Muse Glimmer 1.5 (dense 30B GQA + gated attn + SwiGLU).
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace scoria::glimmer {

// Retain extra history for short rewinds across tool calls. The logical
// attention window remains swa; only physical KV addressing uses the guard.
inline constexpr int rewind_guard = 4096;

using h2_t   = _Float16 __attribute__((ext_vector_type(2)));
using f16x2  = _Float16 __attribute__((ext_vector_type(2)));
using f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8  = float    __attribute__((ext_vector_type(8)));

enum MatFmt : int { MF_Q4K = 0, MF_Q5K = 1, MF_Q6K = 2, MF_I8G64 = 3 };

struct Mat {
    const uint8_t* c  = nullptr;   // codes (uint8_t or int8_t)
    const uint8_t* hd = nullptr;   // superblock headers (q4k/q5k/q6k)
    const uint8_t* hb = nullptr;   // high bits (q5k/q6k)
    const __half*  d  = nullptr;   // superblock scale (q6k) or group scale (i8g64)
    int N = 0, K = 0;
    MatFmt fmt = MF_Q4K;
};

__device__ __forceinline__ void st_f16x8(_Float16* p, f16x8 v) {
    uint4 u;
    __builtin_memcpy(&u, &v, 16);
    *reinterpret_cast<uint4*>(p) = u;
}

__device__ __forceinline__ f16x16 ld_f16x16(const _Float16* p) {
    const uint4 u0 = *reinterpret_cast<const uint4*>(p);
    const uint4 u1 = *reinterpret_cast<const uint4*>(p + 8);
    f16x16 v;
    __builtin_memcpy(&v, &u0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &u1, 16);
    return v;
}

// ============================================================================
// 1. Input preparation for M=1 GEMV: float[K] -> h2_t[K/2] + float xs[K/32]
// ============================================================================
static __global__ void __launch_bounds__(256) prep_x_h2(
    const float* __restrict__ x, h2_t* __restrict__ xh, float* __restrict__ xs, int K) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g * 32 >= K) return;
    const float v = x[g * 32 + lane];
    float s = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if (lane == 0) xs[g] = s;
    const float v1 = __shfl_xor(v, 1, 32);
    if ((lane & 1) == 0) {
        xh[g * 16 + (lane >> 1)] = h2_t{(_Float16)v, (_Float16)v1};
    }
}

// ============================================================================
// 2. Fast M=1 GEMV for Q4_K / Q5_K / Q6_K / I8G64 (2 rows per wave, 8 waves/block)
// ============================================================================
using v4i_t = int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ld_nt_u4(const void* p) {
    v4i_t v = __builtin_nontemporal_load(reinterpret_cast<const v4i_t*>(p));
    uint4 u;
    __builtin_memcpy(&u, &v, 16);
    return u;
}

template <int FMT>
__device__ __forceinline__ float dot_group_32(
    const Mat& m, size_t row, int g, const h2_t* __restrict__ xh16, float xsg) {
    if constexpr (FMT == MF_Q4K || FMT == MF_Q5K) {
        const uint4 cv = ld_nt_u4(m.c + row * (size_t)(m.K >> 1) + (size_t)g * 16);
        const uint32_t hb = (FMT == MF_Q5K)
                                ? __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(m.hb + row * (size_t)(m.K >> 3)) + g)
                                : 0u;
        const uint4 hd = ld_nt_u4(m.hd + (row * (size_t)(m.K >> 8) + (g >> 3)) * 16);
        const int j = g & 7;
        const int sh = 8 * (j & 3);
        const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
        uint32_t sc, mn;
        if (j < 4) { sc = b0 & 63u; mn = b1 & 63u; }
        else       { sc = (b2 & 15u) | ((b0 >> 6) << 4); mn = (b2 >> 4) | ((b1 >> 6) << 4); }
        __half dh, dm;
        const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
        __builtin_memcpy(&dh, &xd, 2);
        __builtin_memcpy(&dm, &xm, 2);
        const float a = __half2float(dh) * (float)sc;
        const float b = __half2float(dm) * (float)mn;

        const uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
        const h2_t off = {(_Float16)1024.f, (_Float16)1024.f};
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            const uint32_t h8 = hb >> (8 * w);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo = (u >> (8 * k)) & 0x0fu;
                uint32_t hi = (u >> (8 * k + 4)) & 0x0fu;
                if constexpr (FMT == MF_Q5K) {
                    lo |= ((h8 >> (2 * k)) & 1u) << 4;
                    hi |= ((h8 >> (2 * k + 1)) & 1u) << 4;
                }
                const uint32_t pk = lo | (hi << 16) | 0x64006400u;
                h2_t q;
                __builtin_memcpy(&q, &pk, 4);
                acc = __builtin_amdgcn_fdot2(q - off, xh16[4 * w + k], acc, false);
            }
        }
        return a * acc - b * xsg;
    } else if constexpr (FMT == MF_Q6K) {
        const uint4 cv = ld_nt_u4(m.c + row * (size_t)(m.K >> 1) + (size_t)g * 16);
        const uint2 hbv = reinterpret_cast<const uint2*>(m.hb + row * (size_t)(m.K >> 2))[g];
        const size_t sb = row * (size_t)(m.K >> 8) + (g >> 3);
        const uint16_t sc = *reinterpret_cast<const uint16_t*>(m.hd + sb * 16 + 2 * (g & 7));
        const float d = __half2float(m.d[sb]);
        const float a0 = d * (float)(int8_t)(sc & 255u);
        const float a1 = d * (float)(int8_t)(sc >> 8);
        const uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
        const h2_t off = {(_Float16)1056.f, (_Float16)1056.f};
        float lo_acc = 0.f, hi_acc = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            const uint32_t h0 = hbv.x >> (8 * w);
            const uint32_t h1 = hbv.y >> (8 * w);
            float tmp = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo = ((u >> (8 * k)) & 0x0fu) | (((h0 >> (2 * k)) & 1u) << 4) | (((h1 >> (2 * k)) & 1u) << 5);
                uint32_t hi = ((u >> (8 * k + 4)) & 0x0fu) | (((h0 >> (2 * k + 1)) & 1u) << 4) | (((h1 >> (2 * k + 1)) & 1u) << 5);
                const uint32_t pk = lo | (hi << 16) | 0x64006400u;
                h2_t q;
                __builtin_memcpy(&q, &pk, 4);
                tmp = __builtin_amdgcn_fdot2(q - off, xh16[4 * w + k], tmp, false);
            }
            if (w < 2) lo_acc += tmp; else hi_acc += tmp;
        }
        return a0 * lo_acc + a1 * hi_acc;
    } else {
        // MF_I8G64: 32 int8 weights = half of a 64-weight scale group
        const uint4 v0 = ld_nt_u4(m.c + row * (size_t)m.K + (size_t)g * 32);
        const uint4 v1 = ld_nt_u4(m.c + row * (size_t)m.K + (size_t)g * 32 + 16);
        const float sc = __half2float(m.d[row * (size_t)(m.K >> 6) + (g >> 1)]);
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const h2_t off = {(_Float16)1152.f, (_Float16)1152.f};
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t ux = ws[w] ^ 0x80808080u;
            const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
            const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
            h2_t q0, q1;
            __builtin_memcpy(&q0, &b0, 4);
            __builtin_memcpy(&q1, &b1, 4);
            acc = __builtin_amdgcn_fdot2(q0 - off, xh16[2 * w], acc, false);
            acc = __builtin_amdgcn_fdot2(q1 - off, xh16[2 * w + 1], acc, false);
        }
        return sc * acc;
    }
}

// One wave per Q4_K output row. Each lane handles 32 consecutive
// activations and their packed weights, with a single reduction at the end.
static __global__ void __launch_bounds__(128) gemv_q4k(
    Mat m, const h2_t* __restrict__ xh, const float* __restrict__ xs, float* __restrict__ y) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m.N) return;
    const int ng = m.K >> 5;
    const uint32_t c_base = (uint32_t)row * (m.K >> 1);
    const uint32_t h_base = (uint32_t)row * (m.K >> 8) * 16;
    const h2_t off = {(_Float16)1024.f, (_Float16)1024.f};
    float sum = 0.f;
    for (int g = lane; g < ng; g += 32) {
        const uint4 cv = ld_nt_u4(m.c + (c_base + g * 16));
        const uint4 hd = ld_nt_u4(m.hd + (h_base + (g >> 3) * 16));
        h2_t xv[16];
        const uint4* xp = reinterpret_cast<const uint4*>(xh + g * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = xp[i];
            __builtin_memcpy(xv + 4 * i, &v, 16);
        }
        const int j = g & 7;
        const int sh = 8 * (j & 3);
        const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
        const uint32_t sc = j < 4 ? b0 & 63u : (b2 & 15u) | ((b0 >> 6) << 4);
        const uint32_t mn = j < 4 ? b1 & 63u : (b2 >> 4) | ((b1 >> 6) << 4);
        __half dh, dm;
        const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
        __builtin_memcpy(&dh, &xd, 2);
        __builtin_memcpy(&dm, &xm, 2);
        const float a = __half2float(dh) * (float)sc;
        const float b = __half2float(dm) * (float)mn;
        const uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // Place each nibble in the mantissa of one half of a packed pair.
                const uint32_t pair = __builtin_amdgcn_perm(u >> 4, u, 0x0c040c00u + k * 0x10001u);
                const uint32_t pk = (pair & 0x000f000fu) | 0x64006400u;
                h2_t q;
                __builtin_memcpy(&q, &pk, 4);
                acc = __builtin_amdgcn_fdot2(q - off, xv[4 * w + k], acc, false);
            }
        }
        sum += a * acc - b * xs[g];
    }
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) sum += __shfl_xor(sum, shift, 32);
    if (lane == 0) y[row] = sum;
}

template <int FMT>
__global__ void __launch_bounds__(256) gemv_mat(
    Mat m, const h2_t* __restrict__ xh, const float* __restrict__ xs, float* __restrict__ y) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    const int r1 = r0 + 1;
    if (r0 >= m.N) return;
    const bool has1 = r1 < m.N;
    const int ng = m.K >> 5;
    float s0 = 0.f, s1 = 0.f;
    for (int g = lane; g < ng; g += 32) {
        // Load 16 h2_t (64 bytes) once, reuse across 2 rows
        h2_t xv[16];
        const uint4* xp = reinterpret_cast<const uint4*>(xh + g * 16);
        uint4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
        __builtin_memcpy(&xv[0],  &a0, 16);
        __builtin_memcpy(&xv[4],  &a1, 16);
        __builtin_memcpy(&xv[8],  &a2, 16);
        __builtin_memcpy(&xv[12], &a3, 16);
        const float xsg = xs[g];
        s0 += dot_group_32<FMT>(m, (size_t)r0, g, xv, xsg);
        if (has1) s1 += dot_group_32<FMT>(m, (size_t)r1, g, xv, xsg);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor(s0, off, 32);
        s1 += __shfl_xor(s1, off, 32);
    }
    if (lane == 0) {
        y[r0] = s0;
        if (has1) y[r1] = s1;
    }
}

// ============================================================================
// 3. WMMA GEMM for M >= 2 (dequant 32 weights -> LDS f16, v_wmma_f32_16x16x16_f16)
// ============================================================================
template <int FMT>
__device__ __forceinline__ void unpack_k_group(uint4 cv, uint4 hd, uint32_t hb, int g, _Float16* dst) {
    const int jg = g & 7;
    const int sh = 8 * (jg & 3);
    const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
    uint32_t sc, mn;
    if (jg < 4) { sc = b0 & 63u; mn = b1 & 63u; }
    else        { sc = (b2 & 15u) | ((b0 >> 6) << 4); mn = (b2 >> 4) | ((b1 >> 6) << 4); }
    __half dh, dm;
    const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
    __builtin_memcpy(&dh, &xd, 2);
    __builtin_memcpy(&dm, &xm, 2);
    const _Float16 af = (_Float16)(__half2float(dh) * (float)sc);
    const _Float16 mf = (_Float16)(__half2float(dm) * (float)mn);
    const f16x2 a2 = {af, af}, m2 = {mf, mf}, off = {(_Float16)1024.f, (_Float16)1024.f};
    const uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = words[j];
        const uint32_t h8 = hb >> (8 * j);
        f16x2 p[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lo = (u >> (8 * k)) & 0x0fu;
            uint32_t hi = (u >> (8 * k + 4)) & 0x0fu;
            if constexpr (FMT == MF_Q5K) {
                lo |= ((h8 >> (2 * k)) & 1u) << 4;
                hi |= ((h8 >> (2 * k + 1)) & 1u) << 4;
            }
            const uint32_t pk = lo | (hi << 16) | 0x64006400u;
            f16x2 q;
            __builtin_memcpy(&q, &pk, 4);
            p[k] = (q - off) * a2 - m2;
        }
        st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
    }
}

__device__ __forceinline__ void unpack_q4k_16_raw(uint2 cv, uint4 hd, int g, f16x8& out0, f16x8& out1) {
    const int jg = g & 7;
    const int sh = 8 * (jg & 3);
    const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
    uint32_t sc, mn;
    if (jg < 4) { sc = b0 & 63u; mn = b1 & 63u; }
    else        { sc = (b2 & 15u) | ((b0 >> 6) << 4); mn = (b2 >> 4) | ((b1 >> 6) << 4); }
    __half dh, dm;
    const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
    __builtin_memcpy(&dh, &xd, 2);
    __builtin_memcpy(&dm, &xm, 2);
    const _Float16 af = (_Float16)(__half2float(dh) * (float)sc);
    const _Float16 mf = (_Float16)(__half2float(dm) * (float)mn);
    const f16x2 a2 = {af, af}, m2 = {mf, mf}, off = {(_Float16)1024.f, (_Float16)1024.f};
    f16x8* outs[2] = {&out0, &out1};
    const uint32_t words[2] = {cv.x, cv.y};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const uint32_t us = u >> 4;
        f16x2 p[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t pk = (__builtin_amdgcn_perm(us, u, 0x0c040c00u + k * 0x10001u) & 0x000f000fu) | 0x64006400u;
            f16x2 q;
            __builtin_memcpy(&q, &pk, 4);
            p[k] = (q - off) * a2 - m2;
        }
        *outs[j] = f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]};
    }
}

__device__ __forceinline__ void unpack_q4k_16(uint2 cv, uint4 hd, int g, _Float16* dst) {
    f16x8 out0, out1;
    unpack_q4k_16_raw(cv, hd, g, out0, out1);
    st_f16x8(dst, out0);
    st_f16x8(dst + 8, out1);
}

template <int FMT>
__device__ __forceinline__ void dequant32_to_f16(const Mat& m, size_t row, int g, _Float16* dst) {
    if constexpr (FMT == MF_Q4K || FMT == MF_Q5K) {
        const uint4 cv = *reinterpret_cast<const uint4*>(m.c + row * (size_t)(m.K >> 1) + (size_t)g * 16);
        const uint32_t hb = (FMT == MF_Q5K)
                                ? reinterpret_cast<const uint32_t*>(m.hb + row * (size_t)(m.K >> 3))[g]
                                : 0u;
        const uint4 hd = *reinterpret_cast<const uint4*>(m.hd + (row * (size_t)(m.K >> 8) + (g >> 3)) * 16);
        unpack_k_group<FMT>(cv, hd, hb, g, dst);
    } else if constexpr (FMT == MF_Q6K) {
        const uint4 cv = *reinterpret_cast<const uint4*>(m.c + row * (size_t)(m.K >> 1) + (size_t)g * 16);
        const uint2 hbv = reinterpret_cast<const uint2*>(m.hb + row * (size_t)(m.K >> 2))[g];
        const size_t sb = row * (size_t)(m.K >> 8) + (g >> 3);
        const uint16_t sc = *reinterpret_cast<const uint16_t*>(m.hd + sb * 16 + 2 * (g & 7));
        const float d = __half2float(m.d[sb]);
        const _Float16 a0 = (_Float16)(d * (float)(int8_t)(sc & 255u));
        const _Float16 a1 = (_Float16)(d * (float)(int8_t)(sc >> 8));
        const f16x2 off = {(_Float16)1056.f, (_Float16)1056.f};
        const uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const f16x2 a2 = (j < 2) ? f16x2{a0, a0} : f16x2{a1, a1};
            const uint32_t u = words[j];
            const uint32_t h0 = hbv.x >> (8 * j);
            const uint32_t h1 = hbv.y >> (8 * j);
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo = ((u >> (8 * k)) & 0x0fu) | (((h0 >> (2 * k)) & 1u) << 4) | (((h1 >> (2 * k)) & 1u) << 5);
                uint32_t hi = ((u >> (8 * k + 4)) & 0x0fu) | (((h0 >> (2 * k + 1)) & 1u) << 4) | (((h1 >> (2 * k + 1)) & 1u) << 5);
                const uint32_t pk = lo | (hi << 16) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &pk, 4);
                p[k] = (q - off) * a2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else {
        const uint4 v0 = *reinterpret_cast<const uint4*>(m.c + row * (size_t)m.K + (size_t)g * 32);
        const uint4 v1 = *reinterpret_cast<const uint4*>(m.c + row * (size_t)m.K + (size_t)g * 32 + 16);
        const _Float16 sch = *reinterpret_cast<const _Float16*>(&m.d[row * (size_t)(m.K >> 6) + (g >> 1)]);
        const f16x2 sc2 = {sch, sch}, off = {(_Float16)1152.f, (_Float16)1152.f};
        const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            f16x2 p[4];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t ux = ws[2 * j + q] ^ 0x80808080u;
                const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
                const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
                f16x2 q0, q1;
                __builtin_memcpy(&q0, &b0, 4);
                __builtin_memcpy(&q1, &b1, 4);
                p[2 * q]     = (q0 - off) * sc2;
                p[2 * q + 1] = (q1 - off) * sc2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    }
}

// ============================================================================
// 3b. XOR-swizzled 128x128x64 Q4_K Prefill GEMM & Fused GLU (gfx1100)
// ============================================================================
__device__ __forceinline__ int pf_xor8(int row, int vec) {
    return vec ^ (row & 7);
}

__device__ __forceinline__ f16x16 pf_read16(const f16x8* row, int r, int ks) {
    const f16x8 lo = row[pf_xor8(r, 2 * ks)];
    const f16x8 hi = row[pf_xor8(r, 2 * ks + 1)];
    f16x16 v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i]     = lo[i];
        v[i + 8] = hi[i];
    }
    return v;
}

__device__ __forceinline__ void pf_store16(f16x8* row, int r, int sub, f16x8 lo, f16x8 hi) {
    row[pf_xor8(r, 2 * sub)]     = lo;
    row[pf_xor8(r, 2 * sub + 1)] = hi;
}

__device__ __forceinline__ void pf_sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

struct PfBlock {
    int m0;
    int n0;
};

template <int BN>
__host__ __device__ __forceinline__ PfBlock pf_block_swizzle_xy(int bx, int by, int nx, int ny, int group) {
    const int linear   = by * nx + bx;
    const int span     = group * nx;
    const int group_id = linear / span;
    const int y0       = group_id * group;
    const int gy       = (group < ny - y0) ? group : (ny - y0);
    const int rem      = linear - group_id * span;
    return {(rem / gy) * 128, (y0 + rem % gy) * BN};
}

template <int BN>
__device__ __forceinline__ PfBlock pf_block_swizzle(int group) {
    return pf_block_swizzle_xy<BN>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, group);
}

struct alignas(16) PfGemmLds {
    f16x8 a[128][8];
    f16x8 b[128][8];
};
static_assert(sizeof(PfGemmLds) == 32768);

struct PfQ4Raw {
    f16x8 a00, a01;
    f16x8 a10, a11;
    uint2 c0, c1;
    uint4 h0, h1;
};

template <bool GLU>
static __global__ void __launch_bounds__(256) gemm_q4k_pf128(
    Mat w, Mat up,
    const _Float16* __restrict__ X, int xs,
    void* __restrict__ Y, int ys,
    int M, int N, int row_base, int group) {
    constexpr int OUT_BN = GLU ? 64 : 128;
    __shared__ PfGemmLds sm;

    const PfBlock blk = pf_block_swizzle<OUT_BN>(group);
    const int m0 = blk.m0;
    const int n0 = blk.n0;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr   = lane & 15;
    const int lh   = lane >> 4;
    const int wm   = wave >> 1;
    const int wn   = wave & 1;

    const int ra  = tid >> 2;
    const int rb  = ra + 64;
    const int sub = tid & 3;

    const int ma = m0 + ra;
    const int mb = m0 + rb;
    const int na = n0 + ra;
    const int nb = GLU ? na : (n0 + rb);

    const bool ma_ok = ma < M;
    const bool mb_ok = mb < M;
    const bool na_ok = na < N;
    const bool nb_ok = nb < N;

    const int K  = w.K;
    const int nk = K >> 6;
    const int wa = na_ok ? (row_base + na) : 0;
    const int wb = nb_ok ? (GLU ? nb : (row_base + nb)) : 0;
    const Mat w1 = GLU ? up : w;

    const auto load = [&](int kt, PfQ4Raw& r) {
        const int k = kt * 64 + sub * 16;
        if (ma_ok) {
            const f16x8* p = reinterpret_cast<const f16x8*>(X + (size_t)ma * xs + k);
            r.a00 = p[0];
            r.a01 = p[1];
        } else {
            r.a00 = {};
            r.a01 = {};
        }
        if (mb_ok) {
            const f16x8* p = reinterpret_cast<const f16x8*>(X + (size_t)mb * xs + k);
            r.a10 = p[0];
            r.a11 = p[1];
        } else {
            r.a10 = {};
            r.a11 = {};
        }
        if (na_ok) {
            const size_t co = (size_t)wa * (K >> 1) + (size_t)kt * 32 + sub * 8;
            r.c0 = *reinterpret_cast<const uint2*>(w.c + co);
            if ((kt & 3) == 0)
                r.h0 = reinterpret_cast<const uint4*>(w.hd)[(size_t)wa * (K >> 8) + (kt >> 2)];
        } else {
            r.c0 = {};
            r.h0 = {};
        }
        if (nb_ok) {
            const size_t co = (size_t)wb * (K >> 1) + (size_t)kt * 32 + sub * 8;
            r.c1 = *reinterpret_cast<const uint2*>(w1.c + co);
            if ((kt & 3) == 0)
                r.h1 = reinterpret_cast<const uint4*>(w1.hd)[(size_t)wb * (K >> 8) + (kt >> 2)];
        } else {
            r.c1 = {};
            r.h1 = {};
        }
    };

    f32x8 acc[2][4] = {};
    PfQ4Raw raw{};
    load(0, raw);

#pragma unroll 1
    for (int kt = 0; kt < nk; ++kt) {
        const int g = kt * 2 + (sub >> 1);
        f16x8 b00, b01, b10, b11;
        unpack_q4k_16_raw(raw.c0, raw.h0, g, b00, b01);
        unpack_q4k_16_raw(raw.c1, raw.h1, g, b10, b11);

        pf_store16(sm.a[ra], ra, sub, raw.a00, raw.a01);
        pf_store16(sm.a[rb], rb, sub, raw.a10, raw.a11);
        pf_store16(sm.b[ra], ra, sub, b00, b01);
        pf_store16(sm.b[rb], rb, sub, b10, b11);
        __syncthreads();

        if (kt + 1 < nk) load(kt + 1, raw);
        pf_sched_barrier();

        const int ar = wm * 32 + lr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const f16x16 a0 = pf_read16(sm.a[ar], ar, ks);
            const f16x16 a1 = pf_read16(sm.a[ar + 16], ar + 16, ks);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int br = GLU
                    ? (wn * 32 + (j & 1) * 16 + (j >> 1) * 64 + lr)
                    : (wn * 64 + j * 16 + lr);
                const f16x16 b = pf_read16(sm.b[br], br, ks);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
            }
            pf_sched_barrier();
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = m0 + wm * 32 + i * 16 + 2 * v + lh;
            if (r >= M) continue;
            if constexpr (GLU) {
                auto* out = static_cast<_Float16*>(Y);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n0 + wn * 32 + j * 16 + lr;
                    if (col < N) {
                        const float g = acc[i][j][v];
                        const float u = acc[i][j + 2][v];
                        out[(size_t)r * ys + col] = (_Float16)((g / (1.f + expf(-g))) * u);
                    }
                }
            } else {
                auto* out = static_cast<float*>(Y);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = n0 + wn * 64 + j * 16 + lr;
                    if (col < N) out[(size_t)r * ys + col] = acc[i][j][v];
                }
            }
        }
    }
}

// Convert once per projection and store each 64-column tile contiguously
// across tokens. All output column blocks reuse these same half values.
static __global__ void pack_pf(const float* X, int xs, _Float16* packed, int M, int K) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K / 8) return;
    const auto* x = reinterpret_cast<const float4*>(X + (size_t)r * xs + i*8);
    const float4 a = x[0], b = x[1];
    const f16x8 v = __builtin_convertvector((f32x8){a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w}, f16x8);
    st_f16x8(packed + ((size_t)(i/8) * M + r) * 64 + (i%8)*8, v);
}
// Prefill WMMA GEMM: BM=128, BN=64, BK=64, Block=256 (8 waves, 4x2 of 32x32 tiles)
// Grid: Packed=false ((N+63)/64, (M+127)/128), Packed=true ((M+127)/128, (N+63)/64) for MALL weight reuse
template <int FMT, bool Packed = false, bool HalfInput = false>
__global__ void __launch_bounds__(256) gemm_mat_pf(
    Mat m, const float* __restrict__ X, int xs, float* __restrict__ Y, int ys, int M) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 8;
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];

    const int n0 = (Packed ? blockIdx.y : blockIdx.x) * BN;
    const int m0 = (Packed ? blockIdx.x : blockIdx.y) * BM;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;
    const int wn = (wave & 1) * 32;

    f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
    const int k_tiles = m.K >> 6; // BK = 64 = 2 groups of 32

    const int a_row = tid >> 1;       // 0..127
    const int a_col = (tid & 1) << 5; // 0 or 32
    const int gm = m0 + a_row;
    const bool m_ok = gm < M;

    // Packed Q4_K uses all 256 threads (16 weights each); generic uses 128 threads (32 weights each).
    const int b_row  = Packed ? (tid >> 2) : (tid >> 1);
    const int b_q    = tid & 3;
    const int b_half = Packed ? (b_q >> 1) : (tid & 1);
    const int gn = n0 + b_row;
    const bool b_active = (Packed || tid < 128) && gn < m.N;

    const int lr = lane & 15;
    const _Float16* xp = Packed && m_ok ? reinterpret_cast<const _Float16*>(X) + (size_t)gm * 64 + a_col : nullptr;
    f16x8 frag[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
        frag[q] = Packed && m_ok ? *reinterpret_cast<const f16x8*>(xp + 8*q) : f16x8{};
    const auto* codes = Packed && b_active ? reinterpret_cast<const uint2*>(m.c) + (size_t)gn * (m.K >> 4) + b_q : nullptr;
    const auto* headers = Packed && b_active ? reinterpret_cast<const uint4*>(m.hd) + (size_t)gn * (m.K >> 8) : nullptr;
    uint2 cv = {};
    uint4 hdr = {};
    if (Packed && b_active) { cv = codes[0]; hdr = headers[0]; }
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 6;
        if constexpr (HalfInput) {
            const auto* xh = reinterpret_cast<const _Float16*>(X);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                f16x8 v{};
                if (m_ok) {
                    const size_t off = (size_t)gm * xs + k0 + a_col + q * 8;
                    v = *reinterpret_cast<const f16x8*>(xh + off);
                }
                st_f16x8(&As[a_row][a_col + q * 8], v);
            }
        } else if constexpr (Packed) {
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&As[a_row][a_col + q * 8], frag[q]);
        } else if (m_ok) {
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

        if constexpr (Packed) {
            if (b_active) {
                unpack_q4k_16(cv, hdr, (kt << 1) + b_half, &Bs[b_row][b_q * 16]);
            } else {
                const f16x8 z = {};
                st_f16x8(&Bs[b_row][b_q * 16], z);
                st_f16x8(&Bs[b_row][b_q * 16 + 8], z);
            }
        } else if (b_active) {
            dequant32_to_f16<FMT>(m, (size_t)gn, (kt << 1) + b_half, &Bs[b_row][b_half * 32]);
        } else if (tid < 128) {
            const f16x8 z = {};
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&Bs[b_row][b_half * 32 + q * 8], z);
        }
        __syncthreads();

        // Prefetch the next tile while the current one is in LDS.
        if (Packed && b_active && kt + 1 < k_tiles) {
            cv = codes[4 * (kt + 1)];
            if ((kt & 3) == 3) hdr = headers[(kt + 1) >> 2];
        }
        if (Packed && kt + 1 < k_tiles && m_ok) {
            xp += M * 64;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                frag[q] = *reinterpret_cast<const f16x8*>(xp + 8*q);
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
            if (cn0 < m.N) Y[(size_t)rm0 * ys + cn0] = c00[i];
            if (cn1 < m.N) Y[(size_t)rm0 * ys + cn1] = c01[i];
        }
        if (rm1 < M) {
            if (cn0 < m.N) Y[(size_t)rm1 * ys + cn0] = c10[i];
            if (cn1 < m.N) Y[(size_t)rm1 * ys + cn1] = c11[i];
        }
    }
}

// Store each 16-column input tile across all rows for register WMMA loads.
// M may be smaller than 16 at the end of a speculative window.
static __global__ void pack_m16(const float* X, int xs, _Float16* packed, int M, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i / (K / 8);
    const int j = i % (K / 8);
    const auto* x = reinterpret_cast<const float4*>(X + (size_t)min(r, M - 1) * xs + j * 8);
    const float4 a = x[0], b = x[1];
    const f16x8 v = __builtin_convertvector((f32x8){a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w}, f16x8);
    st_f16x8(packed + ((j / 2) * 16 + r) * 16 + (j % 2) * 8, v);
}

// Each wave owns every eighth superblock of the same 16 output columns.
// The unpacked fallback shares input rows in LDS across two output tiles.
template<bool Split = false>
static __global__ void __launch_bounds__(Split ? 256 : 64) gemm_q4k_m16(
    Mat m, const float* __restrict__ X, int xs, float* __restrict__ Y, int ys, int M,
    const _Float16* __restrict__ packed = nullptr) {
    constexpr int Waves = Split ? 8 : 1;
    __shared__ alignas(16) _Float16 As[Split ? 1 : 16][264];
    const int n0 = blockIdx.x * (Split ? 16 : 32);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane & 15;
    const int gn = n0 + (Split ? 0 : wave * 16) + lr;
    const bool n_ok = gn < m.N;

    // WMMA needs both 16-lane halves active even on a partial N tile.
    // Inactive columns supply valid operands but never store their result.
    const int weight_row = n_ok ? gn : 0;
    const int n_sb = m.K >> 8;
    const size_t c_row = (size_t)weight_row * (size_t)(m.K >> 1);
    const size_t h_row = (size_t)weight_row * (size_t)n_sb * 16;

    // 64 threads load As[16][256]: 4 threads per row, each loads 64 floats -> 64 f16
    const int a_row = tid >> 2;        // 0..15
    const int a_col = (tid & 3) << 6;  // 0, 64, 128, 192
    const bool a_ok = a_row < M;

    const f16x2 off = {(_Float16)1024.f, (_Float16)1024.f};
    f32x8 c0 = {};

    for (int sb = Split ? wave : 0; sb < n_sb; sb += Waves) {
        if constexpr (!Split) {
            const int k0 = sb << 8;
            if (a_ok) {
                const float4* xp = reinterpret_cast<const float4*>(X + (size_t)a_row * xs + k0 + a_col);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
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
                for (int q = 0; q < 8; ++q) st_f16x8(&As[a_row][a_col + q * 8], z);
            }
            __syncthreads();

        }
        auto activation = [&](int col) {
            if constexpr (Split) {
                const int tile = sb * 16 + col / 16;
                return ld_f16x16(packed + (tile * 16 + lr) * 16);
            } else {
                return ld_f16x16(&As[lr][col]);
            }
        };
        {
            const uint4 hd = *reinterpret_cast<const uint4*>(m.hd + h_row + (size_t)sb * 16);
            __half dh, dm;
            const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
            __builtin_memcpy(&dh, &xd, 2);
            __builtin_memcpy(&dm, &xm, 2);
            const float df = __half2float(dh), dmf = __half2float(dm);
            const uint8_t* cbase = m.c + c_row + (size_t)sb * 128;

#pragma unroll
            for (int jg = 0; jg < 8; ++jg) {
                const uint4 cv = *reinterpret_cast<const uint4*>(cbase + jg * 16);
                const int sh = 8 * (jg & 3);
                const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
                uint32_t sc, mn;
                if (jg < 4) { sc = b0 & 63u; mn = b1 & 63u; }
                else        { sc = (b2 & 15u) | ((b0 >> 6) << 4); mn = (b2 >> 4) | ((b1 >> 6) << 4); }
                const _Float16 af = (_Float16)(df * (float)sc);
                const _Float16 mf = (_Float16)(dmf * (float)mn);
                const f16x2 a2 = {af, af}, m2 = {mf, mf};

                auto deq16 = [&](uint32_t w0, uint32_t w1) -> f16x16 {
                    f16x2 p[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        // Gather byte k from each word and its shifted copy.
                        // Both nibbles land in the low bits of a half mantissa.
                        const uint32_t sel = 0x0c040c00u + k * 0x10001u;
                        const uint32_t pk0 = (__builtin_amdgcn_perm(w0 >> 4, w0, sel) & 0x000f000fu) | 0x64006400u;
                        const uint32_t pk1 = (__builtin_amdgcn_perm(w1 >> 4, w1, sel) & 0x000f000fu) | 0x64006400u;
                        f16x2 q0, q1;
                        __builtin_memcpy(&q0, &pk0, 4); __builtin_memcpy(&q1, &pk1, 4);
                        p[k]     = (q0 - off) * a2 - m2;
                        p[k + 4] = (q1 - off) * a2 - m2;
                    }
                    f16x16 r;
                    __builtin_memcpy(&r, p, 32);
                    return r;
                };

                const f16x16 b_lo = deq16(cv.x, cv.y);
                const f16x16 a_lo = activation(jg * 32);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_lo, c0);

                const f16x16 b_hi = deq16(cv.z, cv.w);
                const f16x16 a_hi = activation(jg * 32 + 16);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_hi, c0);
            }
        }
        if constexpr (!Split) __syncthreads();
    }

    if constexpr (Split) {
        __shared__ f32x8 partial[Waves][32];
        partial[wave][lane] = c0;
        __syncthreads();
        if (wave != 0) return;
#pragma unroll
        for (int w = 1; w < Waves; ++w) c0 += partial[w][lane];
    }
    if (n_ok) {
        const int lh = lane >> 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = 2 * i + lh;
            if (rm < M) Y[(size_t)rm * ys + gn] = c0[i];
        }
    }
}

// Coalesced I8G64 Small-M WMMA GEMM (M <= 16): BM=16, BN=16, BK=128 (128B cache line per row!)
static __global__ void __launch_bounds__(128) gemm_i8g64_m16(
    Mat m, const float* __restrict__ X, int xs, float* __restrict__ Y, int ys, int M) {
    constexpr int BM = 16, BN = 16, BK = 128, PAD = 8;
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wk = wave * 32; // 0, 32, 64, 96

    f32x8 c0 = {};
    const int k_tiles = m.K >> 7; // BK = 128

    // 128 threads load Bs[16][128]: 8 consecutive threads read 128 consecutive int8 bytes of 1 row!
    const int b_row = tid >> 3;      // 0..15
    const int b_col = (tid & 7) << 4;// 0, 16, ..., 112
    const int gn = n0 + b_row;
    const bool n_ok = gn < m.N;
    const size_t c_row = (size_t)gn * (size_t)m.K;
    const size_t s_row = (size_t)gn * (size_t)(m.K >> 6);

    const int a_row = tid >> 3;      // 0..15
    const int a_col = (tid & 7) << 4;// 0, 16, ..., 112
    const bool a_ok = a_row < M;

    const f16x2 off128 = {(_Float16)1152.f, (_Float16)1152.f};
    const int lr = lane & 15;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 7;
        if (a_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)a_row * xs + k0 + a_col);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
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
            st_f16x8(&As[a_row][a_col],     f16x8{});
            st_f16x8(&As[a_row][a_col + 8], f16x8{});
        }

        if (n_ok) {
            const uint4 wv = ld_nt_u4(m.c + c_row + k0 + b_col);
            const _Float16 sch = *reinterpret_cast<const _Float16*>(&m.d[s_row + (kt << 1) + (b_col >> 6)]);
            const f16x2 sc2 = {sch, sch};
            auto deq4 = [&](uint32_t u, _Float16* dst) {
                const uint32_t ux = u ^ 0x80808080u;
                const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
                const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
                f16x2 p0, p1;
                __builtin_memcpy(&p0, &b0, 4); __builtin_memcpy(&p1, &b1, 4);
                p0 = (p0 - off128) * sc2; p1 = (p1 - off128) * sc2;
                *reinterpret_cast<f16x2*>(dst) = p0;
                *reinterpret_cast<f16x2*>(dst + 2) = p1;
            };
            f16x8 r0, r1;
            deq4(wv.x, reinterpret_cast<_Float16*>(&r0));
            deq4(wv.y, reinterpret_cast<_Float16*>(&r0) + 4);
            deq4(wv.z, reinterpret_cast<_Float16*>(&r1));
            deq4(wv.w, reinterpret_cast<_Float16*>(&r1) + 4);
            st_f16x8(&Bs[b_row][b_col],     r0);
            st_f16x8(&Bs[b_row][b_col + 8], r1);
        } else {
            st_f16x8(&Bs[b_row][b_col],     f16x8{});
            st_f16x8(&Bs[b_row][b_col + 8], f16x8{});
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const f16x16 a0 = ld_f16x16(&As[lr][wk + ks]);
            const f16x16 b0 = ld_f16x16(&Bs[lr][wk + ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
        }
        __syncthreads();
    }

    float* red = reinterpret_cast<float*>(&Bs[0][0]);
    const int lc = lane & 15, lh = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) red[(wave * 16 + 2 * i + lh) * 16 + lc] = c0[i];
    __syncthreads();

    for (int idx = tid; idx < 256; idx += 128) {
        const int rm = idx >> 4, cn = idx & 15;
        if (rm < M && n0 + cn < m.N) {
            Y[(size_t)rm * ys + n0 + cn] = red[(0 * 16 + rm) * 16 + cn] + red[(1 * 16 + rm) * 16 + cn]
                                         + red[(2 * 16 + rm) * 16 + cn] + red[(3 * 16 + rm) * 16 + cn];
        }
    }
}

template <int FMT>
__global__ void __launch_bounds__(128) gemm_mat_m16(
    Mat m, const float* __restrict__ X, int xs, float* __restrict__ Y, int ys, int M) {
    constexpr int BM = 16, BN = 64, BK = 64, PAD = 8;
    __shared__ alignas(16) _Float16 As[BM][BK + PAD];
    __shared__ alignas(16) _Float16 Bs[BN][BK + PAD];

    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wn = wave * 16;

    f32x8 c0 = {};
    const int k_tiles = m.K >> 6;

    const int a_row = tid >> 3;        // 0..15
    const int a_col = (tid & 7) << 3;  // 0, 8, ..., 56
    const bool m_ok = a_row < M;

    const int b_row = tid >> 1;        // 0..63
    const int b_half = tid & 1;        // 0 or 1
    const int gn = n0 + b_row;
    const bool n_ok = gn < m.N;

    const int lr = lane & 15;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt << 6;
        if (m_ok) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)a_row * xs + k0 + a_col);
            const float4 v0 = xp[0], v1 = xp[1];
            const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
            const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
            const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
            const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
            uint4 pk;
            __builtin_memcpy(&pk.x, &h0, 4); __builtin_memcpy(&pk.y, &h1, 4);
            __builtin_memcpy(&pk.z, &h2, 4); __builtin_memcpy(&pk.w, &h3, 4);
            *reinterpret_cast<uint4*>(&As[a_row][a_col]) = pk;
        } else {
            st_f16x8(&As[a_row][a_col], f16x8{});
        }

        if (n_ok) {
            dequant32_to_f16<FMT>(m, (size_t)gn, (kt << 1) + b_half, &Bs[b_row][b_half * 32]);
        } else {
            const f16x8 z = {};
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&Bs[b_row][b_half * 32 + q * 8], z);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 a0 = ld_f16x16(&As[lr][ks]);
            const f16x16 b0 = ld_f16x16(&Bs[wn + lr][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c0);
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
    if (cn < m.N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = 2 * i + lh;
            if (rm < M) Y[(size_t)rm * ys + cn] = c0[i];
        }
    }
}

inline int rdna3_wave_stall_pad(dim3 grid, dim3 block) {
    // RX 7900 XTX (gfx1100): 96 CUs * 2 SIMD32/CU * 16 waves/SIMD32 = 3072 wave slots.
    constexpr int64_t slots = 3072;
    const int64_t threads = (int64_t)block.x * block.y * block.z;
    const int64_t wpb = (threads + 31) / 32;
    const int64_t yz = (int64_t)grid.y * grid.z;
    const int64_t per_x = wpb * yz;
    const int64_t waves = (int64_t)grid.x * per_x;
    if (waves < slots - 32 || waves > slots) return 0;
    return (int)((slots - waves) / per_x + 1);
}

inline Mat mat_rows(Mat m, int first, int count) {
    const size_t r = (size_t)first;
    const size_t K = (size_t)m.K;
    switch (m.fmt) {
        case MF_Q4K:
            m.c  += r * (K / 2);
            m.hd += r * (K / 256) * 16;
            break;
        case MF_Q5K:
            m.c  += r * (K / 2);
            m.hd += r * (K / 256) * 16;
            m.hb += r * (K / 8);
            break;
        case MF_Q6K:
            m.c  += r * (K / 2);
            m.hb += r * (K / 4);
            m.hd += r * (K / 256) * 16;
            m.d  += r * (K / 256);
            break;
        case MF_I8G64:
            m.c += r * K;
            m.d += r * (K / 64);
            break;
    }
    m.N = count;
    return m;
}

// Dispatch helpers
inline void launch_gemv(const Mat& m, const h2_t* xh, const float* xs, float* y, hipStream_t st) {
    // The generic kernel handles tensors requiring 64-bit byte offsets.
    if (m.fmt == MF_Q4K && (size_t)m.N * (m.K >> 1) <= UINT32_MAX) {
        dim3 grid((m.N + 3) / 4);
        const dim3 block(128);
        grid.x += rdna3_wave_stall_pad(grid, block);
        gemv_q4k<<<grid, block, 0, st>>>(m, xh, xs, y);
        return;
    }
    dim3 grid((m.N + 15) / 16);
    const dim3 block(256);
    grid.x += rdna3_wave_stall_pad(grid, block);
    switch (m.fmt) {
        case MF_Q4K:   gemv_mat<MF_Q4K><<<grid, block, 0, st>>>(m, xh, xs, y); break;
        case MF_Q5K:   gemv_mat<MF_Q5K><<<grid, block, 0, st>>>(m, xh, xs, y); break;
        case MF_Q6K:   gemv_mat<MF_Q6K><<<grid, block, 0, st>>>(m, xh, xs, y); break;
        case MF_I8G64: gemv_mat<MF_I8G64><<<grid, block, 0, st>>>(m, xh, xs, y); break;
    }
}

// Optional packed scratch holds max(M, 16) * m.K half values.
inline void launch_gemm(const Mat& m, const float* X, int xs, float* Y, int ys, int M, hipStream_t st, _Float16* packed = nullptr) {
    if (M <= 16) {
        if (m.fmt == MF_Q4K) {
            // Narrow projections need more waves. Wide gate/up already
            // saturates the device and avoids the extra reduction.
            if (packed && m.K >= 4096 && m.N >= 4096 && m.N <= 16384) {
                pack_m16<<<m.K / 128, 256, 0, st>>>(X, xs, packed, M, m.K);
                gemm_q4k_m16<true><<<(m.N + 15) / 16, 256, 0, st>>>(m, X, xs, Y, ys, M, packed);
            } else {
                gemm_q4k_m16<false><<<(m.N + 31) / 32, 64, 0, st>>>(m, X, xs, Y, ys, M);
            }
            return;
        }
        if (m.fmt == MF_I8G64) {
            gemm_i8g64_m16<<<(m.N + 15) / 16, 128, 0, st>>>(m, X, xs, Y, ys, M);
            return;
        }
        const dim3 grid((m.N + 63) / 64, 1);
        switch (m.fmt) {
            case MF_Q4K:   gemm_mat_m16<MF_Q4K><<<grid, 128, 0, st>>>(m, X, xs, Y, ys, M); break;
            case MF_Q5K:   gemm_mat_m16<MF_Q5K><<<grid, 128, 0, st>>>(m, X, xs, Y, ys, M); break;
            case MF_Q6K:   gemm_mat_m16<MF_Q6K><<<grid, 128, 0, st>>>(m, X, xs, Y, ys, M); break;
            case MF_I8G64: gemm_mat_m16<MF_I8G64><<<grid, 128, 0, st>>>(m, X, xs, Y, ys, M); break;
        }
    } else {
        const dim3 grid((m.N + 63) / 64, (M + 127) / 128);
        if (m.fmt == MF_Q4K && packed && M >= 64) {
            const dim3 swiz_grid((M + 127) / 128, (m.N + 63) / 64);
            pack_pf<<<dim3((m.K + 2047) / 2048, M), 256, 0, st>>>(X, xs, packed, M, m.K);
            gemm_mat_pf<MF_Q4K, true><<<swiz_grid, 256, 0, st>>>(m, reinterpret_cast<const float*>(packed), xs, Y, ys, M);
            return;
        }
        switch (m.fmt) {
            case MF_Q4K:   gemm_mat_pf<MF_Q4K><<<grid, 256, 0, st>>>(m, X, xs, Y, ys, M); break;
            case MF_Q5K:   gemm_mat_pf<MF_Q5K><<<grid, 256, 0, st>>>(m, X, xs, Y, ys, M); break;
            case MF_Q6K:   gemm_mat_pf<MF_Q6K><<<grid, 256, 0, st>>>(m, X, xs, Y, ys, M); break;
            case MF_I8G64: gemm_mat_pf<MF_I8G64><<<grid, 256, 0, st>>>(m, X, xs, Y, ys, M); break;
        }
    }
}

inline void launch_gemm_h(const Mat& m, const _Float16* X, int xs, float* Y, int ys, int M, hipStream_t st, int group = 8) {
    if (m.fmt == MF_Q4K) {
        const dim3 grid((M + 127) / 128, (m.N + 127) / 128);
        gemm_q4k_pf128<false><<<grid, 256, 0, st>>>(m, Mat{}, X, xs, Y, ys, M, m.N, 0, group);
        return;
    }
    const dim3 grid((m.N + 63) / 64, (M + 127) / 128);
    const float* p = reinterpret_cast<const float*>(X);
    switch (m.fmt) {
        case MF_Q5K:   gemm_mat_pf<MF_Q5K, false, true><<<grid, 256, 0, st>>>(m, p, xs, Y, ys, M); break;
        case MF_Q6K:   gemm_mat_pf<MF_Q6K, false, true><<<grid, 256, 0, st>>>(m, p, xs, Y, ys, M); break;
        case MF_I8G64: gemm_mat_pf<MF_I8G64, false, true><<<grid, 256, 0, st>>>(m, p, xs, Y, ys, M); break;
        default: break;
    }
}

inline void launch_glu_q4k_h(const Mat& gate, const Mat& up, const _Float16* X, int xs,
                             _Float16* mid, int FF, int M, hipStream_t st, int group = 8) {
    const dim3 grid((M + 127) / 128, (FF + 63) / 64);
    gemm_q4k_pf128<true><<<grid, 256, 0, st>>>(gate, up, X, xs, mid, FF, M, FF, 0, group);
}

// ============================================================================
// 4. RMSNorm, Fused Post-Norm + Residual Add, SwiGLU, Logit Softcap
// ============================================================================
static __global__ void __launch_bounds__(256) rms_norm_f32(
    float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w,
    int H, float eps) {
    const int t = blockIdx.x;
    const float* xt = x + (size_t)t * H;
    float* yt = y + (size_t)t * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float v = xt[i];
        ss += v * v;
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    if (w) {
        for (int i = threadIdx.x; i < H; i += 256) yt[i] = xt[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < H; i += 256) yt[i] = xt[i] * inv;
    }
}

static __global__ void __launch_bounds__(256) rms_norm_f16(
    _Float16* __restrict__ y, const float* __restrict__ x, const float* __restrict__ w,
    int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const float* xt = x + (size_t)t * H;
    _Float16* yt = y + (size_t)t * H;
    float ss = 0.f;
    for (int i = tid; i < H; i += 256) {
        const float v = xt[i];
        ss += v * v;
    }
    __shared__ float sm[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    if (w) {
        for (int i = tid; i < H; i += 256) yt[i] = (_Float16)(xt[i] * inv * w[i]);
    } else {
        for (int i = tid; i < H; i += 256) yt[i] = (_Float16)(xt[i] * inv);
    }
}

static __global__ void __launch_bounds__(256) rms_norm_add_f32(
    float* __restrict__ res, const float* __restrict__ x, const float* __restrict__ w,
    int H, float eps) {
    const int t = blockIdx.x;
    const float* xt = x + (size_t)t * H;
    float* rt = res + (size_t)t * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float v = xt[i];
        ss += v * v;
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = threadIdx.x; i < H; i += 256) rt[i] += xt[i] * inv * w[i];
}

static __global__ void __launch_bounds__(256) swiglu_fused(
    float* __restrict__ out, const float* __restrict__ gu, int M, int FF) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * FF;
    if (idx >= total) return;
    const int t = idx / FF;
    const int j = idx - t * FF;
    const float g = gu[(size_t)t * (2 * FF) + j];
    const float u = gu[(size_t)t * (2 * FF) + FF + j];
    out[idx] = (g / (1.f + expf(-g))) * u;
}

static __global__ void __launch_bounds__(256) logit_scale_softcap(
    float* __restrict__ logits, int total, float scale, float cap) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    float v = logits[idx] * scale;
    if (cap > 0.f) v = cap * tanhf(v / cap);
    logits[idx] = v;
}

// ============================================================================
// 5. QK-Norm + NORM RoPE (adjacent pairs 2i, 2i+1) + KV Cache Write
//    qkvg layout per token: [Q (n_head*HD) | K (n_kv*HD) | V (n_kv*HD) | gate (n_head*HD)]
// ============================================================================
// A node occupies a physical row, but its logical position counts only
// ancestors. Each mask includes the node itself. Zero denotes a linear batch.
struct VerifyTree {
    uint16_t path[16];

    __device__ int depth(int row) const {
        return path[0] ? __popc(path[row]) - 1 : row;
    }
    // Pack the branch into the same logical tile positions as a linear
    // verification. Masking siblings in place would change reduction order.
    __device__ int physical(int row, int key, int pos0) const {
        if (!path[0] || key < pos0) return key;
        unsigned bits = path[row];
        for (int i = pos0; i < key; ++i) bits &= bits - 1;
        return pos0 + __ffs(bits) - 1;
    }
};

struct GraphStep {
    int pos;
    VerifyTree tree;
};

// One thread owns a column for the entire gather. Moving increasing source
// rows to earlier destinations in order makes in-place compaction safe.
template<class T>
static __global__ void compact_path(T* a, T* b, int stride, int capacity, int pos, unsigned mask,
                                    __half* ks = nullptr, __half* vs = nullptr) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= stride) return;
    int dst = 0;
    for (int src = 0; mask; ++src, mask >>= 1) {
        if (!(mask & 1)) continue;
        if (src != dst) {
            const size_t from = (pos + src) % capacity;
            const size_t to = (pos + dst) % capacity;
            a[to * stride + d] = a[from * stride + d];
            if (b) b[to * stride + d] = b[from * stride + d];
            if (ks && d < stride / 32) {
                ks[to * (stride / 32) + d] = ks[from * (stride / 32) + d];
                vs[to * (stride / 32) + d] = vs[from * (stride / 32) + d];
            }
        }
        ++dst;
    }
}

template <bool KVOnly = false>
static __global__ void __launch_bounds__(128) qk_norm_rope_kv(
    const float* __restrict__ qkvg, int qkvg_stride,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int n_head, int n_kv, int hd, int pos0, int swa, int capacity, bool is_swa,
    float rope_theta, float rms_eps, VerifyTree tree = {},
    const GraphStep* step = nullptr) {
    if (step) {
        pos0 = step->pos;
        tree = step->tree;
    }
    // blockIdx.x = token t in [0..M-1], blockIdx.y = head index in [0 .. n_head + n_kv - 1]
    // threadIdx.x in [0..hd-1] (hd = 128)
    const int t = blockIdx.x;
    const int bh = KVOnly ? (n_head + (int)blockIdx.y) : (int)blockIdx.y;
    const int d = threadIdx.x;
    const int pos = pos0 + t;
    const int slot = is_swa ? (pos % capacity) : pos;
    const float* base = qkvg + (size_t)t * qkvg_stride;

    const int q_dim = n_head * hd;
    const int kv_dim = n_kv * hd;
    const bool is_q = bh < n_head;
    const int h = is_q ? bh : (bh - n_head);
    const float* src = is_q ? (base + h * hd) : (base + q_dim + h * hd);
    const float* nw  = is_q ? q_norm : k_norm;

    const float val = src[d];
    float ss = val * val;
    __shared__ float sm[4];
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)hd + rms_eps);
    }
    __syncthreads();
    const float xn = val * sm[0] * nw[d];

    // Muse Glimmer: SWA layers use NORM RoPE (2i, 2i+1); global layers (is_swa == false) are NoPE!
    float xr = xn;
    if (is_swa) {
        const float partner = __shfl_xor(xn, 1, 32);
        const int pair = d >> 1;
        const float freq = powf(rope_theta, -2.f * (float)pair / (float)hd);
        const float ang = (float)(pos0 + tree.depth(t)) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        xr = ((d & 1) == 0) ? (xn * c - partner * s) : (partner * s + xn * c);
    }

    if (is_q) {
        q_out[(size_t)t * q_dim + h * hd + d] = xr;
    } else {
        const size_t koff = ((size_t)slot * n_kv + h) * hd + d;
        k_cache[koff] = __float2half(xr);
        const float vv = base[q_dim + kv_dim + h * hd + d];
        v_cache[koff] = __float2half(vv);
    }
}

// ============================================================================
// 6. GQA Attention + Fused Output Gate (sigmoid(gate) * attn_out)
//    Handles M >= 1 (both decode M=1 and prefill/verify M=2..512), causal + SWA
// ============================================================================
__device__ __forceinline__ void attention_wave(
    const __half* k_cache, const __half* v_cache, int n_kv, int kv_h, int hd,
    int capacity, bool is_swa, int k_lo, int k_hi,
    float q0, float q1, float q2, float q3, float scale,
    float& m_max, float& l_sum, float& o0, float& o1, float& o2, float& o3) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Load four independent keys/values per lane before starting the wave
    // reductions. Only the initial physical address needs a ring modulus.
    // The logical window is <= capacity, so each wave wraps at most once.
    using half4_t = _Float16 __attribute__((ext_vector_type(4)));
    const int stride = n_kv * hd;
    const int first = k_lo + wave;
    int slot = is_swa ? first % capacity : first;
    const int offset = kv_h * hd + lane * 4;
    int kp = first;
    for (; kp + 12 < k_hi; kp += 16) {
        half4_t keys[4], values[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int physical = slot + j * 4;
            const int row = physical >= capacity ? physical - capacity : physical;
            const size_t base = (size_t)row * stride + offset;
            keys[j] = *reinterpret_cast<const half4_t*>(k_cache + base);
            values[j] = *reinterpret_cast<const half4_t*>(v_cache + base);
        }
        slot += 16;
        if (slot >= capacity) slot -= capacity;
        float scores[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half4_t k = keys[j];
            scores[j] = q0 * k[0] + q1 * k[1] + q2 * k[2] + q3 * k[3];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                scores[j] += __shfl_xor(scores[j], off, 32);
        }
        // Preserve the scalar path’s rounding and FMA order.
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float dot = scores[j] * scale;
            const float m_new = fmaxf(m_max, dot);
            const float alpha = expf(m_max - m_new);
            const float beta  = expf(dot - m_new);
            m_max = m_new;
            l_sum = l_sum * alpha + beta;
            o0 = fmaf(o0, alpha, beta * values[j][0]);
            o1 = fmaf(o1, alpha, beta * values[j][1]);
            o2 = fmaf(o2, alpha, beta * values[j][2]);
            o3 = fmaf(o3, alpha, beta * values[j][3]);
        }
    }

    // Final zero to three keys never read beyond the causal boundary.
    for (; kp < k_hi; kp += 4) {
        const size_t base = (size_t)slot * stride + offset;
        const half4_t k = *reinterpret_cast<const half4_t*>(k_cache + base);
        const half4_t v = *reinterpret_cast<const half4_t*>(v_cache + base);
        slot += 4;
        if (slot >= capacity) slot -= capacity;
        float dot = q0 * k[0] + q1 * k[1] + q2 * k[2] + q3 * k[3];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        dot *= scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(dot - m_new);
        l_sum = l_sum * alpha + beta;
        o0 = fmaf(o0, alpha, beta * v[0]);
        o1 = fmaf(o1, alpha, beta * v[1]);
        o2 = fmaf(o2, alpha, beta * v[2]);
        o3 = fmaf(o3, alpha, beta * v[3]);
        m_max = m_new;
    }
}

static __global__ void __launch_bounds__(128) gqa_attn_gated(
    const float* __restrict__ q_rot,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int pos0, int swa, int capacity, bool is_swa, float scale) {
    // Grid: (n_head, M), Block: 128 (4 waves; each wave handles 1/4 of k_pos, 32 lanes x 4 dims = 128)
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_dim = n_head * hd;
    const int kv_h = h / (n_head / n_kv);
    const int q_pos = pos0 + t;
    const int k_lo = is_swa ? max(0, q_pos - swa + 1) : 0;
    const int k_hi = q_pos + 1; // exclusive

    const float* qh = q_rot + (size_t)t * q_dim + h * hd;
    const float q0 = qh[lane * 4 + 0];
    const float q1 = qh[lane * 4 + 1];
    const float q2 = qh[lane * 4 + 2];
    const float q3 = qh[lane * 4 + 3];

    float m_max = -1e30f;
    float l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    attention_wave(k_cache, v_cache, n_kv, kv_h, hd, capacity, is_swa, k_lo, k_hi,
                   q0, q1, q2, q3, scale, m_max, l_sum, o0, o1, o2, o3);

    // Merge the 4 waves in LDS
    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0;
    sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2;
    sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    // Thread idx 0..127 reduces dim d across the 4 waves and multiplies by sigmoid(gate)
    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    const float attn_v = (ls > 0.f) ? (od / ls) : 0.f;
    const int gate_off = q_dim + 2 * n_kv * hd + h * hd + d;
    const float g = qkvg[(size_t)t * qkvg_stride + gate_off];
    const float sig = 1.f / (1.f + expf(-g));
    out[(size_t)t * q_dim + h * hd + d] = attn_v * sig;
}

// ============================================================================
// 6b. Flash Attention WMMA for Prefill (16:1 GQA, hd = 128, M > 16)
//     Grid: (n_kv, (M + BQT - 1) / BQT), Block: 128 (4 waves, wave32)
//     BQT consecutive query tokens x 16 GQA heads share every K/V tile load.
//     OnePass=false uses 2-pass 64x64 K/V LDS; OnePass=true uses 1-pass 64x128.
// ============================================================================
// Each split owns a contiguous set of KV tiles. Keep the final causal mask
// and start SWA addressing at the first key owned by this block.
template<int Tile>
static __device__ __forceinline__ void split_kv_tiles(int& lo, int& hi) {
    const int tiles = (hi - lo + Tile - 1) / Tile;
    hi = min(hi, lo + int(tiles * (blockIdx.z + 1) / gridDim.z) * Tile);
    lo += int(tiles * blockIdx.z / gridDim.z) * Tile;
}

template <int BQT, bool OnePass = false, bool Split = false, bool Draft = false>
static __global__ void __launch_bounds__(128) gqa_attn_pf_wmma(
    const float* __restrict__ q_rot,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int pos0, int swa, int capacity, bool is_swa, float scale, int M,
    float* part_m = nullptr, float* part_l = nullptr, float* part_o = nullptr, VerifyTree tree = {},
    const __half* k_blk = nullptr, const __half* v_blk = nullptr,
    const GraphStep* step = nullptr) {
    if (step) {
        pos0 = step->pos;
        tree = step->tree;
    }
    // Draft GQA has four heads per KV head. Group four adjacent positions
    // into the 16 WMMA rows and let each see the entire proposed block.
    static_assert(!Draft || (OnePass && Split && BQT == 1));
    constexpr int QH = 16;
    constexpr int HD = 128;
    constexpr int BKV = 64;
    constexpr int PAD = 8;
    constexpr int QROWS = BQT * QH;
    constexpr float LOG2E = 1.4426950408889634f;

    const int kv_h = blockIdx.x;
    const int t0 = blockIdx.y * (Draft ? 4 : BQT);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int lr = lane & 15;
    const int lc = lane & 15;
    const int lh = lane >> 4;    // 0 or 1
    const int wn = wave * 16;    // 0, 16, 32, 48

    const int q_dim = n_head * HD;
    const int kv_dim = n_kv * HD;
    const float q_scale = scale * LOG2E;

    __shared__ alignas(16) _Float16 sQ[QROWS][HD + PAD];
    __shared__ alignas(16) union {
        _Float16 sKV[OnePass ? 1 : BKV][OnePass ? 1 : (64 + PAD)];
        _Float16 sK[OnePass ? BKV : 1][OnePass ? (HD + PAD) : 1];
        _Float16 sVT[OnePass ? HD : 1][OnePass ? (BKV + PAD) : 1];
        float    sS[QROWS][BKV];
    } u;
    __shared__ alignas(16) _Float16 sP[QROWS][BKV + PAD];
    __shared__ float sMax[QROWS], sScale[QROWS], sL[QROWS];

    // Load Q[BQT * 16][128] pre-multiplied by scale * log2(e)
    {
        const int qr = tid >> 3;        // 0..15 (head within KV group)
        const int qc = (tid & 7) << 4;  // 0, 16, ..., 112
        const int gh = Draft ? kv_h * 4 + qr % 4 : kv_h * QH + qr;
#pragma unroll
        for (int b = 0; b < BQT; ++b) {
            const int t = t0 + b + (Draft ? qr / 4 : 0);
            if (t < M) {
                const float4* qp = reinterpret_cast<const float4*>(q_rot + (size_t)t * q_dim + gh * HD + qc);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4 v0 = qp[2 * q], v1 = qp[2 * q + 1];
                    st_f16x8(&sQ[b * QH + qr][qc + q * 8], f16x8{
                        (_Float16)(v0.x * q_scale), (_Float16)(v0.y * q_scale),
                        (_Float16)(v0.z * q_scale), (_Float16)(v0.w * q_scale),
                        (_Float16)(v1.x * q_scale), (_Float16)(v1.y * q_scale),
                        (_Float16)(v1.z * q_scale), (_Float16)(v1.w * q_scale)});
                }
            } else {
                const f16x8 z = {};
                st_f16x8(&sQ[b * QH + qr][qc], z);
                st_f16x8(&sQ[b * QH + qr][qc + 8], z);
            }
        }
    }
    for (int r = tid; r < QROWS; r += 128) {
        sMax[r] = -INFINITY;
        sL[r] = 0.f;
    }
    __syncthreads();

    int k_lo[BQT], k_hi[BQT];
#pragma unroll
    for (int b = 0; b < BQT; ++b) {
        const int t = t0 + b;
        const int q_pos = pos0 + (Split && !Draft ? tree.depth(t) : t);
        k_lo[b] = is_swa ? max(0, q_pos - swa + 1) : 0;
        k_hi[b] = Draft ? pos0 + M : ((t < M) ? (q_pos + 1) : 0);
    }
    int min_lo = k_lo[0];
    static_assert(!Split || BQT == 1);
    int max_hi = Split ? k_hi[0] : pos0 + min(t0 + BQT, M);
    if constexpr (Split) split_kv_tiles<BKV>(min_lo, max_hi);
    int base_slot = is_swa ? (min_lo % capacity) : min_lo;

    f32x8 o[BQT][2];
#pragma unroll
    for (int b = 0; b < BQT; ++b) { o[b][0] = {}; o[b][1] = {}; }

    const int kv_r = tid >> 1;                    // 0..63
    const int kv_c = (tid & 1) << (OnePass ? 6 : 5); // OnePass: 0/64; 2-pass: 0/32
    const int kv_head_off = kv_h * HD;

    for (int j0 = min_lo; j0 < max_hi; j0 += BKV) {
        const int j = j0 + kv_r;
        const bool tok_ok = j < max_hi;
        int slot = base_slot + kv_r;
        if constexpr (Split && !Draft) {
            if (tok_ok) slot += tree.physical(t0, j, pos0) - j;
        }
        if (is_swa && slot >= capacity) slot -= capacity;
        const bool in_block = Draft && j >= pos0;
        if (in_block) slot = j - pos0;
        const size_t kv_row_off = (size_t)slot * kv_dim + kv_head_off;

        // 1. S = Q * K^T
        f32x8 s_acc[BQT];
#pragma unroll
        for (int b = 0; b < BQT; ++b) s_acc[b] = {};

        if constexpr (OnePass) {
            if (tok_ok) {
                const f16x8* kp = reinterpret_cast<const f16x8*>((in_block ? k_blk : k_cache) + kv_row_off + kv_c);
#pragma unroll
                for (int q = 0; q < 8; ++q) st_f16x8(&u.sK[kv_r][kv_c + q * 8], kp[q]);
            } else {
                const f16x8 z = {};
#pragma unroll
                for (int q = 0; q < 8; ++q) st_f16x8(&u.sK[kv_r][kv_c + q * 8], z);
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < HD; ks += 16) {
                const f16x16 kv = ld_f16x16(&u.sK[wn + lr][ks]);
#pragma unroll
                for (int b = 0; b < BQT; ++b) {
                    const f16x16 qv = ld_f16x16(&sQ[b * QH + lr][ks]);
                    s_acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qv, kv, s_acc[b]);
                }
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 64) {
                if (tok_ok) {
                    const f16x8* kp = reinterpret_cast<const f16x8*>(k_cache + kv_row_off + d0 + kv_c);
#pragma unroll
                    for (int q = 0; q < 4; ++q) st_f16x8(&u.sKV[kv_r][kv_c + q * 8], kp[q]);
                } else {
                    const f16x8 z = {};
#pragma unroll
                    for (int q = 0; q < 4; ++q) st_f16x8(&u.sKV[kv_r][kv_c + q * 8], z);
                }
                __syncthreads();
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const f16x16 kv = ld_f16x16(&u.sKV[wn + lr][ks]);
#pragma unroll
                    for (int b = 0; b < BQT; ++b) {
                        const f16x16 qv = ld_f16x16(&sQ[b * QH + lr][d0 + ks]);
                        s_acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qv, kv, s_acc[b]);
                    }
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int b = 0; b < BQT; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) u.sS[b * QH + 2 * i + lh][wn + lc] = s_acc[b][i];
        }
        __syncthreads();

        // 2. Online softmax with causal + SWA masking (all-masked rows stay NaN-free)
        const int c0 = lane;
        const int c1 = lane + 32;
#pragma unroll
        for (int b = 0; b < BQT; ++b) {
            const int hi = k_hi[b];
#pragma unroll
            for (int hp = 0; hp < 4; ++hp) {
                const int row = b * QH + wave + hp * 4;
                const int lo = Draft ? max(0, pos0 + t0 + hp - swa + 1) : k_lo[b];
                const bool v0 = (j0 + c0 >= lo) && (j0 + c0 < hi);
                const bool v1 = (j0 + c1 >= lo) && (j0 + c1 < hi);
                const float x0 = v0 ? u.sS[row][c0] : -INFINITY;
                const float x1 = v1 ? u.sS[row][c1] : -INFINITY;
                float mt = fmaxf(x0, x1);
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o2, 32));
                const float m_old = sMax[row];
                const float m_new = fmaxf(m_old, mt);
                const float sc = (m_old == -INFINITY) ? 0.f : exp2f(m_old - m_new);
                const float p0 = v0 ? exp2f(x0 - m_new) : 0.f;
                const float p1 = v1 ? exp2f(x1 - m_new) : 0.f;
                float lt = p0 + p1;
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) lt += __shfl_xor(lt, o2, 32);
                sP[row][c0] = (_Float16)p0;
                sP[row][c1] = (_Float16)p1;
                if (lane == 0) {
                    sScale[row] = sc;
                    sL[row] = sL[row] * sc + lt;
                    sMax[row] = m_new;
                }
            }
        }
        __syncthreads();

        // 3. Rescale running O accumulators
#pragma unroll
        for (int b = 0; b < BQT; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rsc = sScale[b * QH + 2 * i + lh];
                o[b][0][i] *= rsc;
                o[b][1][i] *= rsc;
            }
        }

        // 4. O += P * V
        if constexpr (OnePass) {
            if (tok_ok) {
                const f16x8* vp = reinterpret_cast<const f16x8*>((in_block ? v_blk : v_cache) + kv_row_off + kv_c);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const f16x8 r = vp[q];
#pragma unroll
                    for (int i = 0; i < 8; ++i) u.sVT[kv_c + q * 8 + i][kv_r] = r[i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) u.sVT[kv_c + i][kv_r] = (_Float16)0.f;
            }
            __syncthreads();
#pragma unroll
            for (int d_idx = 0; d_idx < 2; ++d_idx) {
                const int d0 = d_idx * 64;
#pragma unroll
                for (int ks = 0; ks < BKV; ks += 16) {
                    const f16x16 vt = ld_f16x16(&u.sVT[d0 + wn + lr][ks]);
#pragma unroll
                    for (int b = 0; b < BQT; ++b) {
                        const f16x16 pv = ld_f16x16(&sP[b * QH + lr][ks]);
                        o[b][d_idx] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pv, vt, o[b][d_idx]);
                    }
                }
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int d_idx = 0; d_idx < 2; ++d_idx) {
                const int d0 = d_idx * 64;
                if (tok_ok) {
                    const f16x8* vp = reinterpret_cast<const f16x8*>(v_cache + kv_row_off + d0 + kv_c);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const f16x8 r = vp[q];
#pragma unroll
                        for (int i = 0; i < 8; ++i) u.sKV[kv_c + q * 8 + i][kv_r] = r[i];
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 32; ++i) u.sKV[kv_c + i][kv_r] = (_Float16)0.f;
                }
                __syncthreads();
#pragma unroll
                for (int ks = 0; ks < BKV; ks += 16) {
                    const f16x16 vt = ld_f16x16(&u.sKV[wn + lr][ks]);
#pragma unroll
                    for (int b = 0; b < BQT; ++b) {
                        const f16x16 pv = ld_f16x16(&sP[b * QH + lr][ks]);
                        o[b][d_idx] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pv, vt, o[b][d_idx]);
                    }
                }
                __syncthreads();
            }
        }

        base_slot += BKV;
        if (is_swa && base_slot >= capacity) base_slot -= capacity;
    }

    // Epilogue: normalize by sL and fuse sigmoid(gate)
#pragma unroll
    for (int b = 0; b < BQT; ++b) {
        const int t = t0 + b;
        if (t >= M) continue;
        const size_t q_base = (size_t)t * q_dim;
        const size_t g_base = (size_t)t * qkvg_stride + q_dim + 2 * kv_dim;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = 2 * i + lh;
            const int gh = Draft ? kv_h * 4 + h % 4 : kv_h * QH + h;
            const float ls = sL[b * QH + h];
            const float inv_l = (ls > 0.f) ? (1.f / ls) : 0.f;
#pragma unroll
            for (int d_idx = 0; d_idx < 2; ++d_idx) {
                const int d = d_idx * 64 + wn + lc;
                if constexpr (Split) {
                    const int row = Draft ? t + h / 4 : t;
                    const int idx = (row * n_head + gh) * gridDim.z + blockIdx.z;
                    if (d == 0) {
                        // The decode reducer uses natural exponentials.
                        part_m[idx] = sMax[b * QH + h] / LOG2E;
                        part_l[idx] = ls;
                    }
                    part_o[(size_t)idx * HD + d] = o[b][d_idx][i];
                    continue;
                }
                const float attn_v = o[b][d_idx][i] * inv_l;
                const float g = qkvg[g_base + gh * HD + d];
                out[q_base + gh * HD + d] = attn_v / (1.f + expf(-g));
            }
        }
    }
}

// ============================================================================
// 7. Split-K Decode Attention (contiguous decode and verification rows)
// ============================================================================
static __global__ void __launch_bounds__(128) gqa_decode_splitk(
    const float* __restrict__ q_rot,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    int n_head, int n_kv, int hd, int pos, int swa, int capacity, bool is_swa, float scale, int n_splits) {
    // Each verification row has a distinct causal boundary.
    const int t = blockIdx.z;
    pos += t;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kv_h = h / (n_head / n_kv);
    const int k_lo = is_swa ? max(0, pos - swa + 1) : 0;
    const int k_hi = pos + 1;
    const int total_k = k_hi - k_lo;
    const int chunk = (total_k + n_splits - 1) / n_splits;
    const int s_lo = k_lo + sp * chunk;
    const int s_hi = min(k_hi, s_lo + chunk);

    const float* qh = q_rot + (t * n_head + h) * hd;
    const float q0 = qh[lane * 4 + 0], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];

    float m_max = -1e30f, l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    attention_wave(k_cache, v_cache, n_kv, kv_h, hd, capacity, is_swa, s_lo, s_hi,
                   q0, q1, q2, q3, scale, m_max, l_sum, o0, o1, o2, o3);

    __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0; sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2; sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    const int idx = (t * n_head + h) * n_splits + sp;
    if (d == 0) { part_m[idx] = mg; part_l[idx] = ls; }
    part_o[(size_t)idx * hd + d] = od;
}

template <bool HalfOut = false>
static __device__ __forceinline__ void gqa_decode_reduce_body(
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
    const float* __restrict__ qkvg, void* __restrict__ out,
    int n_head, int n_kv, int hd, int n_splits) {
    const int h = blockIdx.y * n_head + blockIdx.x;
    if (qkvg) qkvg += blockIdx.y * 2 * (n_head + n_kv) * hd;
    const int d = threadIdx.x;
    const int q_dim = n_head * hd;
    float mg = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[h * n_splits + sp] > 0.f) mg = fmaxf(mg, part_m[h * n_splits + sp]);
    }
    float ls = 0.f, od = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int idx = h * n_splits + sp;
        const float l = part_l[idx];
        if (l > 0.f) {
            const float ew = expf(part_m[idx] - mg);
            ls += l * ew;
            od += part_o[(size_t)idx * hd + d] * ew;
        }
    }
    const float attn_v = (ls > 0.f) ? (od / ls) : 0.f;
    float y = attn_v;
    if (qkvg) { // DFlash-2 has no target output gate.
        const int gate_off = q_dim + 2 * n_kv * hd + blockIdx.x * hd + d;
        const float g = qkvg[gate_off];
        y = attn_v / (1.f + expf(-g));
    }
    if constexpr (HalfOut) static_cast<_Float16*>(out)[h * hd + d] = (_Float16)y;
    else                   static_cast<float*>(out)[h * hd + d] = y;
}

static __global__ void __launch_bounds__(128) gqa_decode_reduce(
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
    const float* __restrict__ qkvg, float* __restrict__ out,
    int n_head, int n_kv, int hd, int n_splits) {
    gqa_decode_reduce_body<false>(part_m, part_l, part_o, qkvg, out, n_head, n_kv, hd, n_splits);
}

static __global__ void __launch_bounds__(128) gqa_decode_reduce_h(
    const float* __restrict__ part_m, const float* __restrict__ part_l, const float* __restrict__ part_o,
    const float* __restrict__ qkvg, _Float16* __restrict__ out,
    int n_head, int n_kv, int hd, int n_splits) {
    gqa_decode_reduce_body<true>(part_m, part_l, part_o, qkvg, out, n_head, n_kv, hd, n_splits);
}

// ============================================================================
// 8. DFlash-2 Kernels: dynamic conv, KV inject norm+rope, non-causal SWA attn, top-16
// ============================================================================
// DFlash-2 grouped dynamic depthwise conv (kernel_size=2, group_size=16, side=0 or 1):
// dynamic: [M, 2 * 2 * n_groups] laid out as [side=0..1][tap=0..1][g=0..n_groups-1]
// base:    [2, 2, H]             laid out as [side=0..1][tap=0..1][c=0..H-1]
static __global__ void __launch_bounds__(256) dflash2_conv_k2(
    float* __restrict__ out, const float* __restrict__ in,
    const float* __restrict__ dyn, const float* __restrict__ base,
    int M, int H, int group_size, int side) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * H) return;
    const int t = idx / H;
    const int c = idx - t * H;
    const int n_groups = H / group_size;
    const int g = c / group_size;
    const int dyn_stride = 4 * n_groups;
    const float* dt = dyn + (size_t)t * dyn_stride + side * (2 * n_groups);
    const float w0 = dt[g]            + base[(side * 2 + 0) * H + c];
    const float w1 = dt[n_groups + g] + base[(side * 2 + 1) * H + c];
    float v = w0 * in[(size_t)t * H + c];
    if (t > 0) v += w1 * in[(size_t)(t - 1) * H + c];
    out[idx] = v;
}

// Inject K/V from target features into DFlash-2 circular SWA KV cache
static __global__ void __launch_bounds__(128) dflash2_inject_kv(
    const float* __restrict__ kv_in, int kv_stride, // [M, 2*n_kv*hd] = [K | V]
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int n_kv, int hd, int pos0, int swa, float rope_theta, float rms_eps) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = pos0 + t;
    const int slot = pos % swa;
    const float* ksrc = kv_in + (size_t)t * kv_stride + kh * hd;
    const float* vsrc = kv_in + (size_t)t * kv_stride + (n_kv + kh) * hd;

    const float val = ksrc[d];
    float ss = val * val;
    __shared__ float sm[4];
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)hd + rms_eps);
    }
    __syncthreads();
    const float xn = val * sm[0] * k_norm[d];
    // LLM_ARCH_DFLASH uses LLAMA_ROPE_TYPE_NEOX: pair (i, i + hd/2)
    __shared__ float sm_x[128];
    sm_x[d] = xn;
    __syncthreads();
    const int half = hd >> 1;
    const int pair = (d < half) ? d : (d - half);
    const float partner = sm_x[(d < half) ? (d + half) : (d - half)];
    // Nano uses theta=0 for its unrotated full-attention layer.
    const float freq = rope_theta == 0.f ? 0.f : powf(rope_theta, -2.f * (float)pair / (float)hd);
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    const float xr = (d < half) ? (xn * c - partner * s) : (partner * s + xn * c);

    const size_t koff = ((size_t)slot * n_kv + kh) * hd + d;
    k_cache[koff] = __float2half(xr);
    v_cache[koff] = __float2half(vsrc[d]);
}

// QK-Norm + NORM RoPE for DFlash-2 draft block (writes Q_rot, K_blk, V_blk; does NOT overwrite context KV cache)
static __global__ void __launch_bounds__(128) dflash2_qkv_rope(
    const float* __restrict__ qkv, int qkv_stride,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    float* __restrict__ q_out, __half* __restrict__ k_blk, __half* __restrict__ v_blk,
    int n_head, int n_kv, int hd, int pos0, float rope_theta, float rms_eps,
    const GraphStep* step = nullptr) {
    if (step) {
        pos0 = step->pos;
    }
    const int t = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = pos0 + t;
    const int q_dim = n_head * hd;
    const int kv_dim = n_kv * hd;
    const float* base = qkv + (size_t)t * qkv_stride;
    const bool is_q = bh < n_head;
    const int h = is_q ? bh : (bh - n_head);
    const float* src = is_q ? (base + h * hd) : (base + q_dim + h * hd);
    const float* nw  = is_q ? q_norm : k_norm;

    const float val = src[d];
    float ss = val * val;
    __shared__ float sm[4];
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)hd + rms_eps);
    }
    __syncthreads();
    const float xn = val * sm[0] * nw[d];
    // LLM_ARCH_DFLASH uses LLAMA_ROPE_TYPE_NEOX: pair (i, i + hd/2)
    __shared__ float sm_x[128];
    sm_x[d] = xn;
    __syncthreads();
    const int half = hd >> 1;
    const int pair = (d < half) ? d : (d - half);
    const float partner = sm_x[(d < half) ? (d + half) : (d - half)];
    // Nano uses theta=0 for its unrotated full-attention layer.
    const float freq = rope_theta == 0.f ? 0.f : powf(rope_theta, -2.f * (float)pair / (float)hd);
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    const float xr = (d < half) ? (xn * c - partner * s) : (partner * s + xn * c);

    if (is_q) {
        q_out[(size_t)t * q_dim + h * hd + d] = xr;
    } else {
        const size_t koff = ((size_t)t * n_kv + h) * hd + d;
        k_blk[koff] = __float2half(xr);
        v_blk[koff] = __float2half(base[q_dim + kv_dim + h * hd + d]);
    }
}

// Non-causal SWA attention for DFlash-2: attends over context KV [ctx_lo .. ctx_len-1] + all B draft tokens [0..B-1]
static __global__ void __launch_bounds__(128) dflash2_attn_noncausal(
    const float* __restrict__ q_rot,
    const __half* __restrict__ k_ctx, const __half* __restrict__ v_ctx,
    const __half* __restrict__ k_blk, const __half* __restrict__ v_blk,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int ctx_len, int B, int swa, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_dim = n_head * hd;
    const int kv_h = h / (n_head / n_kv);
    const int q_pos = ctx_len + t;
    const int ctx_lo = max(0, q_pos - swa + 1);
    const int n_ctx = ctx_len - ctx_lo;
    const int total_k = n_ctx + B;

    const float* qh = q_rot + (size_t)t * q_dim + h * hd;
    const float q0 = qh[lane * 4 + 0], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];

    float m_max = -1e30f, l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int ki = wave; ki < total_k; ki += 4) {
        const __half* kp_ptr;
        const __half* vp_ptr;
        if (ki < n_ctx) {
            const int slot = (ctx_lo + ki) % (swa + rewind_guard);
            const size_t base = ((size_t)slot * n_kv + kv_h) * hd + lane * 4;
            kp_ptr = k_ctx + base;
            vp_ptr = v_ctx + base;
        } else {
            const int bi = ki - n_ctx;
            const size_t base = ((size_t)bi * n_kv + kv_h) * hd + lane * 4;
            kp_ptr = k_blk + base;
            vp_ptr = v_blk + base;
        }
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(kp_ptr));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(kp_ptr + 2));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        dot *= scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(dot - m_new);
        l_sum = l_sum * alpha + beta;
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(vp_ptr));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(vp_ptr + 2));
        o0 = o0 * alpha + beta * vf0.x;
        o1 = o1 * alpha + beta * vf0.y;
        o2 = o2 * alpha + beta * vf1.x;
        o3 = o3 * alpha + beta * vf1.y;
        m_max = m_new;
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0; sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2; sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    out[(size_t)t * q_dim + h * hd + d] = (ls > 0.f) ? (od / ls) : 0.f;
}

static __global__ void __launch_bounds__(256) residual_add_f32(
    float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ============================================================================
// 9. Multi-Slot Batched Decode Kernels (N parallel agents in one forward pass!)
// ============================================================================
static __global__ void __launch_bounds__(128) qk_norm_rope_kv_slots(
    const float* __restrict__ qkvg, int qkvg_stride,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache, size_t slot_kv_stride,
    const int* __restrict__ slot_ids, const int* __restrict__ positions,
    int n_head, int n_kv, int hd, int swa, int capacity, bool is_swa,
    float rope_theta, float rms_eps) {
    const int t = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    const int sid = slot_ids[t];
    const int pos = positions[t];
    const int slot = is_swa ? (pos % capacity) : pos;
    const float* base = qkvg + (size_t)t * qkvg_stride;

    const int q_dim = n_head * hd;
    const int kv_dim = n_kv * hd;
    const bool is_q = bh < n_head;
    const int h = is_q ? bh : (bh - n_head);
    const float* src = is_q ? (base + h * hd) : (base + q_dim + h * hd);
    const float* nw  = is_q ? q_norm : k_norm;

    const float val = src[d];
    float ss = val * val;
    __shared__ float sm[4];
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)hd + rms_eps);
    }
    __syncthreads();
    const float xn = val * sm[0] * nw[d];

    float xr = xn;
    if (is_swa) {
        const float partner = __shfl_xor(xn, 1, 32);
        const int pair = d >> 1;
        const float freq = powf(rope_theta, -2.f * (float)pair / (float)hd);
        float s, c;
        sincosf((float)pos * freq, &s, &c);
        xr = ((d & 1) == 0) ? (xn * c - partner * s) : (partner * s + xn * c);
    }

    if (is_q) {
        q_out[(size_t)t * q_dim + h * hd + d] = xr;
    } else {
        const size_t koff = (size_t)sid * slot_kv_stride + ((size_t)slot * n_kv + h) * hd + d;
        k_cache[koff] = __float2half(xr);
        v_cache[koff] = __float2half(base[q_dim + kv_dim + h * hd + d]);
    }
}

static __global__ void __launch_bounds__(128) gqa_attn_gated_slots(
    const float* __restrict__ q_rot,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache, size_t slot_kv_stride,
    const int* __restrict__ slot_ids, const int* __restrict__ positions,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int swa, int capacity, bool is_swa, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_dim = n_head * hd;
    const int kv_h = h / (n_head / n_kv);
    const int sid = slot_ids[t];
    const int q_pos = positions[t];
    const int k_lo = is_swa ? max(0, q_pos - swa + 1) : 0;
    const int k_hi = q_pos + 1;

    const float* qh = q_rot + (size_t)t * q_dim + h * hd;
    const float q0 = qh[lane * 4 + 0], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];
    const __half* kc = k_cache + (size_t)sid * slot_kv_stride;
    const __half* vc = v_cache + (size_t)sid * slot_kv_stride;

    float m_max = -1e30f, l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    for (int kp = k_lo + wave; kp < k_hi; kp += 4) {
        const int slot = is_swa ? (kp % capacity) : kp;
        const size_t base = ((size_t)slot * n_kv + kv_h) * hd + lane * 4;
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(kc + base));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(kc + base + 2));
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        dot *= scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(dot - m_new);
        l_sum = l_sum * alpha + beta;
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(vc + base));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(vc + base + 2));
        o0 = o0 * alpha + beta * vf0.x;
        o1 = o1 * alpha + beta * vf0.y;
        o2 = o2 * alpha + beta * vf1.x;
        o3 = o3 * alpha + beta * vf1.y;
        m_max = m_new;
    }

    __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0; sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2; sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    const float attn_v = (ls > 0.f) ? (od / ls) : 0.f;
    const int gate_off = q_dim + 2 * n_kv * hd + h * hd + d;
    const float g = qkvg[(size_t)t * qkvg_stride + gate_off];
    out[(size_t)t * q_dim + h * hd + d] = attn_v / (1.f + expf(-g));
}

// ============================================================================
// 10. Per-32 Symmetric INT8 Global KV Cache (NoPE, linear slot == pos)
// ============================================================================
__device__ __forceinline__ int8_t quant32_wave(float v, __half& scale_out) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const __half sh = __float2half(amax > 0.f ? amax / 127.f : 1.f);
    const float sc = __half2float(sh);
    scale_out = sh;
    return (sc > 0.f) ? (int8_t)max(-127, min(127, __float2int_rn(v / sc))) : (int8_t)0;
}

__device__ __forceinline__ f16x2 i8_half_pair(uint32_t u, uint32_t selector) {
    const uint32_t p = __builtin_amdgcn_perm(u, u, selector) | 0x64006400u;
    f16x2 h;
    __builtin_memcpy(&h, &p, sizeof(h));
    return h;
}

__device__ __forceinline__ f16x8 dequant8_i8_raw(uint2 q, _Float16 scale) {
    const uint32_t u0 = q.x ^ 0x80808080u;
    const uint32_t u1 = q.y ^ 0x80808080u;
    const f16x2 sc = {scale, scale};
    const f16x2 off = {(_Float16)1152.f, (_Float16)1152.f};
    const f16x2 a = (i8_half_pair(u0, 0x0c010c00u) - off) * sc;
    const f16x2 b = (i8_half_pair(u0, 0x0c030c02u) - off) * sc;
    const f16x2 c = (i8_half_pair(u1, 0x0c010c00u) - off) * sc;
    const f16x2 d = (i8_half_pair(u1, 0x0c030c02u) - off) * sc;
    return f16x8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

__device__ __forceinline__ void dequant32_i8_raw(uint4 a, uint4 b, __half scale, f16x8 out[4]) {
    _Float16 sh;
    __builtin_memcpy(&sh, &scale, sizeof(sh));
    out[0] = dequant8_i8_raw(make_uint2(a.x, a.y), sh);
    out[1] = dequant8_i8_raw(make_uint2(a.z, a.w), sh);
    out[2] = dequant8_i8_raw(make_uint2(b.x, b.y), sh);
    out[3] = dequant8_i8_raw(make_uint2(b.z, b.w), sh);
}

__device__ __forceinline__ void dequant32_i8_to_f16(const int8_t* src, __half scale, f16x8 out[4]) {
    const uint4 a = *reinterpret_cast<const uint4*>(src);
    const uint4 b = *reinterpret_cast<const uint4*>(src + 16);
    dequant32_i8_raw(a, b, scale, out);
}

__device__ __forceinline__ float dot_i8_4(float q0, float q1, float q2, float q3, uint32_t w) {
    const float k0 = (float)(int8_t)(w & 0xffu);
    const float k1 = (float)(int8_t)((w >> 8) & 0xffu);
    const float k2 = (float)(int8_t)((w >> 16) & 0xffu);
    const float k3 = (float)(int8_t)(w >> 24);
    return q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
}

template <bool KVOnly = false>
static __global__ void __launch_bounds__(128) qk_norm_rope_kv_i8(
    const float* __restrict__ qkvg, int qkvg_stride,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    int8_t* __restrict__ k_cache8, int8_t* __restrict__ v_cache8,
    __half* __restrict__ k_scale, __half* __restrict__ v_scale,
    int n_head, int n_kv, int hd, int pos0, float rms_eps,
    const GraphStep* step = nullptr) {
    if (step) {
        pos0 = step->pos;
    }
    const int t = blockIdx.x;
    const int bh = KVOnly ? (n_head + (int)blockIdx.y) : (int)blockIdx.y;
    const int d = threadIdx.x;
    const int pos = pos0 + t;
    const float* base = qkvg + (size_t)t * qkvg_stride;

    const int q_dim = n_head * hd;
    const int kv_dim = n_kv * hd;
    const bool is_q = bh < n_head;
    const int h = is_q ? bh : (bh - n_head);
    const float* src = is_q ? (base + h * hd) : (base + q_dim + h * hd);
    const float* nw  = is_q ? q_norm : k_norm;

    const float val = src[d];
    float ss = val * val;
    __shared__ float sm[4];
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)hd + rms_eps);
    }
    __syncthreads();
    const float xn = val * sm[0] * nw[d];

    if (is_q) {
        q_out[(size_t)t * q_dim + h * hd + d] = xn;
    } else {
        __half ks, vs;
        const int8_t kq = quant32_wave(xn, ks);
        const float vv = base[q_dim + kv_dim + h * hd + d];
        const int8_t vq = quant32_wave(vv, vs);
        const size_t koff = ((size_t)pos * n_kv + h) * hd + d;
        k_cache8[koff] = kq;
        v_cache8[koff] = vq;
        if (lane == 0) {
            const size_t soff = ((size_t)pos * n_kv + h) * (hd >> 5) + wave;
            k_scale[soff] = ks;
            v_scale[soff] = vs;
        }
    }
}

__device__ __forceinline__ void attention_wave_i8(
    const int8_t* k_cache8, const int8_t* v_cache8,
    const __half* k_scale, const __half* v_scale,
    int n_kv, int kv_h, int hd, int k_lo, int k_hi,
    float q0, float q1, float q2, float q3, float scale,
    float& m_max, float& l_sum, float& o0, float& o1, float& o2, float& o3) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t stride = (size_t)n_kv * hd;
    const size_t s_stride = (size_t)n_kv * (hd >> 5);
    const size_t offset = (size_t)kv_h * hd + lane * 4;
    const size_t soffset = (size_t)kv_h * (hd >> 5) + (lane >> 3);
    int kp = k_lo + wave;
    for (; kp + 12 < k_hi; kp += 16) {
        uint32_t kw[4], vw[4];
        float ks[4], vs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t row = (size_t)(kp + j * 4);
            const size_t base = row * stride + offset;
            const size_t sbase = row * s_stride + soffset;
            kw[j] = *reinterpret_cast<const uint32_t*>(k_cache8 + base);
            vw[j] = *reinterpret_cast<const uint32_t*>(v_cache8 + base);
            ks[j] = __half2float(k_scale[sbase]);
            vs[j] = __half2float(v_scale[sbase]);
        }
        float scores[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            scores[j] = dot_i8_4(q0, q1, q2, q3, kw[j]) * ks[j];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                scores[j] += __shfl_xor(scores[j], off, 32);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float dot = scores[j] * scale;
            const float m_new = fmaxf(m_max, dot);
            const float alpha = expf(m_max - m_new);
            const float beta  = expf(dot - m_new);
            const float bv    = beta * vs[j];
            m_max = m_new;
            l_sum = l_sum * alpha + beta;
            o0 = fmaf(o0, alpha, bv * (float)(int8_t)(vw[j] & 0xffu));
            o1 = fmaf(o1, alpha, bv * (float)(int8_t)((vw[j] >> 8) & 0xffu));
            o2 = fmaf(o2, alpha, bv * (float)(int8_t)((vw[j] >> 16) & 0xffu));
            o3 = fmaf(o3, alpha, bv * (float)(int8_t)(vw[j] >> 24));
        }
    }
    for (; kp < k_hi; kp += 4) {
        const size_t row = (size_t)kp;
        const size_t base = row * stride + offset;
        const size_t sbase = row * s_stride + soffset;
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(k_cache8 + base);
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(v_cache8 + base);
        const float ks = __half2float(k_scale[sbase]);
        const float vs = __half2float(v_scale[sbase]);
        float dot = dot_i8_4(q0, q1, q2, q3, kw) * ks;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        dot *= scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta  = expf(dot - m_new);
        const float bv    = beta * vs;
        l_sum = l_sum * alpha + beta;
        o0 = fmaf(o0, alpha, bv * (float)(int8_t)(vw & 0xffu));
        o1 = fmaf(o1, alpha, bv * (float)(int8_t)((vw >> 8) & 0xffu));
        o2 = fmaf(o2, alpha, bv * (float)(int8_t)((vw >> 16) & 0xffu));
        o3 = fmaf(o3, alpha, bv * (float)(int8_t)(vw >> 24));
        m_max = m_new;
    }
}

static __global__ void __launch_bounds__(128) gqa_attn_gated_i8(
    const float* __restrict__ q_rot,
    const int8_t* __restrict__ k_cache8, const int8_t* __restrict__ v_cache8,
    const __half* __restrict__ k_scale, const __half* __restrict__ v_scale,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int pos0, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_dim = n_head * hd;
    const int kv_h = h / (n_head / n_kv);
    const int k_hi = pos0 + t + 1;

    const float* qh = q_rot + (size_t)t * q_dim + h * hd;
    const float q0 = qh[lane * 4 + 0];
    const float q1 = qh[lane * 4 + 1];
    const float q2 = qh[lane * 4 + 2];
    const float q3 = qh[lane * 4 + 3];

    float m_max = -1e30f, l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    attention_wave_i8(k_cache8, v_cache8, k_scale, v_scale, n_kv, kv_h, hd, 0, k_hi,
                      q0, q1, q2, q3, scale, m_max, l_sum, o0, o1, o2, o3);

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0;
    sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2;
    sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    const float attn_v = (ls > 0.f) ? (od / ls) : 0.f;
    const int gate_off = q_dim + 2 * n_kv * hd + h * hd + d;
    const float g = qkvg[(size_t)t * qkvg_stride + gate_off];
    out[(size_t)t * q_dim + h * hd + d] = attn_v / (1.f + expf(-g));
}

static __global__ void __launch_bounds__(128) gqa_decode_splitk_i8(
    const float* __restrict__ q_rot,
    const int8_t* __restrict__ k_cache8, const int8_t* __restrict__ v_cache8,
    const __half* __restrict__ k_scale, const __half* __restrict__ v_scale,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    int n_head, int n_kv, int hd, int pos, float scale, int n_splits) {
    const int t = blockIdx.z;
    pos += t;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kv_h = h / (n_head / n_kv);
    const int k_hi = pos + 1;
    const int chunk = (k_hi + n_splits - 1) / n_splits;
    const int s_lo = sp * chunk;
    const int s_hi = min(k_hi, s_lo + chunk);

    const float* qh = q_rot + (t * n_head + h) * hd;
    const float q0 = qh[lane * 4 + 0], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];

    float m_max = -1e30f, l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    attention_wave_i8(k_cache8, v_cache8, k_scale, v_scale, n_kv, kv_h, hd, s_lo, s_hi,
                      q0, q1, q2, q3, scale, m_max, l_sum, o0, o1, o2, o3);

    __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0; sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2; sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    const int idx = (t * n_head + h) * n_splits + sp;
    if (d == 0) { part_m[idx] = mg; part_l[idx] = ls; }
    part_o[(size_t)idx * hd + d] = od;
}

template <int BQT, bool Split = false>
static __global__ void __launch_bounds__(128) gqa_attn_pf_wmma_i8(
    const float* __restrict__ q_rot,
    const int8_t* __restrict__ k_cache8, const int8_t* __restrict__ v_cache8,
    const __half* __restrict__ k_scale, const __half* __restrict__ v_scale,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int pos0, float scale, int M,
    float* part_m = nullptr, float* part_l = nullptr, float* part_o = nullptr, VerifyTree tree = {},
    const GraphStep* step = nullptr) {
    if (step) {
        pos0 = step->pos;
        tree = step->tree;
    }
    constexpr int QH = 16;
    constexpr int HD = 128;
    constexpr int BKV = 64;
    constexpr int PAD = 8;
    constexpr int QROWS = BQT * QH;
    constexpr float LOG2E = 1.4426950408889634f;

    const int kv_h = blockIdx.x;
    const int t0 = blockIdx.y * BQT;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane & 15;
    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int wn = wave * 16;

    const int q_dim = n_head * HD;
    const size_t kv_dim = (size_t)n_kv * HD;
    const size_t sc_dim = (size_t)n_kv * 4;
    const float q_scale = scale * LOG2E;

    __shared__ alignas(16) _Float16 sQ[QROWS][HD + PAD];
    __shared__ alignas(16) union {
        _Float16 sK[BKV][HD + PAD];
        _Float16 sVT[HD][BKV + PAD];
        float    sS[QROWS][BKV];
    } u;
    __shared__ alignas(16) _Float16 sP[QROWS][BKV + PAD];
    __shared__ float sMax[QROWS], sScale[QROWS], sL[QROWS];

    {
        const int qr = tid >> 3;
        const int qc = (tid & 7) << 4;
        const int gh = kv_h * QH + qr;
#pragma unroll
        for (int b = 0; b < BQT; ++b) {
            const int t = t0 + b;
            if (t < M) {
                const float4* qp = reinterpret_cast<const float4*>(q_rot + (size_t)t * q_dim + gh * HD + qc);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4 v0 = qp[2 * q], v1 = qp[2 * q + 1];
                    st_f16x8(&sQ[b * QH + qr][qc + q * 8], f16x8{
                        (_Float16)(v0.x * q_scale), (_Float16)(v0.y * q_scale),
                        (_Float16)(v0.z * q_scale), (_Float16)(v0.w * q_scale),
                        (_Float16)(v1.x * q_scale), (_Float16)(v1.y * q_scale),
                        (_Float16)(v1.z * q_scale), (_Float16)(v1.w * q_scale)});
                }
            } else {
                const f16x8 z = {};
                st_f16x8(&sQ[b * QH + qr][qc], z);
                st_f16x8(&sQ[b * QH + qr][qc + 8], z);
            }
        }
    }
    for (int r = tid; r < QROWS; r += 128) {
        sMax[r] = -INFINITY;
        sL[r] = 0.f;
    }
    __syncthreads();

    int k_hi[BQT];
#pragma unroll
    for (int b = 0; b < BQT; ++b) {
        const int t = t0 + b;
        k_hi[b] = (t < M) ? (pos0 + (Split ? tree.depth(t) : t) + 1) : 0;
    }
    static_assert(!Split || BQT == 1);
    int max_hi = Split ? k_hi[0] : pos0 + min(t0 + BQT, M);
    int start = 0;
    if constexpr (Split) split_kv_tiles<BKV>(start, max_hi);

    f32x8 o[BQT][2];
#pragma unroll
    for (int b = 0; b < BQT; ++b) { o[b][0] = {}; o[b][1] = {}; }

    const int kv_r = tid >> 1;
    const int kv_c = (tid & 1) << 6;
    const size_t kv_head_off = (size_t)kv_h * HD;
    const size_t sc_head_off = (size_t)kv_h * 4;

    for (int j0 = start; j0 < max_hi; j0 += BKV) {
        const int j = j0 + kv_r;
        const bool tok_ok = j < max_hi;
        const int slot = Split && tok_ok ? tree.physical(t0, j, pos0) : j;
        const size_t kv_row_off = (size_t)slot * kv_dim + kv_head_off + kv_c;
        const size_t sc_row_off = (size_t)slot * sc_dim + sc_head_off + (kv_c >> 5);

        f32x8 s_acc[BQT];
#pragma unroll
        for (int b = 0; b < BQT; ++b) s_acc[b] = {};

        if (tok_ok) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                f16x8 dec[4];
                dequant32_i8_to_f16(k_cache8 + kv_row_off + g * 32, k_scale[sc_row_off + g], dec);
#pragma unroll
                for (int q = 0; q < 4; ++q) st_f16x8(&u.sK[kv_r][kv_c + g * 32 + q * 8], dec[q]);
            }
        } else {
            const f16x8 z = {};
#pragma unroll
            for (int q = 0; q < 8; ++q) st_f16x8(&u.sK[kv_r][kv_c + q * 8], z);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < HD; ks += 16) {
            const f16x16 kv = ld_f16x16(&u.sK[wn + lr][ks]);
#pragma unroll
            for (int b = 0; b < BQT; ++b) {
                const f16x16 qv = ld_f16x16(&sQ[b * QH + lr][ks]);
                s_acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qv, kv, s_acc[b]);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < BQT; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) u.sS[b * QH + 2 * i + lh][wn + lc] = s_acc[b][i];
        }
        __syncthreads();

        const int c0 = lane;
        const int c1 = lane + 32;
#pragma unroll
        for (int b = 0; b < BQT; ++b) {
            const int hi = k_hi[b];
            const bool v0 = (j0 + c0 < hi);
            const bool v1 = (j0 + c1 < hi);
#pragma unroll
            for (int hp = 0; hp < 4; ++hp) {
                const int row = b * QH + wave + hp * 4;
                const float x0 = v0 ? u.sS[row][c0] : -INFINITY;
                const float x1 = v1 ? u.sS[row][c1] : -INFINITY;
                float mt = fmaxf(x0, x1);
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o2, 32));
                const float m_old = sMax[row];
                const float m_new = fmaxf(m_old, mt);
                const float sc = (m_old == -INFINITY) ? 0.f : exp2f(m_old - m_new);
                const float p0 = v0 ? exp2f(x0 - m_new) : 0.f;
                const float p1 = v1 ? exp2f(x1 - m_new) : 0.f;
                float lt = p0 + p1;
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) lt += __shfl_xor(lt, o2, 32);
                sP[row][c0] = (_Float16)p0;
                sP[row][c1] = (_Float16)p1;
                if (lane == 0) {
                    sScale[row] = sc;
                    sL[row] = sL[row] * sc + lt;
                    sMax[row] = m_new;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < BQT; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rsc = sScale[b * QH + 2 * i + lh];
                o[b][0][i] *= rsc;
                o[b][1][i] *= rsc;
            }
        }

        if (tok_ok) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                f16x8 dec[4];
                dequant32_i8_to_f16(v_cache8 + kv_row_off + g * 32, v_scale[sc_row_off + g], dec);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const f16x8 r = dec[q];
#pragma unroll
                    for (int i = 0; i < 8; ++i) u.sVT[kv_c + g * 32 + q * 8 + i][kv_r] = r[i];
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) u.sVT[kv_c + i][kv_r] = (_Float16)0.f;
        }
        __syncthreads();
#pragma unroll
        for (int d_idx = 0; d_idx < 2; ++d_idx) {
            const int d0 = d_idx * 64;
#pragma unroll
            for (int ks = 0; ks < BKV; ks += 16) {
                const f16x16 vt = ld_f16x16(&u.sVT[d0 + wn + lr][ks]);
#pragma unroll
                for (int b = 0; b < BQT; ++b) {
                    const f16x16 pv = ld_f16x16(&sP[b * QH + lr][ks]);
                    o[b][d_idx] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pv, vt, o[b][d_idx]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < BQT; ++b) {
        const int t = t0 + b;
        if (t >= M) continue;
        const size_t q_base = (size_t)t * q_dim;
        const size_t g_base = (size_t)t * qkvg_stride + q_dim + 2 * kv_dim;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = 2 * i + lh;
            const int gh = kv_h * QH + h;
            const float ls = sL[b * QH + h];
            const float inv_l = (ls > 0.f) ? (1.f / ls) : 0.f;
#pragma unroll
            for (int d_idx = 0; d_idx < 2; ++d_idx) {
                const int d = d_idx * 64 + wn + lc;
                if constexpr (Split) {
                    const int idx = (t * n_head + gh) * gridDim.z + blockIdx.z;
                    if (d == 0) {
                        // The decode reducer uses natural exponentials.
                        part_m[idx] = sMax[b * QH + h] / LOG2E;
                        part_l[idx] = ls;
                    }
                    part_o[(size_t)idx * HD + d] = o[b][d_idx][i];
                    continue;
                }
                const float attn_v = o[b][d_idx][i] * inv_l;
                const float g = qkvg[g_base + gh * HD + d];
                out[q_base + gh * HD + d] = attn_v / (1.f + expf(-g));
            }
        }
    }
}

static __global__ void __launch_bounds__(128) qk_norm_rope_kv_slots_i8(
    const float* __restrict__ qkvg, int qkvg_stride,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    int8_t* __restrict__ k_cache8, int8_t* __restrict__ v_cache8, size_t slot_kv_stride,
    __half* __restrict__ k_scale, __half* __restrict__ v_scale, size_t slot_sc_stride,
    const int* __restrict__ slot_ids, const int* __restrict__ positions,
    int n_head, int n_kv, int hd, float rms_eps) {
    const int t = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    const int sid = slot_ids[t];
    const int pos = positions[t];
    const float* base = qkvg + (size_t)t * qkvg_stride;

    const int q_dim = n_head * hd;
    const int kv_dim = n_kv * hd;
    const bool is_q = bh < n_head;
    const int h = is_q ? bh : (bh - n_head);
    const float* src = is_q ? (base + h * hd) : (base + q_dim + h * hd);
    const float* nw  = is_q ? q_norm : k_norm;

    const float val = src[d];
    float ss = val * val;
    __shared__ float sm[4];
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 4) ? sm[lane] : 0.f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(s / (float)hd + rms_eps);
    }
    __syncthreads();
    const float xn = val * sm[0] * nw[d];

    if (is_q) {
        q_out[(size_t)t * q_dim + h * hd + d] = xn;
    } else {
        __half ks, vs;
        const int8_t kq = quant32_wave(xn, ks);
        const float vv = base[q_dim + kv_dim + h * hd + d];
        const int8_t vq = quant32_wave(vv, vs);
        const size_t koff = (size_t)sid * slot_kv_stride + ((size_t)pos * n_kv + h) * hd + d;
        k_cache8[koff] = kq;
        v_cache8[koff] = vq;
        if (lane == 0) {
            const size_t soff = (size_t)sid * slot_sc_stride + ((size_t)pos * n_kv + h) * (hd >> 5) + wave;
            k_scale[soff] = ks;
            v_scale[soff] = vs;
        }
    }
}

static __global__ void __launch_bounds__(128) gqa_attn_gated_slots_i8(
    const float* __restrict__ q_rot,
    const int8_t* __restrict__ k_cache8, const int8_t* __restrict__ v_cache8, size_t slot_kv_stride,
    const __half* __restrict__ k_scale, const __half* __restrict__ v_scale, size_t slot_sc_stride,
    const int* __restrict__ slot_ids, const int* __restrict__ positions,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_dim = n_head * hd;
    const int kv_h = h / (n_head / n_kv);
    const int sid = slot_ids[t];
    const int k_hi = positions[t] + 1;

    const float* qh = q_rot + (size_t)t * q_dim + h * hd;
    const float q0 = qh[lane * 4 + 0], q1 = qh[lane * 4 + 1], q2 = qh[lane * 4 + 2], q3 = qh[lane * 4 + 3];
    const int8_t* kc = k_cache8 + (size_t)sid * slot_kv_stride;
    const int8_t* vc = v_cache8 + (size_t)sid * slot_kv_stride;
    const __half* ks = k_scale + (size_t)sid * slot_sc_stride;
    const __half* vs = v_scale + (size_t)sid * slot_sc_stride;

    float m_max = -1e30f, l_sum = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

    attention_wave_i8(kc, vc, ks, vs, n_kv, kv_h, hd, 0, k_hi,
                      q0, q1, q2, q3, scale, m_max, l_sum, o0, o1, o2, o3);

    __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_max; sm_l[wave] = l_sum; }
    sm_o[wave][lane * 4 + 0] = o0; sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2; sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    const int d = threadIdx.x;
    const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float ls = 0.f, od = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.f) {
            const float ew = expf(sm_m[w] - mg);
            ls += sm_l[w] * ew;
            od += sm_o[w][d] * ew;
        }
    }
    const float attn_v = (ls > 0.f) ? (od / ls) : 0.f;
    const int gate_off = q_dim + 2 * n_kv * hd + h * hd + d;
    const float g = qkvg[(size_t)t * qkvg_stride + gate_off];
    out[(size_t)t * q_dim + h * hd + d] = attn_v / (1.f + expf(-g));
}

// ============================================================================
// 11. Wave-per-token shared-prefix verify & long-context prefill (gfx1100)
// ============================================================================
__device__ __forceinline__ int glimmer_k_vec_idx(int row, int dg) {
    return row * 16 + (dg ^ (row & 7));
}

__device__ __forceinline__ int glimmer_vt_vec_idx(int d, int tg) {
    return d * 8 + (tg ^ (d & 7));
}

__device__ __forceinline__ f16x8 ld_f16x8_s(const f16x8* p) {
    return *p;
}

__device__ __forceinline__ f16x16 pack_f16x16(f16x8 lo, f16x8 hi) {
    f16x16 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = lo[i];
        r[i + 8] = hi[i];
    }
    return r;
}

__device__ __forceinline__ void transpose_8x8_f16(f16x8& v) {
    uint16_t a[8];
    __builtin_memcpy(a, &v, sizeof(a));
    const int g = threadIdx.x & 7;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const int bit = 1 << b;
        const bool hi = (g & bit) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i & bit) continue;
            const uint32_t send = hi ? (uint32_t)a[i] : (uint32_t)a[i | bit];
            const uint32_t recv = (uint32_t)__shfl_xor(send, bit, 32);
            if (hi) a[i] = (uint16_t)recv;
            else    a[i | bit] = (uint16_t)recv;
        }
    }
    __builtin_memcpy(&v, a, sizeof(a));
}

// Cooperatively load [j0 .. min(j0+64, prefix_end)) of K (64x128) into swizzled sK[64*16].
template <int THREADS, bool Int8>
__device__ __forceinline__ void load_k_tile_swizzled(
    f16x8* sK,
    const void* k_cache, const __half* k_scale,
    int n_kv, int kv_h, int j0, int prefix_end) {
    constexpr int HD = 128;
    const size_t kv_dim = (size_t)n_kv * HD;
    const size_t sc_dim = (size_t)n_kv * 4;
    const size_t kv_head = (size_t)kv_h * HD;
    const size_t sc_head = (size_t)kv_h * 4;
    if constexpr (Int8) {
        const int8_t* k8 = static_cast<const int8_t*>(k_cache);
        // 64 rows * 4 groups (32 elements each) = 256 group loads.
        for (int idx = threadIdx.x; idx < 256; idx += THREADS) {
            const int r = idx >> 2;
            const int g = idx & 3;
            const int j = j0 + r;
            const int dg0 = g * 4;
            if (j < prefix_end) {
                f16x8 dec[4];
                dequant32_i8_to_f16(
                    k8 + (size_t)j * kv_dim + kv_head + g * 32,
                    k_scale[(size_t)j * sc_dim + sc_head + g], dec);
#pragma unroll
                for (int q = 0; q < 4; ++q) sK[glimmer_k_vec_idx(r, dg0 + q)] = dec[q];
            } else {
                const f16x8 z = {};
#pragma unroll
                for (int q = 0; q < 4; ++q) sK[glimmer_k_vec_idx(r, dg0 + q)] = z;
            }
        }
    } else {
        const __half* k16 = static_cast<const __half*>(k_cache);
        // 64 rows * 16 vecs (8 halfs each) = 1024 vec loads.
        for (int idx = threadIdx.x; idx < 1024; idx += THREADS) {
            const int r = idx >> 4;
            const int dg = idx & 15;
            const int j = j0 + r;
            if (j < prefix_end) {
                sK[glimmer_k_vec_idx(r, dg)] = *reinterpret_cast<const f16x8*>(
                    k16 + (size_t)j * kv_dim + kv_head + dg * 8);
            } else {
                sK[glimmer_k_vec_idx(r, dg)] = f16x8{};
            }
        }
    }
}

// Cooperatively load & transpose [j0 .. min(j0+64, prefix_end)) of V (64x128) into swizzled sVT[128*8].
template <int THREADS, bool Int8>
__device__ __forceinline__ void load_vt_tile_swizzled(
    f16x8* sVT,
    const void* v_cache, const __half* v_scale,
    int n_kv, int kv_h, int j0, int prefix_end) {
    constexpr int HD = 128;
    constexpr int WAVES = THREADS / 32;
    const size_t kv_dim = (size_t)n_kv * HD;
    const size_t sc_dim = (size_t)n_kv * 4;
    const size_t kv_head = (size_t)kv_h * HD;
    const size_t sc_head = (size_t)kv_h * 4;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // 8 tiles of (32 tokens x 32 dims): tile_t in {0,1}, tile_g in {0..3}.
    // Each wave takes one (tile_t, tile_g) tile per iteration, doing 4x 8x8 transposes.
    for (int tile = wave; tile < 8; tile += WAVES) {
        const int tg_base = (tile >> 2) * 4;
        const int g = tile & 3;
        const int r = tg_base * 8 + lane;
        const int j = j0 + r;
        const int d0 = g * 32;
        f16x8 dec[4];
        if (j < prefix_end) {
            if constexpr (Int8) {
                const int8_t* v8 = static_cast<const int8_t*>(v_cache);
                dequant32_i8_to_f16(
                    v8 + (size_t)j * kv_dim + kv_head + d0,
                    v_scale[(size_t)j * sc_dim + sc_head + g], dec);
            } else {
                const __half* v16 = static_cast<const __half*>(v_cache);
                const f16x8* vp = reinterpret_cast<const f16x8*>(
                    v16 + (size_t)j * kv_dim + kv_head + d0);
#pragma unroll
                for (int q = 0; q < 4; ++q) dec[q] = vp[q];
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) dec[q] = f16x8{};
        }
        const int tg = tg_base + (lane >> 3);
        const int d_lane = lane & 7;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            transpose_8x8_f16(dec[q]);
            sVT[glimmer_vt_vec_idx(d0 + q * 8 + d_lane, tg)] = dec[q];
        }
    }
}

// ============================================================================
// 11b. Register-only transposed FlashAttention helpers (gfx1100 Wave32)
//      S^T = K * Q^T,  O^T = V^T * P^T  -> ZERO LDS for scores/probabilities!
// ============================================================================
struct alignas(16) AttnTileLds {
    union {
        f16x8 k[64 * 16];
        f16x8 vt[128 * 8];
    };
};
static_assert(sizeof(AttnTileLds) == 16384);

struct alignas(16) VerifyTailLds {
    _Float16 k[16][128];
    _Float16 v[16][128];
};
static_assert(sizeof(VerifyTailLds) == 8192);

struct AttnKVView {
    const void* data;
    const __half* scales;
    int n_kv;
    int kv_h;
    int capacity;   // 0 = linear global cache
};

template <bool Int8>
struct AttnRaw8;

template <>
struct AttnRaw8<true> {
    uint2 q;
    _Float16 scale;
};

template <>
struct AttnRaw8<false> {
    f16x8 v;
};

template <bool Int8>
__device__ __forceinline__ AttnRaw8<Int8> attn_load8(
    const AttnKVView& view, int slot, int dg, bool valid) {
    AttnRaw8<Int8> r{};
    if (!valid) return r;
    const size_t off = ((size_t)slot * view.n_kv + view.kv_h) * 128 + dg * 8;
    if constexpr (Int8) {
        const auto* p = static_cast<const int8_t*>(view.data);
        r.q = *reinterpret_cast<const uint2*>(p + off);
        const size_t si = ((size_t)slot * view.n_kv + view.kv_h) * 4 + (dg >> 2);
        __builtin_memcpy(&r.scale, view.scales + si, sizeof(_Float16));
    } else {
        const auto* p = static_cast<const _Float16*>(view.data);
        r.v = *reinterpret_cast<const f16x8*>(p + off);
    }
    return r;
}

template <bool Int8>
__device__ __forceinline__ f16x8 attn_expand8(const AttnRaw8<Int8>& r) {
    if constexpr (Int8) return dequant8_i8_raw(r.q, r.scale);
    else                return r.v;
}

template <int THREADS, bool Int8>
struct AttnRawTile {
    static constexpr int Count = 1024 / THREADS;
    AttnRaw8<Int8> v[Count];
};

template <int THREADS, bool Int8>
__device__ __forceinline__ void prefetch_k_raw(
    AttnRawTile<THREADS, Int8>& raw,
    const AttnKVView& view, int j0, int lo, int hi) {
    const int tid = threadIdx.x;
    const int base = view.capacity ? (j0 % view.capacity) : j0;
#pragma unroll
    for (int i = 0; i < 1024 / THREADS; ++i) {
        const int idx = tid + i * THREADS;
        const int r   = idx >> 4;
        const int dg  = idx & 15;
        const int j   = j0 + r;
        int slot = base + r;
        if (view.capacity && slot >= view.capacity) slot -= view.capacity;
        raw.v[i] = attn_load8<Int8>(view, slot, dg, j >= lo && j < hi);
    }
}

template <int THREADS, bool Int8>
__device__ __forceinline__ void store_k_raw(
    f16x8* sk, const AttnRawTile<THREADS, Int8>& raw) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 1024 / THREADS; ++i) {
        const int idx = tid + i * THREADS;
        const int r   = idx >> 4;
        const int dg  = idx & 15;
        sk[glimmer_k_vec_idx(r, dg)] = attn_expand8<Int8>(raw.v[i]);
    }
}

template <int THREADS, bool Int8>
__device__ __forceinline__ void prefetch_v_raw(
    AttnRawTile<THREADS, Int8>& raw,
    const AttnKVView& view, int j0, int lo, int hi) {
    const int tid = threadIdx.x;
    const int base = view.capacity ? (j0 % view.capacity) : j0;
#pragma unroll
    for (int i = 0; i < 1024 / THREADS; ++i) {
        const int idx  = tid + i * THREADS;
        const int row8 = idx & 7;
        const int tile = idx >> 3;
        const int dg   = tile & 15;
        const int tg   = tile >> 4;
        const int r    = tg * 8 + row8;
        const int j    = j0 + r;
        int slot = base + r;
        if (view.capacity && slot >= view.capacity) slot -= view.capacity;
        raw.v[i] = attn_load8<Int8>(view, slot, dg, j >= lo && j < hi);
    }
}

template <int THREADS, bool Int8>
__device__ __forceinline__ void store_vt_raw(
    f16x8* svt, const AttnRawTile<THREADS, Int8>& raw) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 1024 / THREADS; ++i) {
        const int idx    = tid + i * THREADS;
        const int d_lane = idx & 7;
        const int tile   = idx >> 3;
        const int dg     = tile & 15;
        const int tg     = tile >> 4;
        f16x8 v = attn_expand8<Int8>(raw.v[i]);
        transpose_8x8_f16(v);
        const int d = dg * 8 + d_lane;
        svt[glimmer_vt_vec_idx(d, tg)] = v;
    }
}

__device__ __forceinline__ float attn_other_half(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
    const uint32_t u = __float_as_uint(x);
    const uint32_t v = __builtin_amdgcn_permlanex16(
        u, u, 0x76543210u, 0xfedcba98u, false, false);
    return __uint_as_float(v);
#else
    return __shfl_xor(x, 16, 32);
#endif
}

struct AttnRegState {
    f32x8 o[8];
    float m;
    float l;
};

__device__ __forceinline__ void attn_init(AttnRegState& a) {
    a.m = -INFINITY;
    a.l = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) a.o[d] = {};
}

// Compute one 16-key probability fragment B operand from s_frag in registers.
// Ensures p[lane r] == p[lane r+16] bitwise.
__device__ __forceinline__ f16x16 attn_build_p16(
    const f32x8& s_frag, float mnew, int lh, float& partial) {
    f16x16 pb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = s_frag[i];
        const float e = (v == -INFINITY) ? 0.f : exp2f(v - mnew);
        const float other = attn_other_half(e);
        partial += e;
        pb[2 * i]     = (_Float16)(lh ? other : e);
        pb[2 * i + 1] = (_Float16)(lh ? e : other);
    }
    return pb;
}

template <bool Split, bool HalfOut = false>
__device__ __forceinline__ void attn_store_out(
    const AttnRegState& a,
    const float* __restrict__ qkvg, int qkvg_stride,
    void* __restrict__ out,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    int t, int kv_h, int n_head, int n_kv, int lr, int lh) {
    constexpr float LOG2E = 1.4426950408889634f;
    const int gh = kv_h * 16 + lr;
    const size_t row = (size_t)t * n_head + gh;
    if constexpr (Split) {
        const size_t idx = row * gridDim.z + blockIdx.z;
        if (lh == 0) {
            part_m[idx] = a.m / LOG2E;
            part_l[idx] = a.l;
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dim = d * 16 + 2 * i + lh;
                part_o[idx * 128 + dim] = a.o[d][i];
            }
        }
    } else {
        const float inv_l = (a.l > 0.f) ? (1.f / a.l) : 0.f;
        const size_t base = row * 128;
        const size_t gate_base = (size_t)t * qkvg_stride + n_head * 128 + 2 * n_kv * 128 + gh * 128;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dim = d * 16 + 2 * i + lh;
                const float g = qkvg[gate_base + dim];
                const float y = (a.o[d][i] * inv_l) / (1.f + expf(-g));
                if constexpr (HalfOut) static_cast<_Float16*>(out)[base + dim] = (_Float16)y;
                else                   static_cast<float*>(out)[base + dim] = y;
            }
        }
    }
}

__device__ __forceinline__ int tree_phys_off(uint16_t my_path, int key, int pos0) {
    if (!my_path) return key - pos0;
    unsigned bits = my_path;
    const int steps = key - pos0;
    for (int i = 0; i < steps; ++i) bits &= bits - 1;
    return __ffs(bits) - 1;
}

template <int BQT, bool Int8>
static __global__ void __launch_bounds__(BQT * 32) gqa_verify_shared_wmma(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale, const __half* __restrict__ v_scale,
    int n_head, int n_kv, int pos0, float scale, int M,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    VerifyTree tree = {}, const GraphStep* step = nullptr) {
    if (step) {
        pos0 = step->pos;
        tree = step->tree;
    }
    constexpr int QH = 16;
    constexpr int HD = 128;
    constexpr int BKV = 64;
    constexpr int THREADS = BQT * 32;
    constexpr float LOG2E = 1.4426950408889634f;

    const int kv_h = blockIdx.x;
    const int t0 = blockIdx.y * BQT;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane & 15;
    const int lh = lane >> 4;
    const int t = t0 + wave;
    const bool wave_active = (t < M);

    const size_t kv_dim = (size_t)n_kv * HD;
    const size_t sc_dim = (size_t)n_kv * 4;
    const float q_scale = scale * LOG2E;

    __shared__ AttnTileLds sm;
    __shared__ VerifyTailLds tail;
    __shared__ int s_lo, s_hi;

    // Persistent scaled Q fragments (identical in lanes r and r+16).
    f16x16 q_reg[8];
    {
        const int safe_t = min(t, M - 1);
        const int gh = kv_h * QH + lr;
        const float4* qp = reinterpret_cast<const float4*>(q_rot + ((size_t)safe_t * n_head + gh) * HD);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v0 = qp[4 * k + 0];
            const float4 v1 = qp[4 * k + 1];
            const float4 v2 = qp[4 * k + 2];
            const float4 v3 = qp[4 * k + 3];
            q_reg[k] = f16x16{
                (_Float16)(v0.x * q_scale), (_Float16)(v0.y * q_scale),
                (_Float16)(v0.z * q_scale), (_Float16)(v0.w * q_scale),
                (_Float16)(v1.x * q_scale), (_Float16)(v1.y * q_scale),
                (_Float16)(v1.z * q_scale), (_Float16)(v1.w * q_scale),
                (_Float16)(v2.x * q_scale), (_Float16)(v2.y * q_scale),
                (_Float16)(v2.z * q_scale), (_Float16)(v2.w * q_scale),
                (_Float16)(v3.x * q_scale), (_Float16)(v3.y * q_scale),
                (_Float16)(v3.z * q_scale), (_Float16)(v3.w * q_scale)};
        }
    }

    if (tid == 0) {
        s_lo = 0x7fffffff;
        s_hi = 0;
    }
    __syncthreads();

    const uint16_t my_path = (wave_active && tree.path[0]) ? tree.path[t] : 0;
    int begin_t = 0, end_t = 0;
    if (wave_active) {
        const int depth = my_path ? (__popc(my_path) - 1) : t;
        end_t = pos0 + depth + 1;
        split_kv_tiles<BKV>(begin_t, end_t);
        if (lane == 0 && begin_t < end_t) {
            atomicMin(&s_lo, begin_t);
            atomicMax(&s_hi, end_t);
        }
    }
    __syncthreads();

    const int shared_begin = s_lo;
    const int shared_end = s_hi;

    AttnRegState a;
    attn_init(a);

    if (shared_begin < shared_end) {
        const int prefix_end = min(shared_end, pos0);
        const AttnKVView k_view{k_cache, k_scale, n_kv, kv_h, 0};
        const AttnKVView v_view{v_cache, v_scale, n_kv, kv_h, 0};
        AttnRawTile<THREADS, Int8> raw;

        prefetch_k_raw<THREADS, Int8>(raw, k_view, shared_begin, shared_begin, prefix_end);

        // 1. Fast pure-prefix loop (zero tail/tree register overhead!).
        int j0 = shared_begin;
        for (; j0 + BKV <= pos0 && j0 < shared_end; j0 += BKV) {
            const bool row_live = wave_active && (begin_t < end_t) && (j0 < end_t) && (j0 + BKV > begin_t);

            store_k_raw<THREADS, Int8>(sm.k, raw);
            __syncthreads();

            prefetch_v_raw<THREADS, Int8>(raw, v_view, j0, shared_begin, prefix_end);
            pf_sched_barrier();

            f32x8 s[4] = {};
            if (row_live) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r = p * 16 + lr;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const f16x16 kfrag = pack_f16x16(
                            sm.k[glimmer_k_vec_idx(r, 2 * k)],
                            sm.k[glimmer_k_vec_idx(r, 2 * k + 1)]);
                        s[p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kfrag, q_reg[k], s[p]);
                        if ((k & 1) == 1) pf_sched_barrier();
                    }
                }
            }
            __syncthreads();

            store_vt_raw<THREADS, Int8>(sm.vt, raw);
            __syncthreads();

            if (j0 + BKV < shared_end)
                prefetch_k_raw<THREADS, Int8>(raw, k_view, j0 + BKV, shared_begin, prefix_end);
            pf_sched_barrier();

            if (row_live) {
                float tile_max = -INFINITY;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int j = j0 + b * 16 + 2 * i + lh;
                        const float v = (j >= begin_t && j < end_t) ? s[b][i] : -INFINITY;
                        s[b][i] = v;
                        tile_max = fmaxf(tile_max, v);
                    }
                }
                tile_max = fmaxf(tile_max, attn_other_half(tile_max));
                if (tile_max != -INFINITY) {
                    const float mnew = fmaxf(a.m, tile_max);
                    const float alpha = (a.m == -INFINITY) ? 0.f : exp2f(a.m - mnew);
#pragma unroll
                    for (int d = 0; d < 8; ++d) a.o[d] *= alpha;
                    float partial = 0.f;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const f16x16 pb = attn_build_p16(s[b], mnew, lh, partial);
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const int dim = d * 16 + lr;
                            const f16x16 vfrag = pack_f16x16(
                                sm.vt[glimmer_vt_vec_idx(dim, 2 * b)],
                                sm.vt[glimmer_vt_vec_idx(dim, 2 * b + 1)]);
                            a.o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vfrag, pb, a.o[d]);
                            if ((d & 1) == 1) pf_sched_barrier();
                        }
                    }
                    a.l = a.l * alpha + (partial + attn_other_half(partial));
                    a.m = mnew;
                }
            }
            __syncthreads();
        }

        // 2. Tail-intersecting loop (at most 1-2 tiles per split).
        if (j0 < shared_end) {
            const size_t kv_head = (size_t)kv_h * HD;
            const size_t sc_head = (size_t)kv_h * 4;
            if constexpr (Int8) {
                const int8_t* k8 = static_cast<const int8_t*>(k_cache);
                const int8_t* v8 = static_cast<const int8_t*>(v_cache);
                const int total_g = M * 4;
                for (int idx = tid; idx < total_g; idx += THREADS) {
                    const int r = idx >> 2;
                    const int g = idx & 3;
                    const int slot = pos0 + r;
                    f16x8 dk[4], dv[4];
                    dequant32_i8_to_f16(k8 + (size_t)slot * kv_dim + kv_head + g * 32,
                                        k_scale[(size_t)slot * sc_dim + sc_head + g], dk);
                    dequant32_i8_to_f16(v8 + (size_t)slot * kv_dim + kv_head + g * 32,
                                        v_scale[(size_t)slot * sc_dim + sc_head + g], dv);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        st_f16x8(&tail.k[r][g * 32 + q * 8], dk[q]);
                        st_f16x8(&tail.v[r][g * 32 + q * 8], dv[q]);
                    }
                }
            } else {
                const __half* k16 = static_cast<const __half*>(k_cache);
                const __half* v16 = static_cast<const __half*>(v_cache);
                const int total_v = M * 16;
                for (int idx = tid; idx < total_v; idx += THREADS) {
                    const int r = idx >> 4;
                    const int dg = idx & 15;
                    const int slot = pos0 + r;
                    const f16x8 kv = *reinterpret_cast<const f16x8*>(k16 + (size_t)slot * kv_dim + kv_head + dg * 8);
                    const f16x8 vv = *reinterpret_cast<const f16x8*>(v16 + (size_t)slot * kv_dim + kv_head + dg * 8);
                    st_f16x8(&tail.k[r][dg * 8], kv);
                    st_f16x8(&tail.v[r][dg * 8], vv);
                }
            }
            __syncthreads();

#pragma unroll 1
            for (; j0 < shared_end; j0 += BKV) {
                const bool row_live = wave_active && (begin_t < end_t) && (j0 < end_t) && (j0 + BKV > begin_t);

                store_k_raw<THREADS, Int8>(sm.k, raw);
                __syncthreads();

                prefetch_v_raw<THREADS, Int8>(raw, v_view, j0, shared_begin, prefix_end);

                f32x8 s[4] = {};
                if (row_live) {
                    // 1. Prefix QK via WMMA (sm.k already zero-fills j >= pos0).
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r = p * 16 + lr;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const f16x16 kfrag = pack_f16x16(
                                sm.k[glimmer_k_vec_idx(r, 2 * k)],
                                sm.k[glimmer_k_vec_idx(r, 2 * k + 1)]);
                            s[p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kfrag, q_reg[k], s[p]);
                        }
                    }
                    // 2. Tail QK (j >= pos0): read Q from L1 cache directly to avoid q_reg[] alloca/scratch!
                    if (j0 + BKV > pos0) {
                        const float* qp_tail = q_rot + ((size_t)t * n_head + (kv_h * QH + lr)) * HD;
                        auto tail_qk = [&](int j, float cur_s) -> float {
                            if (j >= pos0 && j >= begin_t && j < end_t) {
                                const int phys = tree_phys_off(my_path, j, pos0);
                                float dot = 0.f;
#pragma unroll 1
                                for (int d = 0; d < HD; d += 8) {
                                    const f16x8 kf = *reinterpret_cast<const f16x8*>(&tail.k[phys][d]);
#pragma unroll
                                    for (int e = 0; e < 8; ++e)
                                        dot = fmaf((float)kf[e], (float)(_Float16)(qp_tail[d + e] * q_scale), dot);
                                }
                                return dot;
                            }
                            return cur_s;
                        };
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                s[p][i] = tail_qk(j0 + p * 16 + 2 * i + lh, s[p][i]);
                        }
                    }
                }
                __syncthreads();

                store_vt_raw<THREADS, Int8>(sm.vt, raw);
                __syncthreads();

                if (j0 + BKV < shared_end)
                    prefetch_k_raw<THREADS, Int8>(raw, k_view, j0 + BKV, shared_begin, prefix_end);

                if (row_live) {
                    float tile_max = -INFINITY;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int j = j0 + b * 16 + 2 * i + lh;
                            const float v = (j >= begin_t && j < end_t) ? s[b][i] : -INFINITY;
                            s[b][i] = v;
                            tile_max = fmaxf(tile_max, v);
                        }
                    }
                    tile_max = fmaxf(tile_max, attn_other_half(tile_max));
                    if (tile_max != -INFINITY) {
                        const float mnew = fmaxf(a.m, tile_max);
                        const float alpha = (a.m == -INFINITY) ? 0.f : exp2f(a.m - mnew);
#pragma unroll
                        for (int d = 0; d < 8; ++d) a.o[d] *= alpha;
                        float partial = 0.f;
                        // 1. Prefix contribution via WMMA (sm.vt already zero-fills j >= pos0).
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const f16x16 pb = attn_build_p16(s[b], mnew, lh, partial);
#pragma unroll
                            for (int d = 0; d < 8; ++d) {
                                const int dim = d * 16 + lr;
                                const f16x16 vfrag = pack_f16x16(
                                    sm.vt[glimmer_vt_vec_idx(dim, 2 * b)],
                                    sm.vt[glimmer_vt_vec_idx(dim, 2 * b + 1)]);
                                a.o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vfrag, pb, a.o[d]);
                            }
                        }
                        // 2. Tail contribution (j >= pos0): zero alloca by keeping b/i/d/v unrolled without dynamic indexing.
                        if (j0 + BKV > pos0) {
                            auto add_tail_v = [&](int j, float pw) {
                                if (j >= pos0 && j >= begin_t && j < end_t) {
                                    const int phys = tree_phys_off(my_path, j, pos0);
#pragma unroll
                                    for (int d = 0; d < 8; ++d) {
#pragma unroll
                                        for (int v = 0; v < 8; ++v)
                                            a.o[d][v] = fmaf(pw, (float)tail.v[phys][d * 16 + 2 * v + lh], a.o[d][v]);
                                    }
                                }
                            };
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                if (j0 + 16 * b + 16 > pos0) {
#pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const int j_even = j0 + 16 * b + 2 * i;
                                        const float pe = (s[b][i] == -INFINITY) ? 0.f : exp2f(s[b][i] - mnew);
                                        const float po = attn_other_half(pe);
                                        add_tail_v(j_even,     lh ? po : pe);
                                        add_tail_v(j_even + 1, lh ? pe : po);
                                    }
                                }
                            }
                        }
                        a.l = a.l * alpha + (partial + attn_other_half(partial));
                        a.m = mnew;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (!wave_active) return;
    // Empty splits still write m=-INFINITY, l=0, o=0 to prevent stale scratch reads.
    attn_store_out<true, false>(a, nullptr, 0, nullptr, part_m, part_l, part_o,
                                t, kv_h, n_head, n_kv, lr, lh);
}

template <int BQT, bool Int8, bool Split, bool HalfOut = false>
static __global__ void __launch_bounds__(BQT * 32) gqa_prefill_long_wmma(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale, const __half* __restrict__ v_scale,
    const float* __restrict__ qkvg, int qkvg_stride,
    float* __restrict__ out,
    int n_head, int n_kv, int pos0, float scale, int M,
    float* __restrict__ part_m = nullptr, float* __restrict__ part_l = nullptr,
    float* __restrict__ part_o = nullptr,
    int window = 0, int capacity = 0) {
    constexpr int QH = 16;
    constexpr int HD = 128;
    constexpr int BKV = 64;
    constexpr int THREADS = BQT * 32;
    constexpr float LOG2E = 1.4426950408889634f;

    const int kv_h = blockIdx.x;
    const int t0 = blockIdx.y * BQT;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lr = lane & 15;
    const int lh = lane >> 4;
    const int t = t0 + wave;
    const bool wave_active = (t < M);

    const float q_scale = scale * LOG2E;

    __shared__ AttnTileLds sm;

    f16x16 q_reg[8];
    {
        const int safe_t = min(t, M - 1);
        const int gh = kv_h * QH + lr;
        const float4* qp = reinterpret_cast<const float4*>(q_rot + ((size_t)safe_t * n_head + gh) * HD);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v0 = qp[4 * k + 0];
            const float4 v1 = qp[4 * k + 1];
            const float4 v2 = qp[4 * k + 2];
            const float4 v3 = qp[4 * k + 3];
            q_reg[k] = f16x16{
                (_Float16)(v0.x * q_scale), (_Float16)(v0.y * q_scale),
                (_Float16)(v0.z * q_scale), (_Float16)(v0.w * q_scale),
                (_Float16)(v1.x * q_scale), (_Float16)(v1.y * q_scale),
                (_Float16)(v1.z * q_scale), (_Float16)(v1.w * q_scale),
                (_Float16)(v2.x * q_scale), (_Float16)(v2.y * q_scale),
                (_Float16)(v2.z * q_scale), (_Float16)(v2.w * q_scale),
                (_Float16)(v3.x * q_scale), (_Float16)(v3.y * q_scale),
                (_Float16)(v3.z * q_scale), (_Float16)(v3.w * q_scale)};
        }
    }

    const int first_t = t0;
    const int last_t = min(t0 + BQT, M) - 1;
    int shared_begin = (window > 0) ? max(0, pos0 + first_t - window + 1) : 0;
    int shared_end = pos0 + last_t + 1;
    if constexpr (Split) split_kv_tiles<BKV>(shared_begin, shared_end);

    const int pos = pos0 + t;
    const int query_lo = (window > 0) ? max(0, pos - window + 1) : 0;
    const int query_hi = pos + 1;
    const int begin_t = wave_active ? max(shared_begin, query_lo) : 0;
    const int end_t = wave_active ? min(shared_end, query_hi) : 0;

    AttnRegState a;
    attn_init(a);

    if (shared_begin < shared_end) {
        const int cap = (window > 0) ? capacity : 0;
        const AttnKVView k_view{k_cache, k_scale, n_kv, kv_h, cap};
        const AttnKVView v_view{v_cache, v_scale, n_kv, kv_h, cap};
        AttnRawTile<THREADS, Int8> raw;

        prefetch_k_raw<THREADS, Int8>(raw, k_view, shared_begin, shared_begin, shared_end);

        for (int j0 = shared_begin; j0 < shared_end; j0 += BKV) {
            const bool row_live = wave_active && (begin_t < end_t) && (j0 < end_t) && (j0 + BKV > begin_t);

            // A: publish current K tile.
            store_k_raw<THREADS, Int8>(sm.k, raw);
            __syncthreads();

            // B: issue current V loads before QK WMMA.
            prefetch_v_raw<THREADS, Int8>(raw, v_view, j0, shared_begin, shared_end);
            pf_sched_barrier();

            // C: compute S^T = K * Q^T in registers.
            f32x8 s[4] = {};
            if (row_live) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r = p * 16 + lr;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const f16x16 kfrag = pack_f16x16(
                            sm.k[glimmer_k_vec_idx(r, 2 * k)],
                            sm.k[glimmer_k_vec_idx(r, 2 * k + 1)]);
                        s[p] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kfrag, q_reg[k], s[p]);
                        if ((k & 1) == 1) pf_sched_barrier();
                    }
                }
            }
            __syncthreads();

            // D: overwrite K with V^T.
            store_vt_raw<THREADS, Int8>(sm.vt, raw);
            __syncthreads();

            // E: issue next K loads before softmax/PV.
            if (j0 + BKV < shared_end)
                prefetch_k_raw<THREADS, Int8>(raw, k_view, j0 + BKV, shared_begin, shared_end);
            pf_sched_barrier();

            // F+G: register-only online softmax + O^T += V^T * P^T (one 16-key fragment at a time).
            if (row_live) {
                float tile_max = -INFINITY;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int j = j0 + b * 16 + 2 * i + lh;
                        const bool valid = (j >= begin_t && j < end_t);
                        const float v = valid ? s[b][i] : -INFINITY;
                        s[b][i] = v;
                        tile_max = fmaxf(tile_max, v);
                    }
                }
                tile_max = fmaxf(tile_max, attn_other_half(tile_max));
                if (tile_max != -INFINITY) {
                    const float mnew = fmaxf(a.m, tile_max);
                    const float alpha = (a.m == -INFINITY) ? 0.f : exp2f(a.m - mnew);
#pragma unroll
                    for (int d = 0; d < 8; ++d) a.o[d] *= alpha;

                    float partial = 0.f;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const f16x16 pb = attn_build_p16(s[b], mnew, lh, partial);
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const int dim = d * 16 + lr;
                            const f16x16 vfrag = pack_f16x16(
                                sm.vt[glimmer_vt_vec_idx(dim, 2 * b)],
                                sm.vt[glimmer_vt_vec_idx(dim, 2 * b + 1)]);
                            a.o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vfrag, pb, a.o[d]);
                            if ((d & 1) == 1) pf_sched_barrier();
                        }
                    }
                    const float tile_l = partial + attn_other_half(partial);
                    a.l = a.l * alpha + tile_l;
                    a.m = mnew;
                }
            }
            __syncthreads();
        }
    }

    if (!wave_active) return;
    attn_store_out<Split, HalfOut>(a, qkvg, qkvg_stride, out, part_m, part_l, part_o,
                                   t, kv_h, n_head, n_kv, lr, lh);
}

}  // namespace scoria::glimmer
