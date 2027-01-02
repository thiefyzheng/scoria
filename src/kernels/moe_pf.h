// Grouped MoE WMMA GEMM for chunked prefill (gfx1100, wave32, v_wmma_f32_16x16x16_f16).
//   1. bucket_experts_pf: fast GPU counting sort of M*8 (token, slot) pairs by expert (0..255),
//      emitting compact up-to-32-token work tiles (MoETile{expert, start, count}).
//   2. moe_gateup_pf: grouped WMMA gate & up + SiLU(gate)*up -> fp16 eh[pair, 512] (BM=32 dynamic, packed fp16 dequant, 128b LDS).
//   3. moe_down_pf: grouped WMMA down -> fp16 moe_y[(tok*8+slot), 2048] weighted by router weight (BM=32 dynamic).
//   4. moe_reduce_pf: deterministic slot-order f32 sum over 8 routed slots + sgate * shared_out -> blk[tok, 2048].
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "gemm_pf.h"
#include "moe2.h"

namespace scoria::pf {

struct MoETile {
    int exp;
    int start;   // offset into sorted_tok / sorted_slot / sorted_w / eh
    int count;   // 1..32
};

// Fast parallel counting sort of M*8 pairs (up to 4096 pairs for PMAX=512).
// Emits tiles of up to 32 tokens per expert so hot experts reuse dequantized weights across 2 WMMA M-tiles.
// Grid: 1, Block: 256.
// BT: tokens per tile (64 for moe_gateup_pf / moe_down_pf, 128 for the *_pf128 kernels).
template <int BT = 64>
__global__ void __launch_bounds__(256) bucket_experts_pf(
    int M, const int* __restrict__ ids, const float* __restrict__ w,
    int* __restrict__ sorted_tok, int* __restrict__ sorted_slot, float* __restrict__ sorted_w,
    MoETile* __restrict__ tiles, int* __restrict__ n_tiles) {
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_cur[256];
    __shared__ int s_tcnt[256];
    __shared__ int s_toff[256];

    const int e = threadIdx.x;
    const int np = M * 8;
    s_cnt[e] = 0;
    __syncthreads();

    for (int i = e; i < np; i += 256) atomicAdd(&s_cnt[ids[i]], 1);
    __syncthreads();

    const int cnt = s_cnt[e];
    s_tcnt[e] = (cnt + BT - 1) / BT;
    __syncthreads();

    if (e == 0) {
        int po = 0, to = 0;
        for (int i = 0; i < 256; ++i) {
            s_off[i] = po; s_cur[i] = po; po += s_cnt[i];
            s_toff[i] = to; to += s_tcnt[i];
        }
        *n_tiles = to;
    }
    __syncthreads();

    for (int i = e; i < np; i += 256) {
        const int id = ids[i];
        const int pos = atomicAdd(&s_cur[id], 1);
        sorted_tok[pos] = i >> 3;
        sorted_slot[pos] = i & 7;
        sorted_w[pos] = w[i];
    }

    const int nt = s_tcnt[e];
    const int t0 = s_toff[e];
    const int base = s_off[e];
    for (int t = 0; t < nt; ++t) {
        const int c = min(BT, cnt - t * BT);
        tiles[t0 + t] = MoETile{e, base + t * BT, c};
    }
}

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

template <int... F>
constexpr bool pf_needs_iq5_table = ((F == moe2::FI5S) || ...);

__device__ __forceinline__ uint32_t iq5_perm16(
    uint32_t x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel  = x & 0x07070707u;
    const uint32_t a    = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t b    = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t pick = 0x03020100u | ((x >> 1) & 0x04040404u);
    return __builtin_amdgcn_perm(b, a, pick);
}

__device__ __forceinline__ uint32_t iq5_perm32(uint32_t x) {
    const uint32_t lo = iq5_perm16(x, 0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u);
    const uint32_t hi = iq5_perm16(x, 0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u);
    const uint32_t pick = 0x03020100u | ((x >> 2) & 0x04040404u);
    return __builtin_amdgcn_perm(hi, lo, pick);
}

__device__ __forceinline__ uint32_t iq5_indices4(uint32_t u, uint32_t h) {
    const uint32_t nib =
          ( u        & 0x0000000fu)
        | ((u <<  4) & 0x00000f00u)
        | ((u <<  8) & 0x000f0000u)
        | ((u << 12) & 0x0f000000u);
    const uint32_t high =
          ((h & 1u) <<  4)
        | ((h & 2u) << 11)
        | ((h & 4u) << 18)
        | ((h & 8u) << 25);
    return nib | high;
}

__device__ __forceinline__ void iq5_conv4f(
    uint32_t q, float scale, float offset, uint32_t& out0, uint32_t& out1) {
    const uint32_t b = q ^ 0x80808080u;
    const f16x2 lo = {
        (_Float16)fmaf((float)(b & 255u), scale, offset),
        (_Float16)fmaf((float)((b >> 8) & 255u), scale, offset)
    };
    const f16x2 hi = {
        (_Float16)fmaf((float)((b >> 16) & 255u), scale, offset),
        (_Float16)fmaf((float)(b >> 24), scale, offset)
    };
    __builtin_memcpy(&out0, &lo, 4);
    __builtin_memcpy(&out1, &hi, 4);
}

// Prefetched raw weight registers for 32 weights of row `row` at chunk `g`.
template <int FMT, int K>
struct PrefW {
    uint4 cv;
    uint32_t hb0, hb1;
    uint4 hd;
    _Float16 sc;
    float d;
    const int8_t* scs;
};

template <int FMT, int K>
__device__ __forceinline__ PrefW<FMT, K> prefetch_w32(const moe2::EW& w, size_t row, int g) {
    PrefW<FMT, K> p;
    p.cv = *reinterpret_cast<const uint4*>(w.c + row * (K / 2) + g * 16);
    if constexpr (FMT == moe2::FQ4) {
        p.sc = *reinterpret_cast<const _Float16*>(&w.s[row * (K / 32) + g]);
    } else if constexpr (FMT == moe2::FQ5) {
        p.sc = *reinterpret_cast<const _Float16*>(&w.s[row * (K / 64) + (g >> 1)]);
        p.hb0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
    } else if constexpr (FMT == moe2::FK4 || FMT == moe2::FK5) {
        if constexpr (FMT == moe2::FK5) p.hb0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
        p.hd = *reinterpret_cast<const uint4*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
    } else if constexpr (FMT == moe2::FI5S) {
        p.hb0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
        p.hb1 = w.hd[row * (K / 32) + g];   // raw scale byte and row scale: decoded in dequant32 (keeps the
        p.d = w.rd[row];                    // prefetch's loads in flight across the WMMA loop)
    } else if constexpr (FMT == moe2::FI5K) {
        p.hb0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
        p.hd = *reinterpret_cast<const uint4*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
    } else { // FK6
        p.hb0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 4))[2 * g];
        p.hb1 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 4))[2 * g + 1];
        p.scs = reinterpret_cast<const int8_t*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
        p.d = __half2float(w.d[row * (K / 256) + (g >> 3)]);
    }
    return p;
}

template <int GROUPS_PER_STEP>
struct IQ5KPlaneCache {
    static_assert(GROUPS_PER_STEP == 2 || GROUPS_PER_STEP == 4);
    uint4 hd;
};

template <int K, int G>
__device__ __forceinline__ PrefW<moe2::FI5K, K> prefetch_iq5k_cached(
    const moe2::EW& w, size_t row, int g, IQ5KPlaneCache<G>& C) {
    static_assert(G == 2 || G == 4);
    PrefW<moe2::FI5K, K> p{};
    p.cv = *reinterpret_cast<const uint4*>(w.c + row * (K / 2) + g * 16);
    if ((g & 7) / G == 0)
        C.hd = *reinterpret_cast<const uint4*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
    p.hd = C.hd;
    p.hb0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
    return p;
}

template <int FMT, int K, int G>
__device__ __forceinline__ PrefW<FMT, K> prefetch_pf_cached(
    const moe2::EW& w, size_t row, int g, IQ5KPlaneCache<G>& cache) {
    if constexpr (FMT == moe2::FI5K) return prefetch_iq5k_cached<K, G>(w, row, g, cache);
    (void)cache;
    return prefetch_w32<FMT, K>(w, row, g);
}

// Fast packed-fp16 dequantization of prefetched 32 weights -> 4 x 128-bit LDS stores to 16B-aligned `dst[32]`.
template <int FMT, int K>
__device__ __forceinline__ void dequant32_pref_to_f16(const PrefW<FMT, K>& pw, int g, _Float16* dst) {
    const uint32_t words[4] = {pw.cv.x, pw.cv.y, pw.cv.z, pw.cv.w};
    if constexpr (FMT == moe2::FQ4) {
        const f16x2 sc2 = {pw.sc, pw.sc};
        const f16x2 off = {(_Float16)1032.f, (_Float16)1032.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t uk = u >> (8 * k);
                const uint32_t b = (uk & 0x0fu) | ((uk & 0xf0u) << 12) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &b, 4);
                p[k] = (q - off) * sc2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else if constexpr (FMT == moe2::FQ5) {
        const f16x2 sc2 = {pw.sc, pw.sc};
        const f16x2 off = {(_Float16)1040.f, (_Float16)1040.f};
        const uint32_t hb = pw.hb0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            const uint32_t h8 = hb >> (8 * j);
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t uk = u >> (8 * k);
                const uint32_t hk = h8 >> (2 * k);
                const uint32_t b = (uk & 0x0fu) | ((hk & 1u) << 4) |
                                   ((uk & 0xf0u) << 12) | ((hk & 2u) << 19) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &b, 4);
                p[k] = (q - off) * sc2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else if constexpr (FMT == moe2::FK4 || FMT == moe2::FK5) {
        const uint32_t hb = (FMT == moe2::FK5) ? pw.hb0 : 0u;
        const uint4 hd = pw.hd;
        const int jg = g & 7;
        const int sh = 8 * (jg & 3);
        const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
        uint32_t sc, mn;
        if (jg < 4) { sc = b0 & 63u; mn = b1 & 63u; }
        else { sc = (b2 & 15u) | (b0 >> 6) << 4; mn = (b2 >> 4) | (b1 >> 6) << 4; }
        __half dh, dm;
        const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
        __builtin_memcpy(&dh, &xd, 2); __builtin_memcpy(&dm, &xm, 2);
        const _Float16 af = (_Float16)(__half2float(dh) * (float)sc);
        const _Float16 mf = (_Float16)(__half2float(dm) * (float)mn);
        const f16x2 a2 = {af, af}, m2 = {mf, mf}, off = {(_Float16)1024.f, (_Float16)1024.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            const uint32_t h8 = hb >> (8 * j);
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo = (u >> (8 * k)) & 0x0fu;
                uint32_t hi = (u >> (8 * k + 4)) & 0x0fu;
                if constexpr (FMT == moe2::FK5) {
                    lo |= ((h8 >> (2 * k)) & 1u) << 4;
                    hi |= ((h8 >> (2 * k + 1)) & 1u) << 4;
                }
                const uint32_t b = lo | (hi << 16) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &b, 4);
                p[k] = (q - off) * a2 - m2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else if constexpr (FMT == moe2::FI5K) {
        const uint4 hd = pw.hd;
        const int jg = g & 7;
        const uint32_t sl = ((jg < 4 ? hd.z : hd.w) >> (8 * (jg & 3))) & 255u;
        const uint32_t sh = (hd.y >> (4 * jg)) & 15u;
        __half dh;
        const uint16_t xd = (uint16_t)(hd.x & 0xffffu);
        __builtin_memcpy(&dh, &xd, 2);
        const float d = __half2float(dh);
        const int s0 = (int)((sl & 15u) | ((sh & 3u) << 4)) - 32;
        const int s1 = (int)((sl >> 4) | ((sh >> 2) << 4)) - 32;
        const float sc0 = d * (float)s0;
        const float sc1 = d * (float)s1;
        const uint32_t ex = hd.x >> (16 + 2 * jg);
        const float off0 = ((ex & 1u) ? -126.f : -128.f) * sc0;
        const float off1 = ((ex & 2u) ? -126.f : -128.f) * sc1;
        const uint32_t hb = pw.hb0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u  = words[j];
            const uint32_t h8 = (hb >> (8 * j)) & 255u;
            const uint32_t q0 = iq5_perm32(iq5_indices4(u, h8));
            const uint32_t q1 = iq5_perm32(iq5_indices4(u >> 16, h8 >> 4));
            const float sc  = j < 2 ? sc0 : sc1;
            const float off = j < 2 ? off0 : off1;
            uint4 result;
            iq5_conv4f(q0, sc, off, result.x, result.y);
            iq5_conv4f(q1, sc, off, result.z, result.w);
            f16x8 v;
            __builtin_memcpy(&v, &result, sizeof(v));
            st_f16x8(dst + 8 * j, v);
        }
    } else if constexpr (FMT == moe2::FI5S) {
        // consecutive elements (byte k of word j: low, high nibble) -> one iq5_tab pair
        _Float16 af[2];
        int eo[2];
        if constexpr (FMT == moe2::FI5S) {
            af[0] = af[1] = (_Float16)(pw.d * (float)((int)(pw.hb1 & 254u) - 127));
            eo[0] = eo[1] = (int)(pw.hb1 & 1u) << 10;
        } else {
            const uint4 hd = pw.hd;
            const int jg = g & 7;
            const uint32_t sl = ((jg < 4 ? hd.z : hd.w) >> (8 * (jg & 3))) & 255u;
            const uint32_t sh = (hd.y >> (8 * (jg >> 1) + 4 * (jg & 1))) & 15u;
            __half dh;
            const uint16_t xd = hd.x & 0xffffu;
            __builtin_memcpy(&dh, &xd, 2);
            const float d = __half2float(dh);
            af[0] = (_Float16)(d * (float)((int)((sl & 15u) | (sh & 3u) << 4) - 32));
            af[1] = (_Float16)(d * (float)((int)((sl >> 4) | (sh >> 2) << 4) - 32));
            const uint32_t ex = hd.x >> (16 + 2 * jg);
            eo[0] = (int)(ex & 1u) << 10; eo[1] = (int)((ex >> 1) & 1u) << 10;
        }
        const uint32_t hb = pw.hb0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            const uint32_t h8 = hb >> (8 * j);
            const f16x2 a2 = {af[j >> 1], af[j >> 1]};
            const f16x2* t = moe2::iq5_tab + eo[j >> 1];
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t uk = u >> (8 * k), hk = h8 >> (2 * k);
                const uint32_t i0 = (uk & 15u) | (hk & 1u) << 4, i1 = ((uk >> 4) & 15u) | (hk & 2u) << 3;
                p[k] = t[i0 | i1 << 5] * a2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else { // FK6
        const uint32_t h0 = pw.hb0, h1 = pw.hb1;
        const _Float16 a0 = (_Float16)(pw.d * (float)pw.scs[2 * (g & 7)]);
        const _Float16 a1 = (_Float16)(pw.d * (float)pw.scs[2 * (g & 7) + 1]);
        const f16x2 off = {(_Float16)1056.f, (_Float16)1056.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            const f16x2 a2 = (j < 2) ? f16x2{a0, a0} : f16x2{a1, a1};
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i0 = 8 * j + 2 * k, i1 = i0 + 1;
                const uint32_t lo = ((u >> (8 * k)) & 0x0fu) | (((h0 >> i0) & 1u) << 4) | (((h1 >> i0) & 1u) << 5);
                const uint32_t hi = ((u >> (8 * k + 4)) & 0x0fu) | (((h0 >> i1) & 1u) << 4) | (((h1 >> i1) & 1u) << 5);
                const uint32_t b = lo | (hi << 16) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &b, 4);
                p[k] = (q - off) * a2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    }
}

// Grouped MoE gate+up+SiLU WMMA kernel.
// Tile: BM=64 (4 M-waves of 16), BN=32 (2 N-waves of 16), BK=128. 256 threads = 8 waves (4x2).
// 64B coalesced cache-line weight loads (4 lanes/row) + software-pipelined weight prefetch overlapped with WMMA!
// Grid: (F / 32 = 16, max_tiles), Block: 256.
// XH: X is fp16 (the f32 rows rounded to nearest, exactly what the f32 path converts to), else f32.
template <int FG, int FU, bool XH = false>
__global__ void __launch_bounds__(256) moe_gateup_pf(
    moe2::EW wg, moe2::EW wu,
    const void* __restrict__ Xv, int xs,
    const int* __restrict__ sorted_tok,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    __half* __restrict__ eh) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    if constexpr (pf_needs_iq5_table<FG, FU>) { moe2::iq5_fill(); __syncthreads(); }
    const MoETile tile = tiles[tidx];
    const int n0 = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 16;    // 0, 16, 32, 48
    const int wn = (wave & 1) * 16;     // 0, 16
    const bool act = tile.count > wm;
    const bool has_hi = tile.count > 32;

    constexpr int PAD = 8;
    __shared__ alignas(16) _Float16 As[64][128 + PAD];   // 17.4 KB
    __shared__ alignas(16) _Float16 Bg[32][128 + PAD];   //  8.7 KB
    __shared__ alignas(16) _Float16 Bu[32][128 + PAD];   //  8.7 KB -> total 34.8 KB LDS

    f32x8 cg = {}, cu = {};
    const size_t g_base = (size_t)tile.exp * wg.stride + n0;
    const size_t u_base = (size_t)tile.exp * wu.stride + n0;

    // As: 2 passes of 32x128 floats (256 threads -> 8 threads/row, 16 floats/thread = 4 x float4)
    const int a_row0 = tid >> 3;         // 0..31
    const int a_col  = (tid & 7) << 4;   // 0, 16, ..., 112
    const int tok0 = (a_row0 < tile.count) ? sorted_tok[tile.start + a_row0] : -1;
    const int tok1 = (a_row0 + 32 < tile.count) ? sorted_tok[tile.start + a_row0 + 32] : -1;
    // Bg/Bu: 128 threads cover 32 rows x 4 g-chunks (4 adjacent lanes = 64B contiguous per row!)
    const int b_tid = tid & 127;
    const int b_row = b_tid >> 2;        // 0..31
    const int b_q   = b_tid & 3;         // 0, 1, 2, 3
    const bool is_up = tid >= 128;

    auto load_a_row = [&](int r, int tok, int k0) {
        if constexpr (XH) {
            if (tok >= 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(Xv) + (size_t)tok * xs + k0 + a_col);
                *reinterpret_cast<uint4*>(&As[r][a_col]) = xp[0];
                *reinterpret_cast<uint4*>(&As[r][a_col + 8]) = xp[1];
            } else {
                const f16x8 z = {};
                st_f16x8(&As[r][a_col], z);
                st_f16x8(&As[r][a_col + 8], z);
            }
            return;
        }
        const float* X = reinterpret_cast<const float*>(Xv);
        if (tok >= 0) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)tok * xs + k0 + a_col);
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
                *reinterpret_cast<uint4*>(&As[r][a_col + q * 8]) = pk;
            }
        } else {
            const f16x8 z = {};
            st_f16x8(&As[r][a_col], z);
            st_f16x8(&As[r][a_col + 8], z);
        }
    };

    IQ5KPlaneCache<4> cache{};
    PrefW<FG, moe::H> pwg;
    PrefW<FU, moe::H> pwu;
    if (!is_up) pwg = prefetch_pf_cached<FG, moe::H, 4>(wg, g_base + b_row, b_q, cache);
    else        pwu = prefetch_pf_cached<FU, moe::H, 4>(wu, u_base + b_row, b_q, cache);

    const int lr = lane & 15;
    for (int k0 = 0; k0 < moe::H; k0 += 128) {
        load_a_row(a_row0, tok0, k0);
        if (has_hi) load_a_row(a_row0 + 32, tok1, k0);

        const int g = (k0 >> 5) + b_q;
        if (!is_up) dequant32_pref_to_f16<FG, moe::H>(pwg, g, &Bg[b_row][b_q * 32]);
        else        dequant32_pref_to_f16<FU, moe::H>(pwu, g, &Bu[b_row][b_q * 32]);
        __syncthreads();

        // Prefetch next K-tile weights while WMMA runs on current LDS tile
        if (k0 + 128 < moe::H) {
            const int ng = ((k0 + 128) >> 5) + b_q;
            if (!is_up) pwg = prefetch_pf_cached<FG, moe::H, 4>(wg, g_base + b_row, ng, cache);
            else        pwu = prefetch_pf_cached<FU, moe::H, 4>(wu, u_base + b_row, ng, cache);
        }

        if (act) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const f16x16 bg = ld_f16x16(&Bg[wn + lr][ks]);
                const f16x16 bu = ld_f16x16(&Bu[wn + lr][ks]);
                const f16x16 a0 = ld_f16x16(&As[wm + lr][ks]);
                cg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg);
                cu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu);
            }
        }
        __syncthreads();
    }

    if (act) {
        const int lc = lane & 15;
        const int lh = lane >> 4;
        const int cn = n0 + wn + lc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = wm + 2 * i + lh;
            if (rm < tile.count) {
                const float gv = cg[i];
                eh[(size_t)(tile.start + rm) * moe::F + cn] = __float2half((gv / (1.f + __expf(-gv))) * cu[i]);
            }
        }
    }
}

// Grouped MoE down WMMA kernel: eh[pair, 512] * W_down[exp, 2048, 512]^T * sorted_w[pair] -> fp16 moe_y[(tok*8+slot), 2048].
// Tile: BM=64 (up to 4 M-subtiles of 16), BN=128 (8 N-waves of 16), BK=64. 256 threads = 8 waves.
// Software-pipelined weight prefetch overlapped with WMMA!
// Grid: (cols / 128, max_tiles), Block: 256. Computes output columns [c0, c0 + 128 * gridDim.x) into
// moe_y[(tok*8+slot)][ys] at column (c - c0) (ys = moe::H, c0 = 0: the whole row).
template <int FD>
__global__ void __launch_bounds__(256) moe_down_pf(
    moe2::EW wd,
    const __half* __restrict__ eh,
    const int* __restrict__ sorted_tok, const int* __restrict__ sorted_slot, const float* __restrict__ sorted_w,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    __half* __restrict__ moe_y, int c0 = 0, int ys = moe::H) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    if constexpr (pf_needs_iq5_table<FD>) { moe2::iq5_fill(); __syncthreads(); }
    const MoETile tile = tiles[tidx];
    const int n0 = c0 + blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wn = wave * 16;
    const int n_mt = (tile.count + 15) >> 4;   // 1..4

    constexpr int PAD = 8;
    __shared__ alignas(16) _Float16 As[64][64 + PAD];   // 9.2 KB
    __shared__ alignas(16) _Float16 Bs[128][64 + PAD];  // 18.4 KB -> total 27.6 KB LDS (2 WGs/CU!)

    f32x8 c[4] = {};
    const size_t d_base = (size_t)tile.exp * wd.stride + n0;

    const int a_row0 = tid >> 3;         // 0..31
    const int a_col  = (tid & 7) << 3;   // 0, 8, ..., 56
    const int b_row = tid >> 1;          // 0..127
    const int b_half = tid & 1;          // 0 or 1

    IQ5KPlaneCache<2> cache{};
    PrefW<FD, moe::F> pwd = prefetch_pf_cached<FD, moe::F, 2>(wd, d_base + b_row, b_half, cache);

    const int lr = lane & 15;
    for (int k0 = 0; k0 < moe::F; k0 += 64) {
        if (a_row0 < tile.count)
            st_f16x8(&As[a_row0][a_col], *reinterpret_cast<const f16x8*>(eh + (size_t)(tile.start + a_row0) * moe::F + k0 + a_col));
        else
            st_f16x8(&As[a_row0][a_col], f16x8{});
        if (tile.count > 32) {
            if (a_row0 + 32 < tile.count)
                st_f16x8(&As[a_row0 + 32][a_col], *reinterpret_cast<const f16x8*>(eh + (size_t)(tile.start + a_row0 + 32) * moe::F + k0 + a_col));
            else
                st_f16x8(&As[a_row0 + 32][a_col], f16x8{});
        }
        const int g = (k0 >> 5) + b_half;
        dequant32_pref_to_f16<FD, moe::F>(pwd, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

        if (k0 + 64 < moe::F) {
            pwd = prefetch_pf_cached<FD, moe::F, 2>(wd, d_base + b_row, ((k0 + 64) >> 5) + b_half, cache);
        }

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 b = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 a0 = ld_f16x16(&As[lr][ks]);
            c[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c[0]);
            if (n_mt > 1) {
                const f16x16 a1 = ld_f16x16(&As[16 + lr][ks]);
                c[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, c[1]);
            }
            if (n_mt > 2) {
                const f16x16 a2 = ld_f16x16(&As[32 + lr][ks]);
                c[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, c[2]);
            }
            if (n_mt > 3) {
                const f16x16 a3 = ld_f16x16(&As[48 + lr][ks]);
                c[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b, c[3]);
            }
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
    for (int mt = 0; mt < n_mt; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = mt * 16 + 2 * i + lh;
            if (rm < tile.count) {
                const int p = tile.start + rm;
                moe_y[(size_t)(sorted_tok[p] * 8 + sorted_slot[p]) * ys + (cn - c0)] = __float2half(c[mt][i] * sorted_w[p]);
            }
        }
    }
}

// ---- BM = 128 variants for large prefill calls (~256+ tokens per expert): twice the MACs per dequantized weight ----
// (tile shape after Avalon's moe-f16.cu, MIT: 128 routed rows of one expert per item, f16 weights decoded with their
// scale applied, f16 activations, f32 accumulation; this keeps scoria's own decoders and gate/up split.)
// Gate+up: BM=128 tokens, BN=64 rows of each of gate and up, BK=64; 8 waves = 4 (M, 32 rows) x 2 (N, 32 cols), each
// 2 x 2 tiles of gate and of up (8 accumulators). X fp16. Tiles from bucket_experts_pf (BT2 = 128).
// Grid: (F / 64, max_tiles), Block: 256. 36.8 KB LDS.
template <int FG, int FU>
__global__ void __launch_bounds__(256) moe_gateup_pf128(
    moe2::EW wg, moe2::EW wu,
    const _Float16* __restrict__ X, int xs,
    const int* __restrict__ sorted_tok,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    __half* __restrict__ eh) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    if constexpr (pf_needs_iq5_table<FG, FU>) { moe2::iq5_fill(); __syncthreads(); }
    const MoETile tile = tiles[tidx];
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;    // 0, 32, 64, 96
    const int wn = (wave & 1) * 32;     // 0, 32
    const bool act0 = tile.count > wm, act1 = tile.count > wm + 16;

    constexpr int PAD = 8;
    __shared__ alignas(16) _Float16 As[128][64 + PAD];   // 18.4 KB
    __shared__ alignas(16) _Float16 Bg[64][64 + PAD];    //  9.2 KB
    __shared__ alignas(16) _Float16 Bu[64][64 + PAD];    //  9.2 KB

    f32x8 cg[2][2] = {}, cu[2][2] = {};
    const int a_row = tid >> 1;
    const int a_col = (tid & 1) * 32;
    const int tok = (a_row < tile.count) ? sorted_tok[tile.start + a_row] : -1;
    // B: threads 0..127 gate, 128..255 up; 64 rows x 2 groups of 32 each
    const int b_tid = tid & 127;
    const int b_row = b_tid >> 1;
    const int b_h   = b_tid & 1;
    const bool is_up = tid >= 128;
    const size_t g_base = (size_t)tile.exp * wg.stride + n0;
    const size_t u_base = (size_t)tile.exp * wu.stride + n0;

    IQ5KPlaneCache<2> cache{};
    PrefW<FG, moe::H> pwg;
    PrefW<FU, moe::H> pwu;
    if (!is_up) pwg = prefetch_pf_cached<FG, moe::H, 2>(wg, g_base + b_row, b_h, cache);
    else        pwu = prefetch_pf_cached<FU, moe::H, 2>(wu, u_base + b_row, b_h, cache);

    const int lr = lane & 15;
    for (int k0 = 0; k0 < moe::H; k0 += 64) {
        if (tok >= 0) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)tok * xs + k0 + a_col);
            const uint4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
            *reinterpret_cast<uint4*>(&As[a_row][a_col]) = v0;
            *reinterpret_cast<uint4*>(&As[a_row][a_col + 8]) = v1;
            *reinterpret_cast<uint4*>(&As[a_row][a_col + 16]) = v2;
            *reinterpret_cast<uint4*>(&As[a_row][a_col + 24]) = v3;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&As[a_row][a_col + q * 8], f16x8{});
        }
        const int g = (k0 >> 5) + b_h;
        if (!is_up) dequant32_pref_to_f16<FG, moe::H>(pwg, g, &Bg[b_row][b_h * 32]);
        else        dequant32_pref_to_f16<FU, moe::H>(pwu, g, &Bu[b_row][b_h * 32]);
        __syncthreads();

        if (k0 + 64 < moe::H) {
            const int ng = ((k0 + 64) >> 5) + b_h;
            if (!is_up) pwg = prefetch_pf_cached<FG, moe::H, 2>(wg, g_base + b_row, ng, cache);
            else        pwu = prefetch_pf_cached<FU, moe::H, 2>(wu, u_base + b_row, ng, cache);
        }

        if (act0) {
#pragma unroll 1
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a0 = ld_f16x16(&As[wm + lr][ks]);
                f16x16 a1 = {};
                if (act1) a1 = ld_f16x16(&As[wm + 16 + lr][ks]);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const f16x16 bg = ld_f16x16(&Bg[wn + 16 * j + lr][ks]);
                    const f16x16 bu = ld_f16x16(&Bu[wn + 16 * j + lr][ks]);
                    cg[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg[0][j]);
                    cu[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu[0][j]);
                    if (act1) {
                        cg[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg[1][j]);
                        cu[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu[1][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h == 0 ? !act0 : !act1) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = wm + 16 * h + 2 * i + lh;
            if (rm < tile.count) {
                __half* er = eh + (size_t)(tile.start + rm) * moe::F;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float gv = cg[h][j][i];
                    er[n0 + wn + 16 * j + lc] = __float2half((gv / (1.f + __expf(-gv))) * cu[h][j][i]);
                }
            }
        }
    }
}

// Down: BM=128 tokens, BN=128 output columns, BK=64; 8 waves = 4 (M, 32 rows) x 2 (N, 64 cols): 8 accumulators.
// Output as moe_down_pf (columns [c0, c0 + 128 * gridDim.x), moe_y row stride ys). Grid: (cols / 128, max_tiles).
template <int FD>
__global__ void __launch_bounds__(256) moe_down_pf128(
    moe2::EW wd,
    const __half* __restrict__ eh,
    const int* __restrict__ sorted_tok, const int* __restrict__ sorted_slot, const float* __restrict__ sorted_w,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    __half* __restrict__ moe_y, int c0 = 0, int ys = moe::H) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    if constexpr (pf_needs_iq5_table<FD>) { moe2::iq5_fill(); __syncthreads(); }
    const MoETile tile = tiles[tidx];
    const int n0 = c0 + blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;
    const int wn = (wave & 1) * 64;
    const bool act0 = tile.count > wm, act1 = tile.count > wm + 16;

    constexpr int PAD = 8;
    __shared__ alignas(16) _Float16 As[128][64 + PAD];   // 18.4 KB
    __shared__ alignas(16) _Float16 Bs[128][64 + PAD];   // 18.4 KB

    f32x8 c[2][4] = {};
    const size_t d_base = (size_t)tile.exp * wd.stride + n0;
    const int a_row = tid >> 1;
    const int a_col = (tid & 1) * 32;
    const bool a_ok = a_row < tile.count;
    const __half* ap = eh + (size_t)(tile.start + a_row) * moe::F + a_col;
    const int b_row = tid >> 1;
    const int b_half = tid & 1;

    IQ5KPlaneCache<2> cache{};
    PrefW<FD, moe::F> pwd = prefetch_pf_cached<FD, moe::F, 2>(wd, d_base + b_row, b_half, cache);

    const int lr = lane & 15;
    for (int k0 = 0; k0 < moe::F; k0 += 64) {
        if (a_ok) {
            const f16x8* s8 = reinterpret_cast<const f16x8*>(ap + k0);
            const f16x8 v0 = s8[0], v1 = s8[1], v2 = s8[2], v3 = s8[3];
            st_f16x8(&As[a_row][a_col], v0); st_f16x8(&As[a_row][a_col + 8], v1);
            st_f16x8(&As[a_row][a_col + 16], v2); st_f16x8(&As[a_row][a_col + 24], v3);
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) st_f16x8(&As[a_row][a_col + q * 8], f16x8{});
        }
        const int g = (k0 >> 5) + b_half;
        dequant32_pref_to_f16<FD, moe::F>(pwd, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

        if (k0 + 64 < moe::F) pwd = prefetch_pf_cached<FD, moe::F, 2>(wd, d_base + b_row, ((k0 + 64) >> 5) + b_half, cache);

        if (act0) {
#pragma unroll 1
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a0 = ld_f16x16(&As[wm + lr][ks]);
                f16x16 a1 = {};
                if (act1) a1 = ld_f16x16(&As[wm + 16 + lr][ks]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const f16x16 b = ld_f16x16(&Bs[wn + 16 * j + lr][ks]);
                    c[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c[0][j]);
                    if (act1) c[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, c[1][j]);
                }
            }
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h == 0 ? !act0 : !act1) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rm = wm + 16 * h + 2 * i + lh;
            if (rm < tile.count) {
                const int p = tile.start + rm;
                const size_t row = (size_t)(sorted_tok[p] * 8 + sorted_slot[p]) * ys;
                const float sw = sorted_w[p];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cn = n0 + wn + 16 * j + lc;
                    moe_y[row + (cn - c0)] = __float2half(c[h][j][i] * sw);
                }
            }
        }
    }
}

// Deterministic reduction over the 8 slots per token (f32 accumulation) + sgate * sh_out -> blk[M, H].
// Grid: (cols / 256, M), Block: 256. Columns [c0, c0 + 256 * gridDim.x) of moe_y rows of stride ys (see moe_down_pf).
// sh_out may alias blk (read then written by the same thread).
__global__ void __launch_bounds__(256) moe_reduce_pf(
    const __half* __restrict__ moe_y,
    const float* sh_out, int shs,
    const float* __restrict__ sgate,
    float* blk, int c0 = 0, int ys = moe::H) {
    const int m = blockIdx.y;
    const int c = c0 + blockIdx.x * 256 + threadIdx.x;
    if (c >= moe::H) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) acc += __half2float(moe_y[(size_t)(m * 8 + s) * ys + (c - c0)]);
    blk[(size_t)m * moe::H + c] = acc + sgate[m] * sh_out[(size_t)m * shs + c];
}

}  // namespace scoria::pf
