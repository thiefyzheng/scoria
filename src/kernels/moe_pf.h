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
    s_tcnt[e] = (cnt + 31) >> 5;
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
        const int c = min(32, cnt - t * 32);
        tiles[t0 + t] = MoETile{e, base + t * 32, c};
    }
}

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

// Fast packed-fp16 dequantization of 32 weights of row `row` at chunk `g` -> 4 x 128-bit LDS stores to 16B-aligned `dst[32]`.
// Uses normal (L2/MALL-cached) loads so hot experts with multiple tiles hit cache!
template <int FMT, int K>
__device__ __forceinline__ void dequant32_to_f16(const moe2::EW& w, size_t row, int g, _Float16* dst) {
    const uint4 cv = *reinterpret_cast<const uint4*>(w.c + row * (K / 2) + g * 16);
    const uint32_t words[4] = {cv.x, cv.y, cv.z, cv.w};
    if constexpr (FMT == moe2::FQ4) {
        const _Float16 sc = *reinterpret_cast<const _Float16*>(&w.s[row * (K / 32) + g]);
        const f16x2 sc2 = {sc, sc};
        const f16x2 off = {(_Float16)1032.f, (_Float16)1032.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t lo = (u >> (8 * k)) & 0x0fu;
                const uint32_t hi = (u >> (8 * k + 4)) & 0x0fu;
                const uint32_t b = lo | (hi << 16) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &b, 4);
                p[k] = (q - off) * sc2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else if constexpr (FMT == moe2::FQ5) {
        const _Float16 sc = *reinterpret_cast<const _Float16*>(&w.s[row * (K / 64) + (g >> 1)]);
        const f16x2 sc2 = {sc, sc};
        const f16x2 off = {(_Float16)1040.f, (_Float16)1040.f};
        const uint32_t hb = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            const uint32_t h8 = hb >> (8 * j);
            f16x2 p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t lo = ((u >> (8 * k)) & 0x0fu) | (((h8 >> (2 * k)) & 1u) << 4);
                const uint32_t hi = ((u >> (8 * k + 4)) & 0x0fu) | (((h8 >> (2 * k + 1)) & 1u) << 4);
                const uint32_t b = lo | (hi << 16) | 0x64006400u;
                f16x2 q;
                __builtin_memcpy(&q, &b, 4);
                p[k] = (q - off) * sc2;
            }
            st_f16x8(dst + j * 8, f16x8{p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]});
        }
    } else if constexpr (FMT == moe2::FK4 || FMT == moe2::FK5) {
        const uint32_t hb = (FMT == moe2::FK5) ? reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g] : 0u;
        const uint4 hd = *reinterpret_cast<const uint4*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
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
    } else { // FK6
        const uint32_t h0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 4))[2 * g];
        const uint32_t h1 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 4))[2 * g + 1];
        const int8_t* scs = reinterpret_cast<const int8_t*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
        const float d = __half2float(w.d[row * (K / 256) + (g >> 3)]);
        const _Float16 a0 = (_Float16)(d * (float)scs[2 * (g & 7)]);
        const _Float16 a1 = (_Float16)(d * (float)scs[2 * (g & 7) + 1]);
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
// Tile: BM=32 (1 or 2 M-tiles of 16), BN=64 (4 waves x 16 cols), BK=64.
// Grid: (F / 64 = 8, max_tiles), Block: 128.
template <int FG, int FU>
__global__ void __launch_bounds__(128) moe_gateup_pf(
    moe2::EW wg, moe2::EW wu,
    const float* __restrict__ X, int xs,
    const int* __restrict__ sorted_tok,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    __half* __restrict__ eh) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    const MoETile tile = tiles[tidx];
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wn = wave * 16;
    const bool has_m1 = tile.count > 16;

    constexpr int PAD = 8;
    __shared__ alignas(16) _Float16 As[32][64 + PAD];
    __shared__ alignas(16) _Float16 Bs[64][64 + PAD];
    __shared__ int tok_s[32];

    if (tid < 32) tok_s[tid] = (tid < tile.count) ? sorted_tok[tile.start + tid] : -1;
    __syncthreads();

    f32x8 cg0 = {}, cg1 = {}, cu0 = {}, cu1 = {};
    const size_t g_base = (size_t)tile.exp * wg.stride + n0;
    const size_t u_base = (size_t)tile.exp * wu.stride + n0;

    const int a_row0 = tid >> 3;         // 0..15
    const int a_col  = (tid & 7) << 3;   // 0, 8, ..., 56
    const int tok0 = tok_s[a_row0];
    const int tok1 = tok_s[a_row0 + 16];
    const int b_row = tid >> 1;          // 0..63
    const int b_half = tid & 1;          // 0 or 1

    for (int k0 = 0; k0 < moe::H; k0 += 64) {
        if (tok0 >= 0) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)tok0 * xs + k0 + a_col);
            const float4 v0 = xp[0], v1 = xp[1];
            st_f16x8(&As[a_row0][a_col],
                     f16x8{(_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                           (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w});
        } else {
            st_f16x8(&As[a_row0][a_col], f16x8{});
        }
        if (has_m1) {
            if (tok1 >= 0) {
                const float4* xp = reinterpret_cast<const float4*>(X + (size_t)tok1 * xs + k0 + a_col);
                const float4 v0 = xp[0], v1 = xp[1];
                st_f16x8(&As[a_row0 + 16][a_col],
                         f16x8{(_Float16)v0.x, (_Float16)v0.y, (_Float16)v0.z, (_Float16)v0.w,
                               (_Float16)v1.x, (_Float16)v1.y, (_Float16)v1.z, (_Float16)v1.w});
            } else {
                st_f16x8(&As[a_row0 + 16][a_col], f16x8{});
            }
        }

        const int g = (k0 >> 5) + b_half;
        dequant32_to_f16<FG, moe::H>(wg, g_base + b_row, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 bg = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 a0 = ld_f16x16(&As[lr][ks]);
            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg, cg0);
            if (has_m1) {
                const f16x16 a1 = ld_f16x16(&As[16 + lr][ks]);
                cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg, cg1);
            }
        }
        __syncthreads();

        dequant32_to_f16<FU, moe::H>(wu, u_base + b_row, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 bu = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 a0 = ld_f16x16(&As[lr][ks]);
            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu, cu0);
            if (has_m1) {
                const f16x16 a1 = ld_f16x16(&As[16 + lr][ks]);
                cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu, cu1);
            }
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm0 = 2 * i + lh;
        if (rm0 < tile.count) {
            const float gv = cg0[i];
            eh[(size_t)(tile.start + rm0) * moe::F + cn] = __float2half((gv / (1.f + __expf(-gv))) * cu0[i]);
        }
        if (has_m1) {
            const int rm1 = 16 + rm0;
            if (rm1 < tile.count) {
                const float gv = cg1[i];
                eh[(size_t)(tile.start + rm1) * moe::F + cn] = __float2half((gv / (1.f + __expf(-gv))) * cu1[i]);
            }
        }
    }
}

// Grouped MoE down WMMA kernel: eh[pair, 512] * W_down[exp, 2048, 512]^T * sorted_w[pair] -> fp16 moe_y[(tok*8+slot), 2048].
// Tile: BM=32 (1 or 2 M-tiles of 16), BN=64, BK=64.
// Grid: (H / 64 = 32, max_tiles), Block: 128.
template <int FD>
__global__ void __launch_bounds__(128) moe_down_pf(
    moe2::EW wd,
    const __half* __restrict__ eh,
    const int* __restrict__ sorted_tok, const int* __restrict__ sorted_slot, const float* __restrict__ sorted_w,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    __half* __restrict__ moe_y) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    const MoETile tile = tiles[tidx];
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wn = wave * 16;
    const bool has_m1 = tile.count > 16;

    constexpr int PAD = 8;
    __shared__ alignas(16) _Float16 As[32][64 + PAD];
    __shared__ alignas(16) _Float16 Bs[64][64 + PAD];

    f32x8 c0 = {}, c1 = {};
    const size_t d_base = (size_t)tile.exp * wd.stride + n0;

    const int a_row0 = tid >> 3;         // 0..15
    const int a_col  = (tid & 7) << 3;   // 0, 8, ..., 56
    const int b_row = tid >> 1;          // 0..63
    const int b_half = tid & 1;          // 0 or 1

    for (int k0 = 0; k0 < moe::F; k0 += 64) {
        if (a_row0 < tile.count) {
            st_f16x8(&As[a_row0][a_col], *reinterpret_cast<const f16x8*>(eh + (size_t)(tile.start + a_row0) * moe::F + k0 + a_col));
        } else {
            st_f16x8(&As[a_row0][a_col], f16x8{});
        }
        if (has_m1) {
            if (a_row0 + 16 < tile.count) {
                st_f16x8(&As[a_row0 + 16][a_col], *reinterpret_cast<const f16x8*>(eh + (size_t)(tile.start + a_row0 + 16) * moe::F + k0 + a_col));
            } else {
                st_f16x8(&As[a_row0 + 16][a_col], f16x8{});
            }
        }
        const int g = (k0 >> 5) + b_half;
        dequant32_to_f16<FD, moe::F>(wd, d_base + b_row, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 b = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 a0 = ld_f16x16(&As[lr][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, c0);
            if (has_m1) {
                const f16x16 a1 = ld_f16x16(&As[16 + lr][ks]);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, c1);
            }
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm0 = 2 * i + lh;
        if (rm0 < tile.count) {
            const int p = tile.start + rm0;
            moe_y[(size_t)(sorted_tok[p] * 8 + sorted_slot[p]) * moe::H + cn] = __float2half(c0[i] * sorted_w[p]);
        }
        if (has_m1) {
            const int rm1 = 16 + rm0;
            if (rm1 < tile.count) {
                const int p = tile.start + rm1;
                moe_y[(size_t)(sorted_tok[p] * 8 + sorted_slot[p]) * moe::H + cn] = __float2half(c1[i] * sorted_w[p]);
            }
        }
    }
}

// Deterministic reduction over the 8 slots per token (f32 accumulation) + sgate * sh_out -> blk[M, H].
// Grid: (H / 256 = 8, M), Block: 256.
__global__ void __launch_bounds__(256) moe_reduce_pf(
    const __half* __restrict__ moe_y,
    const float* __restrict__ sh_out, int shs,
    const float* __restrict__ sgate,
    float* __restrict__ blk) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= moe::H) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) acc += __half2float(moe_y[(size_t)(m * 8 + s) * moe::H + c]);
    blk[(size_t)m * moe::H + c] = acc + sgate[m] * sh_out[(size_t)m * shs + c];
}

}  // namespace scoria::pf
