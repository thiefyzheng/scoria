// Grouped MoE WMMA GEMM for chunked prefill (gfx1100, wave32, v_wmma_f32_16x16x16_f16).
//   1. bucket_experts: deterministic GPU counting sort of M*8 (token, slot) pairs by expert (0..255),
//      emitting compact 16-token work tiles (Tile{expert, start, count}).
//   2. moe_gateup_pf: grouped WMMA gate & up + SiLU(gate)*up -> fp16 eh[pair, 512] (supports FQ4, FQ5, FK4, FK5, FK6).
//   3. moe_down_pf: grouped WMMA down -> f32 moe_y[(tok*8+slot), 2048] weighted by router weight.
//   4. moe_reduce_pf: deterministic slot-order sum over 8 routed slots + sgate * shared_out -> blk[tok, 2048].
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
    int count;   // 1..16
};

// Maximum pairs = PMAX * 8 (e.g. 256 * 8 = 2048). Maximum tiles = PMAX * 8 / 16 + 256 = 384 (bound: 512).
// Grid: 1, Block: 256 (1 thread per expert). 100% deterministic, zero atomics.
__global__ void __launch_bounds__(256) bucket_experts_pf(
    int M, const int* __restrict__ ids, const float* __restrict__ w,
    int* __restrict__ sorted_tok, int* __restrict__ sorted_slot, float* __restrict__ sorted_w,
    MoETile* __restrict__ tiles, int* __restrict__ n_tiles) {
    constexpr int MAXP = 2048;
    __shared__ int s_ids[MAXP];
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_tcnt[256];
    __shared__ int s_toff[256];

    const int e = threadIdx.x;
    const int np = M * 8;
    for (int i = e; i < np; i += 256) s_ids[i] = ids[i];
    __syncthreads();

    int cnt = 0;
    for (int i = 0; i < np; ++i) cnt += (s_ids[i] == e);
    s_cnt[e] = cnt;
    s_tcnt[e] = (cnt + 15) >> 4;
    __syncthreads();

    // Exclusive prefix sum over 256 elements (single wave or simple loop in thread 0: 256 iters = <0.5 us)
    if (e == 0) {
        int po = 0, to = 0;
        for (int i = 0; i < 256; ++i) {
            s_off[i] = po; po += s_cnt[i];
            s_toff[i] = to; to += s_tcnt[i];
        }
        *n_tiles = to;
    }
    __syncthreads();

    int pos = s_off[e];
    for (int i = 0; i < np; ++i) {
        if (s_ids[i] == e) {
            sorted_tok[pos] = i >> 3;
            sorted_slot[pos] = i & 7;
            sorted_w[pos] = w[i];
            ++pos;
        }
    }
    const int nt = s_tcnt[e];
    const int t0 = s_toff[e];
    const int base = s_off[e];
    for (int t = 0; t < nt; ++t) {
        const int c = min(16, cnt - t * 16);
        tiles[t0 + t] = MoETile{e, base + t * 16, c};
    }
}

// Dequantize 32 consecutive weights of row `row` at chunk `g` (elements 32g .. 32g+31) into fp16 `dst[32]`.
template <int FMT, int K>
__device__ __forceinline__ void dequant32_to_f16(const moe2::EW& w, size_t row, int g, _Float16* dst) {
    const uint4 c = *reinterpret_cast<const uint4*>(w.c + row * (K / 2) + g * 16);
    const uint32_t words[4] = {c.x, c.y, c.z, c.w};
    if constexpr (FMT == moe2::FQ4) {
        const float sc = __half2float(w.s[row * (K / 32) + g]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                dst[j * 8 + k] = (_Float16)((float)((int)((u >> (4 * k)) & 15u) - 8) * sc);
        }
    } else if constexpr (FMT == moe2::FQ5) {
        const float sc = __half2float(w.s[row * (K / 64) + (g >> 1)]);
        const uint32_t hb = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int q = (int)(((u >> (4 * k)) & 15u) | (((hb >> (8 * j + k)) & 1u) << 4)) - 16;
                dst[j * 8 + k] = (_Float16)((float)q * sc);
            }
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
        const float a = __half2float(dh) * (float)sc;
        const float m = __half2float(dm) * (float)mn;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t q = (u >> (4 * k)) & 15u;
                if constexpr (FMT == moe2::FK5) q |= ((hb >> (8 * j + k)) & 1u) << 4;
                dst[j * 8 + k] = (_Float16)(a * (float)q - m);
            }
        }
    } else { // FK6
        const uint32_t h0 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 4))[2 * g];
        const uint32_t h1 = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 4))[2 * g + 1];
        const int8_t* scs = reinterpret_cast<const int8_t*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
        const float d = __half2float(w.d[row * (K / 256) + (g >> 3)]);
        const float a0 = d * (float)scs[2 * (g & 7)];
        const float a1 = d * (float)scs[2 * (g & 7) + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = words[j];
            const float a = (j < 2) ? a0 : a1;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = 8 * j + k;
                const uint32_t q = ((u >> (4 * k)) & 15u) | (((h0 >> idx) & 1u) << 4) | (((h1 >> idx) & 1u) << 5);
                dst[idx] = (_Float16)(a * (float)((int)q - 32));
            }
        }
    }
}

// Grouped MoE gate+up+SiLU WMMA kernel.
// Tile: BM=16 (1 tile from tiles[]), BN=64 (4 waves x 16 cols each), BK=64.
// Grid: (F / 64 = 8, max_tiles), Block: 128 (4 waves). Blocks with blockIdx.y >= *n_tiles exit early.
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

    constexpr int PAD = 8;
    __shared__ _Float16 As[16][64 + PAD];
    __shared__ _Float16 Bs[64][64 + PAD];
    __shared__ int tok_s[16];

    if (tid < 16) tok_s[tid] = (tid < tile.count) ? sorted_tok[tile.start + tid] : -1;
    __syncthreads();

    f32x8 cg = {}, cu = {};
    const size_t g_base = (size_t)tile.exp * wg.stride + n0;
    const size_t u_base = (size_t)tile.exp * wu.stride + n0;

    // Load As: 16x64 = 1024 floats, 128 threads -> 8 floats/thread (2 float4)
    const int a_row = tid >> 3;          // 0..15
    const int a_col = (tid & 7) << 3;    // 0, 8, ..., 56
    const int tok = tok_s[a_row];
    // Load Bs: 64 rows x 2 chunks of 32 = 128 chunks -> 1 chunk (32 elements) per thread!
    const int b_row = tid >> 1;          // 0..63
    const int b_half = tid & 1;          // 0 or 1 (chunk 0 or 1 within BK=64)

    for (int k0 = 0; k0 < moe::H; k0 += 64) {
        if (tok >= 0) {
            const float4* xp = reinterpret_cast<const float4*>(X + (size_t)tok * xs + k0 + a_col);
            const float4 v0 = xp[0], v1 = xp[1];
            As[a_row][a_col + 0] = (_Float16)v0.x; As[a_row][a_col + 1] = (_Float16)v0.y;
            As[a_row][a_col + 2] = (_Float16)v0.z; As[a_row][a_col + 3] = (_Float16)v0.w;
            As[a_row][a_col + 4] = (_Float16)v1.x; As[a_row][a_col + 5] = (_Float16)v1.y;
            As[a_row][a_col + 6] = (_Float16)v1.z; As[a_row][a_col + 7] = (_Float16)v1.w;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) As[a_row][a_col + i] = (_Float16)0.f;
        }

        // Gate weights -> Bs
        const int g = (k0 >> 5) + b_half;
        dequant32_to_f16<FG, moe::H>(wg, g_base + b_row, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

        const int lr = lane & 15;
        f16x16 a[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            f16x16 bg;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a[ks][i] = As[lr][ks * 16 + i];
                bg[i] = Bs[wn + lr][ks * 16 + i];
            }
            cg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[ks], bg, cg);
        }
        __syncthreads();

        // Up weights -> Bs (reuse a[0..3] already in registers!)
        dequant32_to_f16<FU, moe::H>(wu, u_base + b_row, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            f16x16 bu;
#pragma unroll
            for (int i = 0; i < 16; ++i) bu[i] = Bs[wn + lr][ks * 16 + i];
            cu = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[ks], bu, cu);
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm = 2 * i + lh;
        if (rm < tile.count) {
            const float gv = cg[i];
            const float v = (gv / (1.f + __expf(-gv))) * cu[i];
            eh[(size_t)(tile.start + rm) * moe::F + cn] = __float2half(v);
        }
    }
}

// Grouped MoE down WMMA kernel: eh[pair, 512] * W_down[exp, 2048, 512]^T * sorted_w[pair] -> moe_y[(tok*8+slot), 2048].
// Grid: (H / 64 = 32, max_tiles), Block: 128 (4 waves).
template <int FD>
__global__ void __launch_bounds__(128) moe_down_pf(
    moe2::EW wd,
    const __half* __restrict__ eh,
    const int* __restrict__ sorted_tok, const int* __restrict__ sorted_slot, const float* __restrict__ sorted_w,
    const MoETile* __restrict__ tiles, const int* __restrict__ n_tiles,
    float* __restrict__ moe_y) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tiles) return;
    const MoETile tile = tiles[tidx];
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wn = wave * 16;

    constexpr int PAD = 8;
    __shared__ _Float16 As[16][64 + PAD];
    __shared__ _Float16 Bs[64][64 + PAD];

    f32x8 c = {};
    const size_t d_base = (size_t)tile.exp * wd.stride + n0;

    const int a_row = tid >> 3;          // 0..15
    const int a_col = (tid & 7) << 3;    // 0, 8, ..., 56
    const int b_row = tid >> 1;          // 0..63
    const int b_half = tid & 1;          // 0 or 1

    for (int k0 = 0; k0 < moe::F; k0 += 64) {
        if (a_row < tile.count) {
            const uint4 v = *reinterpret_cast<const uint4*>(eh + (size_t)(tile.start + a_row) * moe::F + k0 + a_col);
            const _Float16* hp = reinterpret_cast<const _Float16*>(&v);
#pragma unroll
            for (int i = 0; i < 8; ++i) As[a_row][a_col + i] = hp[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) As[a_row][a_col + i] = (_Float16)0.f;
        }
        const int g = (k0 >> 5) + b_half;
        dequant32_to_f16<FD, moe::F>(wd, d_base + b_row, g, &Bs[b_row][b_half * 32]);
        __syncthreads();

        const int lr = lane & 15;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            f16x16 a, b;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a[i] = As[lr][ks + i];
                b[i] = Bs[wn + lr][ks + i];
            }
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        __syncthreads();
    }

    const int lc = lane & 15;
    const int lh = lane >> 4;
    const int cn = n0 + wn + lc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm = 2 * i + lh;
        if (rm < tile.count) {
            const int p = tile.start + rm;
            const int dst_pair = sorted_tok[p] * 8 + sorted_slot[p];
            moe_y[(size_t)dst_pair * moe::H + cn] = c[i] * sorted_w[p];
        }
    }
}

// Deterministic reduction over the 8 slots per token + sgate * sh_out -> blk[M, H].
// Grid: (H / 256 = 8, M), Block: 256.
__global__ void __launch_bounds__(256) moe_reduce_pf(
    const float* __restrict__ moe_y,
    const float* __restrict__ sh_out, int shs,
    const float* __restrict__ sgate,
    float* __restrict__ blk) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= moe::H) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) acc += moe_y[(size_t)(m * 8 + s) * moe::H + c];
    blk[(size_t)m * moe::H + c] = acc + sgate[m] * sh_out[(size_t)m * shs + c];
}

}  // namespace scoria::pf
