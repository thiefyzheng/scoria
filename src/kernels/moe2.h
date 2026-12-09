// Fused MoE decode block (3 launches instead of 9):
//   route   : router logits (+ shared_expert_gate row) and, in the last block to finish, top-8 + softmax + sigmoid gate
//   gateup  : routed experts' gate|up (q4g32, x read as f32) -> eh = silu(g)*u (f16), and in extra blocks the shared
//             expert's fused gate|up GEMV (i8g64) -> sgu (f32)
//   down    : a wave per output row over all 8 routed experts + the shared expert (activation applied on load),
//             weighted by the router / sigmoid gate: out[n] = sum_s w_s * down_s[n].h_s + sgate * shdown[n].silu(g)*u
#pragma once
#include "moe.h"
#include "gemv.h"

namespace scoria::moe2 {
using namespace scoria::moe;

// top-8 over 256 logits in one wave: lane l holds logits[8l..8l+7]; ties -> lower index (matches router_topk).
__device__ __forceinline__ void topk8_wave(const float* __restrict__ logits, int* __restrict__ ids,
                                           float* __restrict__ w, float* __restrict__ sgate) {
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __hip_atomic_load(logits + 8 * lane + j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    float sel[8];
    int sid[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float m = v[0];
        int mi = 8 * lane;
#pragma unroll
        for (int j = 1; j < 8; ++j) if (v[j] > m) { m = v[j]; mi = 8 * lane + j; }
        for (int o = 16; o; o >>= 1) {
            const float om = __shfl_xor(m, o, 32);
            const int oi = __shfl_xor(mi, o, 32);
            if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
        }
        sel[k] = m; sid[k] = mi;
        if ((mi >> 3) == lane) {
#pragma unroll
            for (int j = 0; j < 8; ++j) if (j == (mi & 7)) v[j] = -INFINITY;
        }
    }
    if (lane == 0) {
        float z = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) z += __expf(sel[k] - sel[0]);
#pragma unroll
        for (int k = 0; k < 8; ++k) { ids[k] = sid[k]; w[k] = __expf(sel[k] - sel[0]) / z; }
        *sgate = 1.f / (1.f + __expf(-__hip_atomic_load(logits + 256, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)));
    }
}

// grid 33, block 256 (a wave per row; rows 0-255 router, row 256 shared_expert_gate). cnt: zero-initialised int,
// left at zero again by the last block.
__global__ void __launch_bounds__(256) route(const __hip_bfloat16* __restrict__ Wr, const __hip_bfloat16* __restrict__ Wsg,
                                             const float* __restrict__ x, float* __restrict__ logits, int* __restrict__ cnt,
                                             int* __restrict__ ids, float* __restrict__ w, float* __restrict__ sgate) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row <= 256) {
        const __hip_bfloat16* wr = row < 256 ? Wr + (size_t)row * H : Wsg;
        uint4 v[H / 256];
#pragma unroll
        for (int i = 0; i < H / 256; ++i) v[i] = *reinterpret_cast<const uint4*>(wr + i * 256 + lane * 8);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < H / 256; ++i) {
            const int k = i * 256 + lane * 8;
            const float4 x0 = *reinterpret_cast<const float4*>(x + k), x1 = *reinterpret_cast<const float4*>(x + k + 4);
            const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            const float xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                a += __uint_as_float(u[j] << 16) * xx[2 * j] + __uint_as_float(u[j] & 0xffff0000u) * xx[2 * j + 1];
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) logits[row] = a;
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) topk8_wave(logits, ids, w, sgate);
    if (threadIdx.x == 0) *cnt = 0;
}

// grid GU_BLOCKS + SH_BLOCKS, block 128 (4 waves).
//   blocks [0, 256): routed, (F / 16) x 8 slots, RPW 4 rows of gate and up per wave (as moe::gateup)
//   blocks [256, 256 + 128): shared gate|up (1024 rows of i8g64, K = 2048), 2 rows per wave
constexpr int GU_RPW = 4, GU_BLOCKS = (F / (4 * GU_RPW)) * 8, SH_RPW = 2, SH_BLOCKS = 2 * F / (4 * SH_RPW);
__global__ void __launch_bounds__(128) gateup(const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
                                              const int* __restrict__ ids, const float* __restrict__ x,
                                              __half* __restrict__ h, const int8_t* __restrict__ shc,
                                              const __half* __restrict__ shs, float* __restrict__ sgu) {
    if (blockIdx.x >= GU_BLOCKS) {
        const int b = blockIdx.x - GU_BLOCKS;
        gemv::i8k_rows<H, SH_RPW>(shc, shs, x, sgu, 2 * F, (b * 4 + (threadIdx.x >> 5)) * SH_RPW);
        return;
    }
    constexpr int RPW = GU_RPW;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x / (F / (4 * RPW)), bx = blockIdx.x % (F / (4 * RPW)), e = ids[slot];
    const int row0 = (bx * 4 + (threadIdx.x >> 5)) * RPW;
    v4i_t cg[RPW][2], cu[RPW][2];
    __half2 sg[RPW], su[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const size_t rg = (size_t)e * 2 * F + row0 + r, ru = rg + F;
        const uint8_t* pg = codes + rg * (H / 2) + lane * 32;
        const uint8_t* pu = codes + ru * (H / 2) + lane * 32;
        cg[r][0] = ld_nt(pg); cg[r][1] = ld_nt(pg + 16);
        cu[r][0] = ld_nt(pu); cu[r][1] = ld_nt(pu + 16);
        sg[r] = reinterpret_cast<const __half2*>(scales + rg * (H / G))[lane];
        su[r] = reinterpret_cast<const __half2*>(scales + ru * (H / G))[lane];
    }
    float xr[64];
    {
        const float4* xp = reinterpret_cast<const float4*>(x + lane * 64);
#pragma unroll
        for (int i = 0; i < 16; ++i) { const float4 f = xp[i]; xr[4*i] = f.x; xr[4*i+1] = f.y; xr[4*i+2] = f.z; xr[4*i+3] = f.w; }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float2 fg = __half22float2(sg[r]), fu = __half22float2(su[r]);
        float g = dot32(cg[r][0], xr) * fg.x + dot32(cg[r][1], xr + 32) * fg.y;
        float u = dot32(cu[r][0], xr) * fu.x + dot32(cu[r][1], xr + 32) * fu.y;
#pragma unroll
        for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); u += __shfl_xor(u, o, 32); }
        if (lane == 0) h[slot * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * u);
    }
}

// grid H / (8 * DN_RPW), block 256 (8 waves). LDS: the 8 routed activations (f32) and the shared activation.
// Per row and lane: routed (slot, group) pairs l, l+32, l+64, l+96 (slot = p / 16, group of 32 = p % 16) and
// the shared row's 16-byte slice l (i8g64: group l / 4).
constexpr int DN_RPW = 2;
template <int RPW = DN_RPW, int WPB = 8>
__global__ void __launch_bounds__(32 * WPB) down(const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
                                            const int* __restrict__ ids, const float* __restrict__ wts,
                                            const __half* __restrict__ h, const int8_t* __restrict__ shc,
                                            const __half* __restrict__ shs, const float* __restrict__ sgu,
                                            const float* __restrict__ sgate, float* __restrict__ out) {
    // LDS layout padded against bank conflicts: routed (slot, group of 32) chunks at stride 33 floats; the shared
    // activation as 32 lane slices of 16 at stride 17 (a lane's reads then hit 32 distinct banks across the wave)
    constexpr int RP = 33, SP = 17, SH0 = 8 * 16 * RP;
    __shared__ float hs[SH0 + 32 * SP];
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW;
    // weight loads first (they only need ids), so DRAM latency overlaps the activation prologue below
    int e[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) e[q] = ids[(lane + 32 * q) >> 4];
    v4i_t c[RPW][4], cs[RPW];
    __half s[RPW][4], ss[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int n = row0 + r;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int g = (lane + 32 * q) & 15;
            const size_t row = (size_t)e[q] * H + n;
            c[r][q] = ld_nt(codes + row * (F / 2) + g * 16);
            s[r][q] = scales[row * (F / G) + g];
        }
        cs[r] = ld_nt(shc + (size_t)n * F + lane * 16);
        ss[r] = shs[(size_t)n * (F / 64) + lane / 4];
    }
    // activation prologue, vectorised: 8*F halves as 16-byte chunks, then the shared expert's F values as float4s
    for (int i = threadIdx.x; i < 8 * F / 8; i += 32 * WPB) {   // chunk i: elements 8i..8i+7
        const uint4 v = reinterpret_cast<const uint4*>(h)[i];
        const __half2* p2 = reinterpret_cast<const __half2*>(&v);
        const int e0 = 8 * i, chunk = e0 >> 5, off = e0 & 31;   // (slot*16 + group), offset in the group
        float* dst = hs + chunk * RP + off;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(p2[k]); dst[2 * k] = f.x; dst[2 * k + 1] = f.y; }
    }
    for (int i = threadIdx.x; i < F; i += 32 * WPB) {
        const float g = sgu[i];
        hs[SH0 + (i >> 4) * SP + (i & 15)] = g / (1.f + __expf(-g)) * sgu[F + i];
    }
    float wl[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) wl[q] = wts[(lane + 32 * q) >> 4];
    const float sg = *sgate;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = lane + 32 * q, slot = p >> 4, g = p & 15;
            a += wl[q] * __half2float(s[r][q]) * dot32(c[r][q], hs + (slot * 16 + g) * RP);
        }
        {
            const int8_t* b = reinterpret_cast<const int8_t*>(&cs[r]);
            const float* xp = hs + SH0 + lane * SP;
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) d += (float)b[j] * xp[j];
            a += sg * __half2float(ss[r]) * d;
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) out[row0 + r] = a;
    }
}

}  // namespace scoria::moe2
