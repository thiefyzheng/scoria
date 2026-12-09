// Routed-expert decode kernels (one token, top-8), on the pack's q4g32 layout:
//   gate_up codes [E][2F][H/2] (rows 0..F-1 gate, F..2F-1 up), scales f16 [E][2F][H/32]
//   down    codes [E][H][F/2],                                  scales f16 [E][H][F/32]
// Nibbles: low first, u = q + 8.  H = 2048, F = 512.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>

namespace scoria::moe {

constexpr int H = 2048, F = 512, G = 32;

typedef int v4i_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ v4i_t ld_nt(const void* p) { return __builtin_nontemporal_load((const v4i_t*)p); }

// dot of 32 int4 codes (16 bytes) against 32 floats
__device__ __forceinline__ float dot32(const v4i_t c, const float* x) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t u = (uint32_t)c[w];
#pragma unroll
        for (int j = 0; j < 8; ++j) a += (float)((int)((u >> (4 * j)) & 15) - 8) * x[w * 8 + j];
    }
    return a;
}

// grid (F / (4*RPW), TOPK), block 128 (4 waves). Lane l owns K slice [64l, 64l+64).
// h[slot][r] = silu(gate_r . x) * (up_r . x), stored as f16.
template <int RPW>
__global__ void __launch_bounds__(128) gateup(const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
                                              const int* __restrict__ ids, const __half* __restrict__ x,
                                              __half* __restrict__ h) {
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.y, e = ids[slot];
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RPW;
    float xr[64];
    {
        const __half2* xp = reinterpret_cast<const __half2*>(x) + lane * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) { float2 f = __half22float2(xp[i]); xr[2 * i] = f.x; xr[2 * i + 1] = f.y; }
    }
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

// grid (H / (2*4*RPW), TOPK), block 128. A half-wave covers one row (K = 512 = 16 groups, a lane per group).
// y[slot][n] = down_n . h[slot]   (router weighting happens in combine)
template <int RPW>
__global__ void __launch_bounds__(128) down(const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
                                            const int* __restrict__ ids, const __half* __restrict__ h,
                                            float* __restrict__ y) {
    const int lane = threadIdx.x & 31, half = lane >> 4, g = lane & 15;
    const int slot = blockIdx.y, e = ids[slot];
    const int pair0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RPW;
    float xr[32];
    {
        const __half2* xp = reinterpret_cast<const __half2*>(h + slot * F) + g * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) { float2 f = __half22float2(xp[i]); xr[2 * i] = f.x; xr[2 * i + 1] = f.y; }
    }
    v4i_t c[RPW];
    __half s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        size_t row = (size_t)e * H + (pair0 + r) * 2 + half;
        c[r] = ld_nt(codes + row * (F / 2) + g * 16);
        s[r] = scales[row * (F / G) + g];
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = dot32(c[r], xr) * __half2float(s[r]);
#pragma unroll
        for (int o = 8; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (g == 0) y[slot * H + (pair0 + r) * 2 + half] = a;
    }
}

// out[n] = sum_slot w[slot] * y[slot][n]
template <int TOPK>
__global__ void combine(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= H) return;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) a += w[s] * y[s * H + n];
    out[n] = a;
}

// Router: logits[e] = Wr[e] . x for e < 256 (bf16 weights), plus logits[256] = shared_expert_gate . x.
// grid 33 (8 waves per block, a wave per row; block 32 does only row 256), block 256.
__global__ void __launch_bounds__(256) router_logits(const __hip_bfloat16* __restrict__ Wr,
                                                     const __hip_bfloat16* __restrict__ Wsg, const float* __restrict__ x,
                                                     float* __restrict__ logits) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row > 256) return;
    const __hip_bfloat16* w = row < 256 ? Wr + (size_t)row * H : Wsg;
    float a = 0.f;
    for (int k = lane * 8; k < H; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + k);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a += __uint_as_float(u[j] << 16) * x[k + 2 * j];
            a += __uint_as_float(u[j] & 0xffff0000u) * x[k + 2 * j + 1];
        }
    }
    for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0) logits[row] = a;
}

// top-8 of 256 logits; weights = softmax over the selected 8 (= softmax then renormalize, norm_topk_prob).
// Also sgate = sigmoid(logits[256]). grid 1, block 256.
template <int TOPK>
__global__ void __launch_bounds__(256) router_topk(const float* __restrict__ logits, int* __restrict__ ids,
                                                   float* __restrict__ w, float* __restrict__ sgate) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ float sel_v[TOPK];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    float v = logits[t];
    for (int k = 0; k < TOPK; ++k) {
        float m = v;
        int mi = t;
        for (int o = 16; o; o >>= 1) {
            const float om = __shfl_xor(m, o, 32);
            const int oi = __shfl_xor(mi, o, 32);
            if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
        }
        if (lane == 0) { bv[wv] = m; bi[wv] = mi; }
        __syncthreads();
        if (t == 0) {
            float bm = bv[0];
            int b = bi[0];
            for (int i = 1; i < 8; ++i)
                if (bv[i] > bm || (bv[i] == bm && bi[i] < b)) { bm = bv[i]; b = bi[i]; }
            ids[k] = b;
            sel_v[k] = bm;
        }
        __syncthreads();
        if (t == ids[k]) v = -INFINITY;
        __syncthreads();
    }
    if (t == 0) {
        float mx = sel_v[0], z = 0.f;
        for (int k = 0; k < TOPK; ++k) z += __expf(sel_v[k] - mx);
        for (int k = 0; k < TOPK; ++k) w[k] = __expf(sel_v[k] - mx) / z;
        *sgate = 1.f / (1.f + __expf(-logits[256]));
    }
}

// shared expert activation: h[i] = silu(gu[i]) * gu[F + i]   (gu = [gate(512) | up(512)] from one GEMV pass)
__global__ void shexp_act(const float* __restrict__ gu, float* __restrict__ h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < F) { const float g = gu[i]; h[i] = g / (1.f + __expf(-g)) * gu[F + i]; }
}

// moe_out[n] = sum_slot w[slot] * y[slot][n] + sgate * shexp[n]
template <int TOPK>
__global__ void combine_shared(const float* __restrict__ y, const float* __restrict__ w,
                               const float* __restrict__ shexp, const float* __restrict__ sgate,
                               float* __restrict__ out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= H) return;
    float a = *sgate * shexp[n];
#pragma unroll
    for (int s = 0; s < TOPK; ++s) a += w[s] * y[s * H + n];
    out[n] = a;
}

}  // namespace scoria::moe
