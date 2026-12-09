// Hyper-connection mix (Qwen4MoeTextGatedResidual) for one token, on the pack layouts:
//   down_inject  i8g64_t  codes [8192][272], scales f16 [128][272]   (rows 0-255 mix-down, 256-259 inject)
//   up           i8g64    codes [8192][256], scales f16 [8192][4]
//   gam = 1 + hc_norm.weight (f32 [8192], prepared at load)
// xn_s = res_s * rsqrt(mean(res_s^2) + eps) * gam_s            (per stream s of 4, 2048 each)
// lo = silu(Wd . xn / 4); gate = Wu . lo; mixed = mean_s xn_s * sigmoid(gate_s); inject_s = 2 sigmoid(Wi . xn / 4)
// Split-K: block partials of P[s][o] = sum over its rows of W[o][k] * res[k] * gam[k] and of res^2 per stream go
// to global 64-bit fixed-point accumulators (deterministic); 1/rms is applied when finishing.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace scoria::hc {

constexpr int NE = 2048, HC = 4, HD = NE * HC, LR = 256, NI = 4, NO = LR + NI, NOP = 272, G = 64;
constexpr float EPS = 1e-6f;

// Deterministic split-K: P accumulates in 64-bit fixed point (2^24: |P| < 5e11, resolution 6e-8; integer adds
// commute), and each down block writes its own sum-of-squares partial, summed by up_mix in block order.
constexpr int NBMAX = 128;
struct Acc { long long P[HC][NOP]; float ssp[NBMAX][HC]; };   // P zeroed before down_partial; ssp overwritten
constexpr float PSC = 16777216.f;
__device__ __forceinline__ void fx_add(long long* p, float v, float sc) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p), (unsigned long long)__float2ll_rn(v * sc));
}

// grid NB (e.g. 96), block 272 = 4 groups of 68; a thread owns outputs 4t..4t+3.
// blk/inject (optional): first apply the pending residual combine res_s[i] += blk[i] * inject_s on this block's rows
// (rows are partitioned by block, so no other block touches them in this kernel).
__global__ void __launch_bounds__(272) down_partial(const int8_t* __restrict__ Wt, const __half* __restrict__ St,
                                                    float* __restrict__ res, const float* __restrict__ gam,
                                                    Acc* acc, const float* __restrict__ blk = nullptr,
                                                    const float* __restrict__ inject = nullptr, int accs = 4) {
    // token blockIdx.y (batched): res + y*HD, acc + y*accs, blk + y*NE, inject + y*8
    {
        const int y = blockIdx.y;
        res += (size_t)y * HD; acc += (size_t)y * accs;
        if (blk) { blk += (size_t)y * NE; inject += 8 * y; }
    }
    __shared__ float red[2][HC][NOP];
    __shared__ float ssr[4][HC];
    const int nb = gridDim.x, b = blockIdx.x;
    const int r0 = (int)((long)NE * b / nb), r1 = (int)((long)NE * (b + 1) / nb);
    if (blk) {
        for (int j = threadIdx.x; j < HC * (r1 - r0); j += blockDim.x) {
            const int s = j / (r1 - r0), i = r0 + j % (r1 - r0);
            res[s * NE + i] += blk[i] * inject[s];
        }
        __syncthreads();
    }
    const int grp = threadIdx.x / 68, t = threadIdx.x % 68;
    float a[HC][4] = {};
    float ss[HC] = {};
    for (int i = r0 + grp; i < r1; i += 4) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const int k = s * NE + i;
            const float r = res[k];
            ss[s] += r * r;
            const float x = r * gam[k];
            const int w = *reinterpret_cast<const int*>(Wt + (size_t)k * NOP + 4 * t);
            const __half2* sp = reinterpret_cast<const __half2*>(St + (size_t)(k / G) * NOP + 4 * t);
            const float2 s01 = __half22float2(sp[0]), s23 = __half22float2(sp[1]);
            const float sc[4] = {s01.x, s01.y, s23.x, s23.y};
#pragma unroll
            for (int j = 0; j < 4; ++j) a[s][j] += (float)(int8_t)(w >> (8 * j)) * sc[j] * x;
        }
    }
    // ((g0 + g1) + g2) + g3 in two LDS buffers (half the LDS of one buffer per group: more blocks resident)
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        if (grp < 2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) red[grp][s][4 * t + j] = a[s][j];
        }
        if (t == 0) ssr[grp][s] = ss[s];
    }
    __syncthreads();
    if (grp == 2) {
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j) red[0][s][4 * t + j] = red[0][s][4 * t + j] + red[1][s][4 * t + j] + a[s][j];
    }
    __syncthreads();
    if (grp == 3) {
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j) red[1][s][4 * t + j] = red[0][s][4 * t + j] + a[s][j];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < HC * NOP; idx += 272) {
        const int s = idx / NOP, o = idx % NOP;
        if (o < NO) fx_add(&acc->P[s][o], red[1][s][o], PSC);
    }
    if (threadIdx.x < HC) {
        const int s = threadIdx.x;
        acc->ssp[b][s] = ssr[0][s] + ssr[1][s] + ssr[2][s] + ssr[3][s];
    }
}

// grid NB, block 256. Prologue (every block) finishes lo from the accumulators. One wave per index i:
// half-wave h computes the gate rows of streams h and h+2 (16 lanes x 16 codes = 256 = LR).
// inject (block 0) = 2 * sigmoid(v), ready for the combine.
__global__ void __launch_bounds__(256) up_mix(const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                              const Acc* __restrict__ acc, const float* __restrict__ res,
                                              const float* __restrict__ gam, float* __restrict__ mixed,
                                              float* __restrict__ inject, Acc* zero_next = nullptr, int nbd = 96,
                                              int accs = 4) {
    {   // token blockIdx.y (batched): acc/zero_next + y*accs, res + y*HD, mixed + y*NE, inject + y*8
        const int y = blockIdx.y;
        acc += (size_t)y * accs; res += (size_t)y * HD; mixed += (size_t)y * NE; inject += 8 * y;
        if (zero_next) zero_next += (size_t)y * accs;
    }
    __shared__ float lo[LR];
    __shared__ float rinv[HC];
    if (threadIdx.x < 32) {   // wave 0: lane-strided partial sums, then a fixed xor tree (deterministic)
        const int lane = threadIdx.x;
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            float ss = 0.f;
            for (int i = lane; i < nbd; i += 32) ss += acc->ssp[i][st];
            for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
            if (lane == 0) rinv[st] = rsqrtf(ss / NE + EPS);
        }
    }
    if (zero_next && blockIdx.x == gridDim.x - 1)   // the next mix's accumulator (not read by anyone now)
        for (int i = threadIdx.x; i < HC * NOP * 2; i += blockDim.x) reinterpret_cast<int*>(zero_next->P)[i] = 0;
    __syncthreads();
    for (int o = threadIdx.x; o < NO; o += 256) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) v += (float)acc->P[s][o] * (1.f / PSC) * rinv[s];
        v *= 1.f / HC;
        if (o < LR) lo[o] = v / (1.f + __expf(-v));
        else if (blockIdx.x == 0) inject[o - LR] = 2.f / (1.f + __expf(-v));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, h = lane >> 4, g = lane & 15;
    float lr[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) lr[j] = lo[16 * g + j];
    const int nw = gridDim.x * 8;
    for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < NE; i += nw) {
        float m = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int s = h + 2 * q, row = s * NE + i;
            const int4 w = *reinterpret_cast<const int4*>(Wu + (size_t)row * LR + 16 * g);
            const int wv[4] = {w.x, w.y, w.z, w.w};
            float d = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) d += (float)(int8_t)(wv[c] >> (8 * j)) * lr[4 * c + j];
            d *= __half2float(Su[(size_t)row * (LR / G) + (16 * g) / G]);
#pragma unroll
            for (int o = 8; o; o >>= 1) d += __shfl_xor(d, o, 32);
            const float xn = res[row] * gam[row] * rinv[s];
            m += xn / (1.f + __expf(-d));
        }
        m += __shfl_xor(m, 16, 32);
        if (lane == 0) mixed[i] = m / HC;
    }
}

// res_s[i] += block_out[i] * inject_s   (the residual combine after attention / MoE). grid HD/256, block 256.
__global__ void combine(float* __restrict__ res, const float* __restrict__ block_out, const float* __restrict__ inject) {
    { const int y = blockIdx.y; res += (size_t)y * HD; block_out += (size_t)y * NE; inject += 8 * y; }
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < HD) res[k] += block_out[k % NE] * inject[k / NE];
}

}  // namespace scoria::hc
