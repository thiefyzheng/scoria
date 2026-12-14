// Hyper-connection mix (Qwen4MoeTextGatedResidual) for one token, on the pack layouts:
//   down_inject  i8g64_t  codes [8192][272], scales f16 [128][272]   (rows 0-255 mix-down, 256-259 inject);
//                         or f16 [8192][272] (St == nullptr, Wt points at them; built at load from the pack's f16)
//   up           i8g64    codes [8192][256], scales f16 [8192][4]; or f16 [8192][256] (Su == nullptr: the weights
//                         are 16-bit, Wu points at them) - the up weights are the hc's most quantization-sensitive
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
// P and done zeroed before the mix (by the previous mix's up phase); ssp overwritten.
// done / done_up count finished down / up blocks for the fused mix kernels.
struct Acc { long long P[HC][NOP]; unsigned int done; unsigned int done_up; float ssp[NBMAX][HC]; };
constexpr int ACC_ZERO_INTS = HC * NOP * 2 + 2;   // P and done, as ints
constexpr float PSC = 16777216.f;
__device__ __forceinline__ void fx_add(long long* p, float v, float sc) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p), (unsigned long long)__float2ll_rn(v * sc));
}

// grid NB (e.g. 96), block 272 = 4 groups of 68; a thread owns outputs 4t..4t+3.
// blk/inject (optional): first apply the pending residual combine res_s[i] += blk[i] * inject_s on this block's rows
// (rows are partitioned by block, so no other block touches them in this kernel).
// The down phase for block b of nb (blockDim 272; res/acc/blk/inject already offset to the token).
// DF: f16 down weights (St == nullptr). Compile-time, not a runtime test of St: a branch in this loop cost 5% of
// decode (registers / unrolling) even for int8 packs. The host launchers below pick the instance from St / Su.
template <bool DF = false>
__device__ __forceinline__ void down_body(int b, int nb, const int8_t* __restrict__ Wt, const __half* __restrict__ St,
                                          float* __restrict__ res, const float* __restrict__ gam, Acc* acc,
                                          const float* __restrict__ blk, const float* __restrict__ inject) {
    __shared__ float red[2][HC][NOP];
    __shared__ float ssr[4][HC];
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
            if constexpr (DF) {   // f16 weights
                const uint2 wv = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(Wt) + (size_t)k * NOP + 4 * t);
                const _Float16* wh = reinterpret_cast<const _Float16*>(&wv);
#pragma unroll
                for (int j = 0; j < 4; ++j) a[s][j] += (float)wh[j] * x;
            } else {
            const int w = *reinterpret_cast<const int*>(Wt + (size_t)k * NOP + 4 * t);
            const __half2* sp = reinterpret_cast<const __half2*>(St + (size_t)(k / G) * NOP + 4 * t);
            const float2 s01 = __half22float2(sp[0]), s23 = __half22float2(sp[1]);
            const float sc[4] = {s01.x, s01.y, s23.x, s23.y};
#pragma unroll
            for (int j = 0; j < 4; ++j) a[s][j] += (float)(int8_t)(w >> (8 * j)) * sc[j] * x;
            }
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

template <bool DF>
__global__ void __launch_bounds__(272) down_partial_k(const int8_t* __restrict__ Wt, const __half* __restrict__ St,
                                                    float* __restrict__ res, const float* __restrict__ gam,
                                                    Acc* acc, const float* __restrict__ blk = nullptr,
                                                    const float* __restrict__ inject = nullptr, int accs = 4) {
    // token blockIdx.y (batched): res + y*HD, acc + y*accs, blk + y*NE, inject + y*8
    const int y = blockIdx.y;
    res += (size_t)y * HD; acc += (size_t)y * accs;
    if (blk) { blk += (size_t)y * NE; inject += 8 * y; }
    down_body<DF>(blockIdx.x, gridDim.x, Wt, St, res, gam, acc, blk, inject);
}

// The up phase for block ub of nu (uses threads 0..255; every thread of the block must call it). Prologue: finish lo
// from the accumulators (nbd down blocks). One wave per index i: half-wave h computes the gate rows of streams h and
// h+2 (16 lanes x 16 codes = 256 = LR). inject (block 0) = 2 * sigmoid(v), ready for the combine.
// WAIT: before the prologue, load this wave's first PF rows of weights, then call wait() (fused kernel: until every
// down block is done). The arithmetic is the same with and without the prefetch.
constexpr int PF = 3;
template <bool WAIT, bool UF, class Wait>   // UF: f16 up weights (Su == nullptr), compile-time like DF
__device__ __forceinline__ void up_body(int ub, int nu, const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                        const Acc* __restrict__ acc, const float* __restrict__ res,
                                        const float* __restrict__ gam, float* __restrict__ mixed,
                                        float* __restrict__ inject, Acc* zero_next, int nbd, Wait wait) {
    __shared__ float lo[LR];
    __shared__ float rinv[HC];
    const bool act = threadIdx.x < 256;
    const int lane = threadIdx.x & 31, h = lane >> 4, g = lane & 15;
    const int nw = nu * 8, i0 = ub * 8 + (threadIdx.x >> 5);
    int4 pw[PF][2];
    float psc[PF][2];
    if constexpr (WAIT) {
        if constexpr (!UF) {   // int8 weights only: f16 rows are not prefetched (UF is compile-time, no Su check)
            if (act) {
#pragma unroll
                for (int it = 0; it < PF; ++it) {
                    const int i = i0 + it * nw;
                    if (i < NE)
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const int row = (h + 2 * q) * NE + i;
                            pw[it][q] = *reinterpret_cast<const int4*>(Wu + (size_t)row * LR + 16 * g);
                            psc[it][q] = __half2float(Su[(size_t)row * (LR / G) + (16 * g) / G]);
                        }
                }
            }
        }
        wait();
    }
    if (threadIdx.x < 32) {   // wave 0: lane-strided partial sums, then a fixed xor tree (deterministic)
#pragma unroll
        for (int st = 0; st < HC; ++st) {
            float ss = 0.f;
            for (int i = lane; i < nbd; i += 32) ss += acc->ssp[i][st];
            for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
            if (lane == 0) rinv[st] = rsqrtf(ss / NE + EPS);
        }
    }
    if (zero_next && ub == nu - 1)   // the next mix's accumulator (not read by anyone now)
        for (int i = threadIdx.x; i < ACC_ZERO_INTS; i += blockDim.x) reinterpret_cast<int*>(zero_next->P)[i] = 0;
    __syncthreads();
    for (int o = threadIdx.x; o < NO; o += blockDim.x) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) v += (float)acc->P[s][o] * (1.f / PSC) * rinv[s];
        v *= 1.f / HC;
        if (o < LR) lo[o] = v / (1.f + __expf(-v));
        else if (ub == 0) inject[o - LR] = 2.f / (1.f + __expf(-v));
    }
    __syncthreads();
    if (!act) return;
    float lr[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) lr[j] = lo[16 * g + j];
    int it = 0;
    for (int i = i0; i < NE; i += nw, ++it) {
        float m = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int s = h + 2 * q, row = s * NE + i;
            float d = 0.f;
            if constexpr (UF) {   // f16 weights (no prefetch: the prefetched rows are int8)
                const int4* wp = reinterpret_cast<const int4*>(reinterpret_cast<const _Float16*>(Wu) + (size_t)row * LR + 16 * g);
                const int4 w0 = wp[0], w1 = wp[1];
                const _Float16* wh0 = reinterpret_cast<const _Float16*>(&w0);
                const _Float16* wh1 = reinterpret_cast<const _Float16*>(&w1);
#pragma unroll
                for (int j = 0; j < 8; ++j) d += (float)wh0[j] * lr[j];
#pragma unroll
                for (int j = 0; j < 8; ++j) d += (float)wh1[j] * lr[8 + j];
            } else {
            int4 w;
            float sc;
            if (WAIT && it < PF) {   // WAIT is a template constant: folded away when false
                // static indexing keeps the prefetch in registers
                w = it == 0 ? pw[0][q] : it == 1 ? pw[1][q] : pw[2][q];
                sc = it == 0 ? psc[0][q] : it == 1 ? psc[1][q] : psc[2][q];
            } else {
                w = *reinterpret_cast<const int4*>(Wu + (size_t)row * LR + 16 * g);
                sc = __half2float(Su[(size_t)row * (LR / G) + (16 * g) / G]);
            }
            const int wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) d += (float)(int8_t)(wv[c] >> (8 * j)) * lr[4 * c + j];
            d *= sc;
            }
#pragma unroll
            for (int o = 8; o; o >>= 1) d += __shfl_xor(d, o, 32);
            const float xn = res[row] * gam[row] * rinv[s];
            m += xn / (1.f + __expf(-d));
        }
        m += __shfl_xor(m, 16, 32);
        if (lane == 0) mixed[i] = m / HC;
    }
}

struct NoWait { __device__ void operator()() const {} };

template <bool UF>
__global__ void __launch_bounds__(256) up_mix_k(const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                              const Acc* __restrict__ acc, const float* __restrict__ res,
                                              const float* __restrict__ gam, float* __restrict__ mixed,
                                              float* __restrict__ inject, Acc* zero_next = nullptr, int nbd = 96,
                                              int accs = 4) {
    // token blockIdx.y (batched): acc/zero_next + y*accs, res + y*HD, mixed + y*NE, inject + y*8
    const int y = blockIdx.y;
    acc += (size_t)y * accs; res += (size_t)y * HD; mixed += (size_t)y * NE; inject += 8 * y;
    if (zero_next) zero_next += (size_t)y * accs;
    up_body<false, UF>(blockIdx.x, gridDim.x, Wu, Su, acc, res, gam, mixed, inject, zero_next, nbd, NoWait{});
}

// Both phases in one launch: blocks [0, nd) are the down phase, [nd, nd + nu) the up phase. A down block counts
// itself into acc->done when its partials are in; an up block loads its first weight rows, then waits until done
// reaches nd. An up block waits only on blocks with lower ids, which the hardware dispatches first, so the wait
// cannot keep a down block from running. Same arithmetic as down_partial + up_mix: bit-identical.
template <bool DF, bool UF>
__global__ void __launch_bounds__(272) mix_k(const int8_t* __restrict__ Wt, const __half* __restrict__ St,
                                           const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                           float* __restrict__ res, const float* __restrict__ gam, Acc* acc,
                                           const float* __restrict__ blk, const float* __restrict__ inject_in,
                                           float* __restrict__ mixed, float* __restrict__ inject_out,
                                           Acc* zero_next, int nd, int accs = 4) {
    const int y = blockIdx.y;
    res += (size_t)y * HD; acc += (size_t)y * accs; mixed += (size_t)y * NE;
    if (blk) { blk += (size_t)y * NE; inject_in += 8 * y; }
    inject_out += 8 * y;
    if (zero_next) zero_next += (size_t)y * accs;
    if ((int)blockIdx.x < nd) {
        down_body<DF>(blockIdx.x, nd, Wt, St, res, gam, acc, blk, inject_in);
        __threadfence();   // every thread's partials and ssp visible device-wide before the count
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&acc->done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    unsigned int* done = &acc->done;
    auto wait = [done, nd]() {
        if (threadIdx.x == 0)
            while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned)nd)
                __builtin_amdgcn_s_sleep(1);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");   // drop stale cached lines of acc / res in this CU
    };
    up_body<true, UF>(blockIdx.x - nd, gridDim.x - nd, Wu, Su, acc, res, gam, mixed, inject_out, zero_next, nd, wait);
}

// Host launchers: hc::mix(grid, block, stream, Wt, St, Wu, Su, ...) runs the instance for the weights' layout
// (St / Su == nullptr: f16). Remaining arguments as the kernels'.
template <class... A>
inline void down_partial(dim3 g, dim3 b, hipStream_t s, const int8_t* Wt, const __half* St, A... a) {
    if (St) down_partial_k<false><<<g, b, 0, s>>>(Wt, St, a...);
    else down_partial_k<true><<<g, b, 0, s>>>(Wt, St, a...);
}
template <class... A>
inline void up_mix(dim3 g, dim3 b, hipStream_t s, const int8_t* Wu, const __half* Su, A... a) {
    if (Su) up_mix_k<false><<<g, b, 0, s>>>(Wu, Su, a...);
    else up_mix_k<true><<<g, b, 0, s>>>(Wu, Su, a...);
}
template <class... A>
inline void mix(dim3 g, dim3 b, hipStream_t s, const int8_t* Wt, const __half* St, const int8_t* Wu, const __half* Su,
                A... a) {
    if (St) {
        if (Su) mix_k<false, false><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
        else mix_k<false, true><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
    } else {
        if (Su) mix_k<true, false><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
        else mix_k<true, true><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
    }
}

// res_s[i] += block_out[i] * inject_s   (the residual combine after attention / MoE). grid HD/256, block 256.
__global__ void combine(float* __restrict__ res, const float* __restrict__ block_out, const float* __restrict__ inject) {
    { const int y = blockIdx.y; res += (size_t)y * HD; block_out += (size_t)y * NE; inject += 8 * y; }
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < HD) res[k] += block_out[k % NE] * inject[k / NE];
}

}  // namespace scoria::hc
