// Batched elementwise, hyper-connection, PLE, and router helpers for chunked prefill (arbitrary M).
// All kernels are deterministic (fixed reduction order, no float atomics).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "hc.h"
#include "ple.h"
#include "moe2.h"

namespace scoria::pf {

// Broadcast bf16 emb[M, NE] -> f32 res[M, HD] (4 streams). Grid: (HD / 256, M), Block: 256.
__global__ void __launch_bounds__(256) bcast4_pf(const uint16_t* __restrict__ emb, float* __restrict__ res) {
    const int m = blockIdx.y;
    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k < hc::HD) {
        const uint16_t h = emb[(size_t)m * hc::NE + (k % hc::NE)];
        res[(size_t)m * hc::HD + k] = __uint_as_float((uint32_t)h << 16);
    }
}

// Residual combine with stride-4 inject: res[m, s, i] += blk[m, i] * inject[m, s]. Grid: (HD / 256, M), Block: 256.
__global__ void __launch_bounds__(256) hc_combine_pf(
    float* __restrict__ res, const float* __restrict__ blk, const float* __restrict__ inject) {
    const int m = blockIdx.y;
    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k < hc::HD) res[(size_t)m * hc::HD + k] += blk[(size_t)m * hc::NE + (k % hc::NE)] * inject[(size_t)m * 4 + (k / hc::NE)];
}

// Convert f32[n] -> fp16[n] for 5060M pipeline handoff. Grid: (n + 255) / 256, Block: 256.
__global__ void __launch_bounds__(256) f32_to_fp16_pf(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        __half h = __float2half(src[i]);
        dst[i] = *reinterpret_cast<uint16_t*>(&h);
    }
}

// Pending residual combine (if blk != nullptr): res[m, s, i] += blk[m, i] * inject[m, s].
// Then per-stream RMSNorm -> fp16 xn[m, s, i] = (half)(res[m, s, i] * rsqrt(mean(res^2) + eps) * gam[s, i]).
// Vectorized float4 loads + 128-bit fp16 stores halve xn VRAM/L2 traffic (80x per chunk -> saves ~3.8 GB/chunk!).
// Grid: (HC=4, M), Block: 256 (2 x float4 = 8 elements per thread).
__global__ void __launch_bounds__(256) hc_norm_combine_pf(
    float* __restrict__ res, const float* __restrict__ gam, __half* __restrict__ xn,
    const float* __restrict__ blk, const float* __restrict__ inject) {
    __shared__ float red[8];
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const int t = threadIdx.x;
    float4* rs = reinterpret_cast<float4*>(res + (size_t)m * hc::HD + s * hc::NE);
    uint2*  xs = reinterpret_cast<uint2*>(xn + (size_t)m * hc::HD + s * hc::NE);
    const float4* gs = reinterpret_cast<const float4*>(gam + s * hc::NE);
    const float4* bs = blk ? reinterpret_cast<const float4*>(blk + (size_t)m * hc::NE) : nullptr;
    const float inj = blk ? inject[(size_t)m * 4 + s] : 0.f;

    float4 v[2];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = t + j * 256;
        float4 r = rs[idx];
        if (bs) {
            const float4 b = bs[idx];
            r.x += b.x * inj; r.y += b.y * inj; r.z += b.z * inj; r.w += b.w * inj;
            rs[idx] = r;
        }
        v[j] = r;
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float rinv = rsqrtf(tot / hc::NE + hc::EPS);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = t + j * 256;
        const float4 g = gs[idx];
        const __half2 h0 = __float22half2_rn(make_float2(v[j].x * rinv * g.x, v[j].y * rinv * g.y));
        const __half2 h1 = __float22half2_rn(make_float2(v[j].z * rinv * g.z, v[j].w * rinv * g.w));
        uint2 pk;
        __builtin_memcpy(&pk.x, &h0, 4);
        __builtin_memcpy(&pk.y, &h1, 4);
        xs[idx] = pk;
    }
}

// Convert lo_raw[M, 260] (already scaled by 1/4) -> lo[M, 256] = silu(lo_raw), inject[M, 4] = 2*sigmoid(lo_raw[256..259]).
// Grid: M, Block: 260 (or 288).
__global__ void __launch_bounds__(288) hc_lo_inject_pf(
    const float* __restrict__ lo_raw, int lrs,
    float* __restrict__ lo, float* __restrict__ inject) {
    const int m = blockIdx.x;
    const int o = threadIdx.x;
    if (o >= hc::NO) return;
    const float v = lo_raw[(size_t)m * lrs + o];
    if (o < hc::LR) lo[(size_t)m * hc::LR + o] = v / (1.f + __expf(-v));
    else inject[(size_t)m * 4 + (o - hc::LR)] = 2.f / (1.f + __expf(-v));
}

// mixed[m, i] = 0.25 * sum_{s=0..3} xn[m, s, i] * sigmoid(gate[m, s, i]).
// Grid: (NE / 256, M), Block: 256.
__global__ void __launch_bounds__(256) hc_gate_mix_pf(
    const float* __restrict__ xn, const float* __restrict__ gate, int gs,
    float* __restrict__ mixed) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= hc::NE) return;
    const float* xm = xn + (size_t)m * hc::HD;
    const float* gm = gate + (size_t)m * gs;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < hc::HC; ++s) {
        const float g = gm[s * hc::NE + i];
        acc += xm[s * hc::NE + i] / (1.f + __expf(-g));
    }
    mixed[(size_t)m * hc::NE + i] = acc * (1.f / hc::HC);
}

// Batched PLE mix over M tokens in one launch (grid: HC=4, block: 1024).
// Keeps the 9-slot dilated conv state in registers across the M tokens and writes back the final state.
__global__ void __launch_bounds__(1024) ple_mix_pf(
    int M, const float* __restrict__ key, int ks,
    const float* __restrict__ value, int vs,
    float* __restrict__ res,
    const float* __restrict__ wk, const float* __restrict__ wq,
    const float* __restrict__ wc, const float* __restrict__ cw,
    float* __restrict__ state) {
    __shared__ float red[32];
    const int s = blockIdx.x, t = threadIdx.x;
    const int i0 = t * 2;
    const int c0 = s * ple::NE + i0;
    float st[2][ple::ST];
    float cwv[2][ple::KS];
    float wkv[2], wqv[2], wcv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = c0 + j;
        wkv[j] = 1.f + wk[c];
        wqv[j] = 1.f + wq[c];
        wcv[j] = 1.f + wc[c];
        for (int q = 0; q < ple::KS; ++q) cwv[j][q] = cw[c * ple::KS + q];
        for (int q = 0; q < ple::ST; ++q) st[j][q] = state[(size_t)c * ple::ST + q];
    }
    for (int m = 0; m < M; ++m) {
        const float* km = key + (size_t)m * ks + c0;
        const float* vm = value + (size_t)m * vs + i0;
        float* rm = res + (size_t)m * ple::HD + c0;
        float k[2], r[2], v[2];
        k[0] = km[0]; k[1] = km[1];
        r[0] = rm[0]; r[1] = rm[1];
        v[0] = vm[0]; v[1] = vm[1];
        const float kk = ple::bsum(k[0] * k[0] + k[1] * k[1], red);
        const float rr = ple::bsum(r[0] * r[0] + r[1] * r[1], red);
        const float vv = ple::bsum(v[0] * v[0] + v[1] * v[1], red);
        const float kr = rsqrtf(kk / ple::NE + 1e-6f), rq = rsqrtf(rr / ple::NE + 1e-6f);
        float dot = k[0] * kr * wkv[0] * r[0] * rq * wqv[0] + k[1] * kr * wkv[1] * r[1] * rq * wqv[1];
        float g = ple::bsum(dot, red) * rsqrtf((float)ple::NE);
        g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        const float sg = 1.f / (1.f + __expf(-g));
        const float gr = rsqrtf(sg * sg * vv / ple::NE + 1e-6f);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float gv = sg * v[j];
            const float gvn = gv * gr * wcv[j];
            const float a = cwv[j][0] * st[j][0] + cwv[j][1] * st[j][3] + cwv[j][2] * st[j][6] + cwv[j][3] * gvn;
            const float y = a / (1.f + __expf(-a));
#pragma unroll
            for (int q = 0; q < ple::ST - 1; ++q) st[j][q] = st[j][q + 1];
            st[j][ple::ST - 1] = gvn;
            rm[j] = r[j] + gv + y;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = c0 + j;
        for (int q = 0; q < ple::ST; ++q) state[(size_t)c * ple::ST + q] = st[j][q];
    }
}

// Compute shared_expert_gate dot (1 row bf16) + top-8 softmax over router logits[M, 256] -> ids[M, 8], w[M, 8], sgate[M].
// Grid: M, Block: 32 (one wave per token).
__global__ void __launch_bounds__(32) router_topk_pf(
    const float* __restrict__ rlogits, int rs,
    const uint16_t* __restrict__ Wsg, const float* __restrict__ x, int xs,
    int* __restrict__ ids, float* __restrict__ w, float* __restrict__ sgate) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    // Shared expert gate dot (2048 elements = 64 per lane)
    const float* xm = x + (size_t)m * xs;
    float sg = 0.f;
    for (int i = 0; i < hc::NE / 256; ++i) {
        const int k = i * 256 + lane * 8;
        const uint4 v = *reinterpret_cast<const uint4*>(Wsg + k);
        const float4 x0 = *reinterpret_cast<const float4*>(xm + k);
        const float4 x1 = *reinterpret_cast<const float4*>(xm + k + 4);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        const float xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sg += __uint_as_float(u[j] << 16) * xx[2 * j] + __uint_as_float(u[j] & 0xffff0000u) * xx[2 * j + 1];
    }
    for (int o = 16; o; o >>= 1) sg += __shfl_xor(sg, o, 32);

    // Top-8 over 256 router logits (ties -> lower index, matches moe2::topk8_wave)
    const float* lg = rlogits + (size_t)m * rs;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = lg[8 * lane + j];
    float sel[8];
    int sid[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float mx = v[0];
        int mi = 8 * lane;
#pragma unroll
        for (int j = 1; j < 8; ++j) if (v[j] > mx) { mx = v[j]; mi = 8 * lane + j; }
        for (int o = 16; o; o >>= 1) {
            const float om = __shfl_xor(mx, o, 32);
            const int oi = __shfl_xor(mi, o, 32);
            if (om > mx || (om == mx && oi < mi)) { mx = om; mi = oi; }
        }
        sel[k] = mx; sid[k] = mi;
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
        for (int k = 0; k < 8; ++k) { ids[m * 8 + k] = sid[k]; w[m * 8 + k] = __expf(sel[k] - sel[0]) / z; }
        sgate[m] = 1.f / (1.f + __expf(-sg));
    }
}

// Shared expert SiLU(gate) * up: sh_gu[M, 1024] -> sh_h[M, 512]. Grid: (2, M), Block: 256.
__global__ void __launch_bounds__(256) shexp_silu_pf(
    const float* __restrict__ sh_gu, int gus, float* __restrict__ sh_h, int hs) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= moe::F) return;
    const float g = sh_gu[(size_t)m * gus + i];
    const float u = sh_gu[(size_t)m * gus + moe::F + i];
    sh_h[(size_t)m * hs + i] = (g / (1.f + __expf(-g))) * u;
}

}  // namespace scoria::pf
