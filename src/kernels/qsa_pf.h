// Batched QSA sparse attention kernel for chunked prefill (1 launch, no split-K scratch).
// Exact same math and selection semantics as qsa::attn_partial + qsa::attn_combine (S = 1).
// Grid: (NKV=2, M), Block: 256 (8 waves; wave w loops j = w, w+8, ... over selected + tail tokens).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "qsa.h"

namespace scoria::pf {

template <bool I8 = false>
__global__ void __launch_bounds__(256) qsa_attn_pf(
    const float* __restrict__ qf,
    qsa::Cache C,
    const int* __restrict__ sel_groups,
    const int* __restrict__ nsel,
    const int* __restrict__ pos_p,
    const float* __restrict__ gate,
    float* __restrict__ out, int os) {
    using namespace qsa;
    constexpr int QH = NH / NKV;  // 8
    const int kvh = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;

    qf += (size_t)m * NH * HD;
    gate += (size_t)m * NH * HD;
    out += (size_t)m * os;
    sel_groups += (size_t)m * BUDGET_G;
    const int pos = pos_p[m];
    const int ng = (pos + 1) / GS;
    const int n_sel_tok = nsel[m] * GS;
    const int n_tail = pos + 1 - ng * GS;
    const int total = n_sel_tok + n_tail;

    __shared__ float sm[8][QH], sl[8][QH];
    __shared__ float sacc[QH][HD];

    float q[QH][8];
#pragma unroll
    for (int h = 0; h < QH; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            q[h][i] = qf[(kvh * QH + h) * HD + lane * 8 + i] * (1.f / 16.f);

    float mx[QH], l[QH], acc[QH][8];
#pragma unroll
    for (int h = 0; h < QH; ++h) {
        mx[h] = -INFINITY; l[h] = 0.f;
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.f;
    }

    for (int j = wave; j < total; j += 8) {
        const int tok = (j < n_sel_tok) ? (sel_groups[j >> 2] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok));
        float kf[8], vf[8];
        const size_t row = (size_t)tok * NKV + kvh;
        if constexpr (I8) {
            size_t r = row;
            const int8_t* kp = C.K8;
            const int8_t* vp = C.V8;
            const __half* ksp = C.Ks;
            const __half* vsp = C.Vs;
            if (C.H_K8) {
                const int g = tok >> 2;
                const int slot = g & C.cache_mask;
                if (j < n_sel_tok && C.tag[slot] == g) {
                    r = (size_t)(slot * GS + (tok & 3)) * NKV + kvh;
                } else {
                    kp = C.H_K8; vp = C.H_V8; ksp = C.H_Ks; vsp = C.H_Vs;
                }
            }
            const uint2 kr = *reinterpret_cast<const uint2*>(kp + r * HD + lane * 8);
            const uint2 vr = *reinterpret_cast<const uint2*>(vp + r * HD + lane * 8);
            const float ks = __half2float(ksp[r * KVNG + (lane >> 2)]);
            const float vs = __half2float(vsp[r * KVNG + (lane >> 2)]);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kr);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vr);
#pragma unroll
            for (int i = 0; i < 8; ++i) { kf[i] = kb[i] * ks; vf[i] = vb[i] * vs; }
        } else {
            size_t r = row;
            const __half* kp = C.K;
            const __half* vp = C.V;
            if (C.H_K) {
                const int g = tok >> 2;
                const int slot = g & C.cache_mask;
                if (j < n_sel_tok && C.tag[slot] == g) {
                    r = (size_t)(slot * GS + (tok & 3)) * NKV + kvh;
                } else {
                    kp = C.H_K; vp = C.H_V;
                }
            }
            const uint4 kr = *reinterpret_cast<const uint4*>(kp + r * HD + lane * 8);
            const uint4 vr = *reinterpret_cast<const uint4*>(vp + r * HD + lane * 8);
            const __half* kh = reinterpret_cast<const __half*>(&kr);
            const __half* vh = reinterpret_cast<const __half*>(&vr);
#pragma unroll
            for (int i = 0; i < 8; ++i) { kf[i] = __half2float(kh[i]); vf[i] = __half2float(vh[i]); }
        }
#pragma unroll
        for (int h = 0; h < QH; ++h) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += q[h][i] * kf[i];
            for (int o = 16; o; o >>= 1) d += __shfl_xor(d, o, 32);
            const float mn = fmaxf(mx[h], d);
            const float sc = __expf(mx[h] - mn);
            const float p = __expf(d - mn);
            l[h] = l[h] * sc + p;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = acc[h][i] * sc + p * vf[i];
            mx[h] = mn;
        }
    }

    // Combine the 8 waves in fixed order (deterministic) and apply sigmoid(gate)
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < QH; ++h) { sm[wave][h] = mx[h]; sl[wave][h] = l[h]; }
    }
    for (int i = threadIdx.x; i < QH * HD; i += 256) (&sacc[0][0])[i] = 0.f;
    __syncthreads();

    float Mh[QH], Lh[QH];
#pragma unroll
    for (int h = 0; h < QH; ++h) {
        float mg = -INFINITY;
        for (int w = 0; w < 8; ++w) mg = fmaxf(mg, sm[w][h]);
        Mh[h] = mg;
        float lg = 0.f;
        for (int w = 0; w < 8; ++w) lg += (sm[w][h] == -INFINITY) ? 0.f : sl[w][h] * __expf(sm[w][h] - mg);
        Lh[h] = lg;
    }
    for (int w = 0; w < 8; ++w) {
        if (w == wave) {
#pragma unroll
            for (int h = 0; h < QH; ++h) {
                const float sc = (mx[h] == -INFINITY) ? 0.f : __expf(mx[h] - Mh[h]);
#pragma unroll
                for (int i = 0; i < 8; ++i) sacc[h][lane * 8 + i] += acc[h][i] * sc;
            }
        }
        __syncthreads();
    }

    // Each thread writes 8 dims? Better: thread tid writes dim tid for all 8 heads!
    const int d = threadIdx.x;
#pragma unroll
    for (int h = 0; h < QH; ++h) {
        const int gh = kvh * QH + h;
        const float g = gate[gh * HD + d];
        out[gh * HD + d] = (sacc[h][d] / Lh[h]) / (1.f + __expf(-g));
    }
}

}  // namespace scoria::pf
