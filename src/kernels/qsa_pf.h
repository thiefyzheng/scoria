// Batched Flash-QSA WMMA sparse attention kernel for chunked prefill (gfx1100, wave32, v_wmma_f32_16x16x16_f16).
// Exact same math and selection semantics as qsa::attn_partial + qsa::attn_combine (S = 1).
// Tile: BT=64 KV tokens (16 QSA groups), 128 threads = 4 waves (wn = 0,16,32,48 -> zero K-split, zero O-reduce!).
// LDS: 22.1 KB (< 32 KB -> 2 WGs/CU). Grid: (NKV=2, M), Block: 128.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "qsa.h"
#include "gemm_pf.h"

namespace scoria::pf {

template <bool I8 = false, bool DirectStaged = false>
__global__ void __launch_bounds__(128) qsa_attn_pf(
    const float* __restrict__ qf,
    qsa::Cache C,
    const int* __restrict__ sel_groups,
    const int* __restrict__ nsel,
    const int* __restrict__ pos_p,
    const float* __restrict__ gate,
    float* __restrict__ out, int os) {
    using namespace qsa;
    using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int QH = NH / NKV;  // 8
    constexpr int BT = 64;        // KV tokens per flash tile (16 QSA groups)
    constexpr float Q_SCALE = (1.f / 16.f) * 1.4426950408889634f;  // (1/sqrt(256)) * log2(e)

    const int kvh = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int lr = lane & 15;
    const int lr_q = lr & 7;      // rows 0..7 in compact sQ/sP (WMMA output rows 0..7 depend only on A rows 0..7)
    const int lc = lane & 15;
    const int lh = lane >> 4;     // 0 or 1

    qf += (size_t)m * NH * HD;
    gate += (size_t)m * NH * HD;
    out += (size_t)m * os;
    sel_groups += (size_t)m * BUDGET_G;

    const int pos = pos_p[m];
    const int ng = (pos + 1) / GS;
    const int n_sel_tok = nsel[m] * GS;
    const int n_tail = pos + 1 - ng * GS;
    const int total = n_sel_tok + n_tail;

    __shared__ alignas(16) _Float16 sQ[8][HD + 8];    // 4.22 KB: rows 0..7 = Q * Q_SCALE
    __shared__ alignas(16) union {
        _Float16 sKV[64][64 + 8];                     // 9.22 KB: K[tok][d] or V^T[d][tok]
        float sS[QH][BT];                             // 2.05 KB: QK^T scores (disjoint lifetime from sKV!)
    } u;
    __shared__ alignas(16) _Float16 sP[8][BT + 8];    // 1.15 KB: rows 0..7 = softmax P
    __shared__ float sMax[QH], sScale[QH], sL[QH];    // 96 B -> TOTAL = 14.69 KB (< 16 KB -> 4 WGs/CU!)

    // Load Q[8, 256] into sQ[0..7] (128 threads -> 2 passes of 4 rows x 32 cols)
    {
        const int qr0 = tid >> 5;          // 0..3
        const int qc  = (tid & 31) << 3;   // 0, 8, ..., 248
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int qr = qr0 + p * 4;
            const float4* qp = reinterpret_cast<const float4*>(qf + (kvh * QH + qr) * HD + qc);
            const float4 v0 = qp[0], v1 = qp[1];
            st_f16x8(&sQ[qr][qc], f16x8{
                (_Float16)(v0.x * Q_SCALE), (_Float16)(v0.y * Q_SCALE), (_Float16)(v0.z * Q_SCALE), (_Float16)(v0.w * Q_SCALE),
                (_Float16)(v1.x * Q_SCALE), (_Float16)(v1.y * Q_SCALE), (_Float16)(v1.z * Q_SCALE), (_Float16)(v1.w * Q_SCALE)});
        }
    }
    if (tid < QH) {
        sMax[tid] = -INFINITY;
        sL[tid] = 0.f;
    }
    __syncthreads();

    const int wn = wave * 16;         // 0, 16, 32, 48
    f32x8 o[4] = {};                  // 32 VGPRs for D = 0..63, 64..127, 128..191, 192..255

    // KV load mapping: 128 threads -> 64 rows x 2 threads/row (32 elems/thread = exact I8 KVG=32 scale group!)
    const int kv_r = tid >> 1;        // 0..63 (token within tile)
    const int kv_c = (tid & 1) << 5;  // 0 or 32
    const f16x2 off128 = {(_Float16)1152.f, (_Float16)1152.f};

    auto deq8_i8 = [&](uint32_t u0, uint32_t u1, f16x2 sc2) -> f16x8 {
        auto d4 = [&](uint32_t u, f16x2& p0, f16x2& p1) {
            const uint32_t ux = u ^ 0x80808080u;
            const uint32_t b0 = (ux & 0xffu) | ((ux & 0xff00u) << 8) | 0x64006400u;
            const uint32_t b1 = ((ux >> 16) & 0xffu) | ((ux >> 8) & 0x00ff0000u) | 0x64006400u;
            __builtin_memcpy(&p0, &b0, 4); __builtin_memcpy(&p1, &b1, 4);
            p0 = (p0 - off128) * sc2; p1 = (p1 - off128) * sc2;
        };
        f16x2 a, b, c, d;
        d4(u0, a, b); d4(u1, c, d);
        return f16x8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
    };

    for (int j0 = 0; j0 < total; j0 += BT) {
        const int j = j0 + kv_r;
        const bool tok_ok = j < total;
        const bool is_sel = j < n_sel_tok;
        const int tok = tok_ok ? (is_sel ? (sel_groups[j >> 2] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok))) : 0;

        size_t kv_row = (size_t)tok * NKV + kvh;
        const int8_t* kp8 = C.K8; const int8_t* vp8 = C.V8;
        const __half* ksp = C.Ks; const __half* vsp = C.Vs;
        const __half* kp16 = C.K; const __half* vp16 = C.V;
        if constexpr (!DirectStaged) {
            if (tok_ok) {
                if constexpr (I8) {
                    if (C.H_K8) {
                        const int g = tok >> 2;
                        const int slot = g & C.cache_mask;
                        if (is_sel && C.tag[slot] == g) kv_row = (size_t)(slot * GS + (tok & 3)) * NKV + kvh;
                        else { kp8 = C.H_K8; vp8 = C.H_V8; ksp = C.H_Ks; vsp = C.H_Vs; }
                    }
                } else {
                    if (C.H_K) {
                        const int g = tok >> 2;
                        const int slot = g & C.cache_mask;
                        if (is_sel && C.tag[slot] == g) kv_row = (size_t)(slot * GS + (tok & 3)) * NKV + kvh;
                        else { kp16 = C.H_K; vp16 = C.H_V; }
                    }
                }
            }
        }

        // 1. S[8, 64] = Q[8, 256] * K[64, 256]^T (4 chunks of d0=0,64,128,192; 4 waves = 4 N-tiles, zero K-split!)
        f32x8 s_acc = {};
        for (int d0 = 0; d0 < HD; d0 += 64) {
            if (tok_ok) {
                if constexpr (I8) {
                    const uint4* kp = reinterpret_cast<const uint4*>(kp8 + kv_row * HD + d0 + kv_c);
                    const uint4 w0 = kp[0], w1 = kp[1];
                    const _Float16 sch = *reinterpret_cast<const _Float16*>(&ksp[kv_row * KVNG + ((d0 + kv_c) >> 5)]);
                    const f16x2 sc2 = {sch, sch};
                    st_f16x8(&u.sKV[kv_r][kv_c +  0], deq8_i8(w0.x, w0.y, sc2));
                    st_f16x8(&u.sKV[kv_r][kv_c +  8], deq8_i8(w0.z, w0.w, sc2));
                    st_f16x8(&u.sKV[kv_r][kv_c + 16], deq8_i8(w1.x, w1.y, sc2));
                    st_f16x8(&u.sKV[kv_r][kv_c + 24], deq8_i8(w1.z, w1.w, sc2));
                } else {
                    const f16x8* kp = reinterpret_cast<const f16x8*>(kp16 + kv_row * HD + d0 + kv_c);
                    st_f16x8(&u.sKV[kv_r][kv_c +  0], kp[0]);
                    st_f16x8(&u.sKV[kv_r][kv_c +  8], kp[1]);
                    st_f16x8(&u.sKV[kv_r][kv_c + 16], kp[2]);
                    st_f16x8(&u.sKV[kv_r][kv_c + 24], kp[3]);
                }
            } else {
                const f16x8 z = {};
                st_f16x8(&u.sKV[kv_r][kv_c +  0], z);
                st_f16x8(&u.sKV[kv_r][kv_c +  8], z);
                st_f16x8(&u.sKV[kv_r][kv_c + 16], z);
                st_f16x8(&u.sKV[kv_r][kv_c + 24], z);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a = ld_f16x16(&sQ[lr_q][d0 + ks]);
                const f16x16 b = ld_f16x16(&u.sKV[wn + lr][ks]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s_acc);
            }
            __syncthreads();
        }

        // Write final sS directly (no K-split reduction!)
#pragma unroll
        for (int i = 0; i < 4; ++i) u.sS[2 * i + lh][wn + lc] = s_acc[i];
        __syncthreads();

        // 2. Online softmax: 4 waves handle 2 heads each (all 64 tokens via 2 vals/lane)
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int h = wave + hp * 4;
            const int c0 = lane, c1 = lane + 32;
            const bool v0 = (j0 + c0) < total;
            const bool v1 = (j0 + c1) < total;
            const float x0 = v0 ? u.sS[h][c0] : -INFINITY;
            const float x1 = v1 ? u.sS[h][c1] : -INFINITY;
            float mt = fmaxf(x0, x1);
            for (int o2 = 16; o2; o2 >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o2, 32));
            const float m_old = sMax[h];
            const float m_new = fmaxf(m_old, mt);
            const float sc = (m_old == -INFINITY) ? 0.f : exp2f(m_old - m_new);
            const float p0 = v0 ? exp2f(x0 - m_new) : 0.f;
            const float p1 = v1 ? exp2f(x1 - m_new) : 0.f;
            float lt = p0 + p1;
            for (int o2 = 16; o2; o2 >>= 1) lt += __shfl_xor(lt, o2, 32);
            sP[h][c0] = (_Float16)p0;
            sP[h][c1] = (_Float16)p1;
            if (lane == 0) {
                sScale[h] = sc;
                sL[h] = sL[h] * sc + lt;
                sMax[h] = m_new;
            }
        }
        __syncthreads();

        // Rescale running O accumulators by sScale[h]
        float rsc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) rsc[i] = sScale[2 * i + lh];
#pragma unroll
        for (int d_idx = 0; d_idx < 4; ++d_idx) {
#pragma unroll
            for (int i = 0; i < 4; ++i) o[d_idx][i] *= rsc[i];
        }

        // 3. O[8, 256] += P[8, 64] * V[64, 256] (4 chunks of d0=0,64,128,192; 4 waves = 4 N-tiles)
        for (int d_idx = 0; d_idx < 4; ++d_idx) {
            const int d0 = d_idx * 64;
            if (tok_ok) {
                if constexpr (I8) {
                    const uint4* vp = reinterpret_cast<const uint4*>(vp8 + kv_row * HD + d0 + kv_c);
                    const uint4 w0 = vp[0], w1 = vp[1];
                    const _Float16 sch = *reinterpret_cast<const _Float16*>(&vsp[kv_row * KVNG + ((d0 + kv_c) >> 5)]);
                    const f16x2 sc2 = {sch, sch};
                    const f16x8 r[4] = {deq8_i8(w0.x, w0.y, sc2), deq8_i8(w0.z, w0.w, sc2),
                                        deq8_i8(w1.x, w1.y, sc2), deq8_i8(w1.z, w1.w, sc2)};
#pragma unroll
                    for (int q = 0; q < 4; ++q)
#pragma unroll
                        for (int i = 0; i < 8; ++i) u.sKV[kv_c + q * 8 + i][kv_r] = r[q][i];
                } else {
                    const f16x8* vp = reinterpret_cast<const f16x8*>(vp16 + kv_row * HD + d0 + kv_c);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const f16x8 r = vp[q];
#pragma unroll
                        for (int i = 0; i < 8; ++i) u.sKV[kv_c + q * 8 + i][kv_r] = r[i];
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) u.sKV[kv_c + i][kv_r] = (_Float16)0.f;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a = ld_f16x16(&sP[lr_q][ks]);
                const f16x16 b = ld_f16x16(&u.sKV[wn + lr][ks]);
                o[d_idx] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o[d_idx]);
            }
            __syncthreads();
        }
    }

    // Write output directly from o[0..3] (zero final LDS reduction!)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = 2 * i + lh;
        const int gh = kvh * QH + h;
        const float inv_l = 1.f / sL[h];
#pragma unroll
        for (int d_idx = 0; d_idx < 4; ++d_idx) {
            const int cn = d_idx * 64 + wn + lc;
            const float g = gate[gh * HD + cn];
            out[gh * HD + cn] = (o[d_idx][i] * inv_l) / (1.f + __expf(-g));
        }
    }
}

}  // namespace scoria::pf
