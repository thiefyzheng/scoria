// Chunked WY / UT-transform GDN prefill for gfx1100 (chunk size C = 64, D = 128).
// Exact algebraic equivalence to per-token gdn::gdn_core + gdn::gdn_norm_gate:
//   1. gdn_conv_pf       : batched conv1d (kernel 4) + SiLU for all M tokens; updates conv_out.
//   2. gdn_l2_gate_pf    : L2-norm(q, k) + g, beta for all M tokens.
//   3. gdn_chunk_prep_pf : per-(vh, chunk), <28KB LDS (2 blocks/CU!) via sA/sK union; writes fp16 P, W, U_raw, K_sc.
//   4. gdn_chunk_state_pf: 64 blocks = 1 wave on 96 CUs, reads fp16 intermediates via 128-bit loads, updates S in-place.
//   5. gdn_norm_gate_pf  : batched RMSNorm(o) * nw * sigmoid(z) over all M tokens.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "gdn.h"
#include "gemm_pf.h"

namespace scoria::pf {

constexpr int GDN_C = 64;

// 1. Batched conv1d (kernel 4) + SiLU + update conv_out. Grid: (CONV / 256 = 32, M), Block: 256.
__global__ void __launch_bounds__(256) gdn_conv_pf(
    int M, const float* __restrict__ qkv_in, int ts,
    const float* __restrict__ conv_w, const float* __restrict__ conv_in, float* __restrict__ conv_out,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= gdn::CONV) return;

    auto raw = [&](int t) -> float {
        if (t < 0) return conv_in[c * 3 + (t + 3)];
        return qkv_in[(size_t)t * ts + c];
    };
    const float* w = conv_w + c * 4;
    const float x = w[0] * raw(m - 3) + w[1] * raw(m - 2) + w[2] * raw(m - 1) + w[3] * raw(m);
    const float y = x / (1.f + __expf(-x));

    if (c < gdn::KD) q_out[(size_t)m * gdn::KD + c] = y;
    else if (c < 2 * gdn::KD) k_out[(size_t)m * gdn::KD + (c - gdn::KD)] = y;
    else v_out[(size_t)m * gdn::VD + (c - 2 * gdn::KD)] = y;

    if (m == M - 1) {
        conv_out[c * 3 + 0] = raw(M - 3);
        conv_out[c * 3 + 1] = raw(M - 2);
        conv_out[c * 3 + 2] = raw(M - 1);
    }
}

// 2. L2-normalize q (with 1/sqrt(128)) and k in place, and compute g, beta from ab[M, abs].
// Grid: (NK * 2 + 1 = 33, M), Block: 128.
__global__ void __launch_bounds__(128) gdn_l2_gate_pf(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ ab, int abs_stride,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ g_out, float* __restrict__ beta_out) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int t = threadIdx.x;
    if (b < 2 * gdn::NK) {
        __shared__ float red[4];
        const bool is_q = b < gdn::NK;
        const int h = is_q ? b : (b - gdn::NK);
        float* ptr = (is_q ? q : k) + (size_t)m * gdn::KD + h * gdn::D;
        const float v = ptr[t];
        float s = v * v;
        for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o, 32);
        if ((t & 31) == 0) red[t >> 5] = s;
        __syncthreads();
        float nrm = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
        if (is_q) nrm *= rsqrtf((float)gdn::D);
        ptr[t] = v * nrm;
    } else if (t < gdn::NV) {
        const float* am = ab + (size_t)m * abs_stride;
        const float a = am[t] + dt_bias[t];
        const float sp = a > 20.f ? a : log1pf(__expf(a));
        g_out[(size_t)m * gdn::NV + t] = -__expf(A_log[t]) * sp;
        beta_out[(size_t)m * gdn::NV + t] = 1.f / (1.f + __expf(-am[gdn::NV + t]));
    }
}

// 3. Per-(vh, chunk) WY/UT preparation with <28 KB LDS (2 blocks/CU!) and fp16 outputs (halves VRAM traffic).
// Grid: (NV=32, n_chunks), Block: 128 (4 waves).
__global__ void __launch_bounds__(128) gdn_chunk_prep_pf(
    int M,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ g_in, const float* __restrict__ beta_in,
    __half* __restrict__ P_out,     // [n_chunks, NV, 64, 64] fp16
    __half* __restrict__ W_out,     // [n_chunks, NV, 64, 128] fp16
    __half* __restrict__ U_raw_out, // [n_chunks, NV, 64, 128] fp16
    __half* __restrict__ K_sc_out,  // [n_chunks, NV, 64, 128] fp16
    float* __restrict__ G_out) {    // [n_chunks, NV, 64] f32
    const int vh = blockIdx.x;
    const int ck = blockIdx.y;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int m0 = ck * GDN_C;
    const int len = min(GDN_C, M - m0);
    const size_t h_idx = (size_t)ck * gdn::NV + vh;

    __shared__ float sG[GDN_C];
    __shared__ float sBeta[GDN_C];
    // Union sA (f32 [64][65], 16.6 KB), sK (f16 [64][136], 17.4 KB), sKT (f16 [128][72], 18.4 KB) -> total LDS = 28.1 KB (< 32 KB -> 2 blocks/CU!)
    __shared__ alignas(16) union {
        float sA[GDN_C][GDN_C + 1];
        _Float16 sK[GDN_C][gdn::D + 8];
        _Float16 sKT[gdn::D][GDN_C + 8];
    } u;
    __shared__ alignas(16) _Float16 sL[GDN_C][GDN_C + 8];   // 9.2 KB: holds L (during solve) then A_f16 (during W, U_raw) then Q_tile (during P)

    if (tid < GDN_C) {
        sG[tid] = (tid < len) ? g_in[(size_t)(m0 + tid) * gdn::NV + vh] : 0.f;
        sBeta[tid] = (tid < len) ? beta_in[(size_t)(m0 + tid) * gdn::NV + vh] : 0.f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.f;
        for (int i = 0; i < GDN_C; ++i) { acc += sG[i]; sG[i] = acc; }
    }
    __syncthreads();
    if (tid < GDN_C) G_out[h_idx * GDN_C + tid] = sG[tid];

    // Load K[len, 128] into u.sK (pretransposed K_sc_T[128, 64] is written below once u.sKT is free)
    const float G_last = sG[len - 1];
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float kv = (r < len) ? K[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d] : 0.f;
        u.sK[r][d] = (_Float16)kv;
    }
    __syncthreads();

    // Compute KK^T -> sL (f16)
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = (wave >> 1) * 32, wn = (wave & 1) * 32;
    const int lr = lane & 15, lc = lane & 15, lh = lane >> 4;
    {
        f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
        for (int ks = 0; ks < gdn::D; ks += 16) {
            const f16x16 a0 = ld_f16x16(&u.sK[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&u.sK[wm + 16 + lr][ks]);
            const f16x16 b0 = ld_f16x16(&u.sK[wn + lr][ks]);
            const f16x16 b1 = ld_f16x16(&u.sK[wn + 16 + lr][ks]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
        auto store_L = [&](int r, int c, float val) {
            sL[r][c] = (c < r && r < len) ? (_Float16)(sBeta[r] * __expf(sG[r] - sG[c]) * val) : (_Float16)0.f;
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c0 = wn + lc, c1 = c0 + 16;
            store_L(r0, c0, c00[i]); store_L(r0, c1, c01[i]);
            store_L(r1, c0, c10[i]); store_L(r1, c1, c11[i]);
        }
    }
    __syncthreads();

    // Block-2x2 forward substitution: u.sA = (I + sL)^{-1} in f32!
    // Wave 0 solves top-left 32x32 A00 and Wave 1 solves bottom-right 32x32 A11 in lockstep (0 barriers inside!).
    for (int idx = tid; idx < GDN_C * GDN_C; idx += 128) u.sA[idx >> 6][idx & 63] = 0.f;
    __syncthreads();
    if (wave < 2) {
        const int off = wave * 32;
        const int j = lane;
        volatile float* vA = &u.sA[0][0];
        constexpr int S = GDN_C + 1;
        for (int t = 0; t < 32; ++t) {
            const int row = off + t;
            if (row >= len) break;
            if (j < t) {
                float sum = (float)sL[row][off + j];
                for (int r = j + 1; r < t; ++r) sum += (float)sL[row][off + r] * vA[(off + r) * S + (off + j)];
                vA[row * S + (off + j)] = -sum;
            } else if (j == t) {
                vA[row * S + (off + t)] = 1.f;
            }
        }
    }
    __syncthreads();

    // Off-diagonal 32x32 block: A10 = -A11 * L10 * A00 (2 steps across all 4 waves = 128 threads, 1 barrier).
    // Step A: T[32][32] = L10[32][32] * A00[32][32] -> stored temporarily in u.sA[0..31][32..63] (upper-right unused!)
    if (len > 32) {
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5, c = idx & 31;
            float sum = 0.f;
            if (32 + r < len) {
                for (int k = c; k < 32; ++k) sum += (float)sL[32 + r][k] * u.sA[k][c];
            }
            u.sA[r][32 + c] = sum;
        }
        __syncthreads();
        // Step B: A10[r][c] = -sum_{k=0..r} A11[r][k] * T[k][c] -> u.sA[32+r][c]
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5, c = idx & 31;
            float sum = 0.f;
            if (32 + r < len) {
                for (int k = 0; k <= r; ++k) sum += u.sA[32 + r][32 + k] * u.sA[k][32 + c];
            }
            u.sA[32 + r][c] = -sum;
        }
        __syncthreads();
        // Zero out temporary upper-right u.sA[0..31][32..63]
        for (int idx = tid; idx < 32 * 32; idx += 128) u.sA[idx >> 5][32 + (idx & 31)] = 0.f;
        __syncthreads();
    }

    // Copy u.sA -> sL (as fp16 A) so u.sKT is free!
    for (int idx = tid; idx < GDN_C * GDN_C; idx += 128) {
        const int r = idx >> 6, c = idx & 63;
        sL[r][c] = (_Float16)u.sA[r][c];
    }
    __syncthreads();

    // Load diag(beta * exp(G)) * K TRANSPOSED into u.sKT[128][64+8] -> compute fp16 W_out = A * K_b via 128-bit LDS loads!
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float kv = (r < len) ? K[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d] * (sBeta[r] * __expf(sG[r])) : 0.f;
        u.sKT[d][r] = (_Float16)kv;
    }
    __syncthreads();

    __half* Wp = W_out + h_idx * GDN_C * gdn::D;
    for (int d0 = 0; d0 < gdn::D; d0 += 64) {
        f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
        for (int ks = 0; ks < GDN_C; ks += 16) {
            const f16x16 a0 = ld_f16x16(&sL[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&sL[wm + 16 + lr][ks]);
            const f16x16 b0 = ld_f16x16(&u.sKT[d0 + wn + lr][ks]);
            const f16x16 b1 = ld_f16x16(&u.sKT[d0 + wn + 16 + lr][ks]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c0 = d0 + wn + lc, c1 = c0 + 16;
            Wp[r0 * gdn::D + c0] = __float2half(c00[i]); Wp[r0 * gdn::D + c1] = __float2half(c01[i]);
            Wp[r1 * gdn::D + c0] = __float2half(c10[i]); Wp[r1 * gdn::D + c1] = __float2half(c11[i]);
        }
    }
    __syncthreads();

    // Load diag(beta) * V TRANSPOSED into u.sKT[128][64+8] -> compute fp16 U_raw_out = A * V_b via 128-bit LDS loads!
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float vv = (r < len) ? V[(size_t)(m0 + r) * gdn::VD + vh * gdn::D + d] * sBeta[r] : 0.f;
        u.sKT[d][r] = (_Float16)vv;
    }
    __syncthreads();

    __half* Up = U_raw_out + h_idx * GDN_C * gdn::D;
    for (int d0 = 0; d0 < gdn::D; d0 += 64) {
        f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
        for (int ks = 0; ks < GDN_C; ks += 16) {
            const f16x16 a0 = ld_f16x16(&sL[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&sL[wm + 16 + lr][ks]);
            const f16x16 b0 = ld_f16x16(&u.sKT[d0 + wn + lr][ks]);
            const f16x16 b1 = ld_f16x16(&u.sKT[d0 + wn + 16 + lr][ks]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c0 = d0 + wn + lc, c1 = c0 + 16;
            Up[r0 * gdn::D + c0] = __float2half(c00[i]); Up[r0 * gdn::D + c1] = __float2half(c01[i]);
            Up[r1 * gdn::D + c0] = __float2half(c10[i]); Up[r1 * gdn::D + c1] = __float2half(c11[i]);
        }
    }
    __syncthreads();

    // Pretranspose K_sc[64, 128] -> K_sc_T[128, 64] once via u.sKT with coalesced 128-bit global stores
    __half* KscT = K_sc_out + h_idx * gdn::D * GDN_C;
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float kv = (r < len) ? K[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d] : 0.f;
        u.sKT[d][r] = (_Float16)((r < len) ? (kv * __expf(G_last - sG[r])) : 0.f);
    }
    __syncthreads();
    for (int i = tid; i < gdn::D * (GDN_C / 8); i += 128) {
        const int d = i >> 3, r = (i & 7) << 3;
        st_f16x8(reinterpret_cast<_Float16*>(KscT + d * GDN_C + r), *reinterpret_cast<const f16x8*>(&u.sKT[d][r]));
    }
    __syncthreads();

    // Compute fp16 P = causal(exp(G_t - G_j) * (q_t . k_j)) [64, 64]
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        u.sK[r][d] = (r < len) ? (_Float16)K[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d] : (_Float16)0.f;
    }
    f32x8 p00 = {}, p01 = {}, p10 = {}, p11 = {};
    for (int d0 = 0; d0 < gdn::D; d0 += 64) {
        for (int idx = tid; idx < GDN_C * 64; idx += 128) {
            const int r = idx >> 6, d = idx & 63;
            sL[r][d] = (r < len) ? (_Float16)Q[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d0 + d] : (_Float16)0.f;
        }
        __syncthreads();
        for (int ks = 0; ks < 64; ks += 16) {
            const f16x16 a0 = ld_f16x16(&sL[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&sL[wm + 16 + lr][ks]);
            const f16x16 b0 = ld_f16x16(&u.sK[wn + lr][d0 + ks]);
            const f16x16 b1 = ld_f16x16(&u.sK[wn + 16 + lr][d0 + ks]);
            p00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, p00);
            p01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, p01);
            p10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, p10);
            p11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, p11);
        }
        __syncthreads();
    }
    __half* Pp = P_out + h_idx * GDN_C * GDN_C;
    auto store_P = [&](int r, int c, float val) {
        Pp[r * GDN_C + c] = __float2half((c <= r && r < len) ? (__expf(sG[r] - sG[c]) * val) : 0.f);
    };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
        const int c0 = wn + lc, c1 = c0 + 16;
        store_P(r0, c0, p00[i]); store_P(r0, c1, p01[i]);
        store_P(r1, c0, p10[i]); store_P(r1, c1, p11[i]);
    }
}

// 4. State recurrence over chunks c = 0..n_chunks-1 (128 blocks x 4 waves, 23.3 KB LDS -> 2 WGs/CU -> all 128 blocks resident on 96 CUs!).
// Grid: (NV=32, 4), Block: 128 (4 waves).
__global__ void __launch_bounds__(128) gdn_chunk_state_pf(
    int M, int n_chunks,
    const float* __restrict__ Q,
    const __half* __restrict__ P_in,
    const __half* __restrict__ W_in,
    const __half* __restrict__ U_raw_in,
    const __half* __restrict__ K_sc_in,
    const float* __restrict__ G_in,
    float* __restrict__ rec,
    float* __restrict__ O_out)
{
    const int vh = blockIdx.x;
    const int qv = blockIdx.y;        // 0..3 (32 rows of S per block)
    const int kh = vh >> 1;
    const int dv0 = qv * 32;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int lr = lane & 15, lc = lane & 15, lh = lane >> 4;

    const int wm = (wave >> 1) * 32;  // 0 or 32 (2 M-subtiles of 16 -> covers 64)
    const int wn = (wave & 1) * 16;   // 0 or 16 (covers 32)
    const int sm0 = (wave >> 1) * 16; // 0 or 16 (covers 32 rows of S)
    const int sn0 = (wave & 1) * 64;  // 0 or 64 (4 tiles of 16 -> covers 128 cols of S)

    f32x8 s_reg[4];
    float* rec_vh = rec + (size_t)(vh * gdn::D + dv0) * gdn::D;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int col = sn0 + t * 16 + lc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = sm0 + 2 * i + lh;
            s_reg[t][i] = rec_vh[row * gdn::D + col];
        }
    }

    // Alias sKT (18.4 KB, Step 3 only) with {sS (8.7 KB) + sA (9.2 KB)} (17.9 KB, Steps 1-2 only) -> total 23.3 KB LDS (2 WGs/CU!)
    __shared__ alignas(16) union {
        struct {
            alignas(16) _Float16 sS[32][gdn::D + 8];
            alignas(16) _Float16 sA[GDN_C][64 + 8];
        } p12;
        alignas(16) _Float16 sKT[gdn::D][GDN_C + 8];
    } us;
    __shared__ alignas(16) _Float16 sU[32][GDN_C + 8];
    __shared__ float sG[GDN_C];

    // 128-bit load mapping for [64, 64] fp16: 128 threads -> 8 threads/row (8 halfs/thread) x 4 passes = 64 rows
    const int lr0 = tid >> 3;          // 0..15
    const int lc0 = (tid & 7) << 3;    // 0, 8, ..., 56

    for (int ck = 0; ck < n_chunks; ++ck) {
        const int m0 = ck * GDN_C;
        const int len = min(GDN_C, M - m0);
        const size_t h_idx = (size_t)ck * gdn::NV + vh;
        if (tid < GDN_C) sG[tid] = G_in[h_idx * GDN_C + tid];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int col = sn0 + t * 16 + lc;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = sm0 + 2 * i + lh;
                us.p12.sS[row][col] = (_Float16)s_reg[t][i];
            }
        }
        __syncthreads();

        // 1) U_tile[64, 32] = U_raw[64, 32] - W[64, 128] * S_tile[32, 128]^T
        const __half* Wp = W_in + h_idx * GDN_C * gdn::D;
        f32x8 ws0 = {}, ws1 = {};
        for (int d0 = 0; d0 < gdn::D; d0 += 64) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = lr0 + p * 16;
                st_f16x8(&us.p12.sA[r][lc0], *reinterpret_cast<const f16x8*>(Wp + r * gdn::D + d0 + lc0));
            }
            __syncthreads();
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a0 = ld_f16x16(&us.p12.sA[wm + lr][ks]);
                const f16x16 a1 = ld_f16x16(&us.p12.sA[wm + 16 + lr][ks]);
                const f16x16 b  = ld_f16x16(&us.p12.sS[wn + lr][d0 + ks]);
                ws0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, ws0);
                ws1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, ws1);
            }
            __syncthreads();
        }
        const __half* Up = U_raw_in + h_idx * GDN_C * gdn::D;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c = wn + lc;
            sU[c][r0] = (r0 < len) ? (_Float16)(__half2float(Up[r0 * gdn::D + dv0 + c]) - ws0[i]) : (_Float16)0.f;
            sU[c][r1] = (r1 < len) ? (_Float16)(__half2float(Up[r1 * gdn::D + dv0 + c]) - ws1[i]) : (_Float16)0.f;
        }
        __syncthreads();

        // 2) O_tile[64, 32] = diag(exp(G)) * Q[64, 128] * S_tile^T + P[64, 64] * U_tile
        f32x8 qs0 = {}, qs1 = {};
        for (int d0 = 0; d0 < gdn::D; d0 += 64) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = lr0 + p * 16;
                if (r < len) {
                    const float4* qp = reinterpret_cast<const float4*>(Q + (size_t)(m0 + r) * gdn::KD + kh * gdn::D + d0 + lc0);
                    const float4 v0 = qp[0], v1 = qp[1];
                    const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
                    const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
                    const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
                    const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
                    uint4 pk;
                    __builtin_memcpy(&pk.x, &h0, 4); __builtin_memcpy(&pk.y, &h1, 4);
                    __builtin_memcpy(&pk.z, &h2, 4); __builtin_memcpy(&pk.w, &h3, 4);
                    *reinterpret_cast<uint4*>(&us.p12.sA[r][lc0]) = pk;
                } else {
                    st_f16x8(&us.p12.sA[r][lc0], f16x8{});
                }
            }
            __syncthreads();
            for (int ks = 0; ks < 64; ks += 16) {
                const f16x16 a0 = ld_f16x16(&us.p12.sA[wm + lr][ks]);
                const f16x16 a1 = ld_f16x16(&us.p12.sA[wm + 16 + lr][ks]);
                const f16x16 b  = ld_f16x16(&us.p12.sS[wn + lr][d0 + ks]);
                qs0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, qs0);
                qs1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, qs1);
            }
            __syncthreads();
        }
        const __half* Pp = P_in + h_idx * GDN_C * GDN_C;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = lr0 + p * 16;
            st_f16x8(&us.p12.sA[r][lc0], *reinterpret_cast<const f16x8*>(Pp + r * GDN_C + lc0));
        }
        __syncthreads();
        f32x8 pu0 = {}, pu1 = {};
        for (int ks = 0; ks < GDN_C; ks += 16) {
            const f16x16 a0 = ld_f16x16(&us.p12.sA[wm + lr][ks]);
            const f16x16 a1 = ld_f16x16(&us.p12.sA[wm + 16 + lr][ks]);
            const f16x16 b  = ld_f16x16(&sU[wn + lr][ks]);
            pu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, pu0);
            pu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, pu1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c = wn + lc;
            if (r0 < len) O_out[(size_t)(m0 + r0) * gdn::VD + vh * gdn::D + dv0 + c] = __expf(sG[r0]) * qs0[i] + pu0[i];
            if (r1 < len) O_out[(size_t)(m0 + r1) * gdn::VD + vh * gdn::D + dv0 + c] = __expf(sG[r1]) * qs1[i] + pu1[i];
        }
        __syncthreads();

        // 3) S_tile = exp(G_{len-1}) * S_tile + U_tile^T * K_sc
        const float decay = __expf(sG[len - 1]);
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) s_reg[t][i] *= decay;

        const __half* KscT = K_sc_in + h_idx * gdn::D * GDN_C;
        for (int i = tid; i < gdn::D * (GDN_C / 8); i += 128) {
            const int d = i >> 3, r = (i & 7) << 3;
            st_f16x8(&us.sKT[d][r], *reinterpret_cast<const f16x8*>(KscT + d * GDN_C + r));
        }
        __syncthreads();

        for (int ks = 0; ks < GDN_C; ks += 16) {
            const f16x16 a = ld_f16x16(&sU[sm0 + lr][ks]);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const f16x16 b = ld_f16x16(&us.sKT[sn0 + t * 16 + lr][ks]);
                s_reg[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s_reg[t]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int col = sn0 + t * 16 + lc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = sm0 + 2 * i + lh;
            rec_vh[row * gdn::D + col] = s_reg[t][i];
        }
    }
}

// 5. Batched gdn_norm_gate: Grid: (NV=32, M), Block: 128.
__global__ void __launch_bounds__(128) gdn_norm_gate_pf(
    const float* __restrict__ o, const float* __restrict__ z, int zs,
    const float* __restrict__ nw, float* __restrict__ y, int ys) {
    __shared__ float red[4];
    const int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    const float v = o[(size_t)m * gdn::VD + h * gdn::D + t];
    float s = v * v;
    for (int o2 = 16; o2; o2 >>= 1) s += __shfl_xor(s, o2, 32);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / gdn::D + 1e-6f);
    const float zz = z[(size_t)m * zs + h * gdn::D + t];
    y[(size_t)m * ys + h * gdn::D + t] = v * r * nw[t] / (1.f + __expf(-zz));
}

}  // namespace scoria::pf
