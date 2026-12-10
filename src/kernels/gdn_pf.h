// Chunked WY / UT-transform GDN prefill for gfx1100 (chunk size C = 64, D = 128).
// Exact algebraic equivalence to per-token gdn::gdn_core + gdn::gdn_norm_gate:
//   1. gdn_conv_norm_pf : batched conv1d (kernel 4) + SiLU + L2-norm(q, k) + g, beta for all M tokens; updates conv_out.
//   2. gdn_chunk_prep_pf: for each (vh, chunk), computes L = strictly-lower(beta_t * exp(G_t - G_j) * (k_t . k_j)),
//                         A = (I + L)^{-1}, P = causal(exp(G_t - G_j) * (q_t . k_j)), W = A * diag(beta*exp(G)) * K,
//                         U_raw = A * diag(beta) * V, K_sc = diag(exp(G_{C-1} - G)) * K.
//   3. gdn_chunk_state_pf: sequential over chunks c = 0..n_chunks-1 (parallel across 32 heads x 4 quarters = 128 blocks,
//                         or 32 heads x 2 = 64 blocks using WMMA):
//                         U = U_raw - W * S^T
//                         O = diag(exp(G)) * Q * S^T + P * U
//                         S = exp(G_{C-1}) * S + U^T * K_sc
//   4. gdn_norm_gate_pf : batched RMSNorm(o) * nw * sigmoid(z) over all M tokens.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "gdn.h"
#include "gemm_pf.h"

namespace scoria::pf {

constexpr int GDN_C = 64;   // chunk size

// 1. Batched conv1d (kernel 4) + SiLU + update conv_out (final 3 raw inputs).
// qkv_in: [M, ts] where channels 0..CONV-1 are raw qkv.
// q_out: [M, NK, D], k_out: [M, NK, D], v_out: [M, NV, D].
// Grid: (CONV / 256 = 32, M), Block: 256.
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

// 1b. L2-normalize q (with 1/sqrt(128)) and k in place, and compute g, beta from ab[M, abs].
// Grid: (NK * 2 + 1 = 33, M), Block: 128.
// Blocks 0..15: q heads; 16..31: k heads; block 32: g[M, NV] and beta[M, NV].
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

// 2. Per-(vh, chunk) WY/UT preparation:
//    Computes G[C] (cumsum of g), L[C, C], A = (I + L)^{-1}, P[C, C],
//    W_out[chunk, vh, C, D] = A * diag(beta * exp(G)) * K,
//    U_raw_out[chunk, vh, C, D] = A * diag(beta) * V,
//    K_sc_out[chunk, vh, C, D] = diag(exp(G_{len-1} - G)) * K,
//    G_out[chunk, vh, C] = G.
// Grid: (NV=32, n_chunks), Block: 128 (4 waves).
__global__ void __launch_bounds__(128) gdn_chunk_prep_pf(
    int M,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ g_in, const float* __restrict__ beta_in,
    float* __restrict__ P_out,     // [n_chunks, NV, 64, 64]
    float* __restrict__ W_out,     // [n_chunks, NV, 64, 128]
    float* __restrict__ U_raw_out, // [n_chunks, NV, 64, 128]
    float* __restrict__ K_sc_out,  // [n_chunks, NV, 64, 128]
    float* __restrict__ G_out) {   // [n_chunks, NV, 64]
    const int vh = blockIdx.x;
    const int ck = blockIdx.y;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int m0 = ck * GDN_C;
    const int len = min(GDN_C, M - m0);
    const size_t h_idx = (size_t)ck * gdn::NV + vh;

    __shared__ float sG[GDN_C];
    __shared__ float sBeta[GDN_C];
    __shared__ float sL[GDN_C][GDN_C + 1];  // 16.25 KB
    __shared__ float sA[GDN_C][GDN_C + 1];  // 16.25 KB
    __shared__ _Float16 sK[GDN_C][gdn::D + 8]; // 17.4 KB  -> total ~50 KB LDS

    // Load g, beta and compute cumsum G in thread 0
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

    // Load K[len, 128] into sK (fp16) and also write K_sc_out = exp(G[len-1] - G[t]) * K[t]
    const float G_last = sG[len - 1];
    float* Ksc = K_sc_out + h_idx * GDN_C * gdn::D;
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float kv = (r < len) ? K[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d] : 0.f;
        sK[r][d] = (_Float16)kv;
        Ksc[idx] = (r < len) ? (kv * __expf(G_last - sG[r])) : 0.f;
    }
    __syncthreads();

    // Compute KK^T = K * K^T [64, 64] using WMMA (4 waves = 2x2 grid of 32x32? Each wave does 2x2 = 4 tiles of 16x16!)
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = (wave >> 1) * 32, wn = (wave & 1) * 32;
    const int lr = lane & 15, lc = lane & 15, lh = lane >> 4;
    {
        f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
        for (int ks = 0; ks < gdn::D; ks += 16) {
            f16x16 a0, a1, b0, b1;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a0[i] = sK[wm + lr][ks + i];
                a1[i] = sK[wm + 16 + lr][ks + i];
                b0[i] = sK[wn + lr][ks + i];
                b1[i] = sK[wn + 16 + lr][ks + i];
            }
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
        auto store_L = [&](int r, int c, float val) {
            if (c < r && r < len) sL[r][c] = sBeta[r] * __expf(sG[r] - sG[c]) * val;
            else sL[r][c] = 0.f;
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

    // Forward substitution: A = (I + L)^{-1}, in f32! Threads 0..63 own columns j = 0..63.
    for (int idx = tid; idx < GDN_C * GDN_C; idx += 128) sA[idx >> 6][idx & 63] = 0.f;
    __syncthreads();
    for (int t = 0; t < len; ++t) {
        if (tid < t) {
            const int j = tid;
            float sum = sL[t][j];
            for (int r = j + 1; r < t; ++r) sum += sL[t][r] * sA[r][j];
            sA[t][j] = -sum;
        } else if (tid == t) {
            sA[t][t] = 1.f;
        }
        __syncthreads();
    }

    // Compute W_out = A * (diag(beta * exp(G)) * K) [64, 128]
    // First scale sK in-place by beta * exp(G), and convert sA into sL (reusing sL as fp16? No, just read sA -> f16!)
    // Actually we have 4 waves: each wave computes a [32, 64] or loop over 2 N-halves of 64 (0..63, 64..127)!
    // Wait: sK is [64, 128] row-major, we need B_col = sK[:, n] for WMMA -> load transposed into registers or just
    // do direct f32 / WMMA! For W = A * K_b, A is [64, 64] and K_b is [64, 128].
    // Let's scale sK[r][d] *= sBeta[r] * exp(sG[r]) first, then do 2 passes of 64 cols (d0 = 0, 64) using WMMA!
    // To use WMMA on A[64,64] * B[64,64], B needs to be [64 cols][64 k], so let's transpose 64x64 into sL (as _Float16)!
    // Wait: sL is float[64][65] = 16.6 KB, we can alias it as _Float16[64][72] (9.2 KB)!
    auto* sAf = reinterpret_cast<_Float16(*)[72]>(&sL[0][0]);
    for (int idx = tid; idx < GDN_C * GDN_C; idx += 128) {
        const int r = idx >> 6, c = idx & 63;
        sAf[r][c] = (_Float16)sA[r][c];
    }
    __syncthreads();

    // Scale sK by beta * exp(G) for W_out, and compute W_out [64, 128]
    // Note: we can keep sK as [64][128] and read B[n][k] = sK[k][n] directly in WMMA loop! (16 reads per lane from LDS)
    // Wait: sK[k][wn + lr] has stride 136 halfs -> 16-way bank conflict? No, 136 halfs = 272 bytes = 68 dwords -> gcd(68, 32) = 4, tiny!
    // Even cleaner: just do it directly with sK!
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float kv = (r < len) ? (float)sK[r][d] * (sBeta[r] * __expf(sG[r])) : 0.f;
        sK[r][d] = (_Float16)kv;
    }
    __syncthreads();

    float* Wp = W_out + h_idx * GDN_C * gdn::D;
    for (int d0 = 0; d0 < gdn::D; d0 += 64) {
        f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
        for (int ks = 0; ks < GDN_C; ks += 16) {
            f16x16 a0, a1, b0, b1;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a0[i] = sAf[wm + lr][ks + i];
                a1[i] = sAf[wm + 16 + lr][ks + i];
                b0[i] = sK[ks + i][d0 + wn + lr];
                b1[i] = sK[ks + i][d0 + wn + 16 + lr];
            }
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c0 = d0 + wn + lc, c1 = c0 + 16;
            Wp[r0 * gdn::D + c0] = c00[i]; Wp[r0 * gdn::D + c1] = c01[i];
            Wp[r1 * gdn::D + c0] = c10[i]; Wp[r1 * gdn::D + c1] = c11[i];
        }
    }
    __syncthreads();

    // Load diag(beta) * V into sK -> compute U_raw_out = A * diag(beta) * V [64, 128]
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        const float vv = (r < len) ? V[(size_t)(m0 + r) * gdn::VD + vh * gdn::D + d] * sBeta[r] : 0.f;
        sK[r][d] = (_Float16)vv;
    }
    __syncthreads();

    float* Up = U_raw_out + h_idx * GDN_C * gdn::D;
    for (int d0 = 0; d0 < gdn::D; d0 += 64) {
        f32x8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
        for (int ks = 0; ks < GDN_C; ks += 16) {
            f16x16 a0, a1, b0, b1;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a0[i] = sAf[wm + lr][ks + i];
                a1[i] = sAf[wm + 16 + lr][ks + i];
                b0[i] = sK[ks + i][d0 + wn + lr];
                b1[i] = sK[ks + i][d0 + wn + 16 + lr];
            }
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c0 = d0 + wn + lc, c1 = c0 + 16;
            Up[r0 * gdn::D + c0] = c00[i]; Up[r0 * gdn::D + c1] = c01[i];
            Up[r1 * gdn::D + c0] = c10[i]; Up[r1 * gdn::D + c1] = c11[i];
        }
    }
    __syncthreads();

    // Compute P = causal(exp(G_t - G_j) * (q_t . k_j)) [64, 64]
    // Reload raw K into sK, load Q into sA (reusing sA as _Float16[64][136] -> wait sA is 16.6 KB, 64*136*2 = 17.4 KB > 16.6 KB!
    // Use sL+sA combined! sL + sA is 33.2 KB, more than enough for sQ[64][136] = 17.4 KB!
    // Or loop over K in 2 halves of 64: load Q[64][64] into sAf[64][72] (9.2 KB)!)
    for (int idx = tid; idx < GDN_C * gdn::D; idx += 128) {
        const int r = idx >> 7, d = idx & 127;
        sK[r][d] = (r < len) ? (_Float16)K[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d] : (_Float16)0.f;
    }
    f32x8 p00 = {}, p01 = {}, p10 = {}, p11 = {};
    for (int d0 = 0; d0 < gdn::D; d0 += 64) {
        for (int idx = tid; idx < GDN_C * 64; idx += 128) {
            const int r = idx >> 6, d = idx & 63;
            sAf[r][d] = (r < len) ? (_Float16)Q[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d0 + d] : (_Float16)0.f;
        }
        __syncthreads();
        for (int ks = 0; ks < 64; ks += 16) {
            f16x16 a0, a1, b0, b1;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a0[i] = sAf[wm + lr][ks + i];
                a1[i] = sAf[wm + 16 + lr][ks + i];
                b0[i] = sK[wn + lr][d0 + ks + i];
                b1[i] = sK[wn + 16 + lr][d0 + ks + i];
            }
            p00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, p00);
            p01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, p01);
            p10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, p10);
            p11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, p11);
        }
        __syncthreads();
    }
    float* Pp = P_out + h_idx * GDN_C * GDN_C;
    auto store_P = [&](int r, int c, float val) {
        Pp[r * GDN_C + c] = (c <= r && r < len) ? (__expf(sG[r] - sG[c]) * val) : 0.f;
    };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
        const int c0 = wn + lc, c1 = c0 + 16;
        store_P(r0, c0, p00[i]); store_P(r0, c1, p01[i]);
        store_P(r1, c0, p10[i]); store_P(r1, c1, p11[i]);
    }
}

// 3. State recurrence over chunks c = 0..n_chunks-1, parallel across (vh=0..31, v_half=0..1) -> 64 blocks!
//    Each block owns 64 dv-rows of S[vh, dv_off..dv_off+63, 0..127] (64 x 128 floats = 32 KB -> fits in registers/LDS!)
//    Wait: 64 x 128 = 8192 floats, 128 threads -> 64 floats per thread in registers!
//    Even better: 4 quarters per head (grid 128 = 32 heads x 4 quarters of 32 dv-rows)!
//    Each block owns 32 dv-rows of S[vh, dv0..dv0+31, 0..127] = 4096 floats -> 32 floats/thread in registers,
//    AND 128 blocks saturate all 96 CUs!
//    Inside each chunk:
//      - S_tile (32 x 128) is converted to fp16 in LDS sS[32][136] (8.7 KB)
//      - W[64, 128] * S_tile^T [32, 128]^T -> U_tile[64, 32] = U_raw_tile - W * S_tile^T (WMMA!)
//      - Q[64, 128] * S_tile^T [32, 128]^T -> O_tile[64, 32] = diag(exp(G)) * Q * S_tile^T + P * U_tile (WMMA!)
//      - S_tile = exp(G_{len-1}) * S_tile + U_tile^T * K_sc (WMMA!)
//    Grid: (NV=32, 4), Block: 128 (4 waves).
__global__ void __launch_bounds__(128) gdn_chunk_state_pf(
    int M, int n_chunks,
    const float* __restrict__ Q,
    const float* __restrict__ P_in,
    const float* __restrict__ W_in,
    const float* __restrict__ U_raw_in,
    const float* __restrict__ K_sc_in,
    const float* __restrict__ G_in,
    float* __restrict__ rec,   // [NV, 128 dv, 128 dk] (in-place update!)
    float* __restrict__ O_out) // [M, VD]
{
    const int vh = blockIdx.x;
    const int qtr = blockIdx.y;
    const int kh = vh >> 1;
    const int dv0 = qtr * 32;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int lr = lane & 15, lc = lane & 15, lh = lane >> 4;
    // 4 waves cover [64 (M) x 32 (dv)] as 2 (M: 32 each) x 2 (dv: 16 each):
    const int wm = (wave >> 1) * 32;   // 0 or 32
    const int wn = (wave & 1) * 16;    // 0 or 16

    // Load S_tile [32 dv, 128 dk] into registers (32 floats per thread: 16 rows? No: tid maps to 32 elements)
    // Map: 4 waves cover [32 dv x 128 dk] for WMMA update S += U^T * K_sc:
    //   wave_m = (wave >> 1) * 16 (dv 0..15 or 16..31), wave_n = (wave & 1) * 64 (dk 0..63 or 64..127 -> 4 tiles of 16)
    const int sm0 = (wave >> 1) * 16;
    const int sn0 = (wave & 1) * 64;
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

    __shared__ _Float16 sS[32][gdn::D + 8];   // 8.7 KB: S_tile in fp16
    __shared__ _Float16 sA[GDN_C][64 + 8];    // 9.2 KB: tile of W, Q, P, or K_sc
    __shared__ _Float16 sU[GDN_C][32 + 8];    // 5.1 KB: U_tile [64, 32] in fp16
    __shared__ float sG[GDN_C];               // 0.25 KB

    for (int ck = 0; ck < n_chunks; ++ck) {
        const int m0 = ck * GDN_C;
        const int len = min(GDN_C, M - m0);
        const size_t h_idx = (size_t)ck * gdn::NV + vh;
        if (tid < GDN_C) sG[tid] = G_in[h_idx * GDN_C + tid];
        // Write s_reg -> sS (fp16)
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int col = sn0 + t * 16 + lc;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = sm0 + 2 * i + lh;
                sS[row][col] = (_Float16)s_reg[t][i];
            }
        }
        __syncthreads();

        // 1) U_tile[64, 32] = U_raw[64, 32] - W[64, 128] * S_tile^T[32, 128]^T
        const float* Wp = W_in + h_idx * GDN_C * gdn::D;
        f32x8 ws0 = {}, ws1 = {};
        for (int d0 = 0; d0 < gdn::D; d0 += 64) {
            for (int idx = tid; idx < GDN_C * 64; idx += 128) {
                const int r = idx >> 6, d = idx & 63;
                sA[r][d] = (_Float16)Wp[r * gdn::D + d0 + d];
            }
            __syncthreads();
            for (int ks = 0; ks < 64; ks += 16) {
                f16x16 a0, a1, b;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    a0[i] = sA[wm + lr][ks + i];
                    a1[i] = sA[wm + 16 + lr][ks + i];
                    b[i]  = sS[wn + lr][d0 + ks + i];
                }
                ws0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, ws0);
                ws1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, ws1);
            }
            __syncthreads();
        }
        const float* Up = U_raw_in + h_idx * GDN_C * gdn::D;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r0 = wm + 2 * i + lh, r1 = r0 + 16;
            const int c = wn + lc;
            sU[r0][c] = (r0 < len) ? (_Float16)(Up[r0 * gdn::D + dv0 + c] - ws0[i]) : (_Float16)0.f;
            sU[r1][c] = (r1 < len) ? (_Float16)(Up[r1 * gdn::D + dv0 + c] - ws1[i]) : (_Float16)0.f;
        }
        __syncthreads();

        // 2) O_tile[64, 32] = diag(exp(G)) * Q[64, 128] * S_tile^T + P[64, 64] * U_tile[64, 32]
        f32x8 qs0 = {}, qs1 = {};
        for (int d0 = 0; d0 < gdn::D; d0 += 64) {
            for (int idx = tid; idx < GDN_C * 64; idx += 128) {
                const int r = idx >> 6, d = idx & 63;
                sA[r][d] = (r < len) ? (_Float16)Q[(size_t)(m0 + r) * gdn::KD + kh * gdn::D + d0 + d] : (_Float16)0.f;
            }
            __syncthreads();
            for (int ks = 0; ks < 64; ks += 16) {
                f16x16 a0, a1, b;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    a0[i] = sA[wm + lr][ks + i];
                    a1[i] = sA[wm + 16 + lr][ks + i];
                    b[i]  = sS[wn + lr][d0 + ks + i];
                }
                qs0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, qs0);
                qs1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, qs1);
            }
            __syncthreads();
        }
        // Load P[64, 64] into sA -> multiply P * U_tile
        const float* Pp = P_in + h_idx * GDN_C * GDN_C;
        for (int idx = tid; idx < GDN_C * GDN_C; idx += 128) {
            const int r = idx >> 6, c = idx & 63;
            sA[r][c] = (_Float16)Pp[r * GDN_C + c];
        }
        __syncthreads();
        f32x8 pu0 = {}, pu1 = {};
        for (int ks = 0; ks < GDN_C; ks += 16) {
            f16x16 a0, a1, b;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                a0[i] = sA[wm + lr][ks + i];
                a1[i] = sA[wm + 16 + lr][ks + i];
                b[i]  = sU[ks + i][wn + lr];
            }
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

        // 3) S_tile = exp(G_{len-1}) * S_tile + U_tile^T [32, 64] * K_sc [64, 128]
        const float decay = __expf(sG[len - 1]);
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) s_reg[t][i] *= decay;

        const float* Ksc = K_sc_in + h_idx * GDN_C * gdn::D;
        // Two halves of dk: d0 = 0 (waves 0,2) and d0 = 64 (waves 1,3) — load K_sc[64, 64] into sA per half!
        // Actually waves 0,2 need d0=0 and waves 1,3 need d0=64! So do 2 passes: pass h=0 loads K_sc[:, 0..63] into sA
        // and updates waves with sn0==0; pass h=1 loads K_sc[:, 64..127] into sA and updates waves with sn0==64!
        // Even better: transpose U_tile into sS[32][64] (already free!) and all 4 waves work on K_sc[:, d0..d0+63]
        // Wait: waves 0,2 have sn0=0, waves 1,3 have sn0=64.
        for (int half = 0; half < 2; ++half) {
            const int d0 = half * 64;
            for (int idx = tid; idx < GDN_C * 64; idx += 128) {
                const int r = idx >> 6, d = idx & 63;
                sA[r][d] = (_Float16)Ksc[r * gdn::D + d0 + d];
            }
            __syncthreads();
            if (sn0 == d0) {
                for (int ks = 0; ks < GDN_C; ks += 16) {
                    f16x16 a;
#pragma unroll
                    for (int i = 0; i < 16; ++i) a[i] = sU[ks + i][sm0 + lr];
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        f16x16 b;
#pragma unroll
                        for (int i = 0; i < 16; ++i) b[i] = sA[ks + i][t * 16 + lr];
                        s_reg[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s_reg[t]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Store final S_tile back to rec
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

// 4. Batched gdn_norm_gate: y[m, h, t] = rmsnorm(o[m, h]) * w[t] * sigmoid(z[m, h, t]).
// Grid: (NV=32, M), Block: 128.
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
