// Experimental KVBits (arXiv:2612.40502) cross-layer INT4 KV codec for Qwen4-35B-A3B.
// Compresses all NL=10 QSA layers' post-RoPE K+V (10,240 dims/tok = 20 KiB FP16 / 10.63 KiB INT8)
// into a single shared 2,048-byte INT4 code per token (C=4096 signed nibbles + 2-byte fp16 scale),
// keeping SINK=4 attention-sink tokens and WINDOW=128 most recent tokens uncompressed.
// (Physical ring capacity is WINDOW_RING=160 so step_verify rollback never clobbers the active 128 window.)
//
// Cyclic sector sharding:
//   Each layer reads G_SHARED=256 global coords + B_SECTOR=1280 depth-local ring coords
//   = R_LAYER=1536 coords (768 B/tok/layer — 2.67x below FP16, 1.42x below INT8).
//
// Zero-materialization code-space attention:
//   1. kvbits_project_q:        q_z = (q / sqrt(HD)) @ W_dec_K, q_bias = (q / sqrt(HD)) . mu_K
//   2. kvbits_qsa_attn_partial: dot q_z directly against packed INT4 codes, accumulate acc_z in
//                               code space (plus exact sink/window/current-chunk K,V in fp32)
//   3. kvbits_combine_splits:   merge online-softmax split partials
//   4. kvbits_decode_v:         project acc_z once via W_dec_V, add acc_v + l_comp*mu_V, apply gate
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "kernels/gemm_pf.h"
#include "kernels/qsa.h"

namespace scoria::kvbits {

constexpr int NL            = 10;    // Qwen4-35B-A3B QSA layers
constexpr int NH            = 16;    // query heads per layer
constexpr int NKV           = 2;     // KV heads per layer
constexpr int QH            = NH / NKV; // 8 query heads per KV head
constexpr int HD            = 256;   // head dim
constexpr int GS            = 4;     // QSA indexer group size
constexpr int BUDGET_G      = 512;   // top-K QSA selected groups (2048 tokens)
constexpr int KV_DIM_LAYER  = NKV * 2 * HD; // 1024 (K then V per layer)

constexpr int C             = 4096;  // shared INT4 coords per token
constexpr int CW            = C / 8; // 512 uint32_t words (2048 B/tok)
constexpr int G_SHARED      = 256;   // global coords [0..255]
constexpr int GW            = G_SHARED / 8; // 32 words
constexpr int C_RING        = C - G_SHARED; // 3840 ring coords [256..4095]
constexpr int RW            = C_RING / 8;   // 480 words
constexpr int B_SECTOR      = 1280;  // per-layer ring slice
constexpr int BW            = B_SECTOR / 8; // 160 words
constexpr int SECTOR_STRIDE = C_RING / NL;  // 384 exact
constexpr int SW            = SECTOR_STRIDE / 8; // 48 words
constexpr int R_LAYER       = G_SHARED + B_SECTOR; // 1536 coords
constexpr int LW            = R_LAYER / 8;  // 192 words (768 B/tok/layer)

static_assert(C_RING % NL == 0, "C_RING must be divisible by NL");
static_assert(G_SHARED % 8 == 0 && B_SECTOR % 8 == 0 && SECTOR_STRIDE % 8 == 0, "sector dims must be word-aligned");

constexpr int SINK          = 4;
constexpr int WINDOW        = 128;   // logical recent exact window kept uncompressed
constexpr int WINDOW_RING   = 160;   // physical ring capacity (+32 headroom for verify rollback)
constexpr int EXACT_CAP     = SINK + WINDOW_RING; // 164 exact token slots per layer

// Maps local sector word index local_w in [0..LW-1] to global code word index in [0..CW-1].
__host__ __device__ __forceinline__ int sector_word_idx(int layer, int local_w) {
    if (local_w < GW) return local_w;
    return GW + ((layer * SW + (local_w - GW)) % RW);
}

// Maps local sector coord index lr in [0..R_LAYER-1] to global coord index in [0..C-1].
__host__ __device__ __forceinline__ int sector_coord_idx(int layer, int lr) {
    if (lr < G_SHARED) return lr;
    return G_SHARED + ((layer * SECTOR_STRIDE + (lr - G_SHARED)) % C_RING);
}

// Maps absolute token index tok to ring slot in [0..EXACT_CAP-1] for sink/recent exact buffers.
__host__ __device__ __forceinline__ int exact_slot(int tok) {
    if (tok < SINK) return tok;
    return SINK + ((tok - SINK) % WINDOW_RING);
}

struct CodecLayer {
    const __half* W_dec_K; // [NKV][HD][R_LAYER] row-major
    const __half* W_dec_V; // [NKV][HD][R_LAYER] row-major
    const float*  mu_K;    // [NKV][HD]
    const float*  mu_V;    // [NKV][HD]
    int           layer;   // 0..NL-1
};

struct CodeCache {
    uint32_t* codes;   // [T][CW] = [T][512] (2048 B/tok)
    __half*   alpha;   // [T] per-token fp16 scale (2 B/tok)
    __half*   exact_K; // [NL][EXACT_CAP][NKV][HD]
    __half*   exact_V; // [NL][EXACT_CAP][NKV][HD]
};

// ---------------------------------------------------------------------------
// 0. Prep: norm + 3D mRoPE + exact K/V ring (+ optional prefill chunk_K/V) + indexer q/k
// ---------------------------------------------------------------------------

// Grid: (NH + 2*NKV + IH + (DO_IK_KEY ? 1 : 0), M), Block: 256.
template <bool DO_IK_KEY = true>
__global__ void __launch_bounds__(256) kvbits_prep_all(
    const float* __restrict__ qp,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ ip,
    qsa::Params  P,
    qsa::Cache   IC,          // only IC.Ik and IC.tail are touched (when DO_IK_KEY)
    CodeCache    CC,
    int          layer,
    const int*   __restrict__ pos_p,
    float*       __restrict__ qf,
    float*       __restrict__ gate,
    float*       __restrict__ iq,
    int          xs = 0,
    __half*      __restrict__ chunk_K = nullptr,
    __half*      __restrict__ chunk_V = nullptr,
    int          chunk_pos0 = 0,
    const int*   __restrict__ pos3_p = nullptr,
    const int*   __restrict__ rope_delta_p = nullptr)
{
    __shared__ float buf[HD], red[8];
    const int b = blockIdx.x, t = threadIdx.x, y = blockIdx.y;
    const int delta = rope_delta_p ? *rope_delta_p : 0;
    if (b < NH) {
        const int pos = pos_p[y];
        const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
        const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
        const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
        const float* qpy = qp + (size_t)y * xs;
        const float yv = qsa::norm_rope3(qpy[b * 2 * HD + t], P.q_norm, pt, ph, pw, P.inv_freq, buf, red);
        qf[(size_t)y * NH * HD + b * HD + t] = yv;
        gate[(size_t)y * NH * HD + b * HD + t] = qpy[b * 2 * HD + HD + t];
        return;
    }
    if (b < NH + 2 * NKV) {
        const int pos = pos_p[y];
        const int es = exact_slot(pos);
        const bool to_chunk = (chunk_K != nullptr && chunk_V != nullptr);
        if (b < NH + NKV) {
            const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
            const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
            const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
            const int h = b - NH;
            const __half yh = __float2half(qsa::norm_rope3(kp[(size_t)y * xs + h * HD + t], P.k_norm, pt, ph, pw, P.inv_freq, buf, red));
            if (to_chunk) chunk_K[((size_t)(pos - chunk_pos0) * NKV + h) * HD + t] = yh;
            else CC.exact_K[((size_t)(layer * EXACT_CAP + es) * NKV + h) * HD + t] = yh;
        } else {
            const int h = b - NH - NKV;
            const __half yh = __float2half(vp[(size_t)y * xs + h * HD + t]);
            if (to_chunk) chunk_V[((size_t)(pos - chunk_pos0) * NKV + h) * HD + t] = yh;
            else CC.exact_V[((size_t)(layer * EXACT_CAP + es) * NKV + h) * HD + t] = yh;
        }
        return;
    }
    const int ib = b - (NH + 2 * NKV);
    if (ib < qsa::IH) {
        const int pos = pos_p[y];
        const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
        const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
        const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
        const float raw = (t < qsa::ID) ? ip[(size_t)y * xs + ib * qsa::ID + t] : 0.f;
        const float yv = qsa::norm_rope3_128(raw, P.iq_norm, pt, ph, pw, P.inv_freq, buf, red);
        if (t < qsa::ID) iq[(size_t)y * qsa::IH * qsa::ID + ib * qsa::ID + t] = yv;
        return;
    }
    if constexpr (DO_IK_KEY) {
        if (y) return;
        for (int j = 0; j < (int)gridDim.y; ++j) {
            const int pos = pos_p[j];
            const float raw = (t < qsa::ID) ? ip[(size_t)j * xs + qsa::IH * qsa::ID + t] : 0.f;
            const int slot = pos & (GS - 1);
            if (t < qsa::ID) IC.tail[slot * qsa::ID + t] = raw;
            if (slot == GS - 1) {
                float m = 0.f;
                if (t < qsa::ID) {
#pragma unroll
                    for (int i = 0; i < GS - 1; ++i) m += IC.tail[i * qsa::ID + t];
                    m = (m + raw) * (1.f / GS);
                }
                const int g0 = pos - (GS - 1);
                const int pt = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 0] : (g0 + delta);
                const int ph = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 1] : (g0 + delta);
                const int pw = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 2] : (g0 + delta);
                const float yv = qsa::norm_rope3_128(m, P.ik_norm, pt, ph, pw, P.inv_freq, buf, red);
                if (t < qsa::ID) IC.Ik[(size_t)(pos >> 2) * qsa::ID + t] = __float2half(yv);
            }
        }
    }
}

// Commits sink and trailing WINDOW_RING tokens from chunk_K/V into CC.exact_K/V AFTER
// all prefill sub-chunks of a layer have finished attention (prevents overwriting previous window tokens).
// Grid: n, Block: 256.
__global__ void __launch_bounds__(256) kvbits_commit_exact(
    CodeCache     CC,
    int           layer,
    const __half* __restrict__ chunk_K,
    const __half* __restrict__ chunk_V,
    int           chunk_pos0,
    int           n)
{
    const int i = blockIdx.x;
    const int tok = chunk_pos0 + i;
    if (tok >= SINK && tok < chunk_pos0 + n - WINDOW_RING) return;
    const int es = exact_slot(tok);
    const int t = threadIdx.x;
    const size_t src = (size_t)i * (NKV * HD);
    const size_t dst = (size_t)(layer * EXACT_CAP + es) * (NKV * HD);
    for (int d = t; d < NKV * HD; d += 256) {
        CC.exact_K[dst + d] = chunk_K[src + d];
        CC.exact_V[dst + d] = chunk_V[src + d];
    }
}

// ---------------------------------------------------------------------------
// 1. Encode & pack: [M][NL][NKV*2*HD] FP16 KV -> z_raw[M][C] -> codes[tok][CW] + alpha[tok]
// ---------------------------------------------------------------------------

// Layer-incremental encoder: accumulates one QSA layer's contribution into z_raw[z_row0 + m][global_c].
// No atomics needed because sector_coord_idx(layer, lr) is strictly injective within a layer.
// Caller zeroes z_raw once before layer 0.
// Grid: (R_LAYER / 8, M) = (192, M), Block: 256 (8 waves; 1 wave per local sector coord lr).
__global__ void __launch_bounds__(256) kvbits_encode_layer_accum(
    CodeCache     CC,
    int           layer,
    const __half* __restrict__ W_enc_layer, // [R_LAYER][KV_DIM_LAYER]
    const float*  __restrict__ mu_K_layer,  // [NKV*HD]
    const float*  __restrict__ mu_V_layer,  // [NKV*HD]
    const int*    __restrict__ pos_p,       // [M]
    float*        __restrict__ z_raw,       // [max_M][C]
    int           z_row0 = 0,
    const __half* __restrict__ chunk_K = nullptr, // [chunk_len][NKV*HD] (if non-null, read from chunk_K/V)
    const __half* __restrict__ chunk_V = nullptr,
    int           chunk_pos0 = 0)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr = blockIdx.x * 8 + wave;
    const int m = blockIdx.y;
    const int pos = pos_p[m];

    const __half* kp;
    const __half* vp;
    if (chunk_K && chunk_V) {
        const size_t off = (size_t)(pos - chunk_pos0) * (NKV * HD);
        kp = chunk_K + off;
        vp = chunk_V + off;
    } else {
        const int es = exact_slot(pos);
        const size_t off = (size_t)(layer * EXACT_CAP + es) * (NKV * HD);
        kp = CC.exact_K + off;
        vp = CC.exact_V + off;
    }
    const __half* wl = W_enc_layer + (size_t)lr * KV_DIM_LAYER;

    float acc = 0.f;
#pragma unroll 4
    for (int d = lane; d < NKV * HD; d += 32) {
        acc += (__half2float(kp[d]) - mu_K_layer[d]) * __half2float(wl[d]);
        acc += (__half2float(vp[d]) - mu_V_layer[d]) * __half2float(wl[NKV * HD + d]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor(acc, o, 32);
    if (lane == 0) {
        const int c = sector_coord_idx(layer, lr);
        z_raw[(size_t)(z_row0 + m) * C + c] += acc;
    }
}

// Grid: (C / 8, M) = (512, M), Block: 256 (8 waves; 1 wave per output coord c).
// W_enc: [NL][R_LAYER][KV_DIM_LAYER] row-major.
// kv: [M][NL][KV_DIM_LAYER] FP16 (K[NKV*HD] then V[NKV*HD] per layer).
__global__ void __launch_bounds__(256) kvbits_encode_proj(
    const __half* __restrict__ kv,
    const __half* __restrict__ W_enc,
    const float*  __restrict__ mu_K,
    const float*  __restrict__ mu_V,
    float*        __restrict__ z_raw)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 8 + wave;
    const int m = blockIdx.y;
    const __half* kv_m = kv + (size_t)m * NL * KV_DIM_LAYER;

    float acc = 0.f;
    if (c < G_SHARED) {
        const int local_r = c;
        for (int l = 0; l < NL; ++l) {
            const __half* kl = kv_m + (size_t)l * KV_DIM_LAYER;
            const __half* wl = W_enc + ((size_t)l * R_LAYER + local_r) * KV_DIM_LAYER;
            const float*  mk = mu_K + (size_t)l * (NKV * HD);
            const float*  mv = mu_V + (size_t)l * (NKV * HD);
            for (int d = lane; d < KV_DIM_LAYER; d += 32) {
                const float mu = (d < NKV * HD) ? mk[d] : mv[d - NKV * HD];
                acc += (__half2float(kl[d]) - mu) * __half2float(wl[d]);
            }
        }
    } else {
        const int ring_c = c - G_SHARED;
        for (int l = 0; l < NL; ++l) {
            const int off = (ring_c - l * SECTOR_STRIDE + C_RING) % C_RING;
            if (off >= B_SECTOR) continue;
            const int local_r = G_SHARED + off;
            const __half* kl = kv_m + (size_t)l * KV_DIM_LAYER;
            const __half* wl = W_enc + ((size_t)l * R_LAYER + local_r) * KV_DIM_LAYER;
            const float*  mk = mu_K + (size_t)l * (NKV * HD);
            const float*  mv = mu_V + (size_t)l * (NKV * HD);
            for (int d = lane; d < KV_DIM_LAYER; d += 32) {
                const float mu = (d < NKV * HD) ? mk[d] : mv[d - NKV * HD];
                acc += (__half2float(kl[d]) - mu) * __half2float(wl[d]);
            }
        }
    }

    for (int o = 16; o; o >>= 1) acc += __shfl_xor(acc, o, 32);
    if (lane == 0) z_raw[(size_t)m * C + c] = acc;
}

__device__ __forceinline__ void quant_pack_row(const float* zr, uint32_t* codes, __half* alpha, int tok) {
    const int t = threadIdx.x;
    float amax = 0.f;
    for (int i = t; i < C; i += 256) amax = fmaxf(amax, fabsf(zr[i]));
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    __shared__ float red[8];
    if ((t & 31) == 0) red[t >> 5] = amax;
    __syncthreads();
    if (t < 8) {
        amax = red[t];
        for (int o = 4; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        if (t == 0) red[0] = amax;
    }
    __syncthreads();
    const float gmax = red[0];
    const __half ah = __float2half(gmax > 0.f ? gmax / 7.f : 1.f);
    const float al = __half2float(ah);
    const float inv_al = 1.f / al;
    if (t == 0) alpha[tok] = ah;

    uint32_t* dst = codes + (size_t)tok * CW;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int w = t + pass * 256;
        const float* zp = zr + w * 8;
        uint32_t packed = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = __float2int_rn(zp[i] * inv_al);
            q = max(-7, min(7, q));
            packed |= (uint32_t)(q + 8) << (4 * i);
        }
        dst[w] = packed;
    }
}

// Grid: M, Block: 256.
__global__ void __launch_bounds__(256) kvbits_quant_pack(
    const float* __restrict__ z_raw,
    uint32_t*    __restrict__ codes,
    __half*      __restrict__ alpha,
    int          tok_base)
{
    const int m = blockIdx.x;
    quant_pack_row(z_raw + (size_t)m * C, codes, alpha, tok_base + m);
}

// Graph-safe variant reading destination token position from device pointer pos_p[m].
// Grid: M, Block: 256.
__global__ void __launch_bounds__(256) kvbits_quant_pack_pos(
    const float* __restrict__ z_raw,
    uint32_t*    __restrict__ codes,
    __half*      __restrict__ alpha,
    const int*   __restrict__ pos_p)
{
    const int m = blockIdx.x;
    quant_pack_row(z_raw + (size_t)m * C, codes, alpha, pos_p[m]);
}

// ---------------------------------------------------------------------------
// 2. Zero-materialization query fold: q[M][NH][HD] -> q_z[M][NH][R_LAYER] + q_bias[M][NH]
// ---------------------------------------------------------------------------

// Grid: (NH, R_LAYER / 256, M) = (16, 6, M), Block: 256.
__global__ void __launch_bounds__(256) kvbits_project_q(
    const float* __restrict__ q,
    CodecLayer   L,
    float*       __restrict__ q_z,
    float*       __restrict__ q_bias)
{
    const int z = blockIdx.z;
    q      += (size_t)z * NH * HD;
    q_z    += (size_t)z * NH * R_LAYER;
    q_bias += (size_t)z * NH;

    const int gh = blockIdx.x;
    const int kvh = gh / QH;
    const int r_blk = blockIdx.y;
    const int t = threadIdx.x;
    const int r = r_blk * 256 + t;

    constexpr float inv_sqrt_hd = 1.f / 16.f; // 256^-0.5
    __shared__ float sq[HD];
    const float qv = q[(size_t)gh * HD + t] * inv_sqrt_hd;
    sq[t] = qv;
    __syncthreads();

    if (r_blk == 0) {
        float b = qv * L.mu_K[(size_t)kvh * HD + t];
        for (int o = 16; o; o >>= 1) b += __shfl_xor(b, o, 32);
        __shared__ float red[8];
        if ((t & 31) == 0) red[t >> 5] = b;
        __syncthreads();
        if (t == 0) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += red[w];
            q_bias[gh] = s;
        }
    }

    const __half* W = L.W_dec_K + (size_t)kvh * HD * R_LAYER + r;
    float acc = 0.f;
#pragma unroll 4
    for (int d = 0; d < HD; ++d) {
        acc += sq[d] * __half2float(W[(size_t)d * R_LAYER]);
    }
    q_z[(size_t)gh * R_LAYER + r] = acc;
}

// ---------------------------------------------------------------------------
// 3. Fused sparse code-space attention (QSA top-512 groups + tail + sink/window/chunk)
// ---------------------------------------------------------------------------

// Grid: (NH / 4, S, M) = (4, S, M), Block: 192 (6 waves * 32 = 192 words = R_LAYER / 8 exact).
__global__ void __launch_bounds__(192) kvbits_qsa_attn_partial(
    const float*  __restrict__ q,
    const float*  __restrict__ q_z,
    const float*  __restrict__ q_bias,
    CodecLayer    L,
    CodeCache     CC,
    const int*    __restrict__ sel_groups,
    const int*    __restrict__ nsel_p,
    const int*    __restrict__ pos_p,
    float*        __restrict__ pm,       // [M][S][NH]
    float*        __restrict__ pl_tot,   // [M][S][NH]
    float*        __restrict__ pl_comp,  // [M][S][NH]
    float*        __restrict__ pacc_z,   // [M][S][NH][R_LAYER]
    float*        __restrict__ pacc_v,   // [M][S][NH][HD]
    const __half* __restrict__ chunk_K = nullptr,
    const __half* __restrict__ chunk_V = nullptr,
    int           chunk_pos0 = 0)
{
    const int S = gridDim.y;
    const int z = blockIdx.z;
    q          += (size_t)z * NH * HD;
    q_z        += (size_t)z * NH * R_LAYER;
    q_bias     += (size_t)z * NH;
    sel_groups += (size_t)z * BUDGET_G;
    nsel_p     += z;
    pos_p      += z;
    pm         += (size_t)z * S * NH;
    pl_tot     += (size_t)z * S * NH;
    pl_comp    += (size_t)z * S * NH;
    pacc_z     += (size_t)z * S * NH * R_LAYER;
    pacc_v     += (size_t)z * S * NH * HD;

    const int t = threadIdx.x;        // 0..191 (1 uint32 word = 8 coords)
    const int lane = t & 31;
    const int wave = t >> 5;          // 0..5
    const int gh0 = blockIdx.x * 4;
    const int kvh = blockIdx.x >> 1;  // 0 for blocks 0,1; 1 for blocks 2,3
    const int split = blockIdx.y;

    const int pos = *pos_p;
    const int n_tok = pos + 1;
    const int ng = n_tok / GS;
    const int n_sel_tok = (*nsel_p) * GS;
    const int n_tail = n_tok - ng * GS;
    const int total = n_sel_tok + n_tail;
    const int per = (total + S - 1) / S;
    const int j0 = split * per;
    const int j1 = min(total, j0 + per);
    const int win_start = max(SINK, n_tok - WINDOW);
    const int gw = sector_word_idx(L.layer, t);

    constexpr float inv_sqrt_hd = 1.f / 16.f;
    float qz[4][8], qb[4], qs[4][2];
    float m[4], l_tot[4], l_comp[4], acc_z[4][8], acc_v[4][2];

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int gh = gh0 + h;
        qb[h] = q_bias[gh];
        const float* qzp = q_z + (size_t)gh * R_LAYER + t * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qz[h][i] = qzp[i];
            acc_z[h][i] = 0.f;
        }
        if (t < 128) {
            qs[h][0] = q[(size_t)gh * HD + 2 * t]     * inv_sqrt_hd;
            qs[h][1] = q[(size_t)gh * HD + 2 * t + 1] * inv_sqrt_hd;
        } else {
            qs[h][0] = 0.f;
            qs[h][1] = 0.f;
        }
        acc_v[h][0] = 0.f;
        acc_v[h][1] = 0.f;
        m[h] = -INFINITY;
        l_tot[h] = 0.f;
        l_comp[h] = 0.f;
    }

    __shared__ float sdot[4][6];
    __shared__ float sK[HD];
    __shared__ float sV[HD];

    for (int j = j0; j < j1; ++j) {
        const int tok = (j < n_sel_tok) ? (sel_groups[j >> 2] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok));
        const bool use_chunk = (chunk_K != nullptr && chunk_V != nullptr && tok >= chunk_pos0);
        if (!use_chunk && tok >= SINK && tok < win_start) {
            // Compressed INT4 code-space path
            const uint32_t w = CC.codes[(size_t)tok * CW + gw];
            const float al = __half2float(CC.alpha[tok]);
            float zf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                zf[i] = (float)((int)((w >> (4 * i)) & 0xFu) - 8);
            }
            float dp[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += qz[h][i] * zf[i];
                for (int o = 16; o; o >>= 1) d += __shfl_xor(d, o, 32);
                dp[h] = d;
            }
            if (lane == 0) {
#pragma unroll
                for (int h = 0; h < 4; ++h) sdot[h][wave] = dp[h];
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float dot = sdot[h][0] + sdot[h][1] + sdot[h][2] +
                                  sdot[h][3] + sdot[h][4] + sdot[h][5];
                const float score = qb[h] + al * dot;
                const float mn = fmaxf(m[h], score);
                const float sc = (m[h] == -INFINITY) ? 0.f : __expf(m[h] - mn);
                const float p = __expf(score - mn);
                const float pa = p * al;
                l_tot[h] = l_tot[h] * sc + p;
                l_comp[h] = l_comp[h] * sc + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_z[h][i] = acc_z[h][i] * sc + pa * zf[i];
                if (t < 128) {
                    acc_v[h][0] *= sc;
                    acc_v[h][1] *= sc;
                }
                m[h] = mn;
            }
            __syncthreads();
        } else {
            // Exact sink, recent window, or current prefill chunk token
            const __half* srcK = use_chunk
                ? (chunk_K + ((size_t)(tok - chunk_pos0) * NKV + kvh) * HD)
                : (CC.exact_K + ((size_t)(L.layer * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD);
            const __half* srcV = use_chunk
                ? (chunk_V + ((size_t)(tok - chunk_pos0) * NKV + kvh) * HD)
                : (CC.exact_V + ((size_t)(L.layer * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD);
            if (t < 128) {
                const __half2 kh2 = *reinterpret_cast<const __half2*>(srcK + 2 * t);
                const __half2 vh2 = *reinterpret_cast<const __half2*>(srcV + 2 * t);
                const float2 kf2 = __half22float2(kh2);
                const float2 vf2 = __half22float2(vh2);
                sK[2 * t]     = kf2.x;
                sK[2 * t + 1] = kf2.y;
                sV[2 * t]     = vf2.x;
                sV[2 * t + 1] = vf2.y;
            }
            __syncthreads();
            if (t < 128) {
                const float k0 = sK[2 * t], k1 = sK[2 * t + 1];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float d = qs[h][0] * k0 + qs[h][1] * k1;
                    for (int o = 16; o; o >>= 1) d += __shfl_xor(d, o, 32);
                    if (lane == 0) sdot[h][wave] = d;
                }
            }
            __syncthreads();
            const float v0 = (t < 128) ? sV[2 * t]     : 0.f;
            const float v1 = (t < 128) ? sV[2 * t + 1] : 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float score = sdot[h][0] + sdot[h][1] + sdot[h][2] + sdot[h][3];
                const float mn = fmaxf(m[h], score);
                const float sc = (m[h] == -INFINITY) ? 0.f : __expf(m[h] - mn);
                const float p = __expf(score - mn);
                l_tot[h] = l_tot[h] * sc + p;
                l_comp[h] = l_comp[h] * sc;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_z[h][i] *= sc;
                if (t < 128) {
                    acc_v[h][0] = acc_v[h][0] * sc + p * v0;
                    acc_v[h][1] = acc_v[h][1] * sc + p * v1;
                }
                m[h] = mn;
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int gh = gh0 + h;
        const size_t sb = (size_t)split * NH + gh;
        if (t == 0) {
            pm[sb]      = m[h];
            pl_tot[sb]  = l_tot[h];
            pl_comp[sb] = l_comp[h];
        }
        float* az = pacc_z + sb * R_LAYER + t * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) az[i] = acc_z[h][i];
        if (t < 128) {
            float* av = pacc_v + sb * HD + 2 * t;
            av[0] = acc_v[h][0];
            av[1] = acc_v[h][1];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Combine split partials across S splits
// ---------------------------------------------------------------------------

// Grid: (NH, R_LAYER / 256, M) = (16, 6, M), Block: 256.
__global__ void __launch_bounds__(256) kvbits_combine_splits(
    const float* __restrict__ pm,
    const float* __restrict__ pl_tot,
    const float* __restrict__ pl_comp,
    const float* __restrict__ pacc_z,
    const float* __restrict__ pacc_v,
    int          S,
    float*       __restrict__ l_tot_out,
    float*       __restrict__ l_comp_out,
    float*       __restrict__ acc_z_out,
    float*       __restrict__ acc_v_out)
{
    const int z = blockIdx.z;
    pm         += (size_t)z * S * NH;
    pl_tot     += (size_t)z * S * NH;
    pl_comp    += (size_t)z * S * NH;
    pacc_z     += (size_t)z * S * NH * R_LAYER;
    pacc_v     += (size_t)z * S * NH * HD;
    l_tot_out  += (size_t)z * NH;
    l_comp_out += (size_t)z * NH;
    acc_z_out  += (size_t)z * NH * R_LAYER;
    acc_v_out  += (size_t)z * NH * HD;

    const int gh = blockIdx.x;
    const int r_blk = blockIdx.y;
    const int t = threadIdx.x;
    const int r = r_blk * 256 + t;

    float M = -INFINITY;
    for (int s = 0; s < S; ++s) {
        M = fmaxf(M, pm[(size_t)s * NH + gh]);
    }

    float az = 0.f;
    float av = 0.f;
    float lt = 0.f;
    float lc = 0.f;
    for (int s = 0; s < S; ++s) {
        const size_t sb = (size_t)s * NH + gh;
        const float ms = pm[sb];
        if (ms == -INFINITY) continue;
        const float sc = __expf(ms - M);
        az += pacc_z[sb * R_LAYER + r] * sc;
        if (r_blk == 0) {
            av += pacc_v[sb * HD + t] * sc;
            lt += pl_tot[sb] * sc;
            lc += pl_comp[sb] * sc;
        }
    }
    acc_z_out[(size_t)gh * R_LAYER + r] = az;
    if (r_blk == 0) {
        acc_v_out[(size_t)gh * HD + t] = av;
        if (t == 0) {
            l_tot_out[gh] = lt;
            l_comp_out[gh] = lc;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Decode value projection once per query head + sigmoid output gate
// ---------------------------------------------------------------------------

// Grid: (NH, HD / 8, M) = (16, 32, M), Block: 256 (8 waves; 1 wave per output dim d).
__global__ void __launch_bounds__(256) kvbits_decode_v(
    const float* __restrict__ acc_z,
    const float* __restrict__ acc_v,
    const float* __restrict__ l_tot,
    const float* __restrict__ l_comp,
    const float* __restrict__ gate,
    CodecLayer   L,
    float*       __restrict__ out,
    int          os = NH * HD)
{
    const int z = blockIdx.z;
    acc_z  += (size_t)z * NH * R_LAYER;
    acc_v  += (size_t)z * NH * HD;
    l_tot  += (size_t)z * NH;
    l_comp += (size_t)z * NH;
    gate   += (size_t)z * NH * HD;
    out    += (size_t)z * os;

    const int gh = blockIdx.x;
    const int kvh = gh / QH;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.y * 8 + wave;

    const __half* W = L.W_dec_V + ((size_t)kvh * HD + d) * R_LAYER;
    const float* az = acc_z + (size_t)gh * R_LAYER;

    float sum = 0.f;
#pragma unroll 4
    for (int r = lane; r < R_LAYER; r += 32) {
        sum += __half2float(W[r]) * az[r];
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor(sum, o, 32);

    if (lane == 0) {
        const float num = acc_v[(size_t)gh * HD + d] + l_comp[gh] * L.mu_V[(size_t)kvh * HD + d] + sum;
        const float g = gate[(size_t)gh * HD + d];
        out[(size_t)gh * HD + d] = (num / l_tot[gh]) / (1.f + __expf(-g));
    }
}

// ---------------------------------------------------------------------------
// 6. Prefill WMMA kernels + single-split 16-key tiled code-space attention
// ---------------------------------------------------------------------------

struct PFWorkspace {
    float*  z_raw;    // [U][C] FP32, lives across all layers of one macro batch
    __half* chunk_K;  // [U][NKV][HD] FP16, lives across all sub-chunks of one QSA layer
    __half* chunk_V;  // [U][NKV][HD] FP16
    __half* z;        // [S][NH][R_LAYER] FP16 (project_q out -> normalized acc_z out)
    float*  q_bias;   // [S][NH] FP32
    float*  l_tot;    // [S][NH] FP32
    float*  l_comp;   // [S][NH] FP32
    float*  acc_v;    // [S][NH][HD] FP32, unnormalized exact V accumulator
};

struct PFEncode {
    const __half* W;
    const float*  mu_K;
    const float*  mu_V;
    const __half* chunk_K;
    const __half* chunk_V;
    float*        z_raw;
    int           layer;
    int           row0;
    int           M;
};

struct PFProject {
    const float* q;
    CodecLayer   L;
    __half*      q_z;
    float*       q_bias;
    int          M;
};

struct PFDecode {
    const __half* az_norm;
    const float*  acc_v;
    const float*  l_tot;
    const float*  l_comp;
    const float*  gate;
    CodecLayer    L;
    float*        out;
    int           M;
    int           os;
};

enum PFOperation : int {
    PF_ENCODE = 0,
    PF_QUERY  = 1,
    PF_VALUE  = 2,
};

__device__ __forceinline__ pf::f16x8 kvbits_load8h(const __half* p) {
    pf::f16x8 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// Common BM=64, BN=64, BK=64 Wave32 WMMA body (8 waves: 4x2, each computes 16x32 via 2 WMMA accumulators).
template <int OP, class Args>
__device__ __forceinline__ void kvbits_wmma_pf_body(
    Args P,
    _Float16 (&As)[64][72],
    _Float16 (&Bs)[64][72])
{
    using pf::f16x8;
    using pf::f16x16;
    using pf::f32x8;
    using pf::ld_f16x16;
    using pf::st_f16x8;

    constexpr int BK = 64;
    constexpr int K = (OP == PF_ENCODE) ? KV_DIM_LAYER :
                      (OP == PF_QUERY)  ? HD : R_LAYER;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lr   = lane & 15;
    const int lh   = lane >> 4;
    const int wm   = (wave >> 1) * 16;
    const int wn   = (wave & 1) * 32;
    const int m0   = blockIdx.y * 64;
    const int n0   = blockIdx.x * 64;
    const int kvh  = blockIdx.z;
    const int rows = (OP == PF_ENCODE) ? P.M : P.M * QH;

    f32x8 c0 = {};
    f32x8 c1 = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int v  = tid + pass * 256;
            const int r  = v >> 3;
            const int kk = (v & 7) * 8;
            const int mr = m0 + r;
            const int nr = n0 + r;

            f16x8 av = {};
            if (mr < rows) {
                if constexpr (OP == PF_ENCODE) {
                    const int tok = P.row0 + mr;
                    const int d0 = k0 + kk;
                    const bool is_v = d0 >= NKV * HD;
                    const int d = is_v ? d0 - NKV * HD : d0;
                    const f16x8 xv = kvbits_load8h((is_v ? P.chunk_V : P.chunk_K) + (size_t)tok * NKV * HD + d);
                    const float* mu = (is_v ? P.mu_V : P.mu_K) + d;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        av[i] = (_Float16)((float)xv[i] - mu[i]);
                } else {
                    const int tok = mr / QH;
                    const int gh  = kvh * QH + mr % QH;
                    if constexpr (OP == PF_QUERY) {
                        const float* q = P.q + ((size_t)tok * NH + gh) * HD + k0 + kk;
                        const float4 q0 = *reinterpret_cast<const float4*>(q);
                        const float4 q1 = *reinterpret_cast<const float4*>(q + 4);
                        av[0] = (_Float16)(q0.x * 0.0625f); av[1] = (_Float16)(q0.y * 0.0625f);
                        av[2] = (_Float16)(q0.z * 0.0625f); av[3] = (_Float16)(q0.w * 0.0625f);
                        av[4] = (_Float16)(q1.x * 0.0625f); av[5] = (_Float16)(q1.y * 0.0625f);
                        av[6] = (_Float16)(q1.z * 0.0625f); av[7] = (_Float16)(q1.w * 0.0625f);
                    } else {
                        av = kvbits_load8h(P.az_norm + ((size_t)tok * NH + gh) * R_LAYER + k0 + kk);
                    }
                }
            }
            st_f16x8(&As[r][kk], av);

            if constexpr (OP == PF_ENCODE) {
                st_f16x8(&Bs[r][kk], kvbits_load8h(P.W + (size_t)nr * KV_DIM_LAYER + k0 + kk));
            } else if constexpr (OP == PF_VALUE) {
                st_f16x8(&Bs[r][kk], kvbits_load8h(P.L.W_dec_V + ((size_t)kvh * HD + nr) * R_LAYER + k0 + kk));
            } else {
                // W_dec_K[kvh][d][r]: load 8 contiguous output coords, transpose into Bs[output_coord][d].
                const f16x8 wv = kvbits_load8h(P.L.W_dec_K + ((size_t)kvh * HD + k0 + r) * R_LAYER + n0 + kk);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    Bs[kk + i][r] = wv[i];
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const f16x16 a  = ld_f16x16(&As[wm + lr][ks]);
            const f16x16 b0 = ld_f16x16(&Bs[wn + lr][ks]);
            const f16x16 b1 = ld_f16x16(&Bs[wn + 16 + lr][ks]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, c1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int mr = m0 + wm + 2 * i + lh;
        if (mr >= rows) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int nr = n0 + wn + j * 16 + lr;
            const float value = j ? c1[i] : c0[i];
            if constexpr (OP == PF_ENCODE) {
                const int gc = sector_coord_idx(P.layer, nr);
                P.z_raw[(size_t)(P.row0 + mr) * C + gc] += value;
            } else {
                const int tok = mr / QH;
                const int gh  = kvh * QH + mr % QH;
                const size_t h = (size_t)tok * NH + gh;
                if constexpr (OP == PF_QUERY) {
                    P.q_z[h * R_LAYER + nr] = __float2half(value);
                } else {
                    const float lt = P.l_tot[h];
                    const float lc = P.l_comp[h];
                    const size_t x = h * HD + nr;
                    const float exact_and_mean = P.acc_v[x] + lc * P.L.mu_V[kvh * HD + nr];
                    const float y = (lt > 0.f) ? (value + exact_and_mean / lt) : 0.f;
                    const float g = P.gate[x];
                    P.out[(size_t)tok * P.os + gh * HD + nr] = y / (1.f + __expf(-g));
                }
            }
        }
    }
}

// Grid: (R_LAYER / 64, (M + 63) / 64, 1), Block: 256.
__global__ void __launch_bounds__(256) kvbits_encode_layer_accum_pf(PFEncode P) {
    __shared__ alignas(16) _Float16 As[64][72];
    __shared__ alignas(16) _Float16 Bs[64][72];
    kvbits_wmma_pf_body<PF_ENCODE>(P, As, Bs);
}

// Grid: (R_LAYER / 64, (M * QH + 63) / 64, NKV), Block: 256.
__global__ void __launch_bounds__(256) kvbits_project_q_pf(PFProject P) {
    __shared__ alignas(16) _Float16 As[64][72];
    __shared__ alignas(16) _Float16 Bs[64][72];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.x == 0) {
        const int kvh = blockIdx.z;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int mr = blockIdx.y * 64 + wave + 8 * j;
            if (mr < P.M * QH) {
                const int tok = mr / QH;
                const int gh  = kvh * QH + mr % QH;
                const size_t h = (size_t)tok * NH + gh;
                const float* q  = P.q + h * HD;
                const float* mu = P.L.mu_K + kvh * HD;
                float sum = 0.f;
#pragma unroll
                for (int d = lane; d < HD; d += 32)
                    sum = fmaf(q[d] * 0.0625f, mu[d], sum);
#pragma unroll
                for (int off = 16; off; off >>= 1)
                    sum += __shfl_xor(sum, off, 32);
                if (lane == 0) P.q_bias[h] = sum;
            }
        }
    }
    kvbits_wmma_pf_body<PF_QUERY>(P, As, Bs);
}

// Grid: (HD / 64, (M * QH + 63) / 64, NKV), Block: 256.
__global__ void __launch_bounds__(256) kvbits_decode_v_pf(PFDecode P) {
    __shared__ alignas(16) _Float16 As[64][72];
    __shared__ alignas(16) _Float16 Bs[64][72];
    kvbits_wmma_pf_body<PF_VALUE>(P, As, Bs);
}

// ---------------------------------------------------------------------------
// 7. Single-split 16-key tiled code-space attention (8 waves = 8 query heads / KV head)
// ---------------------------------------------------------------------------

constexpr int PF_KEY_TILE = 16;

struct alignas(16) PFKeyTile {
    uint32_t data[PF_KEY_TILE][256]; // compressed: [0..191] INT4 words; exact: K[0..127], V[128..255]
    float    alpha[PF_KEY_TILE];
    int      kind[PF_KEY_TILE];      // 0=compressed, 1=exact, 2=padding
};
static_assert(sizeof(PFKeyTile) == 16512);

struct PFAttn {
    const float*  q;
    __half*       z;       // in: projected FP16 q_z, out: normalized FP16 acc_z
    const float*  q_bias;
    CodecLayer    L;
    CodeCache     CC;
    const int*    sel_groups;
    const int*    nsel;
    const int*    pos;
    const __half* chunk_K;
    const __half* chunk_V;
    int           chunk_pos0;
    float*        l_tot;
    float*        l_comp;
    float*        acc_v;
};

__device__ __forceinline__ float pf_wave_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x += __shfl_xor(x, o, 32);
    return x;
}

__device__ __forceinline__ float pf_i4(uint32_t w, int i) {
    return (float)((int)((w >> (4 * i)) & 15u) - 8);
}

__device__ __forceinline__ float2 pf_unpack_half2(uint32_t u) {
    __half2 h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return __half22float2(h);
}

using kvh2 = _Float16 __attribute__((ext_vector_type(2)));

// Unpack two consecutive signed INT4 nibbles [-8..7] from byte `uk` into exact packed _Float16x2.
__device__ __forceinline__ kvh2 pf_i4x2_h(uint32_t uk) {
    const uint32_t b = (uk & 0x0fu) | ((uk & 0xf0u) << 12) | 0x64006400u;
    kvh2 q;
    __builtin_memcpy(&q, &b, 4);
    return q + kvh2{(_Float16)-1032.f, (_Float16)-1032.f};
}

__device__ __forceinline__ float pf_dot2(uint32_t qu, kvh2 k, float acc) {
    kvh2 q;
    __builtin_memcpy(&q, &qu, 4);
    return __builtin_amdgcn_fdot2(q, k, acc, false);
}

__device__ __forceinline__ void pf_load_keys(
    PFKeyTile& T, const PFAttn& P, int qrow, int kvh,
    int j0, int total, int n_sel_tok, int ng, int win_start)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int* sel = P.sel_groups + (size_t)qrow * BUDGET_G;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tj = wave + 8 * pass;
        const int j  = j0 + tj;
        if (j >= total) {
            if (lane == 0) { T.kind[tj] = 2; T.alpha[tj] = 0.f; }
            continue;
        }
        const int tok = (j < n_sel_tok) ? (sel[j >> 2] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok));
        const bool chunk = P.chunk_K && P.chunk_V && tok >= P.chunk_pos0;
        const bool compressed = !chunk && tok >= SINK && tok < win_start;
        if (compressed) {
            if (lane == 0) {
                T.kind[tj]  = 0;
                T.alpha[tj] = __half2float(P.CC.alpha[tok]);
            }
#pragma unroll
            for (int g = 0; g < 6; ++g) {
                const int lw = lane + 32 * g;
                const int gw = sector_word_idx(P.L.layer, lw);
                T.data[tj][lw] = P.CC.codes[(size_t)tok * CW + gw];
            }
        } else {
            if (lane == 0) {
                T.kind[tj]  = 1;
                T.alpha[tj] = 0.f;
            }
            const size_t off = chunk
                ? ((size_t)(tok - P.chunk_pos0) * NKV + kvh) * HD
                : ((size_t)(P.L.layer * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD;
            const uint32_t* kw = reinterpret_cast<const uint32_t*>((chunk ? P.chunk_K : P.CC.exact_K) + off);
            const uint32_t* vw = reinterpret_cast<const uint32_t*>((chunk ? P.chunk_V : P.CC.exact_V) + off);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i = lane + 32 * g;
                T.data[tj][i]       = kw[i];
                T.data[tj][128 + i] = vw[i];
            }
        }
    }
}

// Grid: (NKV, M), Block: 256 (8 waves, 1 query head per wave).
__global__ void __launch_bounds__(256) kvbits_qsa_attn_pf(PFAttn P) {
    __shared__ PFKeyTile T;

    const int kvh  = blockIdx.x;
    const int qr   = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gh   = kvh * QH + wave;
    const size_t h = (size_t)qr * NH + gh;

    const int pos       = P.pos[qr];
    const int n_tok     = pos + 1;
    const int ng        = n_tok / GS;
    const int n_sel_tok = P.nsel[qr] * GS;
    const int total     = n_sel_tok + n_tok - ng * GS;
    const int win_start = max(SINK, n_tok - WINDOW);
    const float qb      = P.q_bias[h];

    const __half* z_in = P.z + h * R_LAYER;
    const float*  q_in = P.q + h * HD;

    uint32_t qz[6][4];
    float az[6][8] = {};
    float av[8] = {};
    float qs[8];

#pragma unroll
    for (int g = 0; g < 6; ++g) {
        const int r = (lane + 32 * g) * 8;
        const uint4 qv = *reinterpret_cast<const uint4*>(z_in + r);
        qz[g][0] = qv.x; qz[g][1] = qv.y; qz[g][2] = qv.z; qz[g][3] = qv.w;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int d = 2 * (lane + 32 * g);
        qs[2 * g]     = q_in[d]     * 0.0625f;
        qs[2 * g + 1] = q_in[d + 1] * 0.0625f;
    }

    float m = -INFINITY, lt = 0.f, lc = 0.f;

    for (int j0 = 0; j0 < total; j0 += PF_KEY_TILE) {
        pf_load_keys(T, P, qr, kvh, j0, total, n_sel_tok, ng, win_start);
        __syncthreads();

        const int valid = min(PF_KEY_TILE, total - j0);
        float own_score = -INFINITY;

#pragma unroll 1
        for (int j = 0; j < valid; ++j) {
            float dot = 0.f;
            if (T.kind[j] == 0) {
#pragma unroll
                for (int g = 0; g < 6; ++g) {
                    const uint32_t w = T.data[j][lane + 32 * g];
#pragma unroll
                    for (int p = 0; p < 4; ++p)
                        dot = pf_dot2(qz[g][p], pf_i4x2_h(w >> (8 * p)), dot);
                }
                dot = pf_wave_sum(dot);
                dot = fmaf(T.alpha[j], dot, qb);
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int i = lane + 32 * g;
                    const float2 k = pf_unpack_half2(T.data[j][i]);
                    dot = fmaf(qs[2 * g], k.x, dot);
                    dot = fmaf(qs[2 * g + 1], k.y, dot);
                }
                dot = pf_wave_sum(dot);
            }
            if (lane == j) own_score = dot;
        }

        float tile_max = own_score;
#pragma unroll
        for (int off = 16; off; off >>= 1)
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off, 32));

        const float mn = fmaxf(m, tile_max);
        const float scale = (m == -INFINITY || mn == -INFINITY) ? 0.f : __expf(m - mn);
        lt *= scale;
        lc *= scale;
#pragma unroll
        for (int g = 0; g < 6; ++g)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                az[g][i] *= scale;
#pragma unroll
        for (int i = 0; i < 8; ++i) av[i] *= scale;

        const float own_p = (lane < valid) ? __expf(own_score - mn) : 0.f;

#pragma unroll 1
        for (int j = 0; j < valid; ++j) {
            const float p = __shfl(own_p, j, 32);
            lt += p;
            if (T.kind[j] == 0) {
                lc += p;
                const float pa = p * T.alpha[j];
#pragma unroll
                for (int g = 0; g < 6; ++g) {
                    const uint32_t w = T.data[j][lane + 32 * g];
#pragma unroll
                    for (int pt = 0; pt < 4; ++pt) {
                        const kvh2 kv = pf_i4x2_h(w >> (8 * pt));
                        az[g][2 * pt]     = fmaf(pa, (float)kv[0], az[g][2 * pt]);
                        az[g][2 * pt + 1] = fmaf(pa, (float)kv[1], az[g][2 * pt + 1]);
                    }
                }
            } else {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int i = lane + 32 * g;
                    const float2 v = pf_unpack_half2(T.data[j][128 + i]);
                    av[2 * g]     = fmaf(p, v.x, av[2 * g]);
                    av[2 * g + 1] = fmaf(p, v.y, av[2 * g + 1]);
                }
            }
        }
        m = mn;
        __syncthreads();
    }

    if (lane == 0) {
        P.l_tot[h]  = lt;
        P.l_comp[h] = lc;
    }
    const float inv_l = (lt > 0.f) ? (1.f / lt) : 0.f;
    __half* z_out = P.z + h * R_LAYER;
#pragma unroll
    for (int g = 0; g < 6; ++g) {
        const int r = (lane + 32 * g) * 8;
        pf::f16x8 out;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            out[i] = (_Float16)(az[g][i] * inv_l);
        __builtin_memcpy(z_out + r, &out, sizeof(out));
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int d = 2 * (lane + 32 * g);
        P.acc_v[h * HD + d]     = av[2 * g];
        P.acc_v[h * HD + d + 1] = av[2 * g + 1];
    }
}

} // namespace scoria::kvbits
