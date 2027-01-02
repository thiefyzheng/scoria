// Experimental KVBits (arXiv:2612.40502) cross-layer INT4 KV codec for Qwen4-35B-A3B.
// Compresses all NL=10 QSA layers' post-RoPE K+V (10,240 dims/tok = 20 KiB FP16 / 10.63 KiB INT8)
// into a single shared 2,048-byte INT4 code per token (C=4096 signed nibbles + 2-byte fp16 scale),
// keeping SINK=4 attention-sink tokens and WINDOW=128 most recent tokens uncompressed.
//
// Cyclic sector sharding:
//   Each layer reads G_SHARED=256 global coords + B_SECTOR=1280 depth-local ring coords
//   = R_LAYER=1536 coords (768 B/tok/layer — 2.67x below FP16, 1.42x below INT8).
//
// Zero-materialization code-space attention:
//   1. kvbits_project_q:        q_z = (q / sqrt(HD)) @ W_dec_K, q_bias = (q / sqrt(HD)) . mu_K
//   2. kvbits_qsa_attn_partial: dot q_z directly against packed INT4 codes, accumulate acc_z in
//                               code space (plus exact sink/window K,V in fp32)
//   3. kvbits_combine_splits:   merge online-softmax split partials
//   4. kvbits_decode_v:         project acc_z once via W_dec_V, add acc_v + l_comp*mu_V, apply gate
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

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
constexpr int WINDOW        = 128;
constexpr int EXACT_CAP     = SINK + WINDOW; // 132 exact tokens per layer

// Maps local sector word index local_w in [0..LW-1] to global code word index in [0..CW-1].
__host__ __device__ __forceinline__ int sector_word_idx(int layer, int local_w) {
    if (local_w < GW) return local_w;
    return GW + ((layer * SW + (local_w - GW)) % RW);
}

// Maps absolute token index tok to ring slot in [0..EXACT_CAP-1] for sink/recent exact buffers.
__host__ __device__ __forceinline__ int exact_slot(int tok) {
    if (tok < SINK) return tok;
    return SINK + ((tok - SINK) % WINDOW);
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
// 1. Encode & pack: [M][NL][NKV*2*HD] FP16 KV -> z_raw[M][C] -> codes[M][CW] + alpha[M]
// ---------------------------------------------------------------------------

// Grid: (C / 8, M) = (512, M), Block: 256 (8 waves; 1 wave per output coord c).
// W_enc: [NL][R_LAYER][KV_DIM_LAYER] row-major.
// mu_K, mu_V: [NL][NKV*HD].
// kv: [M][NL][KV_DIM_LAYER] FP16 (K[NKV*HD] then V[NKV*HD] per layer).
// z_raw: [M][C] float32.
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

// Grid: M, Block: 256.
// Quantizes z_raw[m][0..C-1] to signed INT4 [-7..7] with per-token fp16 alpha,
// packed offset-binary (u = q + 8) into codes[(tok_base + m)][0..CW-1].
__global__ void __launch_bounds__(256) kvbits_quant_pack(
    const float* __restrict__ z_raw,
    uint32_t*    __restrict__ codes,
    __half*      __restrict__ alpha,
    int          tok_base)
{
    const int m = blockIdx.x;
    const int t = threadIdx.x;
    const float* zr = z_raw + (size_t)m * C;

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
    const int tok = tok_base + m;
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

// ---------------------------------------------------------------------------
// 2. Zero-materialization query fold: q[NH][HD] -> q_z[NH][R_LAYER] + q_bias[NH]
// ---------------------------------------------------------------------------

// Grid: (NH, R_LAYER / 256) = (16, 6), Block: 256.
// q: [NH][HD] float32 (unscaled post-norm/RoPE query).
// q_z: [NH][R_LAYER] float32.
// q_bias: [NH] float32 (dot(q/sqrt(HD), mu_K)).
__global__ void __launch_bounds__(256) kvbits_project_q(
    const float* __restrict__ q,
    CodecLayer   L,
    float*       __restrict__ q_z,
    float*       __restrict__ q_bias)
{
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
// 3. Fused sparse code-space attention (QSA top-512 groups + tail + sink/window)
// ---------------------------------------------------------------------------

// Grid: (NH / 4, S) = (4, S), Block: 192 (6 waves * 32 = 192 words = R_LAYER / 8 exact).
// Handles 4 consecutive query heads sharing one kvh = blockIdx.x >> 1.
__global__ void __launch_bounds__(192) kvbits_qsa_attn_partial(
    const float* __restrict__ q,
    const float* __restrict__ q_z,
    const float* __restrict__ q_bias,
    CodecLayer   L,
    CodeCache    CC,
    const int*   __restrict__ sel_groups,
    const int*   __restrict__ nsel_p,
    const int*   __restrict__ pos_p,
    float*       __restrict__ pm,       // [S][NH]
    float*       __restrict__ pl_tot,   // [S][NH]
    float*       __restrict__ pl_comp,  // [S][NH]
    float*       __restrict__ pacc_z,   // [S][NH][R_LAYER]
    float*       __restrict__ pacc_v)   // [S][NH][HD]
{
    const int t = threadIdx.x;        // 0..191 (1 uint32 word = 8 coords)
    const int lane = t & 31;
    const int wave = t >> 5;          // 0..5
    const int gh0 = blockIdx.x * 4;
    const int kvh = blockIdx.x >> 1;  // 0 for blocks 0,1; 1 for blocks 2,3
    const int split = blockIdx.y;
    const int S = gridDim.y;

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
        if (tok >= SINK && tok < win_start) {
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
            // Exact sink or recent window token
            const int es = exact_slot(tok);
            const size_t ebase = ((size_t)(L.layer * EXACT_CAP + es) * NKV + kvh) * HD;
            if (t < 128) {
                const __half2 kh2 = *reinterpret_cast<const __half2*>(CC.exact_K + ebase + 2 * t);
                const __half2 vh2 = *reinterpret_cast<const __half2*>(CC.exact_V + ebase + 2 * t);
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

    // Store split partials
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

// Grid: (NH, R_LAYER / 256) = (16, 6), Block: 256.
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

// Grid: (NH, HD / 8) = (16, 32), Block: 256 (8 waves; 1 wave per output dim d).
// Coalesced reads across R_LAYER in both W_dec_V[kvh][d][r] and acc_z[gh][r].
__global__ void __launch_bounds__(256) kvbits_decode_v(
    const float* __restrict__ acc_z,
    const float* __restrict__ acc_v,
    const float* __restrict__ l_tot,
    const float* __restrict__ l_comp,
    const float* __restrict__ gate,
    CodecLayer   L,
    float*       __restrict__ out)
{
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

} // namespace scoria::kvbits
