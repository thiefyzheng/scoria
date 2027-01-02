// QSA (indexed sparse attention) decode step, Qwen4-35B-A3B shapes:
//   16 q heads x 256 (q_proj gives query|gate per head), 2 kv heads x 256, rope on the first 64 dims (theta 1e7)
//   indexer: 4 q heads x 128 + 1 k head x 128, groups of 4 tokens, budget 2048 tokens = 512 groups + own tail
// Caches (per layer; K/V fp16, or int8 with a scale per (token, kv head)):
//   K, V        [T][2][256] fp16   (K after k_norm + rope)
//   Ik          [T/4][128] fp16    compressed indexer keys: k_layernorm(mean of 4 raw keys), rope at group start
//   tail        [4][128] f32       raw indexer keys of the open group
// Step for token at position p (n = p + 1 tokens):
//   prep -> index_scores (complete groups) -> select (top 512 groups) -> attn (split) -> combine (+ sigmoid gate)
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace scoria::qsa {

constexpr int NH = 16, NKV = 2, HD = 256, ROT = 64, IH = 4, ID = 128, GS = 4, BUDGET_G = 512;
constexpr int QPROJ = NH * HD * 2, MAXSEL = BUDGET_G * GS + GS - 1;

struct Params {
    const float* q_norm;    // [256]  (1 + w) applied in kernel
    const float* k_norm;    // [256]
    const float* iq_norm;   // [128]
    const float* ik_norm;   // [128]
    const float* inv_freq;  // [32]
};

struct Cache {
    __half* K;      // [T][2][256]   (fp16 cache; null when int8)
    __half* V;      // [T][2][256]
    __half* Ik;     // [T/4][128]    (always in VRAM)
    float* tail;    // [4][128]
    int8_t* K8 = nullptr;   // int8 cache: [T][2][256] (or [cache_g*4][2][256] GPU hot-group cache when streaming)
    int8_t* V8 = nullptr;
    __half* Ks = nullptr;   // [T][2][8]
    __half* Vs = nullptr;
    // Host-RAM KV streaming (active when H_K != nullptr or H_K8 != nullptr): mapped pinned host backing store + GPU cache
    __half* H_K  = nullptr;
    __half* H_V  = nullptr;
    int8_t* H_K8 = nullptr;
    int8_t* H_V8 = nullptr;
    __half* H_Ks = nullptr;
    __half* H_Vs = nullptr;
    int*    tag  = nullptr; // [cache_g] in VRAM (-1 = empty, -2 = busy, >= 0 = resident group id)
    int     cache_mask = 0; // cache_g - 1 (power-of-2 - 1; 0 when not streaming)
};
constexpr int KVG = 32, KVNG = HD / KVG;   // int8 KV scale group

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s = fmaxf(s, red[i]);
    return s;
}

// store one 256-dim k or v head row (one value per thread) into the fp16 or int8 cache (or mapped host store).
// When write_alloc is true (streaming prefill complete group), also mirrors the row into the GPU hot-group cache.
__device__ __forceinline__ void store_kv(const Cache& C, bool is_k, size_t row, float y, float* red,
                                         bool write_alloc = false, size_t cache_row = 0) {
    const int t = threadIdx.x;
    if (!C.K8) {
        const __half yh = __float2half(y);
        if (C.H_K) {
            (is_k ? C.H_K : C.H_V)[row * HD + t] = yh;
            if (write_alloc) (is_k ? C.K : C.V)[cache_row * HD + t] = yh;
        } else {
            (is_k ? C.K : C.V)[row * HD + t] = yh;
        }
        return;
    }
    // one wave = one 32-dim group (block 256 = 8 waves)
    float amax = fabsf(y);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const __half sh = __float2half(amax > 0.f ? amax / 127.f : 1.f);
    const float sc = __half2float(sh);
    const int8_t q = (int8_t)max(-127, min(127, __float2int_rn(y / sc)));
    int8_t* dst8 = C.H_K8 ? (is_k ? C.H_K8 : C.H_V8) : (is_k ? C.K8 : C.V8);
    __half* dsts = C.H_K8 ? (is_k ? C.H_Ks : C.H_Vs) : (is_k ? C.Ks : C.Vs);
    dst8[row * HD + t] = q;
    if (write_alloc) (is_k ? C.K8 : C.V8)[cache_row * HD + t] = q;
    // Coalesce all 8 wave scales (16 bytes) into a single uint4 write (critical over PCIe for mapped host RAM)
    __half* sred = reinterpret_cast<__half*>(red);
    __syncthreads();
    if ((t & 31) == 0) sred[t >> 5] = sh;
    __syncthreads();
    if (t == 0) {
        const uint4 s16 = *reinterpret_cast<const uint4*>(sred);
        *reinterpret_cast<uint4*>(dsts + row * KVNG) = s16;
        if (write_alloc) *reinterpret_cast<uint4*>((is_k ? C.Ks : C.Vs) + cache_row * KVNG) = s16;
    }
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += red[i];
    return s;
}

// rmsnorm (x * (1+w)) over blockDim.x == dim, then 3D interleaved mRoPE (mrope_section [11, 11, 10]) on first 64 dims.
// When pt == ph == pw, this is bit-for-bit identical to 1D RoPE.
__device__ __forceinline__ float norm_rope3(float x, const float* w, int pt, int ph, int pw, const float* inv_freq,
                                            float* buf, float* red) {
    const int t = threadIdx.x, dim = blockDim.x;
    const float ss = block_sum(x * x, red);
    float y = x * rsqrtf(ss / dim + 1e-6f) * (1.f + w[t]);
    buf[t] = y;
    __syncthreads();
    if (t < ROT) {
        const int j = t & 31;
        const int rp = (j % 3 == 1) ? ph : ((j % 3 == 2 && j < 30) ? pw : pt);
        const float ang = (float)rp * inv_freq[j];
        float s, c;
        sincosf(ang, &s, &c);
        const float other = (t < 32) ? -buf[t + 32] : buf[t - 32];
        y = y * c + other * s;
    }
    return y;
}

__device__ __forceinline__ float norm_rope(float x, const float* w, int pos, const float* inv_freq, float* buf,
                                           float* red) {
    return norm_rope3(x, w, pos, pos, pos, inv_freq, buf, red);
}

// rmsnorm (x * (1+w)) over ID=128 dims inside a 256-thread block, then 3D interleaved mRoPE on first 64 dims.
// All 256 threads must participate (t >= ID contribute 0.f to block_sum and hit __syncthreads).
__device__ __forceinline__ float norm_rope3_128(float x, const float* w, int pt, int ph, int pw, const float* inv_freq,
                                                float* buf, float* red) {
    const int t = threadIdx.x;
    const float ss = block_sum(t < ID ? x * x : 0.f, red);
    float y = (t < ID) ? (x * rsqrtf(ss / ID + 1e-6f) * (1.f + w[t])) : 0.f;
    if (t < ID) buf[t] = y;
    __syncthreads();
    if (t < ROT) {
        const int j = t & 31;
        const int rp = (j % 3 == 1) ? ph : ((j % 3 == 2 && j < 30) ? pw : pt);
        const float ang = (float)rp * inv_freq[j];
        float s, c;
        sincosf(ang, &s, &c);
        const float other = (t < 32) ? -buf[t + 32] : buf[t - 32];
        y = y * c + other * s;
    }
    return y;
}

// grid 20, block 256: blocks 0-15 q heads (norm + rope; gate copied), 16-17 k heads (-> K cache), 18-19 v heads.
__global__ void __launch_bounds__(256) prep(const float* __restrict__ qp, const float* __restrict__ kp,
                                            const float* __restrict__ vp, Params P, Cache C, const int* __restrict__ pos_p,
                                            float* __restrict__ qf, float* __restrict__ gate, int xs = 0,
                                            const int* __restrict__ pos3_p = nullptr,
                                            const int* __restrict__ rope_delta_p = nullptr) {
    const int y = blockIdx.y;
    const int pos_first = pos_p[0];
    const int pos_last  = pos_p[gridDim.y - 1];
    {   // token blockIdx.y (batched): inputs + y*xs, pos_p + y, qf/gate + y*NH*HD
        qp += (size_t)y * xs; kp += (size_t)y * xs; vp += (size_t)y * xs; pos_p += y;
        qf += y * NH * HD; gate += y * NH * HD;
    }
    __shared__ float buf[HD], red[8];
    const int pos = *pos_p;
    const int delta = rope_delta_p ? *rope_delta_p : 0;
    const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
    const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
    const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < NH) {
        const float yv = norm_rope3(qp[b * 2 * HD + t], P.q_norm, pt, ph, pw, P.inv_freq, buf, red);
        qf[b * HD + t] = yv;
        gate[b * HD + t] = qp[b * 2 * HD + HD + t];
        return;
    }
    // Write-allocate complete groups into the GPU hot-group cache during contiguous streaming prefill so
    // subsequent cache_fetch_pf / qsa_attn_pf hit VRAM directly without reading newly written KV back over PCIe.
    const int g = pos >> 2;
    const bool streaming = (C.H_K != nullptr || C.H_K8 != nullptr);
    const bool write_alloc = streaming && ((int)gridDim.y >= GS) && (pos_last - pos_first == (int)gridDim.y - 1) &&
                             (g * GS >= pos_first) && (g * GS + GS - 1 <= pos_last) &&
                             (((pos_last >> 2) - (pos_first >> 2)) <= C.cache_mask);
    const int slot = g & C.cache_mask;
    if (b < NH + NKV) {
        const int h = b - NH;
        const float yv = norm_rope3(kp[h * HD + t], P.k_norm, pt, ph, pw, P.inv_freq, buf, red);
        const size_t crow = (size_t)(slot * GS + (pos & (GS - 1))) * NKV + h;
        store_kv(C, true, (size_t)pos * NKV + h, yv, red, write_alloc, crow);
    } else {
        const int h = b - NH - NKV;
        const size_t crow = (size_t)(slot * GS + (pos & (GS - 1))) * NKV + h;
        store_kv(C, false, (size_t)pos * NKV + h, vp[h * HD + t], red, write_alloc, crow);
        if (write_alloc && h == NKV - 1 && (pos & (GS - 1)) == GS - 1 && t == 0) C.tag[slot] = g;
    }
}

// indexer q heads (blocks 0-3) and the indexer key (block 4: tail append, compress on group completion).
// grid 5, block 128.
__global__ void __launch_bounds__(128) prep_index(const float* __restrict__ ip, Params P, Cache C,
                                                  const int* __restrict__ pos_p, float* __restrict__ iq, int xs = 0,
                                                  const int* __restrict__ pos3_p = nullptr,
                                                  const int* __restrict__ rope_delta_p = nullptr) {
    // batched (grid (IH + 1, M)): q heads of token y in block (b, y); the indexer keys of all M tokens in block
    // (IH, 0), in token order (a group completing at slot 3 reads the tail slots the earlier tokens wrote)
    __shared__ float buf[ID], red[4];
    const int b = blockIdx.x, t = threadIdx.x, y = blockIdx.y;
    const int delta = rope_delta_p ? *rope_delta_p : 0;
    if (b < IH) {
        const int pos = pos_p[y];
        const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
        const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
        const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
        iq[y * IH * ID + b * ID + t] = norm_rope3(ip[(size_t)y * xs + b * ID + t], P.iq_norm, pt, ph, pw, P.inv_freq, buf, red);
        return;
    }
    if (y) return;
    for (int j = 0; j < (int)gridDim.y; ++j) {
        const int pos = pos_p[j];
        const float raw = ip[(size_t)j * xs + IH * ID + t];
        const int slot = pos & (GS - 1);
        C.tail[slot * ID + t] = raw;
        if (slot == GS - 1) {  // group complete: compress
            float m = 0.f;
#pragma unroll
            for (int i = 0; i < GS - 1; ++i) m += C.tail[i * ID + t];
            m = (m + raw) * (1.f / GS);
            const int g0 = pos - (GS - 1);
            const int pt = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 0] : (g0 + delta);
            const int ph = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 1] : (g0 + delta);
            const int pw = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 2] : (g0 + delta);
            const float yv = norm_rope3(m, P.ik_norm, pt, ph, pw, P.inv_freq, buf, red);
            C.Ik[(size_t)(pos >> 2) * ID + t] = __float2half(yv);
        }
    }
}

// Fused prep + prep_index: grid (NH + 2*NKV + IH + 1, M) = (25, M), block 256.
//   blocks 0..15:  q heads (norm + rope; gate copied)
//   blocks 16..17: k heads (-> K cache)
//   blocks 18..19: v heads (-> V cache)
//   blocks 20..23: indexer q heads (dim ID=128)
//   block  24:     indexer key (y == 0 loops over all M tokens: tail append, compress on group completion)
__global__ void __launch_bounds__(256) prep_all(const float* __restrict__ qp, const float* __restrict__ kp,
                                                const float* __restrict__ vp, const float* __restrict__ ip,
                                                Params P, Cache C, const int* __restrict__ pos_p,
                                                float* __restrict__ qf, float* __restrict__ gate,
                                                float* __restrict__ iq, int xs = 0,
                                                const int* __restrict__ pos3_p = nullptr,
                                                const int* __restrict__ rope_delta_p = nullptr) {
    __shared__ float buf[HD], red[8];
    const int b = blockIdx.x, t = threadIdx.x, y = blockIdx.y;
    const int delta = rope_delta_p ? *rope_delta_p : 0;
    if (b < NH) {
        const int pos = pos_p[y];
        const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
        const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
        const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
        const float* qpy = qp + (size_t)y * xs;
        const float yv = norm_rope3(qpy[b * 2 * HD + t], P.q_norm, pt, ph, pw, P.inv_freq, buf, red);
        qf[(size_t)y * NH * HD + b * HD + t] = yv;
        gate[(size_t)y * NH * HD + b * HD + t] = qpy[b * 2 * HD + HD + t];
        return;
    }
    if (b < NH + 2 * NKV) {
        const int pos_first = pos_p[0];
        const int pos_last  = pos_p[gridDim.y - 1];
        const int pos = pos_p[y];
        const int g = pos >> 2;
        const bool streaming = (C.H_K != nullptr || C.H_K8 != nullptr);
        const bool write_alloc = streaming && ((int)gridDim.y >= GS) && (pos_last - pos_first == (int)gridDim.y - 1) &&
                                 (g * GS >= pos_first) && (g * GS + GS - 1 <= pos_last) &&
                                 (((pos_last >> 2) - (pos_first >> 2)) <= C.cache_mask);
        const int slot = g & C.cache_mask;
        if (b < NH + NKV) {
            const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
            const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
            const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
            const int h = b - NH;
            const float yv = norm_rope3(kp[(size_t)y * xs + h * HD + t], P.k_norm, pt, ph, pw, P.inv_freq, buf, red);
            const size_t crow = (size_t)(slot * GS + (pos & (GS - 1))) * NKV + h;
            store_kv(C, true, (size_t)pos * NKV + h, yv, red, write_alloc, crow);
        } else {
            const int h = b - NH - NKV;
            const size_t crow = (size_t)(slot * GS + (pos & (GS - 1))) * NKV + h;
            store_kv(C, false, (size_t)pos * NKV + h, vp[(size_t)y * xs + h * HD + t], red, write_alloc, crow);
            if (write_alloc && h == NKV - 1 && (pos & (GS - 1)) == GS - 1 && t == 0) C.tag[slot] = g;
        }
        return;
    }
    const int ib = b - (NH + 2 * NKV);
    if (ib < IH) {
        const int pos = pos_p[y];
        const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
        const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
        const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
        const float raw = (t < ID) ? ip[(size_t)y * xs + ib * ID + t] : 0.f;
        const float yv = norm_rope3_128(raw, P.iq_norm, pt, ph, pw, P.inv_freq, buf, red);
        if (t < ID) iq[(size_t)y * IH * ID + ib * ID + t] = yv;
        return;
    }
    if (y) return;
    for (int j = 0; j < (int)gridDim.y; ++j) {
        const int pos = pos_p[j];
        const float raw = (t < ID) ? ip[(size_t)j * xs + IH * ID + t] : 0.f;
        const int slot = pos & (GS - 1);
        if (t < ID) C.tail[slot * ID + t] = raw;
        if (slot == GS - 1) {  // group complete: compress
            float m = 0.f;
            if (t < ID) {
#pragma unroll
                for (int i = 0; i < GS - 1; ++i) m += C.tail[i * ID + t];
                m = (m + raw) * (1.f / GS);
            }
            const int g0 = pos - (GS - 1);
            const int pt = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 0] : (g0 + delta);
            const int ph = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 1] : (g0 + delta);
            const int pw = (pos3_p && j >= GS - 1) ? pos3_p[(j - (GS - 1)) * 3 + 2] : (g0 + delta);
            const float yv = norm_rope3_128(m, P.ik_norm, pt, ph, pw, P.inv_freq, buf, red);
            if (t < ID) C.Ik[(size_t)(pos >> 2) * ID + t] = __float2half(yv);
        }
    }
}

// KV-only form of prep_all for MTP KV-cache prefill: grid (2 * NKV, M) = (4, M), block 256.
//   blocks 0..1: k heads (norm + rope -> K cache)
//   blocks 2..3: v heads (-> V cache)
// When spill_pos0 >= 0 (compact spill mode), the primary store targets local row (pos - spill_pos0) * NKV + h
// inside the redirected VRAM spill buffer while RoPE and write_alloc still use the true absolute pos.
__global__ void __launch_bounds__(256) prep_kv_only(const float* __restrict__ kp, const float* __restrict__ vp,
                                                    Params P, Cache C, const int* __restrict__ pos_p, int xs,
                                                    int spill_pos0 = -1,
                                                    const int* __restrict__ pos3_p = nullptr,
                                                    const int* __restrict__ rope_delta_p = nullptr) {
    __shared__ float buf[HD], red[8];
    const int b = blockIdx.x, t = threadIdx.x, y = blockIdx.y;
    const int delta = rope_delta_p ? *rope_delta_p : 0;
    const int pos_first = pos_p[0];
    const int pos_last  = pos_p[gridDim.y - 1];
    const int pos = pos_p[y];
    const size_t dst_pos = (spill_pos0 >= 0) ? (size_t)(pos - spill_pos0) : (size_t)pos;
    const int g = pos >> 2;
    const bool streaming = (C.H_K != nullptr || C.H_K8 != nullptr);
    const bool write_alloc = streaming && ((int)gridDim.y >= GS) && (pos_last - pos_first == (int)gridDim.y - 1) &&
                             (g * GS >= pos_first) && (g * GS + GS - 1 <= pos_last) &&
                             (((pos_last >> 2) - (pos_first >> 2)) <= C.cache_mask);
    const int slot = g & C.cache_mask;
    if (b < NKV) {
        const int pt = pos3_p ? pos3_p[y * 3 + 0] : (pos + delta);
        const int ph = pos3_p ? pos3_p[y * 3 + 1] : (pos + delta);
        const int pw = pos3_p ? pos3_p[y * 3 + 2] : (pos + delta);
        const int h = b;
        const float yv = norm_rope3(kp[(size_t)y * xs + h * HD + t], P.k_norm, pt, ph, pw, P.inv_freq, buf, red);
        const size_t crow = (size_t)(slot * GS + (pos & (GS - 1))) * NKV + h;
        store_kv(C, true, dst_pos * NKV + h, yv, red, write_alloc, crow);
    } else {
        const int h = b - NKV;
        const size_t crow = (size_t)(slot * GS + (pos & (GS - 1))) * NKV + h;
        store_kv(C, false, dst_pos * NKV + h, vp[(size_t)y * xs + h * HD + t], red, write_alloc, crow);
        if (write_alloc && h == NKV - 1 && (pos & (GS - 1)) == GS - 1 && t == 0) C.tag[slot] = g;
    }
}

// Parallel form of prep_all's indexer-key block (launch prep_all with grid.x = NH + 2 * NKV + IH to skip it) for M
// contiguous positions pos_p[0] .. pos_p[0] + M - 1: one block per group touched, bit-identical to the serial loop.
// A complete group takes its earlier members from C.tail (written by the previous call) and the rest from ip; the
// trailing partial group's members are written to C.tail afterwards by prep_ik_tail (the first group may read the
// slots it overwrites). grid ((pos_last >> 2) - (pos_first >> 2) + 1), block 256.
template <int IK_OFF = IH * ID>
__global__ void __launch_bounds__(256) prep_ik(const float* __restrict__ ip, Params P, Cache C,
                                               const int* __restrict__ pos_p, int M, int xs,
                                               const int* __restrict__ pos3_p = nullptr,
                                               const int* __restrict__ rope_delta_p = nullptr) {
    __shared__ float buf[HD], red[8];
    const int t = threadIdx.x;
    const int pos_first = pos_p[0], pos_last = pos_first + M - 1;
    const int g = (pos_first >> 2) + blockIdx.x;
    const int g0 = g * GS;
    if (g0 + GS - 1 > pos_last) return;   // incomplete: prep_ik_tail
    const int delta = rope_delta_p ? *rope_delta_p : 0;
    float m = 0.f, raw = 0.f;
    if (t < ID) {
#pragma unroll
        for (int i = 0; i < GS - 1; ++i) {
            const int p = g0 + i;
            m += (p < pos_first) ? C.tail[i * ID + t] : ip[(size_t)(p - pos_first) * xs + IK_OFF + t];
        }
        raw = ip[(size_t)(g0 + GS - 1 - pos_first) * xs + IK_OFF + t];
        m = (m + raw) * (1.f / GS);
    }
    const int j0 = g0 - pos_first;
    const int pt = (pos3_p && j0 >= 0) ? pos3_p[j0 * 3 + 0] : (g0 + delta);
    const int ph = (pos3_p && j0 >= 0) ? pos3_p[j0 * 3 + 1] : (g0 + delta);
    const int pw = (pos3_p && j0 >= 0) ? pos3_p[j0 * 3 + 2] : (g0 + delta);
    const float yv = norm_rope3_128(m, P.ik_norm, pt, ph, pw, P.inv_freq, buf, red);
    if (t < ID) C.Ik[(size_t)g * ID + t] = __float2half(yv);
}
// grid 1, block ID: the trailing partial group's raw indexer keys -> C.tail
template <int IK_OFF = IH * ID>
__global__ void __launch_bounds__(ID) prep_ik_tail(const float* __restrict__ ip, Cache C, const int* __restrict__ pos_p,
                                                   int M, int xs) {
    const int pos_first = pos_p[0], pos_last = pos_first + M - 1;
    if ((pos_last & (GS - 1)) == GS - 1) return;
    for (int p = max(pos_first, pos_last & ~(GS - 1)); p <= pos_last; ++p)
        C.tail[(p & (GS - 1)) * ID + threadIdx.x] = ip[(size_t)(p - pos_first) * xs + IK_OFF + threadIdx.x];
}

// score[g] = sum_h relu(iq_h . Ik[g]) / sqrt(128), g < ng. One wave per group, 8 waves per block.
__global__ void __launch_bounds__(256) index_scores(const float* __restrict__ iq, const __half* __restrict__ Ik,
                                                    const int* __restrict__ pos_p, float* __restrict__ score, int ss = 0) {
    { const int y = blockIdx.y; iq += y * IH * ID; pos_p += y; score += (size_t)y * ss; }
    const int ng = (*pos_p + 1) / GS;   // launch with enough blocks for the max context; extra blocks exit
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= ng) return;
    const __half2* kp = reinterpret_cast<const __half2*>(Ik + (size_t)g * ID) + lane * 2;
    const float2 k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        const float* q = iq + h * ID + lane * 4;
        float d = q[0] * k0.x + q[1] * k0.y + q[2] * k1.x + q[3] * k1.y;
        for (int o = 16; o; o >>= 1) d += __shfl_xor(d, o, 32);
        s += fmaxf(d, 0.f);
    }
    if (lane == 0) score[g] = s * rsqrtf((float)ID);
}

// Multi-query prefill version: loads Ik[g] once and scores up to Q_BLK queries (cuts Ik reads Q_BLK x).
// Grid: ((max_ng + 7) / 8, (M + Q_BLK - 1) / Q_BLK), Block: 256. Bit-exact with index_scores.
template <int Q_BLK = 4>
__global__ void __launch_bounds__(256) index_scores_multiq(const float* __restrict__ iq, const __half* __restrict__ Ik,
                                                           const int* __restrict__ pos_p, float* __restrict__ score,
                                                           int M, int ss) {
    const int y0 = blockIdx.y * Q_BLK;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    int ngs[Q_BLK];
    int bmax = 0;
#pragma unroll
    for (int qi = 0; qi < Q_BLK; ++qi) {
        const int ng = (y0 + qi < M) ? ((pos_p[y0 + qi] + 1) / GS) : 0;
        ngs[qi] = ng;
        if (ng > bmax) bmax = ng;
    }
    if (g >= bmax) return;
    const int lane = threadIdx.x & 31;
    const __half2* kp = reinterpret_cast<const __half2*>(Ik + (size_t)g * ID) + lane * 2;
    const float2 k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
    const float inv_r = rsqrtf((float)ID);
#pragma unroll
    for (int qi = 0; qi < Q_BLK; ++qi) {
        if (g >= ngs[qi]) continue;
        const float* iqy = iq + (size_t)(y0 + qi) * IH * ID;
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const float* q = iqy + h * ID + lane * 4;
            float d = q[0] * k0.x + q[1] * k0.y + q[2] * k1.x + q[3] * k1.y;
            for (int o = 16; o; o >>= 1) d += __shfl_xor(d, o, 32);
            s += fmaxf(d, 0.f);
        }
        if (lane == 0) score[(size_t)(y0 + qi) * ss + g] = s * inv_r;
    }
}

// Graph-safe persistent decode/verify version: 1D grid (min(score_blocks, 512)), block 256.
// Eliminates empty tail blocks at short/mid context and loads Ik[g] once across all M verify queries.
template <int M>
__global__ void __launch_bounds__(256) index_scores_persist_m(const float* __restrict__ iq, const __half* __restrict__ Ik,
                                                              const int* __restrict__ pos_p, float* __restrict__ score,
                                                              int ss) {
    int ngs[M];
    int max_ng = 0;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int ng = (pos_p[m] + 1) / GS;
        ngs[m] = ng;
        if (ng > max_ng) max_ng = ng;
    }
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int stride = gridDim.x * 8;
    const float inv_r = rsqrtf((float)ID);
    for (int g = blockIdx.x * 8 + wave; g < max_ng; g += stride) {
        const __half2* kp = reinterpret_cast<const __half2*>(Ik + (size_t)g * ID) + lane * 2;
        const float2 k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (g >= ngs[m]) continue;
            const float* iqm = iq + (size_t)m * IH * ID;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                const float* q = iqm + h * ID + lane * 4;
                float d = q[0] * k0.x + q[1] * k0.y + q[2] * k1.x + q[3] * k1.y;
                for (int o = 16; o; o >>= 1) d += __shfl_xor(d, o, 32);
                s += fmaxf(d, 0.f);
            }
            if (lane == 0) score[(size_t)m * ss + g] = s * inv_r;
        }
    }
}

// Order-preserving map of float to uint32 (larger float -> larger key).
__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Top-BUDGET_G groups by score (any order), one block of 1024 threads, 4 radix passes of 8 bits.
// sel_groups gets min(ng, 512) group ids; *nsel the count.
__global__ void __launch_bounds__(1024) select_topk(const float* __restrict__ score, const int* __restrict__ pos_p,
                                                    int* __restrict__ sel_groups, int* __restrict__ nsel) {
    const int ng = (*pos_p + 1) / GS;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, want, cnt_gt, cnt_eq;
    const int t = threadIdx.x;
    if (ng <= BUDGET_G) {
        for (int g = t; g < ng; g += blockDim.x) sel_groups[g] = g;
        if (t == 0) *nsel = ng;
        return;
    }
    if (t == 0) { prefix = 0; want = BUDGET_G; }
    __syncthreads();
    uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int g = t; g < ng; g += blockDim.x) {
            const uint32_t k = fkey(score[g]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t == 0) {
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= want) break;
                acc += hist[d];
            }
            want -= acc;
            prefix |= (uint32_t)d << shift;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    // threshold key = prefix: take all keys > prefix, then `want` keys == prefix
    if (t == 0) { cnt_gt = 0; cnt_eq = 0; }
    __syncthreads();
    const uint32_t thr = prefix, need_eq = want;
    const uint32_t n_gt = BUDGET_G - need_eq;
    for (int g = t; g < ng; g += blockDim.x) {
        const uint32_t k = fkey(score[g]);
        if (k > thr) sel_groups[atomicAdd(&cnt_gt, 1u)] = g;
        else if (k == thr) {
            const uint32_t e = atomicAdd(&cnt_eq, 1u);
            if (e < need_eq) sel_groups[n_gt + e] = g;
        }
    }
    if (t == 0) *nsel = BUDGET_G;
}

// select_topk, v2: same result set as select_topk (keys > threshold, then the first `want` equal keys in index order
// is NOT guaranteed: ties at the threshold are taken in atomic order, as before). Keys live in registers (KPT per
// thread, 1024 threads: up to 64K groups = 256K tokens); per-wave histograms avoid the LDS atomic pile-up on the few
// bins the exponent byte occupies; the threshold bin is found with a parallel suffix scan.
template <int KPT = 64>
__global__ void __launch_bounds__(1024) select_topk2(const float* __restrict__ score, const int* __restrict__ pos_p,
                                                     int* __restrict__ sel_groups, int* __restrict__ nsel, int ss = 0) {
    { const int y = blockIdx.y; score += (size_t)y * ss; pos_p += y; sel_groups += y * BUDGET_G; nsel += y; }
    const int ng = (*pos_p + 1) / GS;
    const int t = threadIdx.x, wv = t >> 5;
    if (ng <= BUDGET_G) {
        for (int g = t; g < ng; g += blockDim.x) sel_groups[g] = g;
        if (t == 0) *nsel = ng;
        return;
    }
    __shared__ uint32_t wh[32][256];
    __shared__ uint32_t tot[256];
    __shared__ uint32_t s_prefix, s_want;
    if (ng > KPT * 1024) {
        // Streaming path for > 256K tokens (supports up to 1M+ tokens with the same fast per-wave histogram)
        uint32_t prefix = 0, want = BUDGET_G, mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < 32 * 256; i += 1024) (&wh[0][0])[i] = 0;
            __syncthreads();
            for (int g = t; g < ng; g += 1024) {
                const uint32_t k = fkey(score[g]);
                if ((k & mask) == prefix) atomicAdd(&wh[wv][(k >> shift) & 255], 1u);
            }
            __syncthreads();
            if (t < 256) {
                uint32_t c = 0;
#pragma unroll 8
                for (int w = 0; w < 32; ++w) c += wh[w][t];
                tot[t] = c;
            }
            __syncthreads();
            if (t < 256) {
                uint32_t v = tot[t];
                for (int o = 1; o < 32; o <<= 1) { const uint32_t u = __shfl_down(v, o, 32); if ((t & 31) + o < 32) v += u; }
                wh[0][t] = v;
            }
            __syncthreads();
            if (t < 256) {
                uint32_t v = wh[0][t];
                for (int w = (t >> 5) + 1; w < 8; ++w) v += wh[0][w * 32];
                tot[t] = v;
            }
            __syncthreads();
            if (t < 256) {
                const uint32_t above = t < 255 ? tot[t + 1] : 0u;
                if (tot[t] >= want && above < want) { s_prefix = prefix | ((uint32_t)t << shift); s_want = want - above; }
            }
            __syncthreads();
            prefix = s_prefix; want = s_want;
            mask |= 255u << shift;
            __syncthreads();
        }
        __shared__ uint32_t c_gt, c_eq;
        if (t == 0) { c_gt = 0; c_eq = 0; }
        __syncthreads();
        const uint32_t n_gt = BUDGET_G - want;
        for (int g = t; g < ng; g += 1024) {
            const uint32_t k = fkey(score[g]);
            if (k > prefix) sel_groups[atomicAdd(&c_gt, 1u)] = g;
            else if (k == prefix) {
                const uint32_t e = atomicAdd(&c_eq, 1u);
                if (e < want) sel_groups[n_gt + e] = g;
            }
        }
        if (t == 0) *nsel = BUDGET_G;
        return;
    }
    uint32_t key[KPT];
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int g = t + i * 1024;
        key[i] = g < ng ? fkey(score[g]) : 0u;   // 0 sorts below every real key (fkey(x) >= 0x007fffff)
    }
    uint32_t prefix = 0, want = BUDGET_G, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 32 * 256; i += 1024) (&wh[0][0])[i] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < KPT; ++i)
            if (t + i * 1024 < ng && (key[i] & mask) == prefix) atomicAdd(&wh[wv][(key[i] >> shift) & 255], 1u);
        __syncthreads();
        if (t < 256) {
            uint32_t c = 0;
#pragma unroll 8
            for (int w = 0; w < 32; ++w) c += wh[w][t];
            tot[t] = c;
        }
        __syncthreads();
        // suffix sums over bins (inclusive, from 255 down): bins > d hold suf[d+1]
        if (t < 256) {
            uint32_t v = tot[t];
            // wave-level inclusive suffix scan in 8 waves of 32 bins, then add higher waves' totals
            for (int o = 1; o < 32; o <<= 1) { const uint32_t u = __shfl_down(v, o, 32); if ((t & 31) + o < 32) v += u; }
            wh[0][t] = v;   // reuse: per-wave suffix
        }
        __syncthreads();
        if (t < 256) {
            uint32_t v = wh[0][t];
            for (int w = (t >> 5) + 1; w < 8; ++w) v += wh[0][w * 32];
            tot[t] = v;     // tot[d] = number of candidates with digit >= d
        }
        __syncthreads();
        // threshold digit d: tot[d] >= want and tot[d+1] < want (unique)
        if (t < 256) {
            const uint32_t above = t < 255 ? tot[t + 1] : 0u;
            if (tot[t] >= want && above < want) { s_prefix = prefix | ((uint32_t)t << shift); s_want = want - above; }
        }
        __syncthreads();
        prefix = s_prefix; want = s_want;
        mask |= 255u << shift;
        __syncthreads();
    }
    // deterministic compaction: exclusive block scan of per-thread counts (keys > threshold, keys == threshold);
    // order is (thread, slot) — fixed, so attention sums in the same order every run
    uint32_t ngt = 0, neq = 0;
#pragma unroll
    for (int i = 0; i < KPT; ++i)
        if (t + i * 1024 < ng) { ngt += key[i] > prefix; neq += key[i] == prefix; }
    uint32_t pack = (ngt << 16) | neq, incl = pack;   // both counts < 65536
    const int lane = t & 31;
    for (int o = 1; o < 32; o <<= 1) { const uint32_t u = __shfl_up(incl, o, 32); if (lane >= o) incl += u; }
    if (lane == 31) tot[wv] = incl;
    __syncthreads();
    if (t < 32) {
        uint32_t v = tot[t];
        for (int o = 1; o < 32; o <<= 1) { const uint32_t u = __shfl_up(v, o, 32); if (t >= o) v += u; }
        tot[t] = v;   // inclusive over waves
    }
    __syncthreads();
    const uint32_t excl = incl - pack + (wv ? tot[wv - 1] : 0u);
    uint32_t pg = excl >> 16, pe = excl & 0xffff;
    const uint32_t n_gt = BUDGET_G - want;
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int g = t + i * 1024;
        if (g >= ng) continue;
        if (key[i] > prefix) sel_groups[pg++] = g;
        else if (key[i] == prefix) { if (pe < want) sel_groups[n_gt + pe] = g; ++pe; }
    }
    if (t == 0) *nsel = BUDGET_G;
}

inline void launch_select_topk2(int max_ng, int M, const float* score, const int* pos_p,
                                int* sel_groups, int* nsel, int ss, hipStream_t st = 0) {
    if (max_ng <= 8192)
        select_topk2<8><<<dim3(1, M), 1024, 0, st>>>(score, pos_p, sel_groups, nsel, ss);
    else if (max_ng <= 16384)
        select_topk2<16><<<dim3(1, M), 1024, 0, st>>>(score, pos_p, sel_groups, nsel, ss);
    else if (max_ng <= 32768)
        select_topk2<32><<<dim3(1, M), 1024, 0, st>>>(score, pos_p, sel_groups, nsel, ss);
    else
        select_topk2<64><<<dim3(1, M), 1024, 0, st>>>(score, pos_p, sel_groups, nsel, ss);
}
// Grid: (BUDGET_G, M), Block: 256. 98%+ of blocks hit C.tag[slot] == g and exit in 1 instruction.
// Uses atomicExch(-2) to guarantee race-free fills even if two selected groups collide on the same slot.
__global__ void __launch_bounds__(256) cache_fetch(Cache C, const int* __restrict__ sel_groups,
                                                   const int* __restrict__ nsel) {
    const int b = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    if (b >= nsel[m]) return;
    const int g = sel_groups[m * BUDGET_G + b];
    const int slot = g & C.cache_mask;
    __shared__ int claimed;
    if (t == 0) {
        int cur = __hip_atomic_load(&C.tag[slot], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (cur == g || cur == -2) claimed = 0;
        else claimed = (atomicCAS(&C.tag[slot], cur, -2) == cur) ? 1 : 0;
    }
    __syncthreads();
    if (!claimed) return;
    // Copy 4 tokens x 2 KV heads = 8 rows:
    //   FP16: 8*256*2B = 4096B K, 4096B V (256 threads x uint4 = 4096B per pass)
    //   INT8: 8*256*1B = 2048B K8, 2048B V8 (256 threads x uint2 = 2048B) + 64 __half Ks/Vs
    const size_t src_r0 = (size_t)g * GS * NKV;
    const size_t dst_r0 = (size_t)slot * GS * NKV;
    if (C.H_K) {
        reinterpret_cast<uint4*>(C.K + dst_r0 * HD)[t] = reinterpret_cast<const uint4*>(C.H_K + src_r0 * HD)[t];
        reinterpret_cast<uint4*>(C.V + dst_r0 * HD)[t] = reinterpret_cast<const uint4*>(C.H_V + src_r0 * HD)[t];
    } else {
        reinterpret_cast<uint2*>(C.K8 + dst_r0 * HD)[t] = reinterpret_cast<const uint2*>(C.H_K8 + src_r0 * HD)[t];
        reinterpret_cast<uint2*>(C.V8 + dst_r0 * HD)[t] = reinterpret_cast<const uint2*>(C.H_V8 + src_r0 * HD)[t];
        if (t < GS * NKV * KVNG) {
            C.Ks[dst_r0 * KVNG + t] = C.H_Ks[src_r0 * KVNG + t];
            C.Vs[dst_r0 * KVNG + t] = C.H_Vs[src_r0 * KVNG + t];
        }
    }
    __threadfence();
    __syncthreads();
    if (t == 0) __hip_atomic_store(&C.tag[slot], g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// Prefill version of cache_fetch: grid (min(M, 256)), block 256.
// Each block checks 512 selected groups per token m with coalesced loads and skips the entire token
// in 1 __syncthreads_or when all groups are already hot in VRAM; misses are compacted and fetched cooperatively.
__global__ void __launch_bounds__(256) cache_fetch_pf(Cache C, const int* __restrict__ sel_groups,
                                                      const int* __restrict__ nsel, int M) {
    const int t = threadIdx.x;
    __shared__ int miss_g[BUDGET_G];
    __shared__ int n_miss, claimed;
    for (int m = blockIdx.x; m < M; m += gridDim.x) {
        const int ns = nsel[m];
        const int* sg = sel_groups + (size_t)m * BUDGET_G;
        const int g0 = (t < ns) ? sg[t] : -1;
        const int g1 = (t + 256 < ns) ? sg[t + 256] : -1;
        const bool m0 = (g0 >= 0) &&
            (__hip_atomic_load(&C.tag[g0 & C.cache_mask], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != g0);
        const bool m1 = (g1 >= 0) &&
            (__hip_atomic_load(&C.tag[g1 & C.cache_mask], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != g1);
        if (!__syncthreads_or(m0 || m1)) continue;
        if (t == 0) n_miss = 0;
        __syncthreads();
        if (m0) miss_g[atomicAdd(&n_miss, 1)] = g0;
        if (m1) miss_g[atomicAdd(&n_miss, 1)] = g1;
        __syncthreads();
        const int nm = n_miss;
        for (int i = 0; i < nm; ++i) {
            const int g = miss_g[i];
            const int slot = g & C.cache_mask;
            if (t == 0) {
                int cur = __hip_atomic_load(&C.tag[slot], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (cur == g || cur == -2) claimed = 0;
                else claimed = (atomicCAS(&C.tag[slot], cur, -2) == cur) ? 1 : 0;
            }
            __syncthreads();
            const int c = claimed;
            __syncthreads();
            if (!c) continue;
            const size_t src_r0 = (size_t)g * GS * NKV;
            const size_t dst_r0 = (size_t)slot * GS * NKV;
            if (C.H_K) {
                reinterpret_cast<uint4*>(C.K + dst_r0 * HD)[t] = reinterpret_cast<const uint4*>(C.H_K + src_r0 * HD)[t];
                reinterpret_cast<uint4*>(C.V + dst_r0 * HD)[t] = reinterpret_cast<const uint4*>(C.H_V + src_r0 * HD)[t];
            } else {
                reinterpret_cast<uint2*>(C.K8 + dst_r0 * HD)[t] = reinterpret_cast<const uint2*>(C.H_K8 + src_r0 * HD)[t];
                reinterpret_cast<uint2*>(C.V8 + dst_r0 * HD)[t] = reinterpret_cast<const uint2*>(C.H_V8 + src_r0 * HD)[t];
                if (t < GS * NKV * KVNG) {
                    C.Ks[dst_r0 * KVNG + t] = C.H_Ks[src_r0 * KVNG + t];
                    C.Vs[dst_r0 * KVNG + t] = C.H_Vs[src_r0 * KVNG + t];
                }
            }
            __threadfence();
            __syncthreads();
            if (t == 0) __hip_atomic_store(&C.tag[slot], g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Sparse attention over the selected groups' tokens + the open group's tokens (4*ng .. pos).
// grid (NKV, S), block 256 = 8 waves; wave handles tokens j = wave, wave+8, ... of its block's slice.
// Lane owns 8 dims of the 256; the 8 q heads of the kv head are in registers.
// Partial results: m[S][NH], l[S][NH], acc[S][NH][256].
template <bool I8 = false>
__global__ void __launch_bounds__(256) attn_partial(const float* __restrict__ qf, Cache C,
                                                    const int* __restrict__ sel_groups, const int* __restrict__ nsel,
                                                    const int* __restrict__ pos_p, float* __restrict__ pm,
                                                    float* __restrict__ pl, float* __restrict__ pacc) {
    {   // token blockIdx.z (batched)
        const int z = blockIdx.z, S = gridDim.y;
        qf += z * NH * HD; sel_groups += z * BUDGET_G; nsel += z; pos_p += z;
        pm += z * S * NH; pl += z * S * NH; pacc += (size_t)z * S * NH * HD;
    }
    const int pos = *pos_p, ng = (pos + 1) / GS;
    constexpr int QH = NH / NKV;  // 8
    __shared__ float sm[8][QH], sl[8][QH];
    __shared__ float sacc[QH][HD];
    const int kvh = blockIdx.x, split = blockIdx.y, S = gridDim.y;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int n_sel_tok = *nsel * GS, n_tail = pos + 1 - ng * GS, total = n_sel_tok + n_tail;
    const int per = (total + S - 1) / S, j0 = split * per, j1 = min(total, j0 + per);
    float q[QH][8];
#pragma unroll
    for (int h = 0; h < QH; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[h][i] = qf[(kvh * QH + h) * HD + lane * 8 + i] * (1.f / 16.f);  // 256^-0.5
    float m[QH], l[QH], acc[QH][8];
#pragma unroll
    for (int h = 0; h < QH; ++h) { m[h] = -INFINITY; l[h] = 0.f; for (int i = 0; i < 8; ++i) acc[h][i] = 0.f; }
    for (int j = j0 + wave; j < j1; j += 8) {
        const int tok = (j < n_sel_tok) ? sel_groups[j >> 2] * GS + (j & 3) : ng * GS + (j - n_sel_tok);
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
            const float ks = __half2float(ksp[r * KVNG + lane / 4]), vs = __half2float(vsp[r * KVNG + lane / 4]);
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
            const float mn = fmaxf(m[h], d), sc = __expf(m[h] - mn), p = __expf(d - mn);
            l[h] = l[h] * sc + p;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = acc[h][i] * sc + p * vf[i];
            m[h] = mn;
        }
    }
    // combine the 8 waves
    if (lane == 0)
#pragma unroll
        for (int h = 0; h < QH; ++h) { sm[wave][h] = m[h]; sl[wave][h] = l[h]; }
    for (int i = threadIdx.x; i < QH * HD; i += blockDim.x) (&sacc[0][0])[i] = 0.f;
    __syncthreads();
    float M[QH];
#pragma unroll
    for (int h = 0; h < QH; ++h) {
        M[h] = -INFINITY;
        for (int w = 0; w < 8; ++w) M[h] = fmaxf(M[h], sm[w][h]);
    }
    for (int w = 0; w < 8; ++w) {
        if (w == wave) {
#pragma unroll
            for (int h = 0; h < QH; ++h) {
                const float sc = (m[h] == -INFINITY) ? 0.f : __expf(m[h] - M[h]);
#pragma unroll
                for (int i = 0; i < 8; ++i) sacc[h][lane * 8 + i] += acc[h][i] * sc;
            }
        }
        __syncthreads();
    }
    const int base = (split * NKV + kvh) * QH;
    for (int i = threadIdx.x; i < QH * HD; i += blockDim.x) pacc[(size_t)base * HD + i] = (&sacc[0][0])[i];
    if (threadIdx.x < QH) {
        const int h = threadIdx.x;
        float L = 0.f;
        for (int w = 0; w < 8; ++w) L += (sm[w][h] == -INFINITY) ? 0.f : sl[w][h] * __expf(sm[w][h] - M[h]);
        pm[base + h] = M[h];
        pl[base + h] = L;
    }
}

// out[h*256+d] = (sum_s e^{m_s-M} acc_s) / (sum_s e^{m_s-M} l_s) * sigmoid(gate). grid NH, block 256.
__global__ void __launch_bounds__(256) attn_combine(const float* __restrict__ pm, const float* __restrict__ pl,
                                                    const float* __restrict__ pacc, int S,
                                                    const float* __restrict__ gate, float* __restrict__ out, int os = 0) {
    {   // token blockIdx.y (batched)
        const int y = blockIdx.y;
        pm += y * S * NH; pl += y * S * NH; pacc += (size_t)y * S * NH * HD; gate += y * NH * HD; out += (size_t)y * os;
    }
    constexpr int QH = NH / NKV;
    const int h = blockIdx.x, d = threadIdx.x, kvh = h / QH, hh = h % QH;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pm[(s * NKV + kvh) * QH + hh]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const int base = (s * NKV + kvh) * QH + hh;
        const float m = pm[base];
        if (m == -INFINITY) continue;
        const float sc = __expf(m - M);
        L += pl[base] * sc;
        a += pacc[(size_t)base * HD + d] * sc;
    }
    const float g = gate[h * HD + d];
    out[h * HD + d] = a / L / (1.f + __expf(-g));
}

}  // namespace scoria::qsa
