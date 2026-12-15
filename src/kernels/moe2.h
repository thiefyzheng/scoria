// Fused MoE decode block (3 launches instead of 9):
//   route   : router logits (+ shared_expert_gate row) and, in the last block to finish, top-8 + softmax + sigmoid gate
//   gateup  : routed experts' gate|up (q4g32, x read as f32) -> eh = silu(g)*u (f16), and in extra blocks the shared
//             expert's fused gate|up GEMV (i8g64) -> sgu (f32)
//   down    : a wave per output row over all 8 routed experts + the shared expert (activation applied on load),
//             weighted by the router / sigmoid gate: out[n] = sum_s w_s * down_s[n].h_s + sgate * shdown[n].silu(g)*u
#pragma once
#include <stdexcept>
#include <string>
#include <type_traits>
#include "moe.h"
#include "gemv.h"
#include "gemv_m.h"

namespace scoria::moe2 {
using namespace scoria::moe;

// top-8 over 256 logits in one wave: lane l holds logits[8l..8l+7]; ties -> lower index (matches router_topk).
__device__ __forceinline__ void topk8_wave(const float* __restrict__ logits, int* __restrict__ ids,
                                           float* __restrict__ w, float* __restrict__ sgate) {
    const int lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __hip_atomic_load(logits + 8 * lane + j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    float sel[8];
    int sid[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float m = v[0];
        int mi = 8 * lane;
#pragma unroll
        for (int j = 1; j < 8; ++j) if (v[j] > m) { m = v[j]; mi = 8 * lane + j; }
        for (int o = 16; o; o >>= 1) {
            const float om = __shfl_xor(m, o, 32);
            const int oi = __shfl_xor(mi, o, 32);
            if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
        }
        sel[k] = m; sid[k] = mi;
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
        for (int k = 0; k < 8; ++k) { ids[k] = sid[k]; w[k] = __expf(sel[k] - sel[0]) / z; }
        *sgate = 1.f / (1.f + __expf(-__hip_atomic_load(logits + 256, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)));
    }
}

// Router block bx of nb (block 256: a wave per row; rows 0-255 router, row 256 shared_expert_gate). cnt:
// zero-initialised int, left at zero again by the last block, which runs top-8 + softmax + sigmoid gate.
// WAIT: the block loads its weight rows, then calls wait() before it reads x (the fused hc mix + route kernel).
constexpr int ROUTE_BLOCKS = 33;
template <bool WAIT, class Wait>
__device__ __forceinline__ void route_body(int bx, int nb, const __hip_bfloat16* __restrict__ Wr,
                                           const __hip_bfloat16* __restrict__ Wsg, const float* __restrict__ x,
                                           float* __restrict__ logits, int* __restrict__ cnt, int* __restrict__ ids,
                                           float* __restrict__ w, float* __restrict__ sgate, Wait wait) {
    const int lane = threadIdx.x & 31, row = bx * 8 + (threadIdx.x >> 5);
    const bool act = threadIdx.x < 256 && row <= 256;
    uint4 v[H / 256];
    if (act) {
        const __hip_bfloat16* wr = row < 256 ? Wr + (size_t)row * H : Wsg;
#pragma unroll
        for (int i = 0; i < H / 256; ++i) v[i] = *reinterpret_cast<const uint4*>(wr + i * 256 + lane * 8);
    }
    if (WAIT) wait();
    if (act) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < H / 256; ++i) {
            const int k = i * 256 + lane * 8;
            const float4 x0 = *reinterpret_cast<const float4*>(x + k), x1 = *reinterpret_cast<const float4*>(x + k + 4);
            const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            const float xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                a += __uint_as_float(u[j] << 16) * xx[2 * j] + __uint_as_float(u[j] & 0xffff0000u) * xx[2 * j + 1];
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) logits[row] = a;
    }
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1) == nb - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) topk8_wave(logits, ids, w, sgate);
    if (threadIdx.x == 0) *cnt = 0;
}

struct NoWaitR { __device__ void operator()() const {} };

// grid 33 (x tokens on y), block 256.
__global__ void __launch_bounds__(256) route(const __hip_bfloat16* __restrict__ Wr, const __hip_bfloat16* __restrict__ Wsg,
                                             const float* __restrict__ x, float* __restrict__ logits, int* __restrict__ cnt,
                                             int* __restrict__ ids, float* __restrict__ w, float* __restrict__ sgate) {
    // token blockIdx.y (batched): x + y*H, logits + y*264, cnt + y, ids/w + y*8, sgate + y
    const int y = blockIdx.y;
    x += (size_t)y * H; logits += 264 * y; cnt += y; ids += 8 * y; w += 8 * y; sgate += y;
    route_body<false>(blockIdx.x, gridDim.x, Wr, Wsg, x, logits, cnt, ids, w, sgate, NoWaitR{});
}

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
// dot of 32 int4 codes (16 bytes, low nibble first, u = q + 8) against 32 activations given as 16 fp16 pairs in
// nibble-pair order: x2[4w + k] = (x[8w + k], x[8w + k + 4]). A (code k, code k+4) pair becomes two fp16
// 1024 + u via the 0x6400 exponent trick, minus 1032 gives q exactly; v_dot2_f32_f16 accumulates in f32.
__device__ __forceinline__ float dot32h(const v4i_t c, const h2_t* x2) {
    float acc = 0.f;
    const h2_t off = {(_Float16)1032.f, (_Float16)1032.f};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = (uint32_t)c[w];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b = ((u >> (4 * k)) & 0x000f000fu) | 0x64006400u;
            h2_t q;
            __builtin_memcpy(&q, &b, 4);
            acc = __builtin_amdgcn_fdot2(q - off, x2[4 * w + k], acc, false);
        }
    }
    return acc;
}

// q5 variant of dot32h: 32 codes = 16 bytes of low nibbles + 32 high bits (bit e = element e); u = q + 16.
__device__ __forceinline__ float dot32h5(const v4i_t c, uint32_t hb, const h2_t* x2) {
    float acc = 0.f;
    const h2_t off = {(_Float16)1040.f, (_Float16)1040.f};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = (uint32_t)c[w], h8 = hb >> (8 * w);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b = ((u >> (4 * k)) & 0x000f000fu) | ((h8 >> k) & 1u) << 4 | ((h8 >> (k + 4)) & 1u) << 20 | 0x64006400u;
            h2_t q;
            __builtin_memcpy(&q, &b, 4);
            acc = __builtin_amdgcn_fdot2(q - off, x2[4 * w + k], acc, false);
        }
    }
    return acc;
}

// q5 dot against 32 f32 activations (LDS)
__device__ __forceinline__ float dot32f5(const v4i_t c, uint32_t hb, const float* x) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = (uint32_t)c[w];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            a += (float)((int)(((u >> (4 * j)) & 15u) | ((hb >> (8 * w + j)) & 1u) << 4) - 16) * x[w * 8 + j];
    }
    return a;
}

// Expert weight views. q4g32: codes [rows][H/2], scales [rows][H/32]; q5g64: + hbits [rows][K/8], scales [rows][K/64].
// `stride` = rows per expert (2F for the merged gate|up tensor, F when gate and up are separate tensors).
// K-quants (llama.cpp Q4_K / Q5_K / Q6_K, repacked; see scoria_pack.py): codes as q4g32, hd = 16-byte superblock
// headers, hb = high bit plane(s), d = q6k's f16 superblock scale.
struct EW { const uint8_t* c; const uint8_t* hb; const __half* s; int stride; const uint8_t* hd = nullptr;
            const __half* d = nullptr; const float* rd = nullptr; };

// Expert weight formats. The kernels below are templated on one per tensor; a chunk is 32 consecutive weights of a row.
enum : int { FQ4 = 0, FQ5 = 1, FK4 = 2, FK5 = 3, FK6 = 4, FI5K = 5, FI5S = 6 };

// ik_llama.cpp IQ5_K / IQ5_KS (scoria_pack.py iq_repack): a 5-bit index u per weight into the non-linear int8 grid
// IQ5NL (+2 when the sub-block's extra bit is set). Kernels that use them first fill the LDS table iq5_tab with the
// grid's values for every pair of indices (entry e * 1024 + a + 32 b = {grid[a] + 2e, grid[b] + 2e}), so a pair of
// weights costs one LDS read; then __syncthreads.
template <int... Fs> constexpr bool uses_iq5 = ((Fs == FI5K || Fs == FI5S) || ...);
// Decode kernels read single values from iq5_t16 (64 f16: entry 32e + u; one entry per LDS bank, so no bank conflicts,
// at two reads per pair) rather than the 2048-entry pair table. Measured (moe2_cold, all IQ5_KS), single vs pairs:
// gate/up 18.6 vs 20.5 us/layer; 1-token down 17.9 vs 17.5; MTP-verify down_m 24.4 / 33.1 / 41.0 vs 31.0 / 42.0 / 52.4 at
// M = 2 / 3 / 4. Verify dominates when serving with MTP, so single values everywhere.
// SCORIA_IQ5_T16=0 / 1: pairs everywhere / single values for K = 2048 only (pairs for down).
#ifndef SCORIA_IQ5_T16
#define SCORIA_IQ5_T16 2
#endif
template <int K> constexpr bool IQ5_T16 = SCORIA_IQ5_T16 == 2 || (SCORIA_IQ5_T16 == 1 && K == 2048);
__shared__ _Float16 __attribute__((ext_vector_type(2))) iq5_tab[2048];
__shared__ _Float16 iq5_t16[64];
template <bool PAIRS = true>
__device__ __forceinline__ void iq5_fill() {
    constexpr int8_t g[32] = {-126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
                              -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121};
    const int n = blockDim.x * blockDim.y, t = threadIdx.x + blockDim.x * threadIdx.y;
    if constexpr (PAIRS) {
        for (int i = t; i < 2048; i += n) {
            const int e2 = 2 * (i >> 10);
            iq5_tab[i] = {(_Float16)(float)(g[i & 31] + e2), (_Float16)(float)(g[(i >> 5) & 31] + e2)};
        }
    } else if (t < 64) {   // one pass: blocks have >= 64 threads (a strided loop here cost 1.4% decode on IQ5 packs)
        iq5_t16[t] = (_Float16)(float)(g[t & 31] + 2 * (t >> 5));
    }
}
// what a decode kernel over rows of K weights fills, and the table offset of the extra bit
template <int K> __device__ __forceinline__ void iq5_fill_dec() { iq5_fill<!IQ5_T16<K>>(); }
template <int K> constexpr int IQ5_EOFF = IQ5_T16<K> ? 32 : 1024;

// K-quant dot helpers: word w of codes (8 low nibbles) with up to two high-bit planes (8 bits each, already shifted to
// the word) against 4 activation pairs; u = 1024 + code via the exponent trick, minus OFF.
template <int OFF, int NH>
__device__ __forceinline__ float dotw(uint32_t u, uint32_t h0, uint32_t h1, const h2_t* x4, float acc) {
    const h2_t off = {(_Float16)(float)OFF, (_Float16)(float)OFF};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t b = ((u >> (4 * k)) & 0x000f000fu) | 0x64006400u;
        if constexpr (NH >= 1) b |= ((h0 >> k) & 1u) << 4 | ((h0 >> (k + 4)) & 1u) << 20;
        if constexpr (NH >= 2) b |= ((h1 >> k) & 1u) << 5 | ((h1 >> (k + 4)) & 1u) << 21;
        h2_t q;
        __builtin_memcpy(&q, &b, 4);
        acc = __builtin_amdgcn_fdot2(q - off, x4[k], acc, false);
    }
    return acc;
}

// sum of a chunk's 32 activations (16 pairs), for the K-quants' min term
__device__ __forceinline__ float xsum32(const h2_t* x2) {
    const h2_t one = {(_Float16)1.f, (_Float16)1.f};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) a = __builtin_amdgcn_fdot2(x2[i], one, a, false);
    return a;
}

// One chunk of a row: load(w, row, g) reads chunk g of row `row` (K weights per row); dot(x2, xs) is its dot with the
// chunk's 32 activations (16 pairs, xs = their sum), scales applied; dotp(pre, ...) = pre * scale * dot in the order
// the q4g32 / q5g64 kernels always used (bit-identical to them).
template <int FMT, int K> struct Ck;
template <int K> struct Ck<FQ4, K> {
    static constexpr bool XS = false;
    v4i_t c; __half s;
    __device__ __forceinline__ void load(const EW& w, size_t row, int g) {
        c = ld_nt(w.c + row * (K / 2) + g * 16); s = w.s[row * (K / 32) + g];
    }
    __device__ __forceinline__ float dot(const h2_t* x, float) const { return dot32h(c, x) * __half2float(s); }
    __device__ __forceinline__ float dotp(float p, const h2_t* x, float) const { return p * __half2float(s) * dot32h(c, x); }
};
template <int K> struct Ck<FQ5, K> {
    static constexpr bool XS = false;
    v4i_t c; uint32_t h; __half s;
    __device__ __forceinline__ void load(const EW& w, size_t row, int g) {
        c = ld_nt(w.c + row * (K / 2) + g * 16); s = w.s[row * (K / 64) + (g >> 1)];
        h = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
    }
    __device__ __forceinline__ float dot(const h2_t* x, float) const { return dot32h5(c, h, x) * __half2float(s); }
    __device__ __forceinline__ float dotp(float p, const h2_t* x, float) const { return p * __half2float(s) * dot32h5(c, h, x); }
};
// q4k / q5k: w = d*sc[j]*u - dmin*m[j], j = g % 8; header = f16 d, f16 dmin, 12 bytes of packed 6-bit sc / m
template <int FMT, int K> struct CkK {
    static constexpr bool XS = true;
    v4i_t c; uint32_t h; float a, m;
    __device__ __forceinline__ void load(const EW& w, size_t row, int g) {
        c = ld_nt(w.c + row * (K / 2) + g * 16);
        if constexpr (FMT == FK5) h = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
        const uint4 hd = *reinterpret_cast<const uint4*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
        const int j = g & 7;
        // bytes q[0..11] = hd.y, hd.z, hd.w; for j < 4: sc = q[j] & 63, m = q[j+4] & 63;
        // j >= 4: sc = (q[j+4] & 15) | (q[j-4] >> 6) << 4, m = (q[j+4] >> 4) | (q[j] >> 6) << 4
        const int sh = 8 * (j & 3);
        const uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
        uint32_t sc, mn;
        if (j < 4) { sc = b0 & 63u; mn = b1 & 63u; }
        else { sc = (b2 & 15u) | (b0 >> 6) << 4; mn = (b2 >> 4) | (b1 >> 6) << 4; }
        __half dh, dm;
        const uint16_t xd = hd.x & 0xffffu, xm = hd.x >> 16;
        __builtin_memcpy(&dh, &xd, 2); __builtin_memcpy(&dm, &xm, 2);
        a = __half2float(dh) * (float)sc; m = __half2float(dm) * (float)mn;
    }
    __device__ __forceinline__ float dot(const h2_t* x, float xs) const {
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) acc = dotw<1024, FMT == FK5 ? 1 : 0>((uint32_t)c[w], h >> (8 * w), 0, x + 4 * w, acc);
        return a * acc - m * xs;
    }
    __device__ __forceinline__ float dotp(float p, const h2_t* x, float xs) const { return p * dot(x, xs); }
};
template <int K> struct Ck<FK4, K> : CkK<FK4, K> {};
template <int K> struct Ck<FK5, K> : CkK<FK5, K> {};
// q6k: w = d * sc[2j + (e >= 16)] * (u - 32), u 6 bits (low nibble + two high-bit planes); 16 int8 scales per header
template <int K> struct Ck<FK6, K> {
    static constexpr bool XS = false;
    v4i_t c; uint32_t h0, h1; float a0, a1;
    __device__ __forceinline__ void load(const EW& w, size_t row, int g) {
        c = ld_nt(w.c + row * (K / 2) + g * 16);
        const uint2 hb = reinterpret_cast<const uint2*>(w.hb + row * (K / 4))[g];
        h0 = hb.x; h1 = hb.y;
        const size_t sb = row * (K / 256) + (g >> 3);
        const uint16_t sc = *reinterpret_cast<const uint16_t*>(w.hd + sb * 16 + 2 * (g & 7));
        const float d = __half2float(w.d[sb]);
        a0 = d * (float)(int8_t)(sc & 255u); a1 = d * (float)(int8_t)(sc >> 8);
    }
    __device__ __forceinline__ float dot(const h2_t* x, float) const {
        float lo = dotw<1056, 2>((uint32_t)c[0], h0, h1, x, 0.f);
        lo = dotw<1056, 2>((uint32_t)c[1], h0 >> 8, h1 >> 8, x + 4, lo);
        float hi = dotw<1056, 2>((uint32_t)c[2], h0 >> 16, h1 >> 16, x + 8, 0.f);
        hi = dotw<1056, 2>((uint32_t)c[3], h0 >> 24, h1 >> 24, x + 12, hi);
        return a0 * lo + a1 * hi;
    }
    __device__ __forceinline__ float dotp(float p, const h2_t* x, float xs) const { return p * dot(x, xs); }
};

// iq5 dot of word w's 8 weights (indices: nibbles + bit planes h8) against 4 activation pairs, table t (iq5_tab + e)
template <bool T16>
__device__ __forceinline__ float dot_iq5w(uint32_t u, uint32_t h8, const h2_t* x4, int e, float acc) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t i0 = ((u >> (4 * k)) & 15u) | ((h8 >> k) & 1u) << 4;
        const uint32_t i1 = ((u >> (4 * k + 16)) & 15u) | ((h8 >> (k + 4)) & 1u) << 4;
        h2_t q;
        if constexpr (T16) q = h2_t{iq5_t16[e + i0], iq5_t16[e + i1]};
        else q = iq5_tab[e + (i0 | i1 << 5)];
        acc = __builtin_amdgcn_fdot2(q, x4[k], acc, false);
    }
    return acc;
}
// dot_iq5w's 4 weight pairs, decoded (q4[k] is what dot_iq5w multiplies with x4[k])
template <bool T16>
__device__ __forceinline__ void iq5_dec8(uint32_t u, uint32_t h8, int e, h2_t* q4) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t i0 = ((u >> (4 * k)) & 15u) | ((h8 >> k) & 1u) << 4;
        const uint32_t i1 = ((u >> (4 * k + 16)) & 15u) | ((h8 >> (k + 4)) & 1u) << 4;
        if constexpr (T16) q4[k] = h2_t{iq5_t16[e + i0], iq5_t16[e + i1]};
        else q4[k] = iq5_tab[e + (i0 | i1 << 5)];
    }
}
// iq5ks: w = rd * ((b & 254) - 127) * grid[u + 32 (b & 1)], one scale byte b per chunk
template <int K> struct Ck<FI5S, K> {
    static constexpr bool XS = false;
    v4i_t c; uint32_t h; float a; int e;
    __device__ __forceinline__ void load(const EW& w, size_t row, int g) {
        c = ld_nt(w.c + row * (K / 2) + g * 16);
        h = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
        const uint32_t b = w.hd[row * (K / 32) + g];
        a = w.rd[row] * (float)((int)(b & 254u) - 127);
        e = (int)(b & 1u) * IQ5_EOFF<K>;
    }
    __device__ __forceinline__ float dot(const h2_t* x, float) const {
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) acc = dot_iq5w<IQ5_T16<K>>((uint32_t)c[w], h >> (8 * w), x + 4 * w, e, acc);
        return a * acc;
    }
    __device__ __forceinline__ float dotp(float p, const h2_t* x, float xs) const { return p * dot(x, xs); }
    // decoded once (q[16]), then dotq per token: the same products in the same order as dot (bit-identical)
    __device__ __forceinline__ void decode(h2_t* q) const {
#pragma unroll
        for (int w = 0; w < 4; ++w) iq5_dec8<IQ5_T16<K>>((uint32_t)c[w], h >> (8 * w), e, q + 4 * w);
    }
    __device__ __forceinline__ float dotq(const h2_t* q, const h2_t* x) const {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc = __builtin_amdgcn_fdot2(q[i], x[i], acc, false);
        return a * acc;
    }
};
// iq5k: chunk j = g % 8 of a superblock = sub-blocks 2j, 2j+1 (16 weights each), w = d * (sc6 - 32) * grid[u + 32 e];
// header = f16 d, u16 extra (e bit s), scales_h[4] (2 bits each), scales_l[8] (nibbles)
template <int K> struct Ck<FI5K, K> {
    static constexpr bool XS = false;
    v4i_t c; uint32_t h; float a0, a1; int e0, e1;
    __device__ __forceinline__ void load(const EW& w, size_t row, int g) {
        c = ld_nt(w.c + row * (K / 2) + g * 16);
        h = reinterpret_cast<const uint32_t*>(w.hb + row * (K / 8))[g];
        const uint4 hd = *reinterpret_cast<const uint4*>(w.hd + (row * (K / 256) + (g >> 3)) * 16);
        const int j = g & 7;
        const uint32_t sl = ((j < 4 ? hd.z : hd.w) >> (8 * (j & 3))) & 255u;
        const uint32_t sh = (hd.y >> (8 * (j >> 1) + 4 * (j & 1))) & 15u;
        const int sc0 = (int)((sl & 15u) | (sh & 3u) << 4) - 32, sc1 = (int)((sl >> 4) | (sh >> 2) << 4) - 32;
        const uint32_t ex = hd.x >> (16 + 2 * j);
        __half dh;
        const uint16_t xd = hd.x & 0xffffu;
        __builtin_memcpy(&dh, &xd, 2);
        const float d = __half2float(dh);
        a0 = d * (float)sc0; a1 = d * (float)sc1;
        e0 = (int)(ex & 1u) * IQ5_EOFF<K>; e1 = (int)((ex >> 1) & 1u) * IQ5_EOFF<K>;
    }
    __device__ __forceinline__ float dot(const h2_t* x, float) const {
        float lo = dot_iq5w<IQ5_T16<K>>((uint32_t)c[0], h, x, e0, 0.f);
        lo = dot_iq5w<IQ5_T16<K>>((uint32_t)c[1], h >> 8, x + 4, e0, lo);
        float hi = dot_iq5w<IQ5_T16<K>>((uint32_t)c[2], h >> 16, x + 8, e1, 0.f);
        hi = dot_iq5w<IQ5_T16<K>>((uint32_t)c[3], h >> 24, x + 12, e1, hi);
        return a0 * lo + a1 * hi;
    }
    __device__ __forceinline__ void decode(h2_t* q) const {
        iq5_dec8<IQ5_T16<K>>((uint32_t)c[0], h, e0, q);
        iq5_dec8<IQ5_T16<K>>((uint32_t)c[1], h >> 8, e0, q + 4);
        iq5_dec8<IQ5_T16<K>>((uint32_t)c[2], h >> 16, e1, q + 8);
        iq5_dec8<IQ5_T16<K>>((uint32_t)c[3], h >> 24, e1, q + 12);
    }
    __device__ __forceinline__ float dotq(const h2_t* q, const h2_t* x) const {
        float lo = 0.f, hi = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) lo = __builtin_amdgcn_fdot2(q[i], x[i], lo, false);
#pragma unroll
        for (int i = 8; i < 16; ++i) hi = __builtin_amdgcn_fdot2(q[i], x[i], hi, false);
        return a0 * lo + a1 * hi;
    }
    __device__ __forceinline__ float dotp(float p, const h2_t* x, float xs) const { return p * dot(x, xs); }
};

// grid GU_BLOCKS + SH_BLOCKS, block 128 (4 waves).
//   blocks [0, 256): routed, (F / 16) x 8 slots, RPW 4 rows of gate and up per wave (as moe::gateup)
//   blocks [256, 256 + 128): shared gate|up (1024 rows of i8g64, K = 2048), 2 rows per wave
constexpr int GU_RPW = 1, GU_BLOCKS = (F / (4 * GU_RPW)) * 8, SH_RPW = 2, SH_BLOCKS = 2 * F / (4 * SH_RPW);
template <int RPW = GU_RPW, int UF = FQ4, int GF = FQ4>
__global__ void __launch_bounds__(128) gateup(EW gw, EW uw, const int* __restrict__ ids, const float* __restrict__ x,
                                              __half* __restrict__ h, const int8_t* __restrict__ shc,
                                              const __half* __restrict__ shs, float* __restrict__ sgu) {
    constexpr int GB = (F / (4 * RPW)) * 8;
    if constexpr (uses_iq5<GF, UF>) { iq5_fill_dec<H>(); __syncthreads(); }
    if (blockIdx.x >= GB) {
        const int b = blockIdx.x - GB;
        gemv::i8k_rows<H, SH_RPW>(shc, shs, x, sgu, 2 * F, (b * 4 + (threadIdx.x >> 5)) * SH_RPW);
        return;
    }
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x / (F / (4 * RPW)), bx = blockIdx.x % (F / (4 * RPW)), e = ids[slot];
    const int row0 = (bx * 4 + (threadIdx.x >> 5)) * RPW;
    // lane owns 32-element chunks lane and lane + 32 (16 bytes of nibbles each), so each load instruction reads
    // 512 contiguous bytes of the row
    Ck<GF, H> cg[RPW][2];
    Ck<UF, H> cu[RPW][2];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const size_t rg = (size_t)e * gw.stride + row0 + r, ru = (size_t)e * uw.stride + row0 + r;
        cg[r][0].load(gw, rg, lane); cg[r][1].load(gw, rg, lane + 32);
        cu[r][0].load(uw, ru, lane); cu[r][1].load(uw, ru, lane + 32);
    }
    h2_t x2[32];   // the lane's 2 x 32 activations as fp16 pairs in nibble-pair order (see dot32h)
    {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float4* xp = reinterpret_cast<const float4*>(x + half * (H / 2) + lane * 32);
#pragma unroll
            for (int w8 = 0; w8 < 4; ++w8) {   // 4 words of 8 activations
                const float4 lo = xp[2 * w8], hi = xp[2 * w8 + 1];
                const float a[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) x2[16 * half + 4 * w8 + k] = h2_t{(_Float16)a[k], (_Float16)a[k + 4]};
            }
        }
    }
    float xs0 = 0.f, xs1 = 0.f;
    if constexpr (Ck<GF, H>::XS || Ck<UF, H>::XS) { xs0 = xsum32(x2); xs1 = xsum32(x2 + 16); }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float g = cg[r][0].dot(x2, xs0) + cg[r][1].dot(x2 + 16, xs1);
        float u = cu[r][0].dot(x2, xs0) + cu[r][1].dot(x2 + 16, xs1);
#pragma unroll
        for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); u += __shfl_xor(u, o, 32); }
        if (lane == 0) h[slot * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * u);
    }
}

// grid H / (8 * DN_RPW), block 256 (8 waves). LDS: the 8 routed activations (f32) and the shared activation.
// Per row and lane: routed (slot, group) pairs l, l+32, l+64, l+96 (slot = p / 16, group of 32 = p % 16) and
// the shared row's 16-byte slice l (i8g64: group l / 4).
constexpr int DN_RPW = 2;
template <int RPW = DN_RPW, int WPB = 8, int DF = FQ4>
__global__ void __launch_bounds__(32 * WPB) down(EW dw, const int* __restrict__ ids, const float* __restrict__ wts,
                                            const __half* __restrict__ h, const int8_t* __restrict__ shc,
                                            const __half* __restrict__ shs, const float* __restrict__ sgu,
                                            const float* __restrict__ sgate, float* __restrict__ out, int sgs = 0,
                                            int os = 0) {
    {   // token blockIdx.y (batched): ids/wts + 8y, h + y*8F, sgu + y*sgs, sgate + y, out + y*os
        const int y = blockIdx.y;
        ids += 8 * y; wts += 8 * y; h += (size_t)y * 8 * F; sgu += (size_t)y * sgs; sgate += y; out += (size_t)y * os;
    }
    // LDS, padded against bank conflicts: routed activations (already fp16) as 16 fp16 pairs per (slot, group of 32)
    // chunk in nibble-pair order (see dot32h), chunk stride 17 words; the shared activation (f32) as 32 lane slices
    // of 16 at stride 17
    constexpr int RP = 17, SP = 17;
    __shared__ h2_t hr[8 * 16 * RP];
    __shared__ float hs[32 * SP];
    if constexpr (uses_iq5<DF>) iq5_fill_dec<F>();   // visible after the prologue's __syncthreads
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW;
    // weight loads first (they only need ids), so DRAM latency overlaps the activation prologue below
    int e[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) e[q] = ids[(lane + 32 * q) >> 4];
    Ck<DF, F> c[RPW][4];
    v4i_t cs[RPW];
    __half ss[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int n = row0 + r;
#pragma unroll
        for (int q = 0; q < 4; ++q) c[r][q].load(dw, (size_t)e[q] * H + n, (lane + 32 * q) & 15);
        cs[r] = ld_nt(shc + (size_t)n * F + lane * 16);
        ss[r] = shs[(size_t)n * (F / 64) + lane / 4];
    }
    // activation prologue, vectorised: 8*F halves as 16-byte chunks, then the shared expert's F values as float4s
    for (int i = threadIdx.x; i < 8 * F / 8; i += 32 * WPB) {   // word i: elements 8i..8i+7 -> 4 nibble pairs
        const uint4 v = reinterpret_cast<const uint4*>(h)[i];
        const _Float16* e8 = reinterpret_cast<const _Float16*>(&v);
        h2_t* dst = hr + (i >> 2) * RP + (i & 3) * 4;   // chunk = 8i / 32, word in chunk = i % 4
#pragma unroll
        for (int k = 0; k < 4; ++k) dst[k] = h2_t{e8[k], e8[k + 4]};
    }
    for (int i = threadIdx.x; i < F; i += 32 * WPB) {
        const float g = sgu[i];
        hs[(i >> 4) * SP + (i & 15)] = g / (1.f + __expf(-g)) * sgu[F + i];
    }
    float wl[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) wl[q] = wts[(lane + 32 * q) >> 4];
    const float sg = *sgate;
    __syncthreads();
    float xs[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (Ck<DF, F>::XS) {
#pragma unroll
        for (int q = 0; q < 4; ++q) xs[q] = xsum32(hr + (lane + 32 * q) * RP);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = lane + 32 * q, slot = p >> 4, g = p & 15;
            const h2_t* xp = hr + (slot * 16 + g) * RP;
            a += c[r][q].dotp(wl[q], xp, xs[q]);
        }
        {
            const int8_t* b = reinterpret_cast<const int8_t*>(&cs[r]);
            const float* xp = hs + lane * SP;
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) d += (float)b[j] * xp[j];
            a += sg * __half2float(ss[r]) * d;
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) out[row0 + r] = a;
    }
}


// ---- M-token versions (bit-identical per token to gateup / down above) ----

// Distinct experts of the M tokens' top-8 lists, in order of first appearance (t-major): uq[0..*nu). Threads
// [0, 8M) of the block take part; call from every thread (contains __syncthreads).
template <int M>
__device__ __forceinline__ void expert_union(const int* __restrict__ ids, int* uq, int* nu, int* flag, int* sid) {
    // ids staged in LDS first (sid[8M]): the first-appearance scan then reads LDS, not global memory. Strided over
    // the block, so any block size works (one pass when blockDim.x >= 8M, as every launch has today)
    const int t = threadIdx.x, nt = blockDim.x;
    for (int i = t; i < 8 * M; i += nt) sid[i] = ids[i];
    __syncthreads();
    for (int i = t; i < 8 * M; i += nt) {
        const int e = sid[i];
        int first = 1;
        for (int j = 0; j < i; ++j) if (sid[j] == e) { first = 0; break; }
        flag[i] = first;
    }
    __syncthreads();
    for (int i = t; i < 8 * M; i += nt) {
        if (!flag[i]) continue;
        int r = 0;
        for (int j = 0; j < i; ++j) r += flag[j];
        uq[r] = sid[i];
    }
    if (t == 0) { int n = 0; for (int j = 0; j < 8 * M; ++j) n += flag[j]; *nu = n; }
    __syncthreads();
}

// grid 8M * (F/(WPB*R)) + GUM_SH_BLOCKS<WPB>, block 32*WPB. Block (u, bx) streams expert uq[u]'s gate and up rows bx*4 + wave once and
// applies them to every token that routed to it (h[t][slot]). Blocks past the union exit. The shared-expert blocks
// run the M-token i8 GEMV (sgu + t * ss), on min(WPB, 4) waves each: launch GUM_SH_BLOCKS<WPB> of them.
template <int WPB> constexpr int GUM_SH_BLOCKS = SH_BLOCKS * 4 / (WPB < 4 ? WPB : 4);
template <int M, int UF = FQ4, int R = 1, bool SPLIT_SH = false, int WPB = 4, int GF = FQ4>
__global__ void __launch_bounds__(32 * WPB) gateup_m(EW gw, EW uw, const int* __restrict__ ids, const float* __restrict__ x,
                                                int xs, __half* __restrict__ h, const int8_t* __restrict__ shc,
                                                const __half* __restrict__ shs, float* __restrict__ sgu, int ss) {
    // R rows per wave (the per-row arithmetic does not depend on R: bit-identical to gateup for every R)
    static_assert(WPB >= 2 && (WPB & (WPB - 1)) == 0, "gateup_m: WPB must be a power of 2 >= 2 (iq5_fill needs 64 threads)");
    static_assert(F % (WPB * R) == 0, "gateup_m: F must be a multiple of WPB * R");
    constexpr int RB = F / (WPB * R), GB = 8 * M * RB;
    if constexpr (SPLIT_SH) {
        (void)shc; (void)shs; (void)sgu; (void)ss;
    } else if (blockIdx.x >= GB) {
        constexpr int SW = WPB < 4 ? WPB : 4;   // the shared expert's GEMV runs on (up to) 4 waves
        if (threadIdx.x >= 32 * SW) return;
        const int b = blockIdx.x - GB;
        gemv::i8k_m_rows<H, SH_RPW, M>(shc, shs, x, xs, sgu, ss, 2 * F, (b * SW + (threadIdx.x >> 5)) * SH_RPW);
        return;
    }
    __shared__ int uq[8 * M], flag[8 * M], sid[8 * M], nu;
    if constexpr (uses_iq5<GF, UF>) iq5_fill_dec<H>();   // visible after expert_union's __syncthreads
    expert_union<M>(ids, uq, &nu, flag, sid);
    const int u = blockIdx.x / RB, bx = blockIdx.x % RB;
    if (u >= nu) return;
    const int lane = threadIdx.x & 31, e = uq[u], row0 = (bx * WPB + (threadIdx.x >> 5)) * R;
    Ck<GF, H> cg[R][2];
    Ck<UF, H> cu[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t rg = (size_t)e * gw.stride + row0 + r, ru = (size_t)e * uw.stride + row0 + r;
        cg[r][0].load(gw, rg, lane); cg[r][1].load(gw, rg, lane + 32);
        cu[r][0].load(uw, ru, lane); cu[r][1].load(uw, ru, lane + 32);
    }
    // the token's activations as fp16 pairs, converted once per block into LDS: lane l's pairs at xl[l * 33 ..]
    __shared__ h2_t xl[32 * 33];
#pragma unroll 1
    for (int t = 0; t < M; ++t) {
        int slot = -1;
#pragma unroll
        for (int k = 0; k < 8; ++k) if (sid[8 * t + k] == e) slot = k;
        if (slot < 0) continue;   // uniform over the block
        __syncthreads();          // the previous token's pairs are no longer read
        for (int i = threadIdx.x; i < 128; i += 32 * WPB) {   // 128 work items over the block's threads
            const int half = i >> 6, l = (i >> 1) & 31, p = i & 1;
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t)t * xs + half * (H / 2) + l * 32);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int w8 = 2 * p + q;
                const float4 lo = xp[2 * w8], hi = xp[2 * w8 + 1];
                const float a[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) xl[l * 33 + 16 * half + 4 * w8 + k] = h2_t{(_Float16)a[k], (_Float16)a[k + 4]};
            }
        }
        __syncthreads();
        h2_t x2[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) x2[j] = xl[lane * 33 + j];
        float xs0 = 0.f, xs1 = 0.f;
        if constexpr (Ck<GF, H>::XS || Ck<UF, H>::XS) { xs0 = xsum32(x2); xs1 = xsum32(x2 + 16); }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float g = cg[r][0].dot(x2, xs0) + cg[r][1].dot(x2 + 16, xs1);
            float uu = cu[r][0].dot(x2, xs0) + cu[r][1].dot(x2 + 16, xs1);
#pragma unroll
            for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); uu += __shfl_xor(uu, o, 32); }
            if (lane == 0) h[(size_t)t * 8 * F + slot * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * uu);
        }
    }
}

// gateup_m with more work per block: grid 8M * (F/(WPB*RPW)) + GUM_SH_BLOCKS<WPB>, block 32*WPB. Block (u, bx): wave w
// streams rows bx*WPB*RPW + w*RPW .. +RPW of expert uq[u]'s gate and up, loading row i+1 while row i is applied to the
// tokens routed to the expert (their activations in LDS as fp16 pairs, TC tokens at a time). Per row the arithmetic
// is gateup_m's (bit-identical output). gateup_m's blocks move 8 rows each behind an ids round trip; these move 8*RPW.
template <int M, int UF = FQ4, int GF = FQ4, int RPW = 8, int WPB = 4, bool PF = false>
__global__ void __launch_bounds__(32 * WPB) gateup_v(EW gw, EW uw, const int* __restrict__ ids, const float* __restrict__ x,
                                                int xs, __half* __restrict__ h, const int8_t* __restrict__ shc,
                                                const __half* __restrict__ shs, float* __restrict__ sgu, int ss) {
    static_assert(WPB >= 2 && (WPB & (WPB - 1)) == 0, "gateup_v: WPB must be a power of 2 >= 2");
    static_assert(F % (WPB * RPW) == 0, "gateup_v: F must be a multiple of WPB * RPW");
    constexpr int RB = F / (WPB * RPW), GB = 8 * M * RB, TC = M < 4 ? M : 4;
    if (blockIdx.x >= GB) {
        constexpr int SW = WPB < 4 ? WPB : 4;
        if (threadIdx.x >= 32 * SW) return;
        const int b = blockIdx.x - GB;
        gemv::i8k_m_rows<H, SH_RPW, M>(shc, shs, x, xs, sgu, ss, 2 * F, (b * SW + (threadIdx.x >> 5)) * SH_RPW);
        return;
    }
    __shared__ int uq[8 * M], flag[8 * M], sid[8 * M], nu, tt[M], ts[M], ntk;
    __shared__ h2_t xl[TC][32 * 33];
    if constexpr (uses_iq5<GF, UF>) iq5_fill_dec<H>();
    expert_union<M>(ids, uq, &nu, flag, sid);
    const int u = blockIdx.x / RB, bx = blockIdx.x % RB;
    if (u >= nu) return;
    const int lane = threadIdx.x & 31, e = uq[u], row0 = bx * WPB * RPW + (threadIdx.x >> 5) * RPW;
    // PF: every row of the wave in flight from the start (RPW buffers); else row r+1 loads while row r computes
    constexpr int NBUF = PF ? RPW : 2;
    Ck<GF, H> cg[NBUF][2];
    Ck<UF, H> cu[NBUF][2];
    auto ld = [&](int b, int row) {
        const size_t rg = (size_t)e * gw.stride + row, ru = (size_t)e * uw.stride + row;
        cg[b][0].load(gw, rg, lane); cg[b][1].load(gw, rg, lane + 32);
        cu[b][0].load(uw, ru, lane); cu[b][1].load(uw, ru, lane + 32);
    };
    if constexpr (PF) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) ld(r, row0 + r);
    } else ld(0, row0);
    if (threadIdx.x == 0) {   // the tokens routed to e, in order, with their slot
        int n = 0;
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < 8; ++k) if (sid[8 * t + k] == e) { tt[n] = t; ts[n] = k; ++n; }
        ntk = n;
    }
    __syncthreads();
    const int n = ntk;
#pragma unroll 1
    for (int c0 = 0; c0 < n; c0 += TC) {
        const int nc = n - c0 < TC ? n - c0 : TC;
        if (c0) {
            __syncthreads();
            if constexpr (PF) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) ld(r, row0 + r);
            } else ld(0, row0);
        }   // more than TC tokens on one expert (rare): stream the rows again
        for (int i = threadIdx.x; i < 128 * nc; i += 32 * WPB) {
            const int j = i >> 7, half = (i >> 6) & 1, l = (i >> 1) & 31, p = i & 1;
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t)tt[c0 + j] * xs + half * (H / 2) + l * 32);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int w8 = 2 * p + q;
                const float4 lo = xp[2 * w8], hi = xp[2 * w8 + 1];
                const float a[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) xl[j][l * 33 + 16 * half + 4 * w8 + k] = h2_t{(_Float16)a[k], (_Float16)a[k + 4]};
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int rb = PF ? r : (r & 1);
            if (!PF && r + 1 < RPW) ld((r + 1) & 1, row0 + r + 1);
            if constexpr (uses_iq5<GF> && uses_iq5<UF>) {   // decode the row once, apply it to every token
                h2_t qg[32], qu[32];
                cg[rb][0].decode(qg); cg[rb][1].decode(qg + 16);
                cu[rb][0].decode(qu); cu[rb][1].decode(qu + 16);
#pragma unroll 1
                for (int j = 0; j < nc; ++j) {
                    h2_t x2[32];
#pragma unroll
                    for (int q = 0; q < 32; ++q) x2[q] = xl[j][lane * 33 + q];
                    float g = cg[rb][0].dotq(qg, x2) + cg[rb][1].dotq(qg + 16, x2 + 16);
                    float uu = cu[rb][0].dotq(qu, x2) + cu[rb][1].dotq(qu + 16, x2 + 16);
#pragma unroll
                    for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); uu += __shfl_xor(uu, o, 32); }
                    if (lane == 0)
                        h[(size_t)tt[c0 + j] * 8 * F + ts[c0 + j] * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * uu);
                }
                continue;
            }
#pragma unroll 1
            for (int j = 0; j < nc; ++j) {
                h2_t x2[32];
#pragma unroll
                for (int q = 0; q < 32; ++q) x2[q] = xl[j][lane * 33 + q];
                float xs0 = 0.f, xs1 = 0.f;
                if constexpr (Ck<GF, H>::XS || Ck<UF, H>::XS) { xs0 = xsum32(x2); xs1 = xsum32(x2 + 16); }
                float g = cg[rb][0].dot(x2, xs0) + cg[rb][1].dot(x2 + 16, xs1);
                float uu = cu[rb][0].dot(x2, xs0) + cu[rb][1].dot(x2 + 16, xs1);
#pragma unroll
                for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); uu += __shfl_xor(uu, o, 32); }
                if (lane == 0)
                    h[(size_t)tt[c0 + j] * 8 * F + ts[c0 + j] * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * uu);
            }
        }
    }
}

// The shared expert's gate|up for M tokens alone (grid SH_BLOCKS, block 128), when gateup_m runs with SPLIT_SH.
template <int M>
__global__ void __launch_bounds__(128) shared_gateup_m(const float* __restrict__ x, int xs, const int8_t* __restrict__ shc,
                                                       const __half* __restrict__ shs, float* __restrict__ sgu, int ss) {
    gemv::i8k_m_rows<H, SH_RPW, M>(shc, shs, x, xs, sgu, ss, 2 * F, (blockIdx.x * 4 + (threadIdx.x >> 5)) * SH_RPW);
}

// grid H / 8, block 256 (a wave per output row). Tokens in order; the shared expert's row is loaded once, and a
// routed expert row repeated across tokens is re-read moments later by the same wave (L2). out + t * os.
template <int M, int DF = FQ4>
__global__ void __launch_bounds__(256) down_m(EW dw, const int* __restrict__ ids, const float* __restrict__ wts,
                                              const __half* __restrict__ h, const int8_t* __restrict__ shc,
                                              const __half* __restrict__ shs, const float* __restrict__ sgu, int ss,
                                              const float* __restrict__ sgate, float* __restrict__ out, int os) {
    constexpr int RP = 17, SP = 17, WPB = 8;
    __shared__ h2_t hr[8 * 16 * RP];
    __shared__ float hs[32 * SP];
    if constexpr (uses_iq5<DF>) iq5_fill_dec<F>();   // visible after the token loop's __syncthreads
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WPB + (threadIdx.x >> 5);
    const v4i_t cs = ld_nt(shc + (size_t)n * F + lane * 16);
    const __half ssc = shs[(size_t)n * (F / 64) + lane / 4];
#pragma unroll 1
    for (int t = 0; t < M; ++t) {
        const int* it = ids + 8 * t;
        Ck<DF, F> c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) c[q].load(dw, (size_t)it[(lane + 32 * q) >> 4] * H + n, (lane + 32 * q) & 15);
        if (t) __syncthreads();   // the previous token's activations are no longer read
        const __half* ht = h + (size_t)t * 8 * F;
        for (int i = threadIdx.x; i < 8 * F / 8; i += 32 * WPB) {
            const uint4 v = reinterpret_cast<const uint4*>(ht)[i];
            const _Float16* e8 = reinterpret_cast<const _Float16*>(&v);
            h2_t* dst = hr + (i >> 2) * RP + (i & 3) * 4;
#pragma unroll
            for (int k = 0; k < 4; ++k) dst[k] = h2_t{e8[k], e8[k + 4]};
        }
        const float* st = sgu + (size_t)t * ss;
        for (int i = threadIdx.x; i < F; i += 32 * WPB) {
            const float g = st[i];
            hs[(i >> 4) * SP + (i & 15)] = g / (1.f + __expf(-g)) * st[F + i];
        }
        float wl[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) wl[q] = wts[8 * t + ((lane + 32 * q) >> 4)];
        const float sg = sgate[t];
        __syncthreads();
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = lane + 32 * q, slot = p >> 4, g = p & 15;
            const h2_t* xp = hr + (slot * 16 + g) * RP;
            a += c[q].dotp(wl[q], xp, Ck<DF, F>::XS ? xsum32(xp) : 0.f);
        }
        {
            const int8_t* b = reinterpret_cast<const int8_t*>(&cs);
            const float* xp = hs + lane * SP;
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) d += (float)b[j] * xp[j];
            a += sg * __half2float(ssc) * d;
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) out[(size_t)t * os + n] = a;
    }
}

// Host side: call fn(IC<GF>, IC<UF>) / fn(IC<DF>) for the expert formats a layer uses (one instantiation per pair).
template <int V> using IC = std::integral_constant<int, V>;
template <class Fn> inline void gu_fmt(int gf, int uf, Fn&& fn) {
    if (gf == FQ4 && uf == FQ4) fn(IC<FQ4>{}, IC<FQ4>{});
    else if (gf == FQ4 && uf == FQ5) fn(IC<FQ4>{}, IC<FQ5>{});
    else if (gf == FQ5 && uf == FQ5) fn(IC<FQ5>{}, IC<FQ5>{});
    else if (gf == FK4 && uf == FK4) fn(IC<FK4>{}, IC<FK4>{});
    else if (gf == FK5 && uf == FK5) fn(IC<FK5>{}, IC<FK5>{});
    else if (gf == FK6 && uf == FK6) fn(IC<FK6>{}, IC<FK6>{});
    else if (gf == FK5 && uf == FK4) fn(IC<FK5>{}, IC<FK4>{});   // K-quant mixes: up is the cheapest to cut
    else if (gf == FK4 && uf == FK5) fn(IC<FK4>{}, IC<FK5>{});
    else if (gf == FI5S && uf == FI5S) fn(IC<FI5S>{}, IC<FI5S>{});   // ik_llama.cpp IQ5_KS / IQ5_K
    else if (gf == FI5K && uf == FI5K) fn(IC<FI5K>{}, IC<FI5K>{});
    else if (gf == FI5K && uf == FI5S) fn(IC<FI5K>{}, IC<FI5S>{});
    else throw std::runtime_error("unsupported expert gate/up format pair " + std::to_string(gf) + "/" + std::to_string(uf));
}
template <class Fn> inline void dn_fmt(int df, Fn&& fn) {
    switch (df) {
        case FQ4: fn(IC<FQ4>{}); break;
        case FQ5: fn(IC<FQ5>{}); break;
        case FK4: fn(IC<FK4>{}); break;
        case FK5: fn(IC<FK5>{}); break;
        case FK6: fn(IC<FK6>{}); break;
        case FI5K: fn(IC<FI5K>{}); break;
        case FI5S: fn(IC<FI5S>{}); break;
        default: throw std::runtime_error("unsupported expert down format " + std::to_string(df));
    }
}

}  // namespace scoria::moe2
