// Fused MoE decode block (3 launches instead of 9):
//   route   : router logits (+ shared_expert_gate row) and, in the last block to finish, top-8 + softmax + sigmoid gate
//   gateup  : routed experts' gate|up (q4g32, x read as f32) -> eh = silu(g)*u (f16), and in extra blocks the shared
//             expert's fused gate|up GEMV (i8g64) -> sgu (f32)
//   down    : a wave per output row over all 8 routed experts + the shared expert (activation applied on load),
//             weighted by the router / sigmoid gate: out[n] = sum_s w_s * down_s[n].h_s + sgate * shdown[n].silu(g)*u
#pragma once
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

// grid 33, block 256 (a wave per row; rows 0-255 router, row 256 shared_expert_gate). cnt: zero-initialised int,
// left at zero again by the last block.
__global__ void __launch_bounds__(256) route(const __hip_bfloat16* __restrict__ Wr, const __hip_bfloat16* __restrict__ Wsg,
                                             const float* __restrict__ x, float* __restrict__ logits, int* __restrict__ cnt,
                                             int* __restrict__ ids, float* __restrict__ w, float* __restrict__ sgate) {
    {   // token blockIdx.y (batched): x + y*H, logits + y*264, cnt + y, ids/w + y*8, sgate + y
        const int y = blockIdx.y;
        x += (size_t)y * H; logits += 264 * y; cnt += y; ids += 8 * y; w += 8 * y; sgate += y;
    }
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row <= 256) {
        const __hip_bfloat16* wr = row < 256 ? Wr + (size_t)row * H : Wsg;
        uint4 v[H / 256];
#pragma unroll
        for (int i = 0; i < H / 256; ++i) v[i] = *reinterpret_cast<const uint4*>(wr + i * 256 + lane * 8);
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
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) topk8_wave(logits, ids, w, sgate);
    if (threadIdx.x == 0) *cnt = 0;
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
struct EW { const uint8_t* c; const uint8_t* hb; const __half* s; int stride; };

// grid GU_BLOCKS + SH_BLOCKS, block 128 (4 waves).
//   blocks [0, 256): routed, (F / 16) x 8 slots, RPW 4 rows of gate and up per wave (as moe::gateup)
//   blocks [256, 256 + 128): shared gate|up (1024 rows of i8g64, K = 2048), 2 rows per wave
constexpr int GU_RPW = 1, GU_BLOCKS = (F / (4 * GU_RPW)) * 8, SH_RPW = 2, SH_BLOCKS = 2 * F / (4 * SH_RPW);
template <int RPW = GU_RPW, bool UP5 = false>
__global__ void __launch_bounds__(128) gateup(EW gw, EW uw, const int* __restrict__ ids, const float* __restrict__ x,
                                              __half* __restrict__ h, const int8_t* __restrict__ shc,
                                              const __half* __restrict__ shs, float* __restrict__ sgu) {
    constexpr int GB = (F / (4 * RPW)) * 8;
    if (blockIdx.x >= GB) {
        const int b = blockIdx.x - GB;
        gemv::i8k_rows<H, SH_RPW>(shc, shs, x, sgu, 2 * F, (b * 4 + (threadIdx.x >> 5)) * SH_RPW);
        return;
    }
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x / (F / (4 * RPW)), bx = blockIdx.x % (F / (4 * RPW)), e = ids[slot];
    const int row0 = (bx * 4 + (threadIdx.x >> 5)) * RPW;
    v4i_t cg[RPW][2], cu[RPW][2];
    __half2 sg[RPW], su[RPW];
    uint32_t hu[RPW][2];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const size_t rg = (size_t)e * gw.stride + row0 + r, ru = (size_t)e * uw.stride + row0 + r;
        // lane owns 32-element chunks lane and lane + 32 (16 bytes of nibbles each), so each load instruction
        // reads 512 contiguous bytes of the row
        const uint8_t* pg = gw.c + rg * (H / 2) + lane * 16;
        const uint8_t* pu = uw.c + ru * (H / 2) + lane * 16;
        cg[r][0] = ld_nt(pg); cg[r][1] = ld_nt(pg + 512);
        cu[r][0] = ld_nt(pu); cu[r][1] = ld_nt(pu + 512);
        const __half* sgp = gw.s + rg * (H / G);
        sg[r] = __halves2half2(sgp[lane], sgp[lane + 32]);
        if constexpr (UP5) {
            const __half* sup = uw.s + ru * (H / 64);
            su[r] = __halves2half2(sup[lane >> 1], sup[16 + (lane >> 1)]);
            const uint32_t* hp = reinterpret_cast<const uint32_t*>(uw.hb + ru * (H / 8));
            hu[r][0] = hp[lane]; hu[r][1] = hp[32 + lane];
        } else {
            const __half* sup = uw.s + ru * (H / G);
            su[r] = __halves2half2(sup[lane], sup[lane + 32]);
        }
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
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float2 fg = __half22float2(sg[r]), fu = __half22float2(su[r]);
        float g = dot32h(cg[r][0], x2) * fg.x + dot32h(cg[r][1], x2 + 16) * fg.y;
        float u;
        if constexpr (UP5) u = dot32h5(cu[r][0], hu[r][0], x2) * fu.x + dot32h5(cu[r][1], hu[r][1], x2 + 16) * fu.y;
        else u = dot32h(cu[r][0], x2) * fu.x + dot32h(cu[r][1], x2 + 16) * fu.y;
#pragma unroll
        for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); u += __shfl_xor(u, o, 32); }
        if (lane == 0) h[slot * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * u);
    }
}

// grid H / (8 * DN_RPW), block 256 (8 waves). LDS: the 8 routed activations (f32) and the shared activation.
// Per row and lane: routed (slot, group) pairs l, l+32, l+64, l+96 (slot = p / 16, group of 32 = p % 16) and
// the shared row's 16-byte slice l (i8g64: group l / 4).
constexpr int DN_RPW = 2;
template <int RPW = DN_RPW, int WPB = 8, bool DN5 = false>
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
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW;
    // weight loads first (they only need ids), so DRAM latency overlaps the activation prologue below
    int e[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) e[q] = ids[(lane + 32 * q) >> 4];
    v4i_t c[RPW][4], cs[RPW];
    __half s[RPW][4], ss[RPW];
    uint32_t hb[RPW][4];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int n = row0 + r;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int g = (lane + 32 * q) & 15;
            const size_t row = (size_t)e[q] * H + n;
            c[r][q] = ld_nt(dw.c + row * (F / 2) + g * 16);
            if constexpr (DN5) {
                s[r][q] = dw.s[row * (F / 64) + (g >> 1)];
                hb[r][q] = reinterpret_cast<const uint32_t*>(dw.hb + row * (F / 8))[g];
            } else {
                s[r][q] = dw.s[row * (F / G) + g];
            }
        }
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
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = lane + 32 * q, slot = p >> 4, g = p & 15;
            const h2_t* xp = hr + (slot * 16 + g) * RP;
            if constexpr (DN5) a += wl[q] * __half2float(s[r][q]) * dot32h5(c[r][q], hb[r][q], xp);
            else a += wl[q] * __half2float(s[r][q]) * dot32h(c[r][q], xp);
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
    // ids staged in LDS first (sid[8M]): the first-appearance scan then reads LDS, not global memory
    const int i = threadIdx.x;
    if (i < 8 * M) sid[i] = ids[i];
    __syncthreads();
    int e = -1;
    if (i < 8 * M) {
        e = sid[i];
        int first = 1;
        for (int j = 0; j < i; ++j) if (sid[j] == e) { first = 0; break; }
        flag[i] = first;
    }
    __syncthreads();
    if (i < 8 * M && flag[i]) {
        int r = 0;
        for (int j = 0; j < i; ++j) r += flag[j];
        uq[r] = e;
    }
    if (i == 0) { int n = 0; for (int j = 0; j < 8 * M; ++j) n += flag[j]; *nu = n; }
    __syncthreads();
}

// grid 8M * (F/4) + SH_BLOCKS, block 128. Block (u, bx) streams expert uq[u]'s gate and up rows bx*4 + wave once and
// applies them to every token that routed to it (h[t][slot]). Blocks past the union exit. The shared-expert blocks
// run the M-token i8 GEMV (sgu + t * ss).
template <int M, bool UP5 = false, int R = 1, bool SPLIT_SH = false, int WPB = 4>
__global__ void __launch_bounds__(32 * WPB) gateup_m(EW gw, EW uw, const int* __restrict__ ids, const float* __restrict__ x,
                                                int xs, __half* __restrict__ h, const int8_t* __restrict__ shc,
                                                const __half* __restrict__ shs, float* __restrict__ sgu, int ss) {
    // R rows per wave (the per-row arithmetic does not depend on R: bit-identical to gateup for every R)
    constexpr int RB = F / (WPB * R), GB = 8 * M * RB;
    if constexpr (SPLIT_SH) {
        (void)shc; (void)shs; (void)sgu; (void)ss;
    } else if (blockIdx.x >= GB) {
        if (threadIdx.x >= 128) return;   // the shared expert's GEMV runs on 4 waves
        const int b = blockIdx.x - GB;
        gemv::i8k_m_rows<H, SH_RPW, M>(shc, shs, x, xs, sgu, ss, 2 * F, (b * 4 + (threadIdx.x >> 5)) * SH_RPW);
        return;
    }
    __shared__ int uq[8 * M], flag[8 * M], sid[8 * M], nu;
    expert_union<M>(ids, uq, &nu, flag, sid);
    const int u = blockIdx.x / RB, bx = blockIdx.x % RB;
    if (u >= nu) return;
    const int lane = threadIdx.x & 31, e = uq[u], row0 = (bx * WPB + (threadIdx.x >> 5)) * R;
    v4i_t cg[R][2], cu[R][2];
    __half2 sg[R], su[R];
    uint32_t hu[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t rg = (size_t)e * gw.stride + row0 + r, ru = (size_t)e * uw.stride + row0 + r;
        const uint8_t* pg = gw.c + rg * (H / 2) + lane * 16;
        const uint8_t* pu = uw.c + ru * (H / 2) + lane * 16;
        cg[r][0] = ld_nt(pg); cg[r][1] = ld_nt(pg + 512);
        cu[r][0] = ld_nt(pu); cu[r][1] = ld_nt(pu + 512);
        const __half* sgp = gw.s + rg * (H / G);
        sg[r] = __halves2half2(sgp[lane], sgp[lane + 32]);
        if constexpr (UP5) {
            const __half* sup = uw.s + ru * (H / 64);
            su[r] = __halves2half2(sup[lane >> 1], sup[16 + (lane >> 1)]);
            const uint32_t* hp = reinterpret_cast<const uint32_t*>(uw.hb + ru * (H / 8));
            hu[r][0] = hp[lane]; hu[r][1] = hp[32 + lane];
        } else {
            const __half* sup = uw.s + ru * (H / G);
            su[r] = __halves2half2(sup[lane], sup[lane + 32]);
        }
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
        if (threadIdx.x < 128) {
            const int i = threadIdx.x, half = i >> 6, l = (i >> 1) & 31, p = i & 1;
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
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 fg = __half22float2(sg[r]), fu = __half22float2(su[r]);
            float g = dot32h(cg[r][0], x2) * fg.x + dot32h(cg[r][1], x2 + 16) * fg.y;
            float uu;
            if constexpr (UP5) uu = dot32h5(cu[r][0], hu[r][0], x2) * fu.x + dot32h5(cu[r][1], hu[r][1], x2 + 16) * fu.y;
            else uu = dot32h(cu[r][0], x2) * fu.x + dot32h(cu[r][1], x2 + 16) * fu.y;
#pragma unroll
            for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); uu += __shfl_xor(uu, o, 32); }
            if (lane == 0) h[(size_t)t * 8 * F + slot * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * uu);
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
template <int M, bool DN5 = false>
__global__ void __launch_bounds__(256) down_m(EW dw, const int* __restrict__ ids, const float* __restrict__ wts,
                                              const __half* __restrict__ h, const int8_t* __restrict__ shc,
                                              const __half* __restrict__ shs, const float* __restrict__ sgu, int ss,
                                              const float* __restrict__ sgate, float* __restrict__ out, int os) {
    constexpr int RP = 17, SP = 17, WPB = 8;
    __shared__ h2_t hr[8 * 16 * RP];
    __shared__ float hs[32 * SP];
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WPB + (threadIdx.x >> 5);
    const v4i_t cs = ld_nt(shc + (size_t)n * F + lane * 16);
    const __half ssc = shs[(size_t)n * (F / 64) + lane / 4];
#pragma unroll 1
    for (int t = 0; t < M; ++t) {
        const int* it = ids + 8 * t;
        v4i_t c[4];
        __half s[4];
        uint32_t hb[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int g = (lane + 32 * q) & 15;
            const size_t row = (size_t)it[(lane + 32 * q) >> 4] * H + n;
            c[q] = ld_nt(dw.c + row * (F / 2) + g * 16);
            if constexpr (DN5) {
                s[q] = dw.s[row * (F / 64) + (g >> 1)];
                hb[q] = reinterpret_cast<const uint32_t*>(dw.hb + row * (F / 8))[g];
            } else {
                s[q] = dw.s[row * (F / G) + g];
            }
        }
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
            if constexpr (DN5) a += wl[q] * __half2float(s[q]) * dot32h5(c[q], hb[q], xp);
            else a += wl[q] * __half2float(s[q]) * dot32h(c[q], xp);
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

}  // namespace scoria::moe2
