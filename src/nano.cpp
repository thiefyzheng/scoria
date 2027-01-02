// NemoChonk Nano 95B Preview (Mistral 5 Nano) — GPU-resident 40-layer hybrid engine on RX 7900 XTX.
// Combines:
//   - Full dense backbone + lm_head (4.28 GiB, SoA Q8_0 + F32) resident on RX 7900 XTX
//   - Codex's verified HIP mixer kernels (src/kernels/nano.h: conv, delta, gate_norm, attention)
//   - Global shared Tier-1 SoA uint4 MXFP4 LRU expert cache across non-5060M MoE layers
//   - Shortcut-MoE zero-speculation overlap (router + latent dispatched before attn/GDN + shared)
//   - Fast Arrow Lake-P AVX2 vpshufb Tier-3 CPU miss execution (14T = 6P + 8E by default)
//   - Optional RTX 5060M 4-layer static MXFP4 vault (SCORIA_NANO_5060M=0..4, default 4 when SCORIA_CUDA=1)
#include "nano.h"
#include "nlohmann/json.hpp"
#include "glimmer_model.h"  // shared GPU top-64 reduction
#include "kernels/kq_repack.h"
#include "kernels/nano_split_attention.h"
#include "kernels/nano_wave_gemv.h"
#include "nano_cpu.h"
#ifdef SCORIA_VULKAN_MOE
#include "nano_hybrid.h"
#endif
#include "nano_5060m.h"
#include "gguf_loader.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if __has_include(<unistd.h>)
#include <unistd.h>
#endif

namespace scoria {
namespace {

using Vec = std::vector<float>;
using std::string;
using clk = std::chrono::steady_clock;

#define HIPCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(string("HIP ") + #x + ": " + hipGetErrorString(e_)); } while (0)

constexpr int kLayers = 40;
constexpr int kEmb = 3072;
constexpr int kStreams = kEmb * 3;
constexpr int kVocab = 262144;
constexpr int kHidden = 768;
constexpr int kInter = 4096;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kBatch = kNanoPrefillRows;
constexpr int kMaxPrefillRows = 1024;
constexpr int kRoutes = kBatch * kTopK;

// Separate from the scalar exchange buffers at the start of stage_buf.
struct PrefillHits {
    int slots[kRoutes], order[kRoutes];
    float hit_weights[kRoutes];
};
struct PrefillStage {
    float latent[kBatch * kHidden];
    int ids[kRoutes];
    float weights[kRoutes];
    float partial[kBatch * kHidden];
    PrefillHits hits;
};
constexpr size_t kBatchOffset = 65536;
static_assert(kBatchOffset + sizeof(PrefillStage) <= kNanoStageBytes);

struct PrefillStageView {
    float* latent = nullptr;
    int* ids = nullptr;
    float* weights = nullptr;
    float* partial = nullptr;
    int* slots = nullptr;
    int* order = nullptr;
    float* hit_weights = nullptr;
    size_t max_routes = kRoutes;

    static PrefillStageView from_legacy(PrefillStage* s) {
        return {s->latent, s->ids, s->weights, s->partial,
                s->hits.slots, s->hits.order, s->hits.hit_weights, kRoutes};
    }
    static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
    static size_t bytes_for(int max_rows) {
        const size_t routes = (size_t)max_rows * kTopK;
        size_t off = 0;
        off = align256(off + (size_t)max_rows * kHidden * sizeof(float)); // latent
        off = align256(off + routes * sizeof(int));                        // ids
        off = align256(off + routes * sizeof(float));                      // weights
        off = align256(off + (size_t)max_rows * kHidden * sizeof(float)); // partial
        off = align256(off + routes * sizeof(int));                        // slots
        off = align256(off + routes * sizeof(int));                        // order
        off = align256(off + routes * sizeof(float));                      // hit_weights
        return (off + 4095u) & ~size_t(4095u);
    }
    static PrefillStageView from_buffer(void* base, int max_rows) {
        char* p = (char*)base;
        const size_t routes = (size_t)max_rows * kTopK;
        size_t off = 0;
        PrefillStageView v;
        v.max_routes = routes;
        v.latent = (float*)(p + off); off = align256(off + (size_t)max_rows * kHidden * sizeof(float));
        v.ids = (int*)(p + off); off = align256(off + routes * sizeof(int));
        v.weights = (float*)(p + off); off = align256(off + routes * sizeof(float));
        v.partial = (float*)(p + off); off = align256(off + (size_t)max_rows * kHidden * sizeof(float));
        v.slots = (int*)(p + off); off = align256(off + routes * sizeof(int));
        v.order = (int*)(p + off); off = align256(off + routes * sizeof(int));
        v.hit_weights = (float*)(p + off);
        return v;
    }
};

struct PrefillConfig {
    bool group4 = false;
    bool balance = false;
    double dma_us = 0, cpu_scale = 1;
    bool stream_misses = false;
    int stream_slots = 4;
    size_t stream_mib = 64;
    int stream_min_reuse = 3;
    int stream_gain_pct = 105;
    double pcie_gbps = 7.0;
    double cpu_us_per_pass = 60.0;
    double cpu_us_per_row = 45.0;
    double gpu_us_per_row = 4.0;
};

constexpr int kMaxVerify = 16;
constexpr int kMaxCtx = 524288;
constexpr size_t kMiB = 1024ull * 1024ull;

constexpr size_t kExpRawBytes = 4096ull * 768ull / 32ull * 17ull;        // 1,671,168 B
constexpr size_t kExpBlocks = 4096ull * 768ull / 32ull;                  //    98,304
constexpr size_t kExpCodesBytes = kExpBlocks * 16ull;                    // 1,572,864 B
constexpr size_t kExpScalesBytes = kExpBlocks;                           //    98,304 B
constexpr size_t kExpSoaBytes = kExpCodesBytes + kExpScalesBytes;        // 1,671,168 B
constexpr size_t kPairBytes = 2ull * kExpSoaBytes;                       // 3,342,336 B

// ---- HIP Kernels ----

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

using nano::d_act;

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

using h2_t = _Float16 __attribute__((ext_vector_type(2)));
using v4i_t = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ld_nt_u4(const void* p) {
    v4i_t v = __builtin_nontemporal_load(reinterpret_cast<const v4i_t*>(p));
    uint4 u;
    __builtin_memcpy(&u, &v, 16);
    return u;
}

__device__ __forceinline__ float hip_e8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00200000u : ((uint32_t)e << 23);
    return __uint_as_float(bits);
}

// Exact FP16 E2M1 pair decode via v_perm_b32 + fdot2 (nibble-pair order: lo=elem j, hi=elem j+16).
__device__ __forceinline__ float hip_dot_mxfp4_block_fdot2(uint4 c, uint8_t eb, const h2_t* x2) {
    constexpr uint32_t kLo = 0x3E3C3800u;  // FP16 hi bytes for {0, 0.5, 1, 1.5}
    constexpr uint32_t kHi = 0x46444240u;  // FP16 hi bytes for {2, 3, 4, 6}
    const uint32_t ws[4] = {c.x, c.y, c.z, c.w};
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = ws[w];
        // Look up all four magnitudes per nibble plane in parallel. Each
        // FP16 value has a zero low byte. Interleave the signed high bytes
        // with zero selectors while retaining the original dot order.
        const uint32_t lo = __builtin_amdgcn_perm(kHi,kLo,word & 0x07070707u)
                          ^ ((word & 0x08080808u) << 4);
        const uint32_t hi = __builtin_amdgcn_perm(kHi,kLo,(word >> 4) & 0x07070707u)
                          ^ (word & 0x80808080u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t pk = __builtin_amdgcn_perm(hi,lo,0x040c000cu + k*0x01000100u);
            h2_t q;
            __builtin_memcpy(&q, &pk, 4);
            acc = __builtin_amdgcn_fdot2(q, x2[4 * w + k], acc, false);
        }
    }
    return acc * hip_e8m0_to_f32(eb);
}

// Coalesced int4 SoA Q8_0 GEMV: packed h2_t LDS + ld_nt_u4 + __builtin_amdgcn_fdot2.
template <int LDS_HALVES, bool APPLY_ACT, bool ADD_RES, bool COPY_OUT, int Tile>
__device__ __forceinline__ void q8_rows(int first_row,
    const int4* __restrict__ codes,
    const _Float16* __restrict__ scales,
    const float* __restrict__ x,
    int N, int K,
    const float* __restrict__ res,
    float* __restrict__ y,
    float* __restrict__ y_copy, int stride) {
    // Scalar Q8 GEMV reads one block per lane. Skew adjacent blocks
    // by one word to avoid 8-way LDS bank conflicts.
    constexpr int pitch = Tile == 1 ? 9 : 8;
    __shared__ __align__(16) h2_t xs2[LDS_HALVES/8*pitch];
    const int n_pairs = Tile * (K >> 1);
    const int first = blockIdx.y * Tile;
    x += first * K;
    const float2* xf2 = reinterpret_cast<const float2*>(x);
    for (int i = threadIdx.x; i < n_pairs; i += 256) {
        const float2 p = xf2[i];
        xs2[(i/8)*pitch + i%8] = h2_t{(_Float16)p.x, (_Float16)p.y};
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = first_row + warp;
    if (row >= N) return;

    const int n_half = K >> 4;
    const int n_blk = K >> 5;
    const int4* cr = codes + (size_t)row * n_half;
    const _Float16* sr = scales + (size_t)row * n_blk;
    const h2_t off = {(_Float16)1152.0f, (_Float16)1152.0f};

    float sum[Tile] = {};
    for (int h = lane; h < n_half; h += 32) {
        const uint4 v = ld_nt_u4(cr + h);
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        const h2_t* xp2 = xs2 + h*pitch;
        float acc[Tile] = {};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t ux = ws[w] ^ 0x80808080u;
            const uint32_t b0 = __builtin_amdgcn_perm(0x64646464u, ux, 0x04010400u);
            const uint32_t b1 = __builtin_amdgcn_perm(0x64646464u, ux, 0x04030402u);
            h2_t q0, q1;
            __builtin_memcpy(&q0, &b0, 4);
            __builtin_memcpy(&q1, &b1, 4);
            #pragma unroll
            for (int r = 0; r < Tile; ++r) {
                const h2_t* vrow = xp2 + r*(K/2);
                acc[r] = __builtin_amdgcn_fdot2(q0 - off, vrow[2*w], acc[r], false);
                acc[r] = __builtin_amdgcn_fdot2(q1 - off, vrow[2*w+1], acc[r], false);
            }
        }
        #pragma unroll
        for (int r = 0; r < Tile; ++r) sum[r] = fmaf(acc[r], (float)sr[h >> 1], sum[r]);
    }
    #pragma unroll
    for (int r = 0; r < Tile; ++r) {
        float v = warp_sum(sum[r]);
        if (lane == 0) {
            const int idx = (first+r)*(stride ? stride : N) + row;
            if constexpr (APPLY_ACT) v = d_act(v);
            if constexpr (ADD_RES) v += res[idx];
            y[idx] = v;
            if constexpr (COPY_OUT) y_copy[idx] = v;
        }
    }
}

template <int LDS_HALVES, bool APPLY_ACT, bool ADD_RES, bool COPY_OUT, int Tile=1>
__global__ void __launch_bounds__(256) k_q8_gemv(
    const int4* __restrict__ codes,
    const _Float16* __restrict__ scales,
    const float* __restrict__ x,
    int N, int K,
    const float* __restrict__ res,
    float* __restrict__ y,
    float* __restrict__ y_copy, int stride = 0) {
    q8_rows<LDS_HALVES,APPLY_ACT,ADD_RES,COPY_OUT,Tile>(
        blockIdx.x*8,codes,scales,x,N,K,res,y,y_copy,stride);
}

// Each input projection consumes the same embedding. Dispatch one grid
// per layer with a contiguous block range for each matrix. All widths
// are multiples of eight, so a workgroup never crosses a matrix boundary.
using nano::DecodeProjection;
using nano::ProjectionGroup;

template<int Tile, int Count>
__global__ void __launch_bounds__(256) k_decode_inputs(
    const float* x, ProjectionGroup<Count> group) {
    int row = blockIdx.x*8;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        const auto m = group.matrices[i];
        if (row < m.rows) {
            q8_rows<Tile*kEmb/2,false,false,false,Tile>(
                row,m.codes,m.scales,x,m.rows,kEmb,nullptr,m.dest,nullptr,m.stride);
            return;
        }
        row -= m.rows;
    }
}

// Coalesced float4 F32 GEMV for ffn_gate_inp [512, 3072].
__global__ void __launch_bounds__(256) k_f32_gemv(
    const float4* __restrict__ w,
    const float* __restrict__ x,
    int N, int K,
    float* __restrict__ y) {
    x += blockIdx.y*K;
    y += blockIdx.y*N;
    __shared__ __align__(16) float xs[3072];
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    for (int i = threadIdx.x; i < (K >> 2); i += 256) xs4[i] = x4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int k4 = K >> 2;
    const float4* wr = w + (size_t)row * k4;
    float sum = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 a = wr[i];
        float4 b = xs4[i];
        sum = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, sum))));
    }
    sum = warp_sum(sum);
    if (lane == 0) y[row] = sum;
}

template<int T>
__global__ void __launch_bounds__(256) k_f32_gemv_tiled(
    const float4* __restrict__ w,
    const float* __restrict__ x,
    int N, int K,
    float* __restrict__ y) {
    static_assert(T == 4 || T == 8);
    __shared__ __align__(16) float4 xs[T][32];
    const int first = blockIdx.y * T;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int k4 = K >> 2;
    const float4* wr = w + (size_t)row * k4;
    float sum[T] = {};
    for (int k0 = 0; k0 < k4; k0 += 32) {
        if constexpr (T == 8) {
            xs[warp][lane] = reinterpret_cast<const float4*>(x + (size_t)(first + warp) * K)[k0 + lane];
        } else if (warp < 4) {
            xs[warp][lane] = reinterpret_cast<const float4*>(x + (size_t)(first + warp) * K)[k0 + lane];
        }
        __syncthreads();
        if (row < N) {
            const float4 a = wr[k0 + lane];
            #pragma unroll
            for (int r = 0; r < T; ++r) {
                const float4 b = xs[r][lane];
                sum[r] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, sum[r]))));
            }
        }
        __syncthreads();
    }
    if (row < N) {
        #pragma unroll
        for (int r = 0; r < T; ++r) {
            float v = warp_sum(sum[r]);
            if (lane == 0) y[(size_t)(first + r) * N + row] = v;
        }
    }
}

static inline void launch_f32_gemv(const float4* w, const float* x, int N, int K,
                                   int rows, float* y, hipStream_t st) {
    if ((K & 127) == 0 && (rows & 7) == 0) {
        k_f32_gemv_tiled<8><<<dim3((N + 7) / 8, rows / 8), 256, 0, st>>>(w, x, N, K, y);
    } else if ((K & 127) == 0 && (rows & 3) == 0) {
        k_f32_gemv_tiled<4><<<dim3((N + 7) / 8, rows / 4), 256, 0, st>>>(w, x, N, K, y);
    } else {
        k_f32_gemv<<<dim3((N + 7) / 8, rows), 256, 0, st>>>(w, x, N, K, y);
    }
}

__global__ void k_broadcast_emb(const float* __restrict__ emb, float* __restrict__ streams) {
    emb += blockIdx.y*kEmb;
    streams += blockIdx.y*kStreams;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kStreams) streams[i] = emb[i / 3];
}

__global__ void k_hc_read_norm(const float* __restrict__ streams,
                               const float* __restrict__ w,
                               const float* __restrict__ norm,
                               float* __restrict__ out) {
    streams += blockIdx.y*kStreams;
    out += blockIdx.y*kEmb;
    __shared__ float buf[kEmb];
    __shared__ float sm[8];
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kEmb; i += 256) {
        float v = streams[3 * i] * w0 + streams[3 * i + 1] * w1 + streams[3 * i + 2] * w2;
        buf[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(t / (float)kEmb + 1e-5f);
    }
    __syncthreads();
    const float sc = sm[0];
    for (int i = threadIdx.x; i < kEmb; i += 256) out[i] = buf[i] * sc * norm[i];
}

__global__ void k_hc_write_mix(float* __restrict__ streams,
                               const float* __restrict__ w,
                               const float* __restrict__ m,
                               const float* __restrict__ x) {
    streams += blockIdx.y*kStreams;
    x += blockIdx.y*kEmb;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kEmb) return;
    float s0 = streams[3 * i], s1 = streams[3 * i + 1], s2 = streams[3 * i + 2];
    float xi = x[i];
    streams[3 * i]     = s0 * m[0] + s1 * m[1] + s2 * m[2] + w[0] * xi;
    streams[3 * i + 1] = s0 * m[3] + s1 * m[4] + s2 * m[5] + w[1] * xi;
    streams[3 * i + 2] = s0 * m[6] + s1 * m[7] + s2 * m[8] + w[2] * xi;
}

// Exact top-10 sigmoid router with lowest-index tie-break, writing ids & normalized wts directly to mapped host.
__global__ void __launch_bounds__(512) k_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ out_ids,
    float* __restrict__ out_wts) {
    logits += blockIdx.y*kExperts;
    out_ids += blockIdx.y*kTopK;
    out_wts += blockIdx.y*kTopK;
    __shared__ float s_prob[kExperts];
    __shared__ float s_score[kExperts];
    __shared__ int s_best_idx[16];
    __shared__ float s_best_val[16];
    __shared__ int s_sel_id[kTopK];
    __shared__ float s_sel_p[kTopK];

    const int tid = threadIdx.x;
    float p = d_sigmoid(logits[tid]);
    s_prob[tid] = p;
    s_score[tid] = p + bias[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int r = 0; r < kTopK; ++r) {
        float bv = s_score[tid];
        int bi = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_best_val[warp] = bv; s_best_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 16) ? s_best_val[lane] : -1e30f;
            int wi = (lane < 16) ? s_best_idx[lane] : kExperts;
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(wv, off, 32);
                int oi = __shfl_xor(wi, off, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_sel_id[r] = wi;
                s_sel_p[r] = s_prob[wi];
                s_score[wi] = -1e30f;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int j = 0; j < kTopK; ++j) sum += s_sel_p[j];
        float inv = 3.16f / sum;
        for (int j = 0; j < kTopK; ++j) {
            out_ids[j] = s_sel_id[j];
            out_wts[j] = s_sel_p[j] * inv;
        }
    }
}

// Coalesced SoA uint4 MXFP4 cached MoE pass 1: v_perm_b32 + fdot2 with nibble-pair h2_t LDS.
template<int M=1>
__global__ void __launch_bounds__(256) k_moe_up_cached(
    const uint4* __restrict__ up_codes,
    const uint8_t* __restrict__ up_scales,
    const float* __restrict__ x_in,
    const int* __restrict__ slot_ids,
    float* __restrict__ h_out, const int* order = nullptr) {
    __shared__ __align__(16) h2_t xs2[M][24 * 17];
    const int hit = blockIdx.y*M;
    const int slot = slot_ids[hit];
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        const float* x = order ? x_in + (order[hit+r]/kTopK)*kHidden : x_in;
        for (int i = threadIdx.x; i < (kHidden / 2); i += 256) {
            const int b = i >> 4;
            const int j = i & 15;
            xs2[r][17*b+j] = h2_t{(_Float16)x[b*32+j], (_Float16)x[b*32+16+j]};
        }
    }
    __syncthreads();

    const int lane8 = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const size_t base_blk = ((size_t)slot * kInter + (size_t)row) * 24;
    float sum[M] = {};
    #pragma unroll
    for (int b = lane8; b < 24; b += 8) {
        const auto codes = ld_nt_u4(up_codes + base_blk + b);
        const auto scale = up_scales[base_blk + b];
        #pragma unroll
        for (int r = 0; r < M; ++r)
            sum[r] += hip_dot_mxfp4_block_fdot2(codes, scale, xs2[r]+b*17);
    }
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        sum[r] += __shfl_xor(sum[r], 4, 32);
        sum[r] += __shfl_xor(sum[r], 2, 32);
        sum[r] += __shfl_xor(sum[r], 1, 32);
        if (!lane8) h_out[(hit+r)*kInter+row] = d_act(sum[r]);
    }
}

// Coalesced SoA uint4 MXFP4 cached MoE pass 2: v_perm_b32 + fdot2, zero-atomic per-hit output.
template<int M=1>
__global__ void __launch_bounds__(256) k_moe_down_cached(
    const uint4* __restrict__ down_codes,
    const uint8_t* __restrict__ down_scales,
    const float* __restrict__ h_in,
    const int* __restrict__ slot_ids,
    const float* __restrict__ hit_wts,
    float* __restrict__ out_parts, const int* order = nullptr) {
    __shared__ __align__(16) h2_t hs2[M][128 * 17];
    const int hit = blockIdx.y*M;
    const int slot = slot_ids[hit];
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        const float* hp = h_in + (hit+r)*kInter;
        for (int i = threadIdx.x; i < (kInter / 2); i += 256) {
            const int b = i >> 4;
            const int j = i & 15;
            hs2[r][17*b+j] = h2_t{(_Float16)hp[b*32+j], (_Float16)hp[b*32+16+j]};
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;
    const size_t exp_blk = (size_t)slot * kHidden * 128;
    #pragma unroll
    for (int ro = 0; ro < 2; ++ro) {
        const int row = row0 + ro;
        const size_t base_blk = exp_blk + (size_t)row * 128;
        float sum[M] = {};
        #pragma unroll
        for (int b = lane; b < 128; b += 32) {
            const auto codes = ld_nt_u4(down_codes + base_blk + b);
            const auto scale = down_scales[base_blk + b];
            #pragma unroll
            for (int r = 0; r < M; ++r)
                sum[r] += hip_dot_mxfp4_block_fdot2(codes, scale, hs2[r]+b*17);
        }
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            float value = warp_sum(sum[r]);
            const int dst = order ? order[hit+r] : hit;
            if (!lane) out_parts[dst*kHidden+row] = value * hit_wts[hit+r];
        }
    }
}

// Unpacks interleaved 17-byte raw MXFP4 blocks (1B E8M0 scale + 16B codes) into
// SoA uint4 codes + uint8_t scales directly on GPU for streamed prefill misses.
__global__ void __launch_bounds__(256) k_repack_mxfp4_soa_pair(
    const uint8_t* __restrict__ up_raw,
    const uint8_t* __restrict__ dn_raw,
    uint4* __restrict__ up_codes,
    uint8_t* __restrict__ up_scales,
    uint4* __restrict__ dn_codes,
    uint8_t* __restrict__ dn_scales) {
    const size_t b = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (b >= kExpBlocks) return;
    const int is_dn = blockIdx.y;
    const uint8_t* src = (is_dn ? dn_raw : up_raw) + b * 17;
    uint8_t* dst_s = (is_dn ? dn_scales : up_scales) + b;
    uint4* dst_c = (is_dn ? dn_codes : up_codes) + b;
    *dst_s = src[0];
    uint8_t buf[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) buf[i] = src[1 + i];
    uint4 c;
    __builtin_memcpy(&c, buf, 16);
    *dst_c = c;
}

__global__ void __launch_bounds__(256) k_reduce_and_rms_norm_768(
    const float* __restrict__ parts,
    int n_hits,
    const float* __restrict__ cpu_out,
    int has_cpu,
    const float* __restrict__ w,
    float* __restrict__ out) {
    parts += blockIdx.y*kTopK*kHidden;
    cpu_out += blockIdx.y*kHidden;
    out += blockIdx.y*kHidden;
    __shared__ float buf[kHidden];
    __shared__ float sm[8];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < kHidden; i += 256) {
        float v = has_cpu ? cpu_out[i] : 0.0f;
        for (int h = 0; h < n_hits; ++h) v += parts[(size_t)h * kHidden + i];
        buf[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(t / (float)kHidden + 1e-5f);
    }
    __syncthreads();
    float sc = sm[0];
    for (int i = tid; i < kHidden; i += 256) out[i] = buf[i] * sc * w[i];
}

__global__ void k_rms_norm_768(float* __restrict__ x, const float* __restrict__ w) {
    x += blockIdx.y*kHidden;
    __shared__ float sm[8];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < kHidden; i += 256) ss = fmaf(x[i], x[i], ss);
    ss = warp_sum(ss);
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t += __shfl_xor(t, 4, 32);
        t += __shfl_xor(t, 2, 32);
        t += __shfl_xor(t, 1, 32);
        if (lane == 0) sm[0] = rsqrtf(t / (float)kHidden + 1e-5f);
    }
    __syncthreads();
    float sc = sm[0];
    for (int i = tid; i < kHidden; i += 256) x[i] *= sc * w[i];
}

__global__ void k_copy_f32(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}
__global__ void k_f32_to_f16(const float* __restrict__ in, _Float16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (_Float16)in[i];
}
__global__ void k_f16_to_f32(const _Float16* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)in[i];
}

// Fast GPU argmax over 262,144 logits (1st pass 256 blocks -> 2nd pass 1 block).
__global__ void __launch_bounds__(256) k_argmax_p1(const float* __restrict__ x, int* __restrict__ idx, float* __restrict__ val) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int tid = threadIdx.x;
    float bv = -1e30f;
    int bi = kVocab;
    for (int i = blockIdx.x * 256 + tid; i < kVocab; i += gridDim.x * 256) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        int oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -1e30f;
        int wi = (lane < 8) ? si[lane] : kVocab;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(wv, off, 32);
            int oi = __shfl_xor(wi, off, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { val[blockIdx.x] = wv; idx[blockIdx.x] = wi; }
    }
}

__global__ void __launch_bounds__(256) k_argmax_p2(const int* __restrict__ idx_in, const float* __restrict__ val_in, int* __restrict__ out) {
    int tid = threadIdx.x;
    float bv = val_in[tid];
    int bi = idx_in[tid];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        int oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -1e30f;
        int wi = (lane < 8) ? si[lane] : kVocab;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(wv, off, 32);
            int oi = __shfl_xor(wi, off, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out[0] = wi;
    }
}

// ---- GPU Data Structures ----

struct DevBuf {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    explicit DevBuf(size_t b) : bytes(b) { if (b) HIPCK(hipMalloc(&p, b)); }
    ~DevBuf() { if (p) (void)hipFree(p); }
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { if (p) (void)hipFree(p); p = o.p; bytes = o.bytes; o.p = nullptr; o.bytes = 0; }
        return *this;
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

struct Q8Mat {
    DevBuf codes, scales;
    int N = 0, K = 0;
};

struct F32Vec {
    DevBuf data;
    size_t count = 0;
};

struct LayerWeights {
    bool is_gdn = false, is_attn = false, has_ffn = false, is_moe = false;
    int gdn_idx = -1, attn_idx = -1, moe_idx = -1;

    F32Vec hc_attn_read, hc_attn_write, hc_attn_mix, attn_norm;
    F32Vec hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn_norm;
    F32Vec hc_moe_read, ffn_pre_exp_norm, ffn_routed_norm, exp_probs_b, ffn_gate_inp;
    F32Vec ssm_conv1d, ssm_dt, ssm_a, ssm_norm;

    Q8Mat attn_q, attn_k, attn_v, attn_gate, ssm_alpha, ssm_beta, attn_output;
    Q8Mat index_k, index_q;
    F32Vec index_proj, index_kw, index_kb, index_qw, index_qb;
    Q8Mat ffn_up, ffn_down;
    Q8Mat ffn_latent_down, ffn_latent_up, ffn_up_shexp, ffn_down_shexp;

    const uint8_t* up_exps_host = nullptr;
    const uint8_t* down_exps_host = nullptr;
};

static size_t parse_nonneg_env(const char* name, const char* value);

// Global shared SoA uint4 LRU cache across all non-5060M MoE layers, with
// dedicated background DMA stream + 4-slot pinned staging ring (when cap >= 64).
// Optional opt-in policies:
//   - SCORIA_NANO_CACHE_HOT_PCT=0..100 (default 0): segmented SLRU protected hot list
//   - SCORIA_NANO_CACHE_ADAPT=0|1 (default 0): adaptive victim-aware admission with decay
//     (SCORIA_NANO_CACHE_ADMIT_MIN, SCORIA_NANO_CACHE_ADMIT_MAX, SCORIA_NANO_CACHE_DECAY)
struct GlobalExpertCache {
    static constexpr int kPromoRing = 4;
    static constexpr size_t kPromoMaxQ = 8;
    static constexpr int kMinProbSlots = kTopK + (int)kPromoMaxQ + 4;
    struct SlotNode { int key; int slot; };
    struct PromoJob {
        int key = -1;
        int slot = -1;
        const uint8_t* up_src = nullptr;
        const uint8_t* dn_src = nullptr;
    };
    struct RingSlot {
        uint8_t* raw_up = nullptr;
        uint8_t* raw_dn = nullptr;
        hipEvent_t ev = nullptr;
        bool in_use = false;
        int key = -1;
        int slot = -1;
    };
    struct PromoSpan {
        int offset = 0;
        int quads = 0;
        int pairs = 0;
        int singles = 0;
    };
    struct PromoBatch {
        std::vector<PromoJob> jobs;
        std::vector<PromoSpan> spans;
        const int* gpu_slots = nullptr;
        const int* gpu_order = nullptr;
        const float* gpu_wts = nullptr;
        const float* d_latent = nullptr;
        float* d_moe_h = nullptr;
        float* d_routed_parts = nullptr;
        hipEvent_t ev_res_done = nullptr;
        int chunk_size = 4;
    };

    int cap = 0;
    int n_used = 0;
    int hot_cap = 0;
    std::list<SlotNode> lru;                            // probationary (or unified) LRU
    std::list<SlotNode> hot_lru;                        // protected hot SLRU segment
    std::vector<int> slot_of;                           // [40 * 512], -1 if not resident
    std::vector<std::list<SlotNode>::iterator> node_of_slot; // [cap]
    std::vector<uint8_t> slot_is_hot;                   // [cap], 1 iff node is in hot_lru
    std::vector<uint8_t> misses;                        // [40 * 512]
    std::vector<uint8_t> freq;                          // [40 * 512], used when adaptive_admission
    std::vector<uint8_t> slot_in_dma;                   // [cap]
    std::vector<uint8_t> key_in_dma;                    // [40 * 512]
    std::vector<uint32_t> slot_prot_gen;                // [cap], O(1) protected-slot mark
    uint32_t prot_epoch = 0;
    bool direct_dma = false;                            // true when GGUF shards are hipHostRegistered
    double last_batch_dma_ms = 0.0;
    int last_batch_n = 0;
    DevBuf up_codes, up_scales, down_codes, down_scales;

    // Adaptive admission state (opt-in via SCORIA_NANO_CACHE_ADAPT=1)
    bool adaptive_admission = false;
    int admit_min = 2;
    int admit_max = 6;
    int admit_thresh = 2;
    uint32_t decay_interval = 4096;
    uint64_t window_hits = 0;
    uint64_t window_misses = 0;

    // Background promoter state
    bool async_enabled = false;
    hipStream_t st_dma = nullptr;
    hipStream_t st_promo = nullptr;
    hipEvent_t ev_dma_chunk = nullptr;
    hipEvent_t ev_promo_done = nullptr;
    DevBuf d_promo_raw;
    RingSlot ring[kPromoRing]{};
    int next_ring = 0;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_drain;
    std::condition_variable cv_submit;
    std::deque<PromoJob> job_q;
    std::deque<PromoBatch> batch_q;
    bool promo_submitted = true;
    std::vector<std::pair<int, int>> done_q;
    bool stop_req = false;
    bool drain_req = false;
    std::thread worker;
    std::exception_ptr dma_error;  // published under mu, rethrown on the inference thread

    std::vector<uint64_t> route_counts;

    ~GlobalExpertCache() { stop_promoter(); }

    void init(size_t requested_mib) {
        size_t hot_pct = 0;
        if (const char* env = std::getenv("SCORIA_NANO_CACHE_HOT_PCT"); env && *env) {
            hot_pct = parse_nonneg_env("SCORIA_NANO_CACHE_HOT_PCT", env);
            if (hot_pct > 100)
                throw std::runtime_error("SCORIA_NANO_CACHE_HOT_PCT must be in 0..100");
        }
        if (const char* env = std::getenv("SCORIA_NANO_CACHE_ADAPT"); env && *env) {
            if (std::string_view(env) != "0" && std::string_view(env) != "1")
                throw std::runtime_error("SCORIA_NANO_CACHE_ADAPT must be 0 or 1");
            adaptive_admission = std::string_view(env) == "1";
        }
        if (const char* env = std::getenv("SCORIA_NANO_CACHE_ADMIT_MIN"); env && *env) {
            size_t v = parse_nonneg_env("SCORIA_NANO_CACHE_ADMIT_MIN", env);
            if (v < 1 || v > 255)
                throw std::runtime_error("SCORIA_NANO_CACHE_ADMIT_MIN must be in 1..255");
            admit_min = (int)v;
        }
        if (const char* env = std::getenv("SCORIA_NANO_CACHE_ADMIT_MAX"); env && *env) {
            size_t v = parse_nonneg_env("SCORIA_NANO_CACHE_ADMIT_MAX", env);
            if (v < 1 || v > 255)
                throw std::runtime_error("SCORIA_NANO_CACHE_ADMIT_MAX must be in 1..255");
            admit_max = (int)v;
        }
        if (admit_min > admit_max)
            throw std::runtime_error("SCORIA_NANO_CACHE_ADMIT_MIN must be <= SCORIA_NANO_CACHE_ADMIT_MAX");
        if (const char* env = std::getenv("SCORIA_NANO_CACHE_DECAY"); env && *env) {
            size_t v = parse_nonneg_env("SCORIA_NANO_CACHE_DECAY", env);
            if (v > UINT32_MAX)
                throw std::runtime_error("SCORIA_NANO_CACHE_DECAY exceeds uint32 range");
            decay_interval = (uint32_t)v;
        }
        admit_thresh = admit_min;
        window_hits = 0;
        window_misses = 0;

        if (const char* profile = std::getenv("SCORIA_NANO_PROFILE"); profile && string(profile) == "1")
            route_counts.resize(kLayers * kExperts);
        slot_of.assign(kLayers * kExperts, -1);
        misses.assign(kLayers * kExperts, 0);
        freq.assign(adaptive_admission ? kLayers * kExperts : 0, 0);
        key_in_dma.assign(kLayers * kExperts, 0);

        size_t vfree = 0, vtot = 0;
        HIPCK(hipMemGetInfo(&vfree, &vtot));
        const size_t reserve = 1536ull * kMiB;
        const size_t avail_mib = vfree > reserve ? (vfree - reserve) / kMiB : 0;
        const size_t budget_mib = std::min(requested_mib, avail_mib);
        cap = (int)(budget_mib * kMiB / kPairBytes);
        while (cap > 0) {
            hipError_t e1 = hipMalloc(&up_codes.p, (size_t)cap * kExpCodesBytes);
            hipError_t e2 = (e1 == hipSuccess) ? hipMalloc(&up_scales.p, (size_t)cap * kExpScalesBytes) : e1;
            hipError_t e3 = (e2 == hipSuccess) ? hipMalloc(&down_codes.p, (size_t)cap * kExpCodesBytes) : e2;
            hipError_t e4 = (e3 == hipSuccess) ? hipMalloc(&down_scales.p, (size_t)cap * kExpScalesBytes) : e3;
            if (e4 == hipSuccess) {
                up_codes.bytes = (size_t)cap * kExpCodesBytes;
                up_scales.bytes = (size_t)cap * kExpScalesBytes;
                down_codes.bytes = (size_t)cap * kExpCodesBytes;
                down_scales.bytes = (size_t)cap * kExpScalesBytes;
                break;
            }
            if (up_codes.p)    { (void)hipFree(up_codes.p); up_codes.p = nullptr; }
            if (up_scales.p)   { (void)hipFree(up_scales.p); up_scales.p = nullptr; }
            if (down_codes.p)  { (void)hipFree(down_codes.p); down_codes.p = nullptr; }
            if (down_scales.p) { (void)hipFree(down_scales.p); down_scales.p = nullptr; }
            if (e4 != hipErrorOutOfMemory) HIPCK(e4);
            (void)hipGetLastError();
            cap /= 2;
        }
        node_of_slot.resize(cap);
        slot_in_dma.assign(cap, 0);
        slot_prot_gen.assign(cap, 0);
        prot_epoch = 0;
        slot_is_hot.assign(cap, 0);
        hot_cap = 0;
        if (hot_pct > 0 && cap >= 64) {
            hot_cap = std::min((int)((size_t)cap * hot_pct / 100), cap - kMinProbSlots);
        }
        hot_lru.clear();
        lru.clear();
        for (int s = 0; s < cap; ++s) {
            lru.push_back({-1, s});
            node_of_slot[s] = std::prev(lru.end());
        }
        if (cap > 0 && (hot_cap > 0 || adaptive_admission)) {
            fprintf(stderr, "Nano cache policy: hot=%d/%d prob=%d adapt=%d (admit=%d..%d decay=%u)\n",
                    hot_cap, cap, cap - hot_cap, adaptive_admission ? 1 : 0,
                    admit_min, admit_max, decay_interval);
        }
        if (cap > 0) {
            HIPCK(hipStreamCreateWithFlags(&st_dma, hipStreamNonBlocking));
            const int n_ring = (cap >= 64) ? kPromoRing : 1;
            d_promo_raw = DevBuf((size_t)n_ring * 2 * kExpRawBytes);
            for (int r = 0; r < n_ring; ++r) {
                HIPCK(hipHostMalloc(&ring[r].raw_up, kExpRawBytes, hipHostMallocDefault));
                HIPCK(hipHostMalloc(&ring[r].raw_dn, kExpRawBytes, hipHostMallocDefault));
                HIPCK(hipEventCreateWithFlags(&ring[r].ev, hipEventDisableTiming));
            }
            if (cap >= 64) {
                HIPCK(hipStreamCreateWithFlags(&st_promo, hipStreamNonBlocking));
                HIPCK(hipEventCreateWithFlags(&ev_dma_chunk, hipEventDisableTiming));
                HIPCK(hipEventCreateWithFlags(&ev_promo_done, hipEventDisableTiming));
                async_enabled = true;
                worker = std::thread([this] {
                    try { worker_loop(); }
                    catch (...) {
                        std::lock_guard<std::mutex> lk(mu);
                        dma_error = std::current_exception();
                        promo_submitted = true;
                        cv_drain.notify_all();
                        cv_submit.notify_all();
                    }
                });
            }
        }
    }

    void reap_ring_locked_or_free(bool wait_all) {
        std::vector<std::pair<int, int>> ready;
        for (int r = 0; r < kPromoRing; ++r) {
            auto& rs = ring[r];
            if (!rs.in_use) continue;
            auto status = wait_all ? hipEventSynchronize(rs.ev) : hipEventQuery(rs.ev);
            if (!wait_all && status == hipErrorNotReady) continue;
            HIPCK(status);
            ready.emplace_back(rs.key, rs.slot);
            rs.in_use = false;
        }
        if (!ready.empty()) {
            std::lock_guard<std::mutex> lk(mu);
            for (auto& kv : ready) done_q.push_back(kv);
        }
    }

    static void copy_nt_aligned(uint8_t* dst, const uint8_t* src, size_t bytes) {
#if defined(__AVX2__)
        if (((uintptr_t)dst & 31u) == 0 && (bytes & 31u) == 0) {
            for (size_t i = 0; i < bytes; i += 32) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
            }
            _mm_sfence();
            return;
        }
#endif
        std::memcpy(dst, src, bytes);
    }

    void dma_repack_job(const PromoJob& job) {
        int r = next_ring++ & (kPromoRing - 1);
        auto& rs = ring[r];
        if (rs.in_use) {
            HIPCK(hipEventSynchronize(rs.ev));
            {
                std::lock_guard<std::mutex> lk(mu);
                done_q.emplace_back(rs.key, rs.slot);
            }
            rs.in_use = false;
        }
        const uint8_t* up_src = job.up_src;
        const uint8_t* dn_src = job.dn_src;
        if (!direct_dma) {
            copy_nt_aligned(rs.raw_up, job.up_src, kExpRawBytes);
            copy_nt_aligned(rs.raw_dn, job.dn_src, kExpRawBytes);
            up_src = rs.raw_up;
            dn_src = rs.raw_dn;
        }
        uint8_t* d_ur = d_promo_raw.p + (size_t)r * 2 * kExpRawBytes;
        uint8_t* d_dr = d_ur + kExpRawBytes;
        HIPCK(hipMemcpyAsync(d_ur, up_src, kExpRawBytes, hipMemcpyHostToDevice, st_dma));
        HIPCK(hipMemcpyAsync(d_dr, dn_src, kExpRawBytes, hipMemcpyHostToDevice, st_dma));
        k_repack_mxfp4_soa_pair<<<dim3((kExpBlocks + 255) / 256, 2), 256, 0, st_dma>>>(
            d_ur, d_dr,
            (uint4*)(up_codes.p + (size_t)job.slot * kExpCodesBytes),
            up_scales.p + (size_t)job.slot * kExpScalesBytes,
            (uint4*)(down_codes.p + (size_t)job.slot * kExpCodesBytes),
            down_scales.p + (size_t)job.slot * kExpScalesBytes);
        HIPCK(hipEventRecord(rs.ev, st_dma));
        rs.key = job.key;
        rs.slot = job.slot;
        rs.in_use = true;
    }

    template<int M>
    void launch_promo_wave(const PromoBatch& b, int offset, int n) {
        static_assert(kRoutes % M == 0);
        const auto* up_c = (const uint4*)up_codes.p;
        const auto* dn_c = (const uint4*)down_codes.p;
        for (; n > 0; n -= kRoutes, offset += kRoutes) {
            int blocks = std::min(n, kRoutes) / M;
            k_moe_up_cached<M><<<dim3(kInter / 32, blocks), 256, 0, st_promo>>>(
                up_c, up_scales.p, b.d_latent, b.gpu_slots + offset, b.d_moe_h, b.gpu_order + offset);
            k_moe_down_cached<M><<<dim3(kHidden / 16, blocks), 256, 0, st_promo>>>(
                dn_c, down_scales.p, b.d_moe_h, b.gpu_slots + offset, b.gpu_wts + offset,
                b.d_routed_parts, b.gpu_order + offset);
        }
    }

    void worker_loop() {
        HIPCK(hipSetDevice(0));
        for (;;) {
            PromoJob job;
            PromoBatch batch;
            bool has_job = false;
            bool has_batch = false;
            bool do_drain = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                while (!stop_req && !drain_req && job_q.empty() && batch_q.empty()) {
                    bool any_in_use = false;
                    for (int r = 0; r < kPromoRing; ++r) any_in_use |= ring[r].in_use;
                    if (any_in_use) {
                        lk.unlock();
                        reap_ring_locked_or_free(false);
                        lk.lock();
                        if (!stop_req && !drain_req && job_q.empty() && batch_q.empty()) {
                            cv_work.wait_for(lk, std::chrono::microseconds(200));
                        }
                    } else {
                        cv_work.wait(lk);
                    }
                }
                if (!batch_q.empty()) {
                    batch = std::move(batch_q.front());
                    batch_q.pop_front();
                    has_batch = true;
                } else if (!job_q.empty()) {
                    job = job_q.front();
                    job_q.pop_front();
                    has_job = true;
                } else if (drain_req) {
                    do_drain = true;
                } else if (stop_req) {
                    break;
                }
            }
            if (has_batch) {
                const int total = (int)batch.jobs.size();
                const auto t_b0 = (total > kPromoRing) ? clk::now() : clk::time_point{};
                int launched = 0;
                bool waited_res = false;
                for (int i = 0; i < total; ++i) {
                    reap_ring_locked_or_free(false);
                    dma_repack_job(batch.jobs[i]);
                    if ((i + 1) % batch.chunk_size == 0 || i + 1 == total) {
                        HIPCK(hipEventRecord(ev_dma_chunk, st_dma));
                        if (!waited_res && batch.ev_res_done) {
                            HIPCK(hipStreamWaitEvent(st_promo, batch.ev_res_done, 0));
                            waited_res = true;
                        }
                        HIPCK(hipStreamWaitEvent(st_promo, ev_dma_chunk, 0));
                        for (int j = launched; j <= i; ++j) {
                            const auto& sp = batch.spans[j];
                            int off = sp.offset;
                            if (sp.quads) { launch_promo_wave<4>(batch, off, sp.quads * 4); off += sp.quads * 4; }
                            if (sp.pairs) { launch_promo_wave<2>(batch, off, sp.pairs * 2); off += sp.pairs * 2; }
                            if (sp.singles) launch_promo_wave<1>(batch, off, sp.singles);
                        }
                        launched = i + 1;
                    }
                }
                HIPCK(hipEventRecord(ev_promo_done, st_promo));
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (total > kPromoRing) {
                        last_batch_dma_ms = std::chrono::duration<double, std::milli>(clk::now() - t_b0).count();
                        last_batch_n = total - kPromoRing;
                    }
                    promo_submitted = true;
                }
                cv_submit.notify_all();
                reap_ring_locked_or_free(false);
            } else if (has_job) {
                reap_ring_locked_or_free(false);
                dma_repack_job(job);
                reap_ring_locked_or_free(false);
            } else if (do_drain) {
                reap_ring_locked_or_free(true);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    drain_req = false;
                }
                cv_drain.notify_all();
            }
        }
        reap_ring_locked_or_free(true);
    }

    void poll_completed() {
        if (!async_enabled) return;
        std::vector<std::pair<int, int>> ready;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (dma_error) std::rethrow_exception(dma_error);
            if (done_q.empty()) return;
            ready.swap(done_q);
        }
        for (auto [key, slot] : ready) {
            auto vit = node_of_slot[slot];
            vit->key = key;
            slot_of[key] = slot;
            slot_in_dma[slot] = 0;
            key_in_dma[key] = 0;
            lru.splice(lru.begin(), lru, vit);
        }
    }

    void drain_promotions() {
        if (!async_enabled) return;
        {
            std::unique_lock<std::mutex> lk(mu);
            drain_req = true;
            cv_work.notify_all();
            cv_drain.wait(lk, [this] { return !drain_req || dma_error; });
        }
        poll_completed();
    }

    void wait_promo_submitted() {
        if (!async_enabled) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_submit.wait(lk, [this] { return promo_submitted || dma_error; });
        if (dma_error) std::rethrow_exception(dma_error);
    }

    void stop_promoter() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_req = true;
                cv_work.notify_all();
            }
            worker.join();
        }
        async_enabled = false;
        // A failed worker may not have recorded the last ring event.
        if (st_promo) (void)hipStreamSynchronize(st_promo);
        if (st_dma) (void)hipStreamSynchronize(st_dma);
        for (int r = 0; r < kPromoRing; ++r) {
            if (ring[r].ev)     { (void)hipEventDestroy(ring[r].ev); ring[r].ev = nullptr; }
            if (ring[r].raw_up) { (void)hipHostFree(ring[r].raw_up); ring[r].raw_up = nullptr; }
            if (ring[r].raw_dn) { (void)hipHostFree(ring[r].raw_dn); ring[r].raw_dn = nullptr; }
            ring[r].in_use = false;
        }
        if (ev_dma_chunk)  { (void)hipEventDestroy(ev_dma_chunk); ev_dma_chunk = nullptr; }
        if (ev_promo_done) { (void)hipEventDestroy(ev_promo_done); ev_promo_done = nullptr; }
        if (st_promo)      { (void)hipStreamDestroy(st_promo); st_promo = nullptr; }
        if (st_dma)        { (void)hipStreamDestroy(st_dma); st_dma = nullptr; }
        d_promo_raw = DevBuf();
    }

    void adapt_and_decay() {
        const uint64_t total = window_hits + window_misses;
        if (total > 0) {
            const double hr = (double)window_hits / (double)total;
            if (hr >= 0.80) {
                admit_thresh = std::min(admit_max, admit_thresh + 1);
            } else if (hr < 0.55) {
                admit_thresh = std::max(admit_min, admit_thresh - 1);
            }
        }
        for (auto& m : misses) m >>= 1;
        for (auto& f : freq) f >>= 1;
        window_hits = 0;
        window_misses = 0;
    }

    // Only completed slots can enter hot_lru; DMA always takes from lru.
    void touch(int s) {
        auto it = node_of_slot[s];
        if (!hot_cap) {
            lru.splice(lru.begin(), lru, it);
        } else if (slot_is_hot[s]) {
            hot_lru.splice(hot_lru.begin(), hot_lru, it);
        } else {
            if ((int)hot_lru.size() == hot_cap) {
                slot_is_hot[hot_lru.back().slot] = 0;
                lru.splice(lru.begin(), hot_lru, std::prev(hot_lru.end()));
            }
            slot_is_hot[s] = 1;
            hot_lru.splice(hot_lru.begin(), lru, it);
        }
    }

    int peek_victim_key() const {
        for (auto rit = lru.rbegin(); rit != lru.rend(); ++rit) {
            if (!slot_in_dma[rit->slot]) return rit->key;
        }
        return -1;
    }

    // Place drained preloaded keys in exact rank order (keys[0] = hottest).
    // Top min(keys.size(), hot_cap) enter the protected hot segment; the rest
    // enter the probationary MRU head, leaving any empty slots at the tail.
    // Caller must ensure no DMA promotions are in flight.
    void arrange_preloaded(const std::vector<int>& keys) {
        const int n = (int)keys.size();
        for (int idx = n - 1; idx >= 0; --idx) {
            int key = keys[idx];
            if (slot_of[key] < 0) throw std::runtime_error("Incomplete Nano preload");
            touch(slot_of[key]);
            if (adaptive_admission) freq[key] = 8 - 2 * (4 * idx / n);
        }
    }

    int lookup_and_touch(int layer, int expert) {
        if (!route_counts.empty()) ++route_counts[layer * kExperts + expert];
        if (cap <= 0) return -1;
        int key = layer * kExperts + expert;
        int s = slot_of[key];
        if (s >= 0) {
            touch(s);
            if (adaptive_admission) {
                if (freq[key] < 255) ++freq[key];
                ++window_hits;
                if (decay_interval > 0 && window_hits + window_misses >= decay_interval)
                    adapt_and_decay();
            }
        }
        return s;
    }

    void record_miss(int layer, int expert) {
        if (cap <= 0) return;
        int key = layer * kExperts + expert;
        if (misses[key] < 255) ++misses[key];
        if (adaptive_admission) {
            if (freq[key] < 255) ++freq[key];
            ++window_misses;
            if (decay_interval > 0 && window_hits + window_misses >= decay_interval)
                adapt_and_decay();
        }
    }

    int demand(int layer, int expert) const {
        int key = layer * kExperts + expert;
        if (!adaptive_admission) return misses[key];
        return (int)freq[key] * 256 + (int)misses[key];
    }

    bool should_promote(int layer, int expert) const {
        if (cap <= 0) return false;
        int key = layer * kExperts + expert;
        if (slot_of[key] >= 0 || key_in_dma[key]) return false;
        if (n_used < cap || cap < 64) return true;
        if (!adaptive_admission) return misses[key] >= 2;
        if (misses[key] < admit_thresh) return false;
        const int victim_key = peek_victim_key();
        if (victim_key < 0) return true;
        return (int)freq[key] >= (int)freq[victim_key];
    }

    // Pick an LRU victim slot not in `protected_slots[0..n_prot-1]` and not currently in DMA.
    int pick_victim_slot(const int* protected_slots, int n_prot, uint32_t& evictions, std::list<SlotNode>::iterator& out_vit) {
        if (cap <= 0) return -1;
        auto rit = lru.rbegin();
        for (; rit != lru.rend(); ++rit) {
            if (slot_in_dma[rit->slot]) continue;
            bool busy = false;
            for (int p = 0; p < n_prot; ++p) {
                if (protected_slots[p] == rit->slot) { busy = true; break; }
            }
            if (!busy) break;
        }
        if (rit == lru.rend()) return -1;
        out_vit = std::prev(rit.base());
        int old_key = out_vit->key;
        if (old_key >= 0) {
            slot_of[old_key] = -1;
            out_vit->key = -1;
            ++evictions;
        } else {
            ++n_used;
        }
        return out_vit->slot;
    }

    bool enqueue_async(int layer, int expert, const uint8_t* up_bank, const uint8_t* down_bank,
                       const int* protected_slots, int n_prot, uint32_t& evictions, size_t limit=kPromoMaxQ, int* reserved=nullptr) {
        if (!async_enabled) return false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (job_q.size() >= limit) return false;
        }
        std::list<SlotNode>::iterator vit;
        int slot = pick_victim_slot(protected_slots, n_prot, evictions, vit);
        if (slot < 0) return false;
        int key = layer * kExperts + expert;
        if (reserved) *reserved = slot;
        slot_in_dma[slot] = 1;
        key_in_dma[key] = 1;
        misses[key] = 0;
        lru.splice(lru.begin(), lru, vit);
        {
            std::lock_guard<std::mutex> lk(mu);
            job_q.push_back({key, slot,
                             up_bank + (size_t)expert * kExpRawBytes,
                             down_bank + (size_t)expert * kExpRawBytes});
        }
        cv_work.notify_one();
        return true;
    }

    void mark_protected(const int* protected_slots, int n_prot) {
        if (++prot_epoch == 0) {
            std::fill(slot_prot_gen.begin(), slot_prot_gen.end(), 0u);
            prot_epoch = 1;
        }
        for (int p = 0; p < n_prot; ++p) {
            int s = protected_slots[p];
            if (s >= 0 && s < cap) slot_prot_gen[s] = prot_epoch;
        }
    }

    int pick_victim_slot_marked(uint32_t& evictions, std::list<SlotNode>::iterator& out_vit) {
        if (cap <= 0) return -1;
        auto rit = lru.rbegin();
        for (; rit != lru.rend(); ++rit) {
            if (slot_in_dma[rit->slot] || slot_prot_gen[rit->slot] == prot_epoch) continue;
            break;
        }
        if (rit == lru.rend()) return -1;
        out_vit = std::prev(rit.base());
        int old_key = out_vit->key;
        if (old_key >= 0) {
            slot_of[old_key] = -1;
            out_vit->key = -1;
            ++evictions;
        } else {
            ++n_used;
        }
        return out_vit->slot;
    }

    int reserve_promo_slot(int layer, int expert, uint32_t& evictions) {
        if (!async_enabled) return -1;
        std::list<SlotNode>::iterator vit;
        int slot = pick_victim_slot_marked(evictions, vit);
        if (slot < 0) return -1;
        int key = layer * kExperts + expert;
        slot_in_dma[slot] = 1;
        key_in_dma[key] = 1;
        misses[key] = 0;
        lru.splice(lru.begin(), lru, vit);
        return slot;
    }

    void submit_promo_batch(PromoBatch&& batch) {
        {
            std::lock_guard<std::mutex> lk(mu);
            promo_submitted = false;
            batch_q.push_back(std::move(batch));
        }
        cv_work.notify_one();
    }

    int promote_sync(int layer, int expert, const uint8_t* up_bank, const uint8_t* down_bank,
                     const int* protected_slots, int n_prot, uint32_t& evictions, hipStream_t st) {
        std::list<SlotNode>::iterator vit;
        int slot = pick_victim_slot(protected_slots, n_prot, evictions, vit);
        if (slot < 0) return -1;
        int key = layer * kExperts + expert;
        const uint8_t* up_src = up_bank + (size_t)expert * kExpRawBytes;
        const uint8_t* dn_src = down_bank + (size_t)expert * kExpRawBytes;
        if (!direct_dma) {
            auto& rs = ring[0];
            copy_nt_aligned(rs.raw_up, up_src, kExpRawBytes);
            copy_nt_aligned(rs.raw_dn, dn_src, kExpRawBytes);
            up_src = rs.raw_up;
            dn_src = rs.raw_dn;
        }
        uint8_t* d_ur = d_promo_raw.p;
        uint8_t* d_dr = d_ur + kExpRawBytes;
        HIPCK(hipMemcpyAsync(d_ur, up_src, kExpRawBytes, hipMemcpyHostToDevice, st));
        HIPCK(hipMemcpyAsync(d_dr, dn_src, kExpRawBytes, hipMemcpyHostToDevice, st));
        k_repack_mxfp4_soa_pair<<<dim3((kExpBlocks + 255) / 256, 2), 256, 0, st>>>(
            d_ur, d_dr,
            (uint4*)(up_codes.p + (size_t)slot * kExpCodesBytes),
            up_scales.p + (size_t)slot * kExpScalesBytes,
            (uint4*)(down_codes.p + (size_t)slot * kExpCodesBytes),
            down_scales.p + (size_t)slot * kExpScalesBytes);
        vit->key = key;
        slot_of[key] = slot;
        misses[key] = 0;
        lru.splice(lru.begin(), lru, vit);
        return slot;
    }
};

struct PrefillStream {
    static constexpr int kMaxSlots = 16;
    struct HostSlot {
        uint8_t* up_raw = nullptr;
        uint8_t* dn_raw = nullptr;
        hipEvent_t ev = nullptr;
        bool in_use = false;
    };
    int n_slots = 0;
    int next_slot = 0;
    HostSlot slots[kMaxSlots]{};
    DevBuf d_up_raw, d_dn_raw;
    DevBuf d_up_codes, d_up_scales, d_dn_codes, d_dn_scales;

    void init(const PrefillConfig& cfg) {
        release();
        if (!cfg.stream_misses) return;
        constexpr size_t kSlotVram = 2ull * kPairBytes; // raw + SoA pair
        const size_t budget_bytes = cfg.stream_mib * kMiB;
        int want = std::clamp(cfg.stream_slots, 1, kMaxSlots);
        int max_by_budget = (int)(budget_bytes / kSlotVram);
        want = std::min(want, max_by_budget);
        if (want <= 0) return;

        size_t vfree = 0, vtot = 0;
        HIPCK(hipMemGetInfo(&vfree, &vtot));
        const size_t reserve = 1536ull * kMiB;
        const size_t avail = vfree > reserve ? vfree - reserve : 0;
        want = std::min(want, (int)(avail / kSlotVram));
        while (want > 0) {
            hipError_t e1 = hipMalloc(&d_up_raw.p, (size_t)want * kExpRawBytes);
            hipError_t e2 = (e1 == hipSuccess) ? hipMalloc(&d_dn_raw.p, (size_t)want * kExpRawBytes) : e1;
            hipError_t e3 = (e2 == hipSuccess) ? hipMalloc(&d_up_codes.p, (size_t)want * kExpCodesBytes) : e2;
            hipError_t e4 = (e3 == hipSuccess) ? hipMalloc(&d_up_scales.p, (size_t)want * kExpScalesBytes) : e3;
            hipError_t e5 = (e4 == hipSuccess) ? hipMalloc(&d_dn_codes.p, (size_t)want * kExpCodesBytes) : e4;
            hipError_t e6 = (e5 == hipSuccess) ? hipMalloc(&d_dn_scales.p, (size_t)want * kExpScalesBytes) : e5;
            if (e6 == hipSuccess) {
                d_up_raw.bytes = (size_t)want * kExpRawBytes;
                d_dn_raw.bytes = (size_t)want * kExpRawBytes;
                d_up_codes.bytes = (size_t)want * kExpCodesBytes;
                d_up_scales.bytes = (size_t)want * kExpScalesBytes;
                d_dn_codes.bytes = (size_t)want * kExpCodesBytes;
                d_dn_scales.bytes = (size_t)want * kExpScalesBytes;
                break;
            }
            d_up_raw = DevBuf(); d_dn_raw = DevBuf();
            d_up_codes = DevBuf(); d_up_scales = DevBuf();
            d_dn_codes = DevBuf(); d_dn_scales = DevBuf();
            if (e6 != hipErrorOutOfMemory) HIPCK(e6);
            (void)hipGetLastError();
            want /= 2;
        }
        int allocated = 0;
        for (int r = 0; r < want; ++r) {
            if (hipHostMalloc(&slots[r].up_raw, kExpRawBytes, hipHostMallocDefault) != hipSuccess ||
                hipHostMalloc(&slots[r].dn_raw, kExpRawBytes, hipHostMallocDefault) != hipSuccess ||
                hipEventCreateWithFlags(&slots[r].ev, hipEventDisableTiming) != hipSuccess) {
                (void)hipGetLastError();
                break;
            }
            ++allocated;
        }
        if (allocated == 0) {
            release();
            return;
        }
        for (int r = allocated; r < want; ++r) {
            if (slots[r].up_raw) { (void)hipHostFree(slots[r].up_raw); slots[r].up_raw = nullptr; }
            if (slots[r].dn_raw) { (void)hipHostFree(slots[r].dn_raw); slots[r].dn_raw = nullptr; }
            if (slots[r].ev) { (void)hipEventDestroy(slots[r].ev); slots[r].ev = nullptr; }
        }
        n_slots = allocated;
    }

    void release() {
        for (int r = 0; r < kMaxSlots; ++r) {
            if (slots[r].ev) { (void)hipEventDestroy(slots[r].ev); slots[r].ev = nullptr; }
            if (slots[r].up_raw) { (void)hipHostFree(slots[r].up_raw); slots[r].up_raw = nullptr; }
            if (slots[r].dn_raw) { (void)hipHostFree(slots[r].dn_raw); slots[r].dn_raw = nullptr; }
            slots[r].in_use = false;
        }
        d_up_raw = DevBuf(); d_dn_raw = DevBuf();
        d_up_codes = DevBuf(); d_up_scales = DevBuf();
        d_dn_codes = DevBuf(); d_dn_scales = DevBuf();
        n_slots = 0;
        next_slot = 0;
    }

    ~PrefillStream() { release(); }
};

static size_t parse_nonneg_env(const char* name, const char* value) {
    size_t out = 0;
    auto end = value + std::strlen(value);
    auto res = std::from_chars(value, end, out);
    if (res.ec != std::errc{} || res.ptr != end)
        throw std::runtime_error(string(name) + " must be a nonnegative integer");
    return out;
}

static bool parse_bool_env(const char* name) {
    const char* value = std::getenv(name);
    if (!value) return false;
    if (std::string_view(value) == "0") return false;
    if (std::string_view(value) == "1") return true;
    throw std::runtime_error(string(name) + " must be 0 or 1");
}

struct DecodeProfile {
    uint64_t steps = 0;
    uint64_t moe_layers = 0;
    uint64_t hit_only_layers = 0;
    uint64_t miss_layers = 0;
    uint64_t cu_layers = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    double step_ms = 0.0;
    double emb_ms = 0.0;
    double router_sub_ms = 0.0;
    double attn_sub_ms = 0.0;
    double router_wait_ms = 0.0;
    double latent_wait_ms = 0.0;
    double cache_lookup_ms = 0.0;
    double hit_sub_ms = 0.0;
    double cpu_miss_ms = 0.0;
    double cu_wait_ms = 0.0;
    double tail_sub_ms = 0.0;
    double promo_ms = 0.0;
    double head_wait_ms = 0.0;
};

#include "nano_draft.inc"

struct NanoEngine {
    std::unique_ptr<NanoDraft> draft;
    Vec draft_input;
    std::unique_ptr<GgufState> model;
    hipStream_t st = nullptr;
    hipEvent_t ev_router = nullptr;
    hipEvent_t ev_latent = nullptr;
    hipEvent_t ev_res_done = nullptr;

    LayerWeights L[kLayers];
    F32Vec hc_head_read, output_norm;
    Q8Mat lm_head;
    const uint8_t* emb_host = nullptr;

    // State buffers
    DevBuf d_streams, d_x, d_shortcut, d_y, d_qkv, d_gate, d_alpha, d_beta;
    DevBuf d_q_attn, d_y_attn, d_split_scores;
    DevBuf d_ffn_h, d_rlogits, d_latent, d_routed, d_routed_parts, d_shared, d_moe_h, d_promo_moe_h, d_logits;
    DevBuf d_conv, d_state, d_kv_k, d_kv_v;
    bool kv_stream = false;
    int kv_cache_pos = 8192;
    int kv_max_pos = 0;
    void* kv_host_k = nullptr;
    void* kv_host_v = nullptr;
    __half* kv_dev_k = nullptr;
    __half* kv_dev_v = nullptr;
    DevBuf d_kv_tag, d_kv_claim, d_kv_gather_k, d_kv_gather_v, d_kv_tmp_k, d_kv_tmp_v;
    DevBuf d_kv_pool_k, d_kv_pool_v;
    DevBuf d_kv_bits, d_kv_wpref, d_kv_btot, d_kv_bpref, d_kv_uniq_ids, d_kv_pos2uniq, d_kv_remap_ids, d_kv_uniq_cnt;
    DevBuf d_hits;
    DevBuf d_arg_i, d_arg_v, d_arg_out, d_pair;
    DevBuf d_ids_fb, d_wts_fb, d_lat_fb, d_slot_fb, d_hwts_fb, d_cpu_fb;

    // Dual-registered zero-copy staging buffer
    void* stage_buf = nullptr;
    void* hip_dev_stage = nullptr;
    bool hip_mapped = false;
    void* prefill_stage_buf = nullptr;
    void* prefill_dev_stage = nullptr;
    int max_prefill_rows = kBatch;
    bool wmma_prefill = false, wave_gemv = false;
    PrefillConfig pf_cfg;
    PrefillStream pf_stream;
    std::vector<int> pf_hits, pf_misses, pf_slots;
    float* h_lat_f32 = nullptr;
    _Float16* h_lat_f16 = nullptr;
    int* h_ids = nullptr;
    float* h_wts = nullptr;
    float* h_out_f32 = nullptr;
    _Float16* h_out_f16 = nullptr;
    int* h_slot_ids = nullptr;
    float* h_hit_wts = nullptr;
    float* h_cpu_out = nullptr;

    // Optional RTX 5060M 4-layer static vault
#ifdef SCORIA_CUDA
    std::unique_ptr<Nano5060m> cu;
#endif
    int cu_slot_of_layer[kLayers];
    bool fp16_5060m = false;

    // Global shared Tier-1 XTX expert cache for non-5060M MoE layers
    GlobalExpertCache cache;
    bool pin_experts = false;
    std::vector<void*> pinned_shards;
    int promo_chunk = 4;

    // CPU Tier-3 scratch
#ifdef SCORIA_VULKAN_MOE
    std::unique_ptr<VulkanVision> igpu;
    int hybrid_pct = 0;
    uint64_t hybrid_cpu_routes = 0, hybrid_igpu_routes = 0;
#endif
    int cpu_threads = 14;
    int pf_cpu_threads = 14;
    std::vector<float> cpu_scratch;
    std::vector<float> emb_tmp;
    const float* vis_rows = nullptr;
    int vis_n_rows = 0;
    int pos = 0;
    int capacity;
    DevBuf index_cache, index_tmp, index_keys, index_work, index_ids;
    DevBuf index_q_batch, index_w_batch, index_keys_batch, index_work_batch, index_ids_batch, index_tile_batch;

    // Stats & telemetry
    bool print_stats = false;
    bool profile_decode = false;
    bool split_router = false;
    bool prefetch_misses = false;
    bool defer_promo = false;
    DecodeProfile dec_prof;
    double wait_ms = 0, wait_latent_ms = 0, wait_promo_ms = 0, pf_host_ms = 0, cpu_ms = 0, cuda_ms = 0;
    static double since(clk::time_point t) {
        return std::chrono::duration<double,std::milli>(clk::now()-t).count();
    }
    DevBuf proposal_conv, proposal_state;
    DevBuf prefix_conv, prefix_state;
    bool trace_cache = false;
    double load_s = 0.0;
    uint64_t stat_hits = 0, stat_misses = 0, stat_5060m_calls = 0, stat_promos = 0;
    uint64_t stat_pf_stream_exps = 0, stat_pf_stream_routes = 0, stat_pf_cpu_routes = 0;
    unsigned step_hits[kLayers]{}, step_misses[kLayers]{};
    uint32_t step_evictions = 0, step_promos = 0;

    const GgufRawTensor& get_t(const string& prefix, const string& name) {
        string full = prefix + name;
        if (!name.ends_with(".bias")) full += ".weight";
        return model->raw.at(full);
    }

    bool has_t(const string& prefix, const string& name) const {
        return model->raw.contains(prefix + name + ".weight");
    }

    struct StartupUploadPipe {
        static constexpr int kHostSlots = 4;
        static constexpr int kDevSlots = 2;
        static constexpr size_t kStage = 32ull << 20;

        void* h_stage[kHostSlots]{};
        void* d_raw[kDevSlots]{};
        hipStream_t s_dma = nullptr;
        hipStream_t s_rep = nullptr;
        hipEvent_t ev_h2d[kHostSlots]{};
        hipEvent_t ev_rep[kDevSlots]{};
        bool h_busy[kHostSlots]{};
        bool d_busy[kDevSlots]{};
        size_t h_off[kHostSlots]{};
        int h_cur = 0;
        int d_cur = 0;

        StartupUploadPipe() {
            for (int i = 0; i < kHostSlots; ++i) HIPCK(hipHostMalloc(&h_stage[i], kStage));
            for (int i = 0; i < kDevSlots; ++i) HIPCK(hipMalloc(&d_raw[i], kStage));
            HIPCK(hipStreamCreateWithFlags(&s_dma, hipStreamNonBlocking));
            HIPCK(hipStreamCreateWithFlags(&s_rep, hipStreamNonBlocking));
            for (int i = 0; i < kHostSlots; ++i) HIPCK(hipEventCreateWithFlags(&ev_h2d[i], hipEventDisableTiming));
            for (int i = 0; i < kDevSlots; ++i) HIPCK(hipEventCreateWithFlags(&ev_rep[i], hipEventDisableTiming));
        }

        ~StartupUploadPipe() {
            if (s_dma) (void)hipStreamSynchronize(s_dma);
            if (s_rep) (void)hipStreamSynchronize(s_rep);
            for (int i = 0; i < kHostSlots; ++i) if (ev_h2d[i]) (void)hipEventDestroy(ev_h2d[i]);
            for (int i = 0; i < kDevSlots; ++i) if (ev_rep[i]) (void)hipEventDestroy(ev_rep[i]);
            if (s_rep) (void)hipStreamDestroy(s_rep);
            if (s_dma) (void)hipStreamDestroy(s_dma);
            for (int i = 0; i < kDevSlots; ++i) if (d_raw[i]) (void)hipFree(d_raw[i]);
            for (int i = 0; i < kHostSlots; ++i) if (h_stage[i]) (void)hipHostFree(h_stage[i]);
        }

        void close_slot() {
            if (h_off[h_cur] == 0) return;
            HIPCK(hipEventRecord(ev_h2d[h_cur], s_dma));
            h_busy[h_cur] = true;
            h_off[h_cur] = 0;
            h_cur = (h_cur + 1) & (kHostSlots - 1);
        }

        void acquire_space(size_t need) {
            const size_t aligned = (need + 15u) & ~size_t(15u);
            if (h_off[h_cur] > 0 && h_off[h_cur] + aligned > kStage) close_slot();
            if (h_off[h_cur] == 0 && h_busy[h_cur]) {
                HIPCK(hipEventSynchronize(ev_h2d[h_cur]));
                h_busy[h_cur] = false;
            }
        }

        void upload_raw_async(void* dev_ptr, const uint8_t* src, size_t bytes) {
            for (size_t o = 0; o < bytes; o += kStage) {
                const size_t n = std::min(kStage, bytes - o);
                acquire_space(n);
                const size_t off = h_off[h_cur];
                uint8_t* dst = static_cast<uint8_t*>(h_stage[h_cur]) + off;
                std::memcpy(dst, src + o, n);
                HIPCK(hipMemcpyAsync(static_cast<uint8_t*>(dev_ptr) + o, dst, n,
                                     hipMemcpyHostToDevice, s_dma));
                h_off[h_cur] += (n + 15u) & ~size_t(15u);
                if (h_off[h_cur] >= kStage) close_slot();
            }
        }

        void upload_q8_async(const uint8_t* src, int rows, int width,
                             int8_t* d_codes, uint16_t* d_scales) {
            const size_t n_blk = (size_t)(width / 32);
            const size_t rb = n_blk * 34u;
            if (rb == 0 || rb > kStage)
                throw std::runtime_error("Nano Q8_0 row too large for staging buffer");
            const size_t max_rows = std::max<size_t>(1, kStage / rb);
            for (size_t r0 = 0; r0 < (size_t)rows; r0 += max_rows) {
                const size_t nr = std::min(max_rows, (size_t)rows - r0);
                const size_t nbytes = nr * rb;
                acquire_space(nbytes);
                const size_t off = h_off[h_cur];
                uint8_t* dst = static_cast<uint8_t*>(h_stage[h_cur]) + off;
                std::memcpy(dst, src + r0 * rb, nbytes);
                h_off[h_cur] += (nbytes + 15u) & ~size_t(15u);

                if (d_busy[d_cur]) HIPCK(hipStreamWaitEvent(s_dma, ev_rep[d_cur], 0));
                HIPCK(hipMemcpyAsync(d_raw[d_cur], dst, nbytes, hipMemcpyHostToDevice, s_dma));
                const int h_idx = h_cur;
                close_slot();

                HIPCK(hipStreamWaitEvent(s_rep, ev_h2d[h_idx], 0));
                kq_repack::launch_q8_0_soa(d_raw[d_cur], nr, (size_t)width,
                                           d_codes + r0 * (size_t)width,
                                           d_scales + r0 * n_blk,
                                           s_rep);
                HIPCK(hipEventRecord(ev_rep[d_cur], s_rep));
                d_busy[d_cur] = true;
                d_cur = (d_cur + 1) & (kDevSlots - 1);
            }
        }

        void sync_all() {
            close_slot();
            HIPCK(hipStreamSynchronize(s_dma));
            HIPCK(hipStreamSynchronize(s_rep));
            HIPCK(hipGetLastError());
        }
    };

    F32Vec upload_f32(const string& prefix, const string& name, size_t count,
                      StartupUploadPipe* pipe = nullptr) {
        const auto& t = get_t(prefix, name);
        if (t.type != 0 || t.nbytes != count * sizeof(float))
            throw std::runtime_error("invalid F32 tensor " + t.name);
        F32Vec v;
        v.count = count;
        v.data = DevBuf(t.nbytes);
        if (pipe) {
            pipe->upload_raw_async(v.data.p, t.data, t.nbytes);
        } else {
            HIPCK(hipMemcpy(v.data.p, t.data, t.nbytes, hipMemcpyHostToDevice));
        }
        return v;
    }

    Q8Mat upload_q8(const string& prefix, const string& name, int rows, int width,
                    std::vector<int8_t>& tmp_c, std::vector<uint16_t>& tmp_s,
                    StartupUploadPipe* pipe = nullptr) {
        const auto& t = get_t(prefix, name);
        if (t.type != 8 || t.ne.size() < 2 || t.ne[0] != (size_t)width || t.ne[1] != (size_t)rows ||
            t.nbytes != (size_t)rows * (size_t)(width / 32) * 34)
            throw std::runtime_error("invalid Q8_0 tensor " + t.name);
        size_t cbytes = (size_t)rows * (size_t)width;
        size_t sbytes = (size_t)rows * (size_t)(width / 32) * sizeof(uint16_t);
        Q8Mat m;
        m.N = rows; m.K = width;
        m.codes = DevBuf(cbytes);
        m.scales = DevBuf(sbytes);
        if (pipe) {
            (void)tmp_c;
            (void)tmp_s;
            pipe->upload_q8_async(t.data, rows, width,
                                  reinterpret_cast<int8_t*>(m.codes.p),
                                  reinterpret_cast<uint16_t*>(m.scales.p));
        } else {
            if (tmp_c.size() < cbytes) tmp_c.resize(cbytes);
            if (tmp_s.size() < sbytes / 2) tmp_s.resize(sbytes / 2);
            nano_repack_q8_0_soa(t.data, (size_t)rows, (size_t)width, tmp_c.data(), tmp_s.data());
            HIPCK(hipMemcpy(m.codes.p, tmp_c.data(), cbytes, hipMemcpyHostToDevice));
            HIPCK(hipMemcpy(m.scales.p, tmp_s.data(), sbytes, hipMemcpyHostToDevice));
        }
        return m;
    }

    template <bool APPLY_ACT = false, bool ADD_RES = false, bool COPY_OUT = false>
    void launch_q8(const Q8Mat& m, const float* x, float* y,
                   const float* res = nullptr, float* y_copy = nullptr) {
        if (wave_gemv && nano::launch_wave_q8<APPLY_ACT,ADD_RES,COPY_OUT>(
                (const int4*)m.codes.p, (const _Float16*)m.scales.p, x, m.N, m.K, res, y, y_copy, st))
            return;
        int grid = (m.N + 7) / 8;
        if (m.K <= 4096) {
            k_q8_gemv<2048, APPLY_ACT, ADD_RES, COPY_OUT><<<grid, 256, 0, st>>>(
                (const int4*)m.codes.p, (const _Float16*)m.scales.p, x, m.N, m.K, res, y, y_copy);
        } else {
            k_q8_gemv<6144, APPLY_ACT, ADD_RES, COPY_OUT><<<grid, 256, 0, st>>>(
                (const int4*)m.codes.p, (const _Float16*)m.scales.p, x, m.N, m.K, res, y, y_copy);
        }
    }

    explicit NanoEngine(std::unique_ptr<GgufState> m, int ctx, const string& adapter = {},
                        bool req_kv_stream = false) : model(std::move(m)), capacity(ctx) {
        auto t0 = clk::now();
        (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
        HIPCK(hipSetDevice(0));
        HIPCK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        HIPCK(hipEventCreateWithFlags(&ev_router, hipEventDisableTiming));
        HIPCK(hipEventCreateWithFlags(&ev_latent, hipEventDisableTiming));
        HIPCK(hipEventCreateWithFlags(&ev_res_done, hipEventDisableTiming));

        // Validate & parse Codex-compatible environment flags upfront.
        if (const char* overlap = std::getenv("SCORIA_NANO_OVERLAP")) {
            if (std::string_view(overlap) != "0" && std::string_view(overlap) != "1")
                throw std::runtime_error("SCORIA_NANO_OVERLAP must be 0 or 1");
        }
        profile_decode = parse_bool_env("SCORIA_NANO_DECODE_PROFILE");
        split_router = parse_bool_env("SCORIA_NANO_SPLIT_ROUTER");
        prefetch_misses = parse_bool_env("SCORIA_NANO_PREFETCH");
        defer_promo = parse_bool_env("SCORIA_NANO_DEFER_PROMO");
        if (const char* stats = std::getenv("SCORIA_NANO_CACHE_STATS"))
            trace_cache = std::string_view(stats) == "1";

        size_t requested_mib = 16384;
        if (const char* mib_env = std::getenv("SCORIA_NANO_CACHE_MIB")) {
            requested_mib = parse_nonneg_env("SCORIA_NANO_CACHE_MIB", mib_env);
        } else if (const char* mb_env = std::getenv("SCORIA_NANO_CACHE_MB")) {
            requested_mib = parse_nonneg_env("SCORIA_NANO_CACHE_MB", mb_env);
        }

        print_stats = std::getenv("SCORIA_NANO_STATS") != nullptr;
        wmma_prefill = parse_bool_env("SCORIA_NANO_PF_WMMA");
        wave_gemv = parse_bool_env("SCORIA_NANO_WAVE_GEMV");
        if (wmma_prefill || wave_gemv) {
            int device;
            hipDeviceProp_t prop{};
            HIPCK(hipGetDevice(&device));
            HIPCK(hipGetDeviceProperties(&prop, device));
            if (!std::string_view(prop.gcnArchName).starts_with("gfx1100")) {
                fprintf(stderr, "Nano Q8 WMMA/wave GEMV unsupported on %s; using baseline\n", prop.gcnArchName);
                wmma_prefill = wave_gemv = false;
            } else if (print_stats) {
                fprintf(stderr, "Nano Q8 WMMA=%d wave GEMV=%d (%s)\n", wmma_prefill, wave_gemv, prop.gcnArchName);
            }
        }
        fp16_5060m = std::getenv("SCORIA_NANO_FP16_5060M") && std::atoi(std::getenv("SCORIA_NANO_FP16_5060M")) != 0;
        pf_cfg.balance = parse_bool_env("SCORIA_NANO_PF_BALANCE");
        const bool want_kv_stream = req_kv_stream || parse_bool_env("SCORIA_NANO_KV_STREAM");
        if (const char* v = std::getenv("SCORIA_NANO_KV_CACHE_POS"); v && *v) {
            size_t p = parse_nonneg_env("SCORIA_NANO_KV_CACHE_POS", v);
            if (p < 2048 || p > 32768 || (p & (p - 1)) != 0)
                throw std::runtime_error("SCORIA_NANO_KV_CACHE_POS must be a power of 2 in 2048..32768");
            kv_cache_pos = (int)p;
        }
        kv_stream = want_kv_stream && capacity > kv_cache_pos;
        pin_experts = parse_bool_env("SCORIA_NANO_PIN_EXPERTS");
        if (const char* v = std::getenv("SCORIA_NANO_PROMO_CHUNK"); v && *v) {
            promo_chunk = std::clamp<int>((int)parse_nonneg_env("SCORIA_NANO_PROMO_CHUNK", v), 1, 16);
        }
        if (const char* v = std::getenv("SCORIA_NANO_PF_GROUP4")) {
            if (std::string_view(v) != "0" && std::string_view(v) != "1")
                throw std::runtime_error("SCORIA_NANO_PF_GROUP4 must be 0 or 1");
            pf_cfg.group4 = std::string_view(v) == "1";
        }
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM")) {
            if (std::string_view(v) != "0" && std::string_view(v) != "1")
                throw std::runtime_error("SCORIA_NANO_PF_STREAM must be 0 or 1");
            pf_cfg.stream_misses = std::string_view(v) == "1";
        }
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_SLOTS"))
            pf_cfg.stream_slots = std::clamp<int>((int)parse_nonneg_env("SCORIA_NANO_PF_STREAM_SLOTS", v), 1, PrefillStream::kMaxSlots);
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_MIB"))
            pf_cfg.stream_mib = parse_nonneg_env("SCORIA_NANO_PF_STREAM_MIB", v);
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_MIN_REUSE"))
            pf_cfg.stream_min_reuse = std::max<int>(1, (int)parse_nonneg_env("SCORIA_NANO_PF_STREAM_MIN_REUSE", v));
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_GAIN_PCT"))
            pf_cfg.stream_gain_pct = std::max<int>(1, (int)parse_nonneg_env("SCORIA_NANO_PF_STREAM_GAIN_PCT", v));
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_PCIE_GBS")) {
            size_t gbs = parse_nonneg_env("SCORIA_NANO_PF_STREAM_PCIE_GBS", v);
            if (!gbs) throw std::runtime_error("SCORIA_NANO_PF_STREAM_PCIE_GBS must be positive");
            pf_cfg.pcie_gbps = (double)gbs;
        }
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_CPU_US_ROW"))
            pf_cfg.cpu_us_per_row = (double)parse_nonneg_env("SCORIA_NANO_PF_STREAM_CPU_US_ROW", v);
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_CPU_US_PASS"))
            pf_cfg.cpu_us_per_pass = (double)parse_nonneg_env("SCORIA_NANO_PF_STREAM_CPU_US_PASS", v);
        if (const char* v = std::getenv("SCORIA_NANO_PF_STREAM_GPU_US_ROW"))
            pf_cfg.gpu_us_per_row = (double)parse_nonneg_env("SCORIA_NANO_PF_STREAM_GPU_US_ROW", v);

        if (pf_cfg.balance && pf_cfg.stream_misses)
            throw std::runtime_error("Nano PF_BALANCE and PF_STREAM are mutually exclusive");
        pf_cfg.dma_us = kPairBytes / (pf_cfg.pcie_gbps * 1e3);
        if (const char* v = std::getenv("SCORIA_NANO_PREFILL_ROWS")) {
            size_t req = parse_nonneg_env("SCORIA_NANO_PREFILL_ROWS", v);
            if (req > (size_t)kBatch) {
                req = (std::min<size_t>(req, kMaxPrefillRows) / 4) * 4;
                if (req > (size_t)kBatch) max_prefill_rows = (int)req;
            }
        }
        cpu_threads = nano_cpu_default_threads();
        pf_cpu_threads = cpu_threads;
        if (const char* v = std::getenv("SCORIA_NANO_PF_THREADS"); v && *v) {
            size_t t = parse_nonneg_env("SCORIA_NANO_PF_THREADS", v);
            if (t < 1 || t > 256)
                throw std::runtime_error("SCORIA_NANO_PF_THREADS must be in 1..256");
            pf_cpu_threads = (int)t;
        }
        if (const char* device = std::getenv("SCORIA_NANO_MISSES")) {
            if (std::string_view(device) == "igpu" || std::string_view(device) == "hybrid") {
#ifdef SCORIA_VULKAN_MOE
                if (std::string_view(device) == "hybrid") {
                    const char* key = "SCORIA_NANO_IGPU_PCT";
                    const char* value = std::getenv(key);
                    size_t pct = value ? parse_nonneg_env(key, value) : 5;
                    if (pct < 1 || pct > 99)
                        throw std::runtime_error("SCORIA_NANO_IGPU_PCT must be in 1..99");
                    hybrid_pct = int(pct);
                }
                igpu = std::make_unique<VulkanVision>();
                if (hybrid_pct)
                    fprintf(stderr, "Nano hybrid misses: prefill CPU + Vulkan iGPU (up to %d%%), decode CPU\n", hybrid_pct);
                else
                    fprintf(stderr, "Nano expert misses on Vulkan iGPU\n");
#else
                throw std::runtime_error("Nano igpu and hybrid misses require SCORIA_VULKAN_VISION=ON");
#endif
            } else if (std::string(device) != "cpu")
                throw std::runtime_error("SCORIA_NANO_MISSES expects cpu, igpu or hybrid");
        }
        cpu_scratch.resize((size_t)max_prefill_rows * kTopK * (kInter+kHidden));
        emb_tmp.resize((size_t)max_prefill_rows * kEmb);

        std::fill(cu_slot_of_layer, cu_slot_of_layer + kLayers, -1);

        // Shared 1 MiB staging buffer (dual-registered with HIP + optional CUDA)
        stage_buf = std::aligned_alloc(4096, kNanoStageBytes);
        if (!stage_buf) throw std::runtime_error("aligned_alloc failed");
        std::memset(stage_buf, 0, kNanoStageBytes);
        if (hipHostRegister(stage_buf, kNanoStageBytes, hipHostRegisterMapped) == hipSuccess) {
            if (hipHostGetDevicePointer(&hip_dev_stage, stage_buf, 0) == hipSuccess && hip_dev_stage)
                hip_mapped = true;
        }
        char* sb = (char*)stage_buf;
        h_lat_f32  = (float*)(sb + kNanoOffLatF32);
        h_lat_f16  = (_Float16*)(sb + kNanoOffLatF16);
        h_ids      = (int*)(sb + kNanoOffIds);
        h_wts      = (float*)(sb + kNanoOffWts);
        h_out_f32  = (float*)(sb + kNanoOffOutF32);
        h_out_f16  = (_Float16*)(sb + kNanoOffOutF16);
        h_slot_ids = (int*)(sb + kNanoOffSlotIds);
        h_hit_wts  = (float*)(sb + kNanoOffHitWts);
        h_cpu_out  = (float*)(sb + kNanoOffCpuOut);

        // Optional RTX 5060M 4-layer vault (blk.3, 4, 5, 7) overlapped with XTX dense upload
        std::thread cu_thread;
        std::exception_ptr cu_ex;
        double cu_init_s = 0.0;
        struct ThreadJoinGuard {
            std::thread& t;
            ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
        } cu_join{cu_thread};
#ifdef SCORIA_CUDA
        int req_5060 = 4;
        if (const char* env = std::getenv("SCORIA_NANO_5060M")) req_5060 = std::atoi(env);
        if (req_5060 > 0) {
            cu_thread = std::thread([this, req_5060, &cu_ex, &cu_init_s] {
                const auto tc0 = clk::now();
                try {
                    cu = std::make_unique<Nano5060m>();
                    int fit = cu->max_fit_layers(req_5060);
                    if (fit > 0) {
                        static const int kCandidates[4] = {3, 4, 5, 7};
                        for (int i = 0; i < fit; ++i) {
                            int b = kCandidates[i];
                            string pfx = "blk." + std::to_string(b) + ".";
                            const auto& tu = get_t(pfx, "ffn_up_exps");
                            const auto& td = get_t(pfx, "ffn_down_exps");
                            int slot = cu->upload_layer(tu.data, td.data);
                            cu_slot_of_layer[b] = slot;
                        }
                        cu->finish_upload();
                        cu->register_staging(stage_buf, kNanoStageBytes);
                        cu->capture_graphs();
                    } else {
                        cu.reset();
                    }
                } catch (const std::exception& e) {
                    fprintf(stderr, "NemoChonk: RTX 5060M disabled (%s)\n", e.what());
                    cu.reset();
                    std::fill(cu_slot_of_layer, cu_slot_of_layer + kLayers, -1);
                } catch (...) {
                    cu.reset();
                    std::fill(cu_slot_of_layer, cu_slot_of_layer + kLayers, -1);
                    cu_ex = std::current_exception();
                }
                cu_init_s = std::chrono::duration<double>(clk::now() - tc0).count();
            });
        }
#endif

        // Upload dense backbone + lm_head to RX 7900 XTX via async pinned staging + GPU Q8_0 SoA repack
        const auto td0 = clk::now();
        std::vector<int8_t> tmp_c;
        std::vector<uint16_t> tmp_s;
        int gdn_n = 0, attn_n = 0, moe_n = 0;
        {
            StartupUploadPipe pipe;
            const auto& emb = get_t("", "token_embd");
            if (emb.type != 8 || emb.nbytes != (size_t)3264 * kVocab)
                throw std::runtime_error("invalid token_embd");
            emb_host = emb.data;
            hc_head_read = upload_f32("", "hc_head_read", 3, &pipe);
            output_norm = upload_f32("", "output_norm", kEmb, &pipe);
            lm_head = upload_q8("", "output", kVocab, kEmb, tmp_c, tmp_s, &pipe);

            for (int i = 0; i < kLayers; ++i) {
                string pfx = "blk." + std::to_string(i) + ".";
                auto& lw = L[i];
                lw.hc_attn_read = upload_f32(pfx, "hc_attn_read", 3, &pipe);
                lw.hc_attn_write = upload_f32(pfx, "hc_attn_write", 3, &pipe);
                lw.hc_attn_mix = upload_f32(pfx, "hc_attn_mix", 9, &pipe);
                lw.attn_norm = upload_f32(pfx, "attn_norm", kEmb, &pipe);
                lw.is_gdn = has_t(pfx, "ssm_a");
                lw.is_attn = !lw.is_gdn;
                lw.has_ffn = has_t(pfx, "ffn_norm");
                lw.is_moe = has_t(pfx, "hc_moe_read");
                if (lw.is_gdn) {
                    lw.gdn_idx = gdn_n++;
                    lw.attn_q = upload_q8(pfx, "attn_q", 3072, kEmb, tmp_c, tmp_s, &pipe);
                    lw.attn_k = upload_q8(pfx, "attn_k", 9216, kEmb, tmp_c, tmp_s, &pipe);
                    lw.attn_v = upload_q8(pfx, "attn_v", 4608, kEmb, tmp_c, tmp_s, &pipe);
                    lw.attn_gate = upload_q8(pfx, "attn_gate", 1536, kEmb, tmp_c, tmp_s, &pipe);
                    lw.ssm_alpha = upload_q8(pfx, "ssm_alpha", 24, kEmb, tmp_c, tmp_s, &pipe);
                    lw.ssm_beta = upload_q8(pfx, "ssm_beta", 72, kEmb, tmp_c, tmp_s, &pipe);
                    lw.ssm_conv1d = upload_f32(pfx, "ssm_conv1d", 4 * 16896, &pipe);
                    lw.ssm_dt = upload_f32(pfx, "ssm_dt.bias", 24, &pipe);
                    lw.ssm_a = upload_f32(pfx, "ssm_a", 24, &pipe);
                    lw.ssm_norm = upload_f32(pfx, "ssm_norm", 1536, &pipe);
                    lw.attn_output = upload_q8(pfx, "attn_output", kEmb, 1536, tmp_c, tmp_s, &pipe);
                } else {
                    lw.attn_idx = attn_n++;
                    if (capacity > 2048) {
                        const string idx = pfx + "indexer.";
                        lw.index_k = upload_q8(idx,"attn_k",128,kEmb,tmp_c,tmp_s,&pipe);
                        lw.index_q = upload_q8(idx,"attn_q_b",512,kEmb,tmp_c,tmp_s,&pipe);
                        lw.index_proj = upload_f32(idx,"proj",4*kEmb,&pipe);
                        lw.index_kw = upload_f32(idx,"k_norm",128,&pipe);
                        lw.index_kb = upload_f32(idx,"k_norm.bias",128,&pipe);
                        lw.index_qw = upload_f32(idx,"q_norm",kEmb,&pipe);
                        lw.index_qb = upload_f32(idx,"q_norm.bias",kEmb,&pipe);
                    }
                    lw.attn_q = upload_q8(pfx, "attn_q", 4096, kEmb, tmp_c, tmp_s, &pipe);
                    lw.attn_k = upload_q8(pfx, "attn_k", 256, kEmb, tmp_c, tmp_s, &pipe);
                    lw.attn_v = upload_q8(pfx, "attn_v", 256, kEmb, tmp_c, tmp_s, &pipe);
                    lw.attn_output = upload_q8(pfx, "attn_output", kEmb, 4096, tmp_c, tmp_s, &pipe);
                }
                if (lw.has_ffn) {
                    lw.hc_ffn_read = upload_f32(pfx, "hc_ffn_read", 3, &pipe);
                    lw.hc_ffn_write = upload_f32(pfx, "hc_ffn_write", 3, &pipe);
                    lw.hc_ffn_mix = upload_f32(pfx, "hc_ffn_mix", 9, &pipe);
                    lw.ffn_norm = upload_f32(pfx, "ffn_norm", kEmb, &pipe);
                    if (lw.is_moe) {
                        lw.moe_idx = moe_n++;
                        lw.hc_moe_read = upload_f32(pfx, "hc_moe_read", 3, &pipe);
                        lw.ffn_pre_exp_norm = upload_f32(pfx, "ffn_pre_exp_norm", kEmb, &pipe);
                        lw.ffn_routed_norm = upload_f32(pfx, "ffn_routed_norm", kHidden, &pipe);
                        lw.exp_probs_b = upload_f32(pfx, "exp_probs_b.bias", kExperts, &pipe);
                        lw.ffn_gate_inp = upload_f32(pfx, "ffn_gate_inp", (size_t)kExperts * kEmb, &pipe);
                        lw.ffn_latent_down = upload_q8(pfx, "ffn_latent_down", kHidden, kEmb, tmp_c, tmp_s, &pipe);
                        lw.ffn_latent_up = upload_q8(pfx, "ffn_latent_up", kEmb, kHidden, tmp_c, tmp_s, &pipe);
                        lw.ffn_up_shexp = upload_q8(pfx, "ffn_up_shexp", kInter, kEmb, tmp_c, tmp_s, &pipe);
                        lw.ffn_down_shexp = upload_q8(pfx, "ffn_down_shexp", kEmb, kInter, tmp_c, tmp_s, &pipe);
                        lw.up_exps_host = get_t(pfx, "ffn_up_exps").data;
                        lw.down_exps_host = get_t(pfx, "ffn_down_exps").data;
                    } else {
                        lw.ffn_up = upload_q8(pfx, "ffn_up", 12288, kEmb, tmp_c, tmp_s, &pipe);
                        lw.ffn_down = upload_q8(pfx, "ffn_down", kEmb, 12288, tmp_c, tmp_s, &pipe);
                    }
                }
            }
            pipe.sync_all();
        }
        const double dense_s = std::chrono::duration<double>(clk::now() - td0).count();
        if (cu_thread.joinable()) cu_thread.join();
        if (cu_ex) std::rethrow_exception(cu_ex);
        const double upload_wall_s = std::chrono::duration<double>(clk::now() - td0).count();
        fprintf(stderr, "Nano upload: dense_gpu_repack=%.2f s, 5060m_init=%.2f s, overlapped_wall=%.2f s\n",
                dense_s, cu_init_s, upload_wall_s);

        // Scratch & state buffers (sized to max_prefill_rows; default kBatch=64).
        if (max_prefill_rows > kBatch) {
            // Allocate a dedicated host-registered staging buffer for large tiles
            // so kNanoStageBytes / PrefillStage / RTX 5060M staging stay unchanged.
            size_t vfree = 0, vtot = 0;
            HIPCK(hipMemGetInfo(&vfree, &vtot));
            while (max_prefill_rows > kBatch) {
                const size_t pf_est = (size_t)max_prefill_rows * ((size_t)kTopK * (kInter + kHidden) * sizeof(float) + 320ull * 1024ull);
                if (vfree > pf_est + 1536ull * kMiB) {
                    const size_t sbytes = PrefillStageView::bytes_for(max_prefill_rows);
                    void* ptr = std::aligned_alloc(4096, sbytes);
                    void* devp = nullptr;
                    if (ptr) {
                        std::memset(ptr, 0, sbytes);
                        if (hipHostRegister(ptr, sbytes, hipHostRegisterMapped) == hipSuccess &&
                            hipHostGetDevicePointer(&devp, ptr, 0) == hipSuccess && devp) {
                            prefill_stage_buf = ptr;
                            prefill_dev_stage = devp;
                            break;
                        }
                        (void)hipHostUnregister(ptr);
                        std::free(ptr);
                        (void)hipGetLastError();
                    }
                }
                fprintf(stderr, "NemoChonk: falling back prefill rows %d -> %d (staging/VRAM)\n",
                        max_prefill_rows, max_prefill_rows / 2);
                max_prefill_rows /= 2;
            }
            if (max_prefill_rows < kBatch) max_prefill_rows = kBatch;
        }
        const size_t pf_rows = (size_t)max_prefill_rows;
        const size_t pf_routes = pf_rows * kTopK;
        pf_hits.resize(pf_routes);
        pf_misses.resize(pf_routes);
        pf_slots.resize(pf_routes);

        d_hits = DevBuf(max_prefill_rows == kBatch ? sizeof(PrefillHits)
                                                   : pf_routes * (2 * sizeof(int) + sizeof(float)));
        d_streams  = DevBuf(pf_rows * (kStreams * sizeof(float)));
        d_x        = DevBuf(pf_rows * (kEmb * sizeof(float)));
        d_shortcut = DevBuf(pf_rows * (kEmb * sizeof(float)));
        d_y        = DevBuf(pf_rows * (kEmb * sizeof(float)));
        d_qkv      = DevBuf(pf_rows * (16896 * sizeof(float)));
        d_gate     = DevBuf(pf_rows * (1536 * sizeof(float)));
        d_alpha    = DevBuf(pf_rows * (24 * sizeof(float)));
        d_beta     = DevBuf(pf_rows * (72 * sizeof(float)));
        {
            const char* split_env = std::getenv("SCORIA_NANO_SPLIT_ATTN");
            const bool use_split = split_env ? (std::atoi(split_env) != 0) : (capacity >= 8192);
            if (use_split) d_split_scores = DevBuf(nano::attention_scratch_bytes);
        }
        d_q_attn   = DevBuf(pf_rows * (4096 * sizeof(float)));
        d_y_attn   = DevBuf(pf_rows * (4096 * sizeof(float)));
        d_ffn_h    = DevBuf(pf_rows * (16384 * sizeof(float)));
        d_rlogits  = DevBuf(pf_rows * (kExperts * sizeof(float)));
        d_latent   = DevBuf(pf_rows * (kHidden * sizeof(float)));
        d_routed   = DevBuf(pf_rows * (kHidden * sizeof(float)));
        d_routed_parts = DevBuf(pf_routes * (kHidden * sizeof(float)));
        d_shared   = DevBuf(pf_rows * (kEmb * sizeof(float)));
        d_moe_h    = DevBuf(kRoutes * (kInter * sizeof(float)));
        d_promo_moe_h = DevBuf(kRoutes * (kInter * sizeof(float)));
        d_logits   = DevBuf(2ull*kVocab*sizeof(float));
        d_pair = DevBuf(pf_rows * (kEmb * sizeof(float)));
        d_conv     = DevBuf((size_t)gdn_n * 3 * 16896 * sizeof(float));
        d_state    = DevBuf((size_t)gdn_n * 24 * 64 * 128 * sizeof(float));
        if (kv_stream) {
            d_kv_k = DevBuf((size_t)attn_n * kv_cache_pos * 256 * sizeof(float));
            d_kv_v = DevBuf((size_t)attn_n * kv_cache_pos * 256 * sizeof(float));
            d_kv_tag = DevBuf((size_t)attn_n * kv_cache_pos * sizeof(int));
            d_kv_claim = DevBuf((size_t)kv_cache_pos * sizeof(int));
            d_kv_gather_k = DevBuf(2048ull * 256 * sizeof(float));
            d_kv_gather_v = DevBuf(2048ull * 256 * sizeof(float));
            d_kv_tmp_k = DevBuf(pf_rows * 256 * sizeof(float));
            d_kv_tmp_v = DevBuf(pf_rows * 256 * sizeof(float));
            const size_t pool_pos = std::min<size_t>((size_t)capacity, 65536ull);
            d_kv_pool_k = DevBuf(pool_pos * 256 * sizeof(__half));
            d_kv_pool_v = DevBuf(pool_pos * 256 * sizeof(__half));
            const size_t n_words = ((size_t)capacity + 31) / 32;
            const size_t n_blocks = (n_words + 255) / 256;
            d_kv_bits = DevBuf(n_words * sizeof(unsigned));
            d_kv_wpref = DevBuf(n_words * sizeof(unsigned));
            d_kv_btot = DevBuf(n_blocks * sizeof(unsigned));
            d_kv_bpref = DevBuf(n_blocks * sizeof(unsigned));
            d_kv_uniq_ids = DevBuf(pool_pos * sizeof(int));
            d_kv_pos2uniq = DevBuf((size_t)capacity * sizeof(int));
            d_kv_remap_ids = DevBuf(32ull * 2048 * sizeof(int));
            d_kv_uniq_cnt = DevBuf(sizeof(unsigned));
            const size_t hbytes = (size_t)attn_n * capacity * 256 * sizeof(__half);
            HIPCK(hipHostMalloc(&kv_host_k, hbytes, hipHostMallocMapped));
            HIPCK(hipHostMalloc(&kv_host_v, hbytes, hipHostMallocMapped));
            HIPCK(hipHostGetDevicePointer((void**)&kv_dev_k, kv_host_k, 0));
            HIPCK(hipHostGetDevicePointer((void**)&kv_dev_v, kv_host_v, 0));
            const size_t vram_kv = d_kv_k.bytes + d_kv_v.bytes + d_kv_tag.bytes +
                                   d_kv_pool_k.bytes + d_kv_pool_v.bytes +
                                   d_kv_bits.bytes + d_kv_wpref.bytes + d_kv_pos2uniq.bytes;
            fprintf(stderr, "Nano KV stream (FP16 host): host %.2f GiB, VRAM hot cache %d pos/layer + unique pool %zu (%.1f MiB)\n",
                    2.0 * (double)hbytes / 1073741824.0, kv_cache_pos, pool_pos,
                    (double)vram_kv / (double)kMiB);
        } else {
            d_kv_k = DevBuf((size_t)attn_n * capacity * 256 * sizeof(float));
            d_kv_v = DevBuf((size_t)attn_n * capacity * 256 * sizeof(float));
        }
        if (capacity > 2048) {
            index_cache = DevBuf((size_t)attn_n * capacity * 128 * sizeof(__half));
            index_tmp = DevBuf((kEmb+512+4)*sizeof(float));
            index_keys = DevBuf(capacity*sizeof(unsigned));
            index_work = DevBuf((128*256+2)*sizeof(unsigned));
            index_ids = DevBuf(2048*sizeof(int));
            index_q_batch = DevBuf((size_t)pf_rows * 512 * sizeof(float));
            index_w_batch = DevBuf((size_t)pf_rows * 4 * sizeof(float));
            const size_t ik_bytes = std::min<size_t>(32ull * kMiB, 32ull * (size_t)capacity * sizeof(unsigned));
            index_keys_batch = DevBuf(ik_bytes);
            index_work_batch = DevBuf(32ull * (128 * 256 + 2) * sizeof(unsigned));
            index_ids_batch = DevBuf(32ull * 2048 * sizeof(int));
            const size_t tile_stride = ((size_t)capacity + 1023) / 1024;
            index_tile_batch = DevBuf(32ull * tile_stride * sizeof(nano::TileCount));
        }
        d_arg_i    = DevBuf(256 * sizeof(int));
        d_arg_v    = DevBuf(256 * sizeof(float));
        d_arg_out  = DevBuf(2*sizeof(int));
        d_ids_fb   = DevBuf(kTopK * sizeof(int));
        d_wts_fb   = DevBuf(kTopK * sizeof(float));
        d_lat_fb   = DevBuf(kHidden * sizeof(float));
        d_slot_fb  = DevBuf(kTopK * sizeof(int));
        d_hwts_fb  = DevBuf(kTopK * sizeof(float));
        d_cpu_fb   = DevBuf(kHidden * sizeof(float));

        // Global shared Tier-1 XTX SoA expert cache (dense weights are already uploaded)
        if (!adapter.empty()) {
            draft = std::make_unique<NanoDraft>(adapter, ctx, st, max_prefill_rows);
            draft_input.resize(16*kEmb);
            gguf_dequant_row(emb_host + 3264*999, 8, kEmb, draft_input.data()+kEmb);
            for (int i=2; i<16; ++i)
                std::copy_n(draft_input.data()+kEmb,kEmb,draft_input.data()+i*kEmb);
        }
        cache.init(requested_mib);
        bool allow_pin = pin_experts && cache.cap > 0;
        // Collect page-aligned expert-bank intervals per shard (44.625 GiB vs 49.70 GiB whole shards).
        struct PinRange { uintptr_t start, end; };
        std::vector<PinRange> pin_ranges;
        size_t expert_pin_bytes = 0;
        if (allow_pin) {
            size_t page_sz = 4096;
#ifdef _SC_PAGESIZE
            if (long ps = sysconf(_SC_PAGESIZE); ps > 0) page_sz = (size_t)ps;
#endif
            const size_t bank_bytes = (size_t)kExperts * kExpRawBytes;
            std::vector<std::vector<PinRange>> per_shard(model->shards.size());
            auto add_bank = [&](const uint8_t* ptr) {
                if (!ptr) return;
                const uintptr_t b0 = (uintptr_t)ptr;
                const uintptr_t b1 = b0 + bank_bytes;
                for (size_t si = 0; si < model->shards.size(); ++si) {
                    const auto& sh = model->shards[si];
                    if (!sh || !sh->map || !sh->len) continue;
                    const uintptr_t s0 = (uintptr_t)sh->map;
                    const uintptr_t s1 = s0 + sh->len;
                    if (b0 >= s0 && b1 <= s1) {
                        const uintptr_t a0 = std::max(s0, b0 & ~(page_sz - 1));
                        const uintptr_t a1 = std::min(s1, (b1 + page_sz - 1) & ~(page_sz - 1));
                        per_shard[si].push_back({a0, a1});
                        return;
                    }
                }
            };
            for (int li = 0; li < kLayers; ++li) {
                if (!L[li].is_moe) continue;
                add_bank(L[li].up_exps_host);
                add_bank(L[li].down_exps_host);
            }
            for (auto& vec : per_shard) {
                if (vec.empty()) continue;
                std::sort(vec.begin(), vec.end(), [](const PinRange& a, const PinRange& b) {
                    return a.start < b.start;
                });
                PinRange cur = vec[0];
                for (size_t i = 1; i < vec.size(); ++i) {
                    if (vec[i].start <= cur.end) cur.end = std::max(cur.end, vec[i].end);
                    else { pin_ranges.push_back(cur); cur = vec[i]; }
                }
                pin_ranges.push_back(cur);
            }
            for (const auto& r : pin_ranges) expert_pin_bytes += (size_t)(r.end - r.start);
        }
        if (allow_pin && kv_stream) {
            const size_t kv_host_total = 2ull * (size_t)attn_n * capacity * 256 * sizeof(__half);
            size_t phys_ram = 0;
#ifdef _SC_PHYS_PAGES
            const long pages = sysconf(_SC_PHYS_PAGES);
            const long page_size = sysconf(_SC_PAGESIZE);
            if (pages > 0 && page_size > 0)
                phys_ram = (size_t)pages * (size_t)page_size;
#endif
            constexpr size_t kHeadroomBytes = 10ull * 1024 * 1024 * 1024;
            if (phys_ram > 0 && expert_pin_bytes + kv_host_total + kHeadroomBytes > phys_ram) {
                fprintf(stderr,
                        "NemoChonk: skipping expert pinning with KV stream (%.1f + %.1f GiB vs %.1f GiB RAM); "
                        "using staged NT-memcpy DMA\n",
                        (double)expert_pin_bytes / 1073741824.0,
                        (double)kv_host_total / 1073741824.0,
                        (double)phys_ram / 1073741824.0);
                allow_pin = false;
                cache.direct_dma = false;
            }
        }
        if (allow_pin && !pin_ranges.empty()) {
            auto t_pin = clk::now();
            bool ok = true;
            for (const auto& r : pin_ranges) {
                void* base = (void*)r.start;
                const size_t len = (size_t)(r.end - r.start);
                hipError_t e = hipHostRegister(base, len, hipHostRegisterReadOnly);
                if (e != hipSuccess) {
                    fprintf(stderr, "NemoChonk: hipHostRegister failed (%s), falling back to staged DMA\n",
                            hipGetErrorString(e));
                    (void)hipGetLastError();
                    for (void* p : pinned_shards) (void)hipHostUnregister(p);
                    pinned_shards.clear();
                    ok = false;
                    break;
                }
                pinned_shards.push_back(base);
            }
            cache.direct_dma = ok && !pinned_shards.empty();
            if (print_stats && cache.direct_dma) {
                fprintf(stderr, "Nano pinned %zu expert ranges (%.2f GiB) for direct DMA in %.1f ms\n",
                        pinned_shards.size(), (double)expert_pin_bytes / 1073741824.0, since(t_pin));
            }
        }
        if (pf_cfg.stream_misses && hip_mapped && !fp16_5060m) {
            pf_stream.init(pf_cfg);
            if (!pf_stream.n_slots)
                fprintf(stderr, "NemoChonk: prefill miss streaming disabled (insufficient memory)\n");
        }
        if (const char* path = std::getenv("SCORIA_NANO_PRELOAD"); path && *path)
            preload(path);
        reset_state();
        load_s = std::chrono::duration<double>(clk::now() - t0).count();

        int n5060 = 0;
#ifdef SCORIA_CUDA
        if (cu) n5060 = cu->n_layers();
#endif
        fprintf(stderr, "NemoChonk expert cache: %d slots (%.1f MiB, 5060M=%dL, CPU=%dT)\n",
                cache.cap, (double)cache.cap * (double)kPairBytes / (double)kMiB, n5060, cpu_threads);
        if (print_stats && (max_prefill_rows > kBatch || pf_cfg.group4 || pf_stream.n_slots)) {
            fprintf(stderr, "Nano prefill opts: max_rows=%d group4=%d stream_slots=%d (%.1f MiB VRAM, min_reuse=%d, pcie=%.0f GB/s)\n",
                    max_prefill_rows, pf_cfg.group4 ? 1 : 0, pf_stream.n_slots,
                    (double)pf_stream.n_slots * 2.0 * (double)kPairBytes / (double)kMiB,
                    pf_cfg.stream_min_reuse, pf_cfg.pcie_gbps);
        }
        if (print_stats) {
            fprintf(stderr, "Nano loaded in %.2f s | 5060M=%dL (fp16=%d) | XTX global cache=%d slots (%.2f GiB) | CPU=%dT | HIP mapped=%d\n",
                    load_s, n5060, fp16_5060m ? 1 : 0, cache.cap,
                    (double)cache.cap * (double)kPairBytes / 1073741824.0,
                    cpu_threads, hip_mapped ? 1 : 0);
        }
    }

    // Profiles contain only ranked model-local keys. Never load weight
    // bytes from a profile. Default leaves half the LRU for new demand;
    // opt-in SCORIA_NANO_PRELOAD_PCT (1..100) or SCORIA_NANO_PRELOAD_LIMIT (0=full)
    // configures up to full cache preload.
    void preload(const char* path) {
        size_t max_preload = (size_t)cache.cap / 2;
        if (const char* env = std::getenv("SCORIA_NANO_PRELOAD_LIMIT"); env && *env) {
            size_t lim = parse_nonneg_env("SCORIA_NANO_PRELOAD_LIMIT", env);
            max_preload = (lim == 0) ? (size_t)cache.cap : std::min((size_t)cache.cap, lim);
        } else if (const char* env = std::getenv("SCORIA_NANO_PRELOAD_PCT"); env && *env) {
            size_t pct = parse_nonneg_env("SCORIA_NANO_PRELOAD_PCT", env);
            if (pct < 1 || pct > 100)
                throw std::runtime_error("SCORIA_NANO_PRELOAD_PCT must be in 1..100");
            max_preload = (size_t)cache.cap * pct / 100;
        }
        std::ifstream file(path);
        string header;
        if (!(file >> header) || header != "nano-v1")
            throw std::runtime_error("Invalid Nano preload profile");
        std::vector<int> keys;
        std::vector<bool> seen(kLayers*kExperts);
        while (file >> std::ws && !file.eof()) {
            int key;
            if (!(file >> key) || key < 0 || key >= kLayers*kExperts ||
                seen[key] || !L[key/kExperts].is_moe)
                throw std::runtime_error("Bad expert key in Nano preload profile");
            seen[key] = true;
#ifdef SCORIA_CUDA
            if (cu_slot_of_layer[key/kExperts] >= 0) continue;
#endif
            if (keys.size() < max_preload) keys.push_back(key);
        }
        if (!cache.async_enabled || keys.empty())
            throw std::runtime_error("Nano preload needs an async cache and eligible experts");
        const auto start = clk::now();
        // Submit in reverse rank order so the hottest slots finish last.
        uint32_t evictions = 0;
        for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
            int layer = *it/kExperts;
            const auto& lw = L[layer];
            if (!cache.enqueue_async(layer,*it%kExperts,lw.up_exps_host,lw.down_exps_host,
                                     nullptr,0,evictions,keys.size()))
                throw std::runtime_error("Nano expert preload failed");
        }
        cache.drain_promotions();
        // Preload uses the same repack worker, pinned ring and DMA stream as prefill.
        if (pf_cfg.balance && keys.size() >= 64)
            pf_cfg.dma_us = std::max(1.0, since(start)*1000.0/keys.size());
        if (cache.hot_cap || cache.adaptive_admission || max_preload > (size_t)cache.cap/2)
            cache.arrange_preloaded(keys);
        fprintf(stderr, "Nano preloaded %zu experts in %.1f ms (cap=%d hot=%d)\n",
                keys.size(), since(start), cache.cap, (int)cache.hot_lru.size());
    }

    ~NanoEngine() {
        for (size_t key = 0; key < cache.route_counts.size(); ++key)
            if (cache.route_counts[key])
                fprintf(stderr, "nano_route %zu %llu\n", key, (unsigned long long)cache.route_counts[key]);
        cache.stop_promoter();
        if (st) (void)hipStreamSynchronize(st);
        for (void* p : pinned_shards) (void)hipHostUnregister(p);
        pinned_shards.clear();
        if (kv_host_k) { (void)hipHostFree(kv_host_k); kv_host_k = nullptr; kv_dev_k = nullptr; }
        if (kv_host_v) { (void)hipHostFree(kv_host_v); kv_host_v = nullptr; kv_dev_v = nullptr; }
        pf_stream.release();
        if (prefill_stage_buf) {
            (void)hipHostUnregister(prefill_stage_buf);
            std::free(prefill_stage_buf);
        }
        if (stage_buf) {
            (void)hipHostUnregister(stage_buf);
            std::free(stage_buf);
        }
        if (ev_router) (void)hipEventDestroy(ev_router);
        if (ev_latent) (void)hipEventDestroy(ev_latent);
        if (ev_res_done) (void)hipEventDestroy(ev_res_done);
        if (st) (void)hipStreamDestroy(st);
    }

    void reset_state() {
        pos = 0;
        kv_max_pos = 0;
        cache.drain_promotions();
        if (kv_stream) HIPCK(hipMemsetAsync(d_kv_tag.p, 0xff, d_kv_tag.bytes, st));
        HIPCK(hipMemsetAsync(d_conv.p, 0, d_conv.bytes, st));
        HIPCK(hipMemsetAsync(d_state.p, 0, d_state.bytes, st));
        HIPCK(hipStreamSynchronize(st));
    }

    void report_cache_step() {
        if (!trace_cache) return;
        unsigned h = 0, m = 0;
        std::ostringstream line;
        line << "nano_cache";
        std::ostringstream layers;
        for (int i = 0; i < kLayers; ++i) {
            if (step_hits[i] + step_misses[i]) {
                h += step_hits[i];
                m += step_misses[i];
                layers << ' ' << i << '=' << step_hits[i] << '/' << step_misses[i];
            }
            step_hits[i] = step_misses[i] = 0;
        }
        const size_t bytes = (size_t)step_promos * kPairBytes;
        line << " hits=" << h << " misses=" << m << " bytes=" << bytes
             << " evictions=" << step_evictions << " layers(hit/miss)" << layers.str();
        step_evictions = 0;
        step_promos = 0;
        std::cerr << line.str() << '\n';
    }

    void print_summary(const char* tag, int n_prompt, double pf_ms, int n_gen, double dec_ms) {
        if (print_stats) {
            uint64_t total_xtx = stat_hits + stat_misses;
            double hr = total_xtx ? (100.0 * (double)stat_hits / (double)total_xtx) : 0.0;
            fprintf(stderr, "[Nano %s] pf %d tok %.1f ms (%.2f tok/s) | dec %d tok %.1f ms (%.2f tok/s) | "
                            "XTX hit %.1f%% (%llu/%llu) | 5060M %llu calls | promos %llu\n",
                    tag, n_prompt, pf_ms, n_prompt > 0 ? n_prompt / (pf_ms / 1000.0) : 0.0,
                    n_gen, dec_ms, n_gen > 0 ? n_gen / (dec_ms / 1000.0) : 0.0,
                    hr, (unsigned long long)stat_hits, (unsigned long long)total_xtx,
                    (unsigned long long)stat_5060m_calls, (unsigned long long)stat_promos);
        }
#ifdef SCORIA_VULKAN_MOE
        if (print_stats && hybrid_pct)
            fprintf(stderr, "[Nano %s] hybrid prefill misses: %llu CPU, %llu iGPU routes\n", tag,
                    (unsigned long long)hybrid_cpu_routes, (unsigned long long)hybrid_igpu_routes);
#endif
        if (print_stats && pf_cfg.balance)
            fprintf(stderr,"[Nano %s] pf_balance: %.1f us/pair CPU scale %.2f\n",tag,pf_cfg.dma_us,pf_cfg.cpu_scale);
        if (print_stats && (pf_stream.n_slots || pf_cfg.balance))
            fprintf(stderr, "[Nano %s] pf_stream: %llu exps, %llu routes on XTX, %llu host routes\n",
                    tag, (unsigned long long)stat_pf_stream_exps,
                    (unsigned long long)stat_pf_stream_routes, (unsigned long long)stat_pf_cpu_routes);
        if (profile_decode && dec_prof.steps > 0) {
            const double inv = 1.0 / (double)dec_prof.steps;
            fprintf(stderr, "[Nano dec_prof %s] steps=%llu moe=%llu (hit_only=%llu miss=%llu 5060m=%llu) "
                            "hits=%llu misses=%llu | ms/scalar-call: step=%.3f emb=%.3f r_sub=%.3f attn_sub=%.3f "
                            "r_wait=%.3f l_wait=%.3f lookup=%.3f hit_sub=%.3f cpu=%.3f cu=%.3f "
                            "tail_sub=%.3f promo=%.3f head=%.3f\n",
                    tag,
                    (unsigned long long)dec_prof.steps,
                    (unsigned long long)dec_prof.moe_layers,
                    (unsigned long long)dec_prof.hit_only_layers,
                    (unsigned long long)dec_prof.miss_layers,
                    (unsigned long long)dec_prof.cu_layers,
                    (unsigned long long)dec_prof.hits,
                    (unsigned long long)dec_prof.misses,
                    dec_prof.step_ms * inv,
                    dec_prof.emb_ms * inv,
                    dec_prof.router_sub_ms * inv,
                    dec_prof.attn_sub_ms * inv,
                    dec_prof.router_wait_ms * inv,
                    dec_prof.latent_wait_ms * inv,
                    dec_prof.cache_lookup_ms * inv,
                    dec_prof.hit_sub_ms * inv,
                    dec_prof.cpu_miss_ms * inv,
                    dec_prof.cu_wait_ms * inv,
                    dec_prof.tail_sub_ms * inv,
                    dec_prof.promo_ms * inv,
                    dec_prof.head_wait_ms * inv);
            dec_prof = {};
        }
    }

    // Both mixer types project independent inputs together. The recurrent
    // update and causal attention still consume the rows in token order.
    void project_inputs(const Q8Mat& m, float* out, int rows, int stride=0) {
        const float* input = (float*)d_pair.p;
        if (rows > 2) {
            batch_q8(m, input, out, rows, stride);
        } else if (rows == 2) {
            k_q8_gemv<3072,false,false,false,2><<<(m.N+7)/8,256,0,st>>>(
                (int4*)m.codes.p, (_Float16*)m.scales.p, input, m.N, kEmb,
                nullptr, out, nullptr, stride);
        } else launch_q8(m, input, out);
    }

    static DecodeProjection projection(const Q8Mat& m, DevBuf& dest, size_t offset=0, int stride=0) {
        return {(const int4*)m.codes.p,(const _Float16*)m.scales.p,
                (float*)dest.p + offset,m.N,stride};
    }

    template<int Count>
    void decode_inputs(int rows, ProjectionGroup<Count> group) {
        int total = 0;
        for (auto& m : group.matrices) total += m.rows;
        auto* x = (const float*)d_pair.p;
        if (wmma_prefill && nano::launch_q8_wmma_group(group, x, rows, st)) return;
        if (wave_gemv && rows == 1) nano::wave_inputs<<<total/4,96,0,st>>>(x,group);
        else if (rows == 1) k_decode_inputs<1><<<total/8,256,0,st>>>(x,group);
        else k_decode_inputs<4><<<dim3(total/8,rows/4),256,0,st>>>(x,group);
    }

    void project_gdn(const LayerWeights& lw, int rows, bool verifying) {
        if (rows == 1 || verifying) {
            decode_inputs(rows,ProjectionGroup<6>{{
                projection(lw.attn_q,d_qkv,0,16896),
                projection(lw.attn_k,d_qkv,3072,16896),
                projection(lw.attn_v,d_qkv,12288,16896),
                projection(lw.attn_gate,d_gate),
                projection(lw.ssm_alpha,d_alpha),
                projection(lw.ssm_beta,d_beta)}});
            return;
        }
        auto project = [&](const Q8Mat& m, DevBuf& dest, int offset=0, int stride=0) {
            project_inputs(m, (float*)dest.p + offset, rows, stride);
        };
        project(lw.attn_q, d_qkv, 0, 16896);
        project(lw.attn_k, d_qkv, 3072, 16896);
        project(lw.attn_v, d_qkv, 12288, 16896);
        project(lw.attn_gate, d_gate);
        project(lw.ssm_alpha, d_alpha);
        project(lw.ssm_beta, d_beta);
    }

    void run_attn_or_gdn(const LayerWeights& lw, int row, int rows, bool proposal, bool verifying = false) {
        if (row == 0) {
            k_hc_read_norm<<<dim3(1,rows),256,0,st>>>(
                (float*)d_streams.p, (float*)lw.hc_attn_read.data.p,
                (float*)lw.attn_norm.data.p, (float*)d_pair.p);
        }
        if (lw.is_gdn) {
            if (!row) project_gdn(lw, rows, verifying);
            float* qkv = (float*)d_qkv.p + row*16896;
            float* gate = (float*)d_gate.p + row*1536;
            float* conv_l = (float*)d_conv.p + (size_t)lw.gdn_idx * 3 * 16896;
            float* state_l = (float*)d_state.p + (size_t)lw.gdn_idx * 24 * 64 * 128;
            // Reuse Codex's verified HIP mixer kernels (src/kernels/nano.h).
            nano::conv<<<16896 / 128, 128, 0, st>>>(
                qkv, conv_l, (const float*)lw.ssm_conv1d.data.p,
                proposal ? (float*)proposal_conv.p + (size_t)lw.gdn_idx*3*16896 : nullptr, rows > 2 ? rows : 1,
                verifying ? (float*)prefix_conv.p + (size_t)lw.gdn_idx*3*16896 : nullptr,
                d_conv.bytes/sizeof(float));
            nano::delta<<<384, 128, 0, st>>>(
                qkv, state_l, gate,
                (const float*)d_alpha.p+row*24, (const float*)d_beta.p+row*72,
                (const float*)lw.ssm_dt.data.p, (const float*)lw.ssm_a.data.p,
                proposal ? (float*)proposal_state.p + (size_t)lw.gdn_idx*24*64*128 : nullptr, rows > 2 ? rows : 1,
                verifying ? (float*)prefix_state.p + (size_t)lw.gdn_idx*24*64*128 : nullptr,
                d_state.bytes/sizeof(float));
            nano::gate_norm<<<dim3(24, rows > 2 ? rows : 1), 32, 0, st>>>(
                gate, (const float*)lw.ssm_norm.data.p);
            if (rows <= 2) launch_q8(lw.attn_output, gate, (float*)d_y.p);
        } else {
            const int stride_pos = kv_stream ? kv_cache_pos : capacity;
            float* kc = (float*)d_kv_k.p + (size_t)lw.attn_idx * stride_pos * 256;
            float* vc = (float*)d_kv_v.p + (size_t)lw.attn_idx * stride_pos * 256;
            int* tags_l = kv_stream ? (int*)d_kv_tag.p + (size_t)lw.attn_idx * kv_cache_pos : nullptr;
            __half* hk_l = kv_stream ? kv_dev_k + (size_t)lw.attn_idx * capacity * 256 : nullptr;
            __half* hv_l = kv_stream ? kv_dev_v + (size_t)lw.attn_idx * capacity * 256 : nullptr;
            if (!row && kv_stream) {
                if (rows == 1 || verifying) {
                    decode_inputs(rows,ProjectionGroup<3>{{
                        projection(lw.attn_q,d_q_attn),
                        projection(lw.attn_k,d_kv_tmp_k),
                        projection(lw.attn_v,d_kv_tmp_v)}});
                } else {
                    project_inputs(lw.attn_q, (float*)d_q_attn.p, rows);
                    project_inputs(lw.attn_k, (float*)d_kv_tmp_k.p, rows);
                    project_inputs(lw.attn_v, (float*)d_kv_tmp_v.p, rows);
                }
                nano::kv_store_cached<<<rows, 256, 0, st>>>(
                    (float*)d_kv_tmp_k.p, (float*)d_kv_tmp_v.p, kc, vc, tags_l, hk_l, hv_l,
                    pos, kv_cache_pos - 1);
                kv_max_pos = std::max(kv_max_pos, pos + rows);
            } else if (!row && (rows == 1 || verifying)) {
                const size_t offset = ((size_t)lw.attn_idx * capacity + pos) * 256;
                decode_inputs(rows,ProjectionGroup<3>{{
                    projection(lw.attn_q,d_q_attn),
                    projection(lw.attn_k,d_kv_k,offset),
                    projection(lw.attn_v,d_kv_v,offset)}});
            } else if (!row) {
                project_inputs(lw.attn_q, (float*)d_q_attn.p, rows);
                project_inputs(lw.attn_k, kc + (size_t)pos * 256, rows);
                project_inputs(lw.attn_v, vc + (size_t)pos * 256, rows);
            }
            const bool wrapped = kv_stream && kv_max_pos > kv_cache_pos;
            if (rows > 2 && pos+rows <= 2048) {
                if (capacity > 2048) {
                    auto* keys = (__half*)index_cache.p + (size_t)lw.attn_idx * capacity * 128;
                    auto* tmp = (float*)d_y.p;
                    project_inputs(lw.index_k, tmp, rows);
                    nano::index_norm<128, __half><<<dim3(1,rows),256,0,st>>>(
                        tmp, (float*)lw.index_kw.data.p, (float*)lw.index_kb.data.p, keys + (size_t)pos*128);
                }
                if (wrapped)
                    nano::attention_half<<<dim3(16,rows),256,0,st>>>(
                        (float*)d_q_attn.p, hk_l, hv_l, pos+1, (float*)d_y_attn.p);
                else
                    nano::attention<<<dim3(16,rows),256,0,st>>>(
                        (float*)d_q_attn.p, kc, vc, pos+1, (float*)d_y_attn.p);
                return;
            }
            float* input = (float*)d_pair.p + row*kEmb;
            int* selected = nullptr;
            if (capacity > 2048) {
                __half* keys = (__half*)index_cache.p + (size_t)lw.attn_idx * capacity * 128;
                float* tmp = (float*)index_tmp.p;
                launch_q8(lw.index_k, input, tmp);
                nano::index_norm<128, __half><<<1,256,0,st>>>(tmp, (float*)lw.index_kw.data.p,
                    (float*)lw.index_kb.data.p, keys + (size_t)pos*128);
                if (pos >= 2048) {
                    float* q = tmp+kEmb;
                    float* weights = q+512;
                    nano::index_norm<kEmb><<<1,256,0,st>>>(input, (float*)lw.index_qw.data.p,
                        (float*)lw.index_qb.data.p, tmp);
                    launch_q8(lw.index_q, tmp, q);
                    k_f32_gemv<<<1,256,0,st>>>((float4*)lw.index_proj.data.p,input,4,kEmb,weights);
                    auto* scores = (unsigned*)index_keys.p;
                    selected = (int*)index_ids.p;
                    nano::index_score_t<__half><<<(pos+8)/8,256,0,st>>>(q,keys,weights,pos+1,scores);
                    nano::select_positions(scores,pos+1,(unsigned*)index_work.p,selected,st);
                }
            }
            const int nk = std::min(pos+1, 2048);
            auto* q = (const float*)d_q_attn.p + row*4096;
            auto* y = (float*)d_y_attn.p + (rows > 2 ? row*4096 : 0);
            const float* ak = kc;
            const float* av = vc;
            const int* aids = selected;
            bool half_dense = false;
            if (wrapped && selected) {
                auto* gk = (float*)d_kv_gather_k.p;
                auto* gv = (float*)d_kv_gather_v.p;
                auto* claim = (int*)d_kv_claim.p;
                nano::kv_gather_read<<<2048, 256, 0, st>>>(
                    kc, vc, tags_l, hk_l, hv_l, selected, gk, gv, claim, kv_cache_pos - 1);
                nano::kv_cache_fill<<<2048, 256, 0, st>>>(
                    kc, vc, tags_l, gk, gv, selected, claim, kv_cache_pos - 1);
                ak = gk;
                av = gv;
                aids = nullptr;
            } else if (wrapped) {
                half_dense = true;
            }
            if (half_dense)
                nano::attention_half<<<16,256,0,st>>>(q,hk_l,hv_l,nk,y,aids);
            else if (d_split_scores.p && nk >= 96)
                nano::split_attention(q,ak,av,nk,y,aids,(float*)d_split_scores.p,st);
            else
                nano::attention<<<16,256,0,st>>>(q,ak,av,nk,y,aids);
            if (rows <= 2) launch_q8(lw.attn_output, (float*)d_y_attn.p, (float*)d_y.p);
        }
    }

    void run_batched_sparse_attn(const LayerWeights& lw, int base, int rows) {
        const int stride_pos = kv_stream ? kv_cache_pos : capacity;
        float* kc = (float*)d_kv_k.p + (size_t)lw.attn_idx * stride_pos * 256;
        float* vc = (float*)d_kv_v.p + (size_t)lw.attn_idx * stride_pos * 256;
        int* tags_l = kv_stream ? (int*)d_kv_tag.p + (size_t)lw.attn_idx * kv_cache_pos : nullptr;
        __half* hk_l = kv_stream ? kv_dev_k + (size_t)lw.attn_idx * capacity * 256 : nullptr;
        __half* hv_l = kv_stream ? kv_dev_v + (size_t)lw.attn_idx * capacity * 256 : nullptr;
        __half* keys = (__half*)index_cache.p + (size_t)lw.attn_idx * capacity * 128;
        k_hc_read_norm<<<dim3(1,rows),256,0,st>>>(
            (float*)d_streams.p, (float*)lw.hc_attn_read.data.p,
            (float*)lw.attn_norm.data.p, (float*)d_pair.p);
        project_inputs(lw.attn_q, (float*)d_q_attn.p, rows);
        if (kv_stream) {
            project_inputs(lw.attn_k, (float*)d_kv_tmp_k.p, rows);
            project_inputs(lw.attn_v, (float*)d_kv_tmp_v.p, rows);
            nano::kv_store_cached<<<rows, 256, 0, st>>>(
                (float*)d_kv_tmp_k.p, (float*)d_kv_tmp_v.p, kc, vc, tags_l, hk_l, hv_l,
                base, kv_cache_pos - 1);
            kv_max_pos = std::max(kv_max_pos, base + rows);
        } else {
            project_inputs(lw.attn_k, kc + (size_t)base * 256, rows);
            project_inputs(lw.attn_v, vc + (size_t)base * 256, rows);
        }
        const bool wrapped = kv_stream && kv_max_pos > kv_cache_pos;
        project_inputs(lw.index_k, (float*)d_y.p, rows);
        nano::index_norm<128, __half><<<dim3(1,rows),256,0,st>>>(
            (float*)d_y.p, (float*)lw.index_kw.data.p, (float*)lw.index_kb.data.p,
            keys + (size_t)base * 128);
        if (base < 2048) {
            int n_dense = std::min(rows, 2048 - base);
            if (wrapped)
                nano::attention_half<<<dim3(16,n_dense),256,0,st>>>(
                    (float*)d_q_attn.p, hk_l, hv_l, base + 1, (float*)d_y_attn.p);
            else
                nano::attention<<<dim3(16,n_dense),256,0,st>>>(
                    (float*)d_q_attn.p, kc, vc, base + 1, (float*)d_y_attn.p);
        }
        int s0 = std::max(0, 2048 - base);
        if (s0 < rows) {
            nano::index_norm<kEmb><<<dim3(1,rows),256,0,st>>>(
                (float*)d_pair.p, (float*)lw.index_qw.data.p, (float*)lw.index_qb.data.p,
                (float*)d_y.p);
            project_inputs(lw.index_q, (float*)index_q_batch.p, rows);
            launch_f32_gemv((float4*)lw.index_proj.data.p, (float*)d_pair.p, 4, kEmb,
                            rows, (float*)index_w_batch.p, st);
            const int tile_stride = (capacity + 1023) / 1024;
            for (int s = s0; s < rows; ) {
                int pos0 = base + s;
                int rem = rows - s;
                int max_n_cap = pos0 + std::min(rem, 32);
                int B = std::min({rem, 32, std::max(1, (int)(index_keys_batch.bytes / ((size_t)max_n_cap * sizeof(unsigned))))});
                int max_n = pos0 + B;
                nano::index_score_batch_wave<4, __half><<<dim3((max_n + 7) / 8, (B + 3) / 4), 256, 0, st>>>(
                    (float*)index_q_batch.p + (size_t)s * 512, keys,
                    (float*)index_w_batch.p + (size_t)s * 4, pos0, max_n, B,
                    (unsigned*)index_keys_batch.p);
                nano::select_positions_batch(
                    (unsigned*)index_keys_batch.p, pos0, max_n, B,
                    (unsigned*)index_work_batch.p, (int*)index_ids_batch.p, st,
                    (nano::TileCount*)index_tile_batch.p, tile_stride);
                if (!wrapped) {
                    nano::attention_gather_batch<<<dim3(16, B), 256, 0, st>>>(
                        (float*)d_q_attn.p + (size_t)s * 4096,
                        kc, vc, (int*)index_ids_batch.p, (float*)d_y_attn.p + (size_t)s * 4096);
                } else {
                    const int total_refs = B * 2048;
                    const int n_words = (max_n + 31) / 32;
                    const int n_blocks = (n_words + 255) / 256;
                    auto* bits = (unsigned*)d_kv_bits.p;
                    auto* wpref = (unsigned*)d_kv_wpref.p;
                    auto* btot = (unsigned*)d_kv_btot.p;
                    auto* bpref = (unsigned*)d_kv_bpref.p;
                    auto* uniq_ids = (int*)d_kv_uniq_ids.p;
                    auto* pos2uniq = (int*)d_kv_pos2uniq.p;
                    auto* remap_ids = (int*)d_kv_remap_ids.p;
                    auto* uniq_cnt = (unsigned*)d_kv_uniq_cnt.p;
                    auto* pool_k = (__half*)d_kv_pool_k.p;
                    auto* pool_v = (__half*)d_kv_pool_v.p;
                    auto* claim = (int*)d_kv_claim.p;
                    HIPCK(hipMemsetAsync(bits, 0, (size_t)n_words * sizeof(unsigned), st));
                    nano::kv_mark_positions<<<(total_refs + 255) / 256, 256, 0, st>>>(
                        (int*)index_ids_batch.p, total_refs, bits);
                    nano::kv_word_count<<<n_blocks, 256, 0, st>>>(bits, n_words, wpref, btot);
                    nano::kv_scan_blocks<<<1, 32, 0, st>>>(btot, n_blocks, bpref, uniq_cnt);
                    nano::kv_emit_unique<<<n_blocks, 256, 0, st>>>(bits, wpref, bpref, n_words, uniq_ids, pos2uniq);
                    nano::kv_remap_ids<<<(total_refs + 255) / 256, 256, 0, st>>>(
                        (int*)index_ids_batch.p, total_refs, pos2uniq, remap_ids);
                    nano::kv_gather_unique_half<<<1024, 128, 0, st>>>(
                        kc, vc, tags_l, hk_l, hv_l, uniq_ids, uniq_cnt, pool_k, pool_v, kv_cache_pos - 1);
                    HIPCK(hipMemsetAsync(claim, 0xff, d_kv_claim.bytes, st));
                    nano::kv_claim_unique<<<(total_refs + 255) / 256, 256, 0, st>>>(
                        uniq_ids, uniq_cnt, tags_l, claim, kv_cache_pos - 1);
                    nano::kv_fill_unique_half<<<1024, 128, 0, st>>>(
                        kc, vc, tags_l, pool_k, pool_v, uniq_ids, uniq_cnt, claim, kv_cache_pos - 1);
                    nano::attention_gather_batch_half<<<dim3(16, B), 256, 0, st>>>(
                        (float*)d_q_attn.p + (size_t)s * 4096,
                        pool_k, pool_v, remap_ids, (float*)d_y_attn.p + (size_t)s * 4096);
                }
                s += B;
            }
        }
    }

    #include "nano_prefill.inc"

    int step_no_head(int id, int second = -1, bool verifying = false) {
        const auto t_step0 = profile_decode ? clk::now() : clk::time_point{};
        const int rows = second < 0 ? 1 : 2;
        const int base_pos = pos;
        if (pos+rows > capacity) throw std::runtime_error("Nano context capacity exceeded");
        for (int r = 0; r < rows; ++r) {
            const int tok = r ? second : id;
            float* dst = emb_tmp.data() + r * kEmb;
            if (tok >= 0) {
                gguf_dequant_row(emb_host + (size_t)3264 * tok, 8, kEmb, dst);
            } else {
                const int row = -1 - tok;
                if (!vis_rows || row < 0 || row >= vis_n_rows)
                    throw std::runtime_error("missing or out-of-range Nano vision row");
                std::memcpy(dst, vis_rows + (size_t)row * kEmb, kEmb * sizeof(float));
            }
            HIPCK(hipMemcpyAsync(d_x.p, dst, kEmb * sizeof(float), hipMemcpyHostToDevice, st));
            k_broadcast_emb<<<(kStreams+255)/256,256,0,st>>>((float*)d_x.p,(float*)d_streams.p+r*kStreams);
        }
        if (profile_decode) dec_prof.emb_ms += since(t_step0);

        char* hdb = (char*)hip_dev_stage;
        float* hd_lat32 = hip_mapped ? (float*)(hdb + kNanoOffLatF32) : nullptr;
        _Float16* hd_lat16 = hip_mapped ? (_Float16*)(hdb + kNanoOffLatF16) : nullptr;
        int* hd_ids = hip_mapped ? (int*)(hdb + kNanoOffIds) : (int*)d_ids_fb.p;
        float* hd_wts = hip_mapped ? (float*)(hdb + kNanoOffWts) : (float*)d_wts_fb.p;
        float* hd_out32 = hip_mapped ? (float*)(hdb + kNanoOffOutF32) : nullptr;
        _Float16* hd_out16 = hip_mapped ? (_Float16*)(hdb + kNanoOffOutF16) : nullptr;
        int* hd_slot_ids = hip_mapped ? (int*)(hdb + kNanoOffSlotIds) : (int*)d_slot_fb.p;
        float* hd_hit_wts = hip_mapped ? (float*)(hdb + kNanoOffHitWts) : (float*)d_hwts_fb.p;
        float* hd_cpu_out = hip_mapped ? (float*)(hdb + kNanoOffCpuOut) : (float*)d_cpu_fb.p;

        struct PendingPromo {
            bool active = false;
            int layer = -1;
            const uint8_t* up_bank = nullptr;
            const uint8_t* down_bank = nullptr;
            int n_miss = 0;
            int miss_ids[kTopK]{};
            int n_prot = 0;
            int protected_slots[kTopK + 4]{};
        } pending_promo;

        auto flush_pending_promo = [&]() {
            if (!pending_promo.active) return;
            const auto t_p = profile_decode ? clk::now() : clk::time_point{};
            const int max_p = (cache.n_used < cache.cap) ? 4 : 1;
            // Once full we can admit one expert. Break demand
            // ties by router order, after the weighted CPU sum.
            if (max_p == 1) {
                int best = -1;
                for (int j = 0; j < pending_promo.n_miss; ++j) {
                    if (!cache.should_promote(pending_promo.layer, pending_promo.miss_ids[j])) continue;
                    if (best < 0 || cache.demand(pending_promo.layer, pending_promo.miss_ids[j]) >
                                    cache.demand(pending_promo.layer, pending_promo.miss_ids[best]))
                        best = j;
                }
                if (best > 0) std::swap(pending_promo.miss_ids[0], pending_promo.miss_ids[best]);
            }
            int promoted = 0;
            for (int j = 0; j < pending_promo.n_miss && promoted < max_p; ++j) {
                int e = pending_promo.miss_ids[j];
                if (!cache.should_promote(pending_promo.layer, e)) continue;
                if (cache.enqueue_async(pending_promo.layer, e,
                                        pending_promo.up_bank, pending_promo.down_bank,
                                        pending_promo.protected_slots, pending_promo.n_prot,
                                        step_evictions)) {
                    ++promoted;
                    ++step_promos;
                    ++stat_promos;
                } else {
                    break;
                }
            }
            pending_promo.active = false;
            if (profile_decode) dec_prof.promo_ms += since(t_p);
        };

        for (int i = 0; i < kLayers; ++i) {
            const auto& lw = L[i];
            for (int row=0; row<rows; ++row) {
                pos = base_pos + row;
                float* streams = (float*)d_streams.p + row*kStreams;
                if (!lw.is_moe) {
                    const auto t_a = profile_decode ? clk::now() : clk::time_point{};
                    run_attn_or_gdn(lw, row, rows, verifying && row == 1);
                    k_hc_write_mix<<<(kEmb + 255) / 256, 256, 0, st>>>(
                        streams, (const float*)lw.hc_attn_write.data.p,
                        (const float*)lw.hc_attn_mix.data.p, (const float*)d_y.p);
                    if (lw.has_ffn) {
                        k_hc_read_norm<<<1, 256, 0, st>>>(
                            streams, (const float*)lw.hc_ffn_read.data.p,
                            (const float*)lw.ffn_norm.data.p, (float*)d_x.p);
                        launch_q8<true>(lw.ffn_up, (const float*)d_x.p, (float*)d_ffn_h.p);
                        launch_q8(lw.ffn_down, (const float*)d_ffn_h.p, (float*)d_y.p);
                        k_hc_write_mix<<<(kEmb + 255) / 256, 256, 0, st>>>(
                            streams, (const float*)lw.hc_ffn_write.data.p,
                            (const float*)lw.hc_ffn_mix.data.p, (const float*)d_y.p);
                    }
                    if (draft) draft->capture(i,row,streams,(const float*)hc_head_read.data.p);
                    if (profile_decode) dec_prof.attn_sub_ms += since(t_a);
                    continue;
                }

                // ---- Shortcut-MoE Overlapped Layer ----
                if (profile_decode) ++dec_prof.moe_layers;
                const int cu_slot = cu_slot_of_layer[i];
                const auto t_rsub = profile_decode ? clk::now() : clk::time_point{};
                // 1. Read pre-attention shortcut & dispatch router + latent_down BEFORE attn/GDN!
                k_hc_read_norm<<<1, 256, 0, st>>>(
                    streams, (const float*)lw.hc_moe_read.data.p,
                    (const float*)lw.ffn_pre_exp_norm.data.p, (float*)d_shortcut.p);
                k_f32_gemv<<<kExperts / 8, 256, 0, st>>>(
                    (const float4*)lw.ffn_gate_inp.data.p, (const float*)d_shortcut.p,
                    kExperts, kEmb, (float*)d_rlogits.p);
                k_router_topk<<<1, 512, 0, st>>>(
                    (const float*)d_rlogits.p, (const float*)lw.exp_probs_b.data.p, hd_ids, hd_wts);
                if (!hip_mapped) {
                    HIPCK(hipMemcpyAsync(h_ids, d_ids_fb.p, kTopK * sizeof(int), hipMemcpyDeviceToHost, st));
                    HIPCK(hipMemcpyAsync(h_wts, d_wts_fb.p, kTopK * sizeof(float), hipMemcpyDeviceToHost, st));
                }
                if (split_router) HIPCK(hipEventRecord(ev_router, st));
                if (hip_mapped) {
                    launch_q8<false, false, true>(lw.ffn_latent_down, (const float*)d_shortcut.p,
                                                  (float*)d_latent.p, nullptr, hd_lat32);
                    if (cu_slot >= 0 && fp16_5060m)
                        k_f32_to_f16<<<3, 256, 0, st>>>((const float*)d_latent.p, hd_lat16, kHidden);
                } else {
                    launch_q8(lw.ffn_latent_down, (const float*)d_shortcut.p, (float*)d_latent.p);
                    HIPCK(hipMemcpyAsync(h_lat_f32, d_latent.p, kHidden * sizeof(float), hipMemcpyDeviceToHost, st));
                }
                HIPCK(hipEventRecord(ev_latent, st));
                if (profile_decode) dec_prof.router_sub_ms += since(t_rsub);

                // 2. Immediately enqueue attn/GDN + shared expert on XTX to overlap with host/5060M dispatch!
                const auto t_asub = profile_decode ? clk::now() : clk::time_point{};
                run_attn_or_gdn(lw, row, rows, verifying && row == 1);
                k_hc_write_mix<<<(kEmb + 255) / 256, 256, 0, st>>>(
                    streams, (const float*)lw.hc_attn_write.data.p,
                    (const float*)lw.hc_attn_mix.data.p, (const float*)d_y.p);
                k_hc_read_norm<<<1, 256, 0, st>>>(
                    streams, (const float*)lw.hc_ffn_read.data.p,
                    (const float*)lw.ffn_norm.data.p, (float*)d_x.p);
                launch_q8<true>(lw.ffn_up_shexp, (const float*)d_x.p, (float*)d_moe_h.p);
                launch_q8(lw.ffn_down_shexp, (const float*)d_moe_h.p, (float*)d_shared.p);
                if (profile_decode) dec_prof.attn_sub_ms += since(t_asub);

                // If previous MoE layer deferred async promotion, flush it now while
                // the GPU executes this layer's router + latent_down + attn/GDN + shared.
                flush_pending_promo();

                // 3. Execute routed experts
                bool fused_norm_done = false;
    #ifdef SCORIA_CUDA
                if (cu_slot >= 0 && cu) {
                    const auto t_lw = profile_decode ? clk::now() : clk::time_point{};
                    HIPCK(hipEventSynchronize(ev_latent));
                    if (profile_decode) dec_prof.latent_wait_ms += since(t_lw);
                    if (profile_decode) ++dec_prof.cu_layers;
                    const auto t_cu = profile_decode ? clk::now() : clk::time_point{};
                    cu->launch_layer(cu_slot, fp16_5060m);
                    cu->sync();
                    if (profile_decode) dec_prof.cu_wait_ms += since(t_cu);
                    ++stat_5060m_calls;
                    step_hits[i] += kTopK;
                    if (hip_mapped) {
                        if (fp16_5060m)
                            k_f16_to_f32<<<3, 256, 0, st>>>(hd_out16, (float*)d_routed.p, kHidden);
                        else
                            k_copy_f32<<<3, 256, 0, st>>>(hd_out32, (float*)d_routed.p, kHidden);
                    } else {
                        HIPCK(hipMemcpyAsync(d_routed.p, h_out_f32, kHidden * sizeof(float), hipMemcpyHostToDevice, st));
                    }
                } else
    #endif
                {
                    if (split_router) {
                        const auto t_rw = profile_decode ? clk::now() : clk::time_point{};
                        HIPCK(hipEventSynchronize(ev_router));
                        if (profile_decode) dec_prof.router_wait_ms += since(t_rw);
                    } else {
                        const auto t_lw = profile_decode ? clk::now() : clk::time_point{};
                        HIPCK(hipEventSynchronize(ev_latent));
                        if (profile_decode) dec_prof.latent_wait_ms += since(t_lw);
                    }

                    const auto t_lk = profile_decode ? clk::now() : clk::time_point{};
                    cache.poll_completed();
                    int n_hits = 0, n_miss = 0;
                    int miss_ids[kTopK];
                    float miss_wts[kTopK];
                    int protected_slots[kTopK + 4];
                    int n_prot = 0;
                    for (int j = 0; j < kTopK; ++j) {
                        int e = h_ids[j];
                        float w = h_wts[j];
                        int s = cache.lookup_and_touch(i, e);
                        if (s >= 0) {
                            h_slot_ids[n_hits] = s;
                            h_hit_wts[n_hits] = w;
                            protected_slots[n_prot++] = s;
                            ++n_hits;
                        } else {
                            cache.record_miss(i, e);
                            miss_ids[n_miss] = e;
                            miss_wts[n_miss] = w;
                            ++n_miss;
                        }
                    }
                    stat_hits += (uint64_t)n_hits;
                    stat_misses += (uint64_t)n_miss;
                    step_hits[i] += (unsigned)n_hits;
                    step_misses[i] += (unsigned)n_miss;
                    if (profile_decode) {
                        dec_prof.cache_lookup_ms += since(t_lk);
                        dec_prof.hits += (uint64_t)n_hits;
                        dec_prof.misses += (uint64_t)n_miss;
                        if (n_miss == 0) ++dec_prof.hit_only_layers;
                        else ++dec_prof.miss_layers;
                    }

                    if (n_hits > 0) {
                        const auto t_hs = profile_decode ? clk::now() : clk::time_point{};
                        if (!hip_mapped) {
                            HIPCK(hipMemcpyAsync(d_slot_fb.p, h_slot_ids, (size_t)n_hits * sizeof(int), hipMemcpyHostToDevice, st));
                            HIPCK(hipMemcpyAsync(d_hwts_fb.p, h_hit_wts, (size_t)n_hits * sizeof(float), hipMemcpyHostToDevice, st));
                        }
                        k_moe_up_cached<<<dim3(kInter / 32, n_hits), 256, 0, st>>>(
                            (const uint4*)cache.up_codes.p, cache.up_scales.p,
                            (const float*)d_latent.p, hd_slot_ids, (float*)d_moe_h.p);
                        k_moe_down_cached<<<dim3(kHidden / 16, n_hits), 256, 0, st>>>(
                            (const uint4*)cache.down_codes.p, cache.down_scales.p,
                            (const float*)d_moe_h.p, hd_slot_ids, hd_hit_wts, (float*)d_routed_parts.p);
                        if (profile_decode) dec_prof.hit_sub_ms += since(t_hs);
                    }

                    // Run Tier-3 CPU misses concurrently with XTX GPU hit kernels!
                    if (n_miss > 0) {
                        if (split_router) {
                            if (prefetch_misses) {
#ifdef SCORIA_VULKAN_MOE
                                if (!igpu || hybrid_pct)
#endif
                                nano_cpu_prefetch_experts(lw.up_exps_host, miss_ids, n_miss);
                            }
                            const auto t_lw = profile_decode ? clk::now() : clk::time_point{};
                            HIPCK(hipEventSynchronize(ev_latent));
                            if (profile_decode) dec_prof.latent_wait_ms += since(t_lw);
                        }
                        const auto t_cpu = profile_decode ? clk::now() : clk::time_point{};
#ifdef SCORIA_VULKAN_MOE
                        if (igpu && !hybrid_pct)
                            igpu->nano_moe(lw.up_exps_host, lw.down_exps_host, h_lat_f32,
                                           miss_ids, miss_wts, nullptr, n_miss, 1, n_miss, h_cpu_out);
                        else
#endif
                        nano_cpu_moe_avx2(lw.up_exps_host, lw.down_exps_host, h_lat_f32,
                                          miss_ids, miss_wts, n_miss, cpu_threads,
                                          cpu_scratch.data(), h_cpu_out);
                        if (!hip_mapped) {
                            HIPCK(hipMemcpyAsync(d_cpu_fb.p, h_cpu_out, kHidden * sizeof(float), hipMemcpyHostToDevice, st));
                        }
                        if (profile_decode) dec_prof.cpu_miss_ms += since(t_cpu);
                    }

                    // Fused zero-atomic routed reduction + RMSNorm directly into d_routed.
                    const auto t_tl = profile_decode ? clk::now() : clk::time_point{};
                    k_reduce_and_rms_norm_768<<<1, 256, 0, st>>>(
                        (const float*)d_routed_parts.p, n_hits, hd_cpu_out, n_miss > 0 ? 1 : 0,
                        (const float*)lw.ffn_routed_norm.data.p, (float*)d_routed.p);
                    fused_norm_done = true;
                    if (profile_decode) dec_prof.tail_sub_ms += since(t_tl);

                    // Dynamic global LRU cache promotion:
                    //   - cap >= 64: async background thread + dedicated st_dma (up to 4 while filling, 1 once full)
                    //   - cap < 64:  deterministic synchronous promotion on st
                    if (cache.cap > 0 && n_miss > 0) {
                        if (cache.async_enabled) {
                            pending_promo.active = true;
                            pending_promo.layer = i;
                            pending_promo.up_bank = lw.up_exps_host;
                            pending_promo.down_bank = lw.down_exps_host;
                            pending_promo.n_miss = n_miss;
                            std::memcpy(pending_promo.miss_ids, miss_ids, (size_t)n_miss * sizeof(int));
                            pending_promo.n_prot = n_prot;
                            if (n_prot > 0) {
                                std::memcpy(pending_promo.protected_slots, protected_slots, (size_t)n_prot * sizeof(int));
                            }
                            if (!defer_promo) flush_pending_promo();
                        } else {
                            const auto t_p = profile_decode ? clk::now() : clk::time_point{};
                            const int max_p = (cache.n_used < cache.cap) ? 2 : 1;
                            int promoted = 0;
                            for (int j = 0; j < n_miss && promoted < max_p; ++j) {
                                int e = miss_ids[j];
                                if (!cache.should_promote(i, e)) continue;
                                if (promoted > 0) HIPCK(hipStreamSynchronize(st));
                                int victim = cache.promote_sync(i, e, lw.up_exps_host, lw.down_exps_host,
                                                                protected_slots, n_prot, step_evictions, st);
                                if (victim < 0) break;
                                protected_slots[n_prot++] = victim;
                                ++promoted;
                                ++step_promos;
                                ++stat_promos;
                            }
                            if (profile_decode) dec_prof.promo_ms += since(t_p);
                        }
                    }
                }

                // 5. Routed norm (if not fused) + latent_up + shared + HC write
                const auto t_tail = profile_decode ? clk::now() : clk::time_point{};
                if (!fused_norm_done) {
                    k_rms_norm_768<<<1, 256, 0, st>>>((float*)d_routed.p, (const float*)lw.ffn_routed_norm.data.p);
                }
                launch_q8<false, true>(lw.ffn_latent_up, (const float*)d_routed.p, (float*)d_y.p, (const float*)d_shared.p);
                k_hc_write_mix<<<(kEmb + 255) / 256, 256, 0, st>>>(
                    streams, (const float*)lw.hc_ffn_write.data.p,
                    (const float*)lw.hc_ffn_mix.data.p, (const float*)d_y.p);
                if (draft) draft->capture(i,row,streams,(const float*)hc_head_read.data.p);
                if (profile_decode) dec_prof.tail_sub_ms += since(t_tail);
            }
        }
        flush_pending_promo();
        if (draft) draft->inject(base_pos, rows);
        pos = base_pos + rows;
        report_cache_step();
        if (profile_decode) {
            ++dec_prof.steps;
            dec_prof.step_ms += since(t_step0);
        }
        return 0;
    }

    void head_input(float* dest, int row=0) {
        k_hc_read_norm<<<1, 256, 0, st>>>(
            (const float*)d_streams.p + row*kStreams, (const float*)hc_head_read.data.p,
            (const float*)output_norm.data.p, dest);
    }

    bool propose(int id, int slot, int* guesses, int count) {
        if (slot == 1) {
            gguf_dequant_row(emb_host + (size_t)3264*id,8,kEmb,draft_input.data());
            draft->propose(pos,draft_input.data());
        }
        float* masks = draft->mask(slot,count);
        if (count == 1) launch_q8(lm_head,masks,(float*)d_logits.p);
        else k_q8_gemv<4608,false,false,false,3><<<kVocab/8,256,0,st>>>(
            (int4*)lm_head.codes.p, (_Float16*)lm_head.scales.p, masks, kVocab, kEmb,
            nullptr, (float*)d_logits.p, nullptr);
        return draft->select(id,(float*)d_logits.p,guesses,count);
    }

    // Consume an anchor and a causal block of guesses. Retain intermediate
    // recurrent states so a partial acceptance never needs target replay.
    void verify_block(const int* tokens, int rows, bool greedy, float* scores, int* ids) {
        prefill(tokens,rows,true);
        auto* x = (float*)d_x.p;
        k_hc_read_norm<<<dim3(1,rows),256,0,st>>>(
            (float*)d_streams.p,(float*)hc_head_read.data.p,(float*)output_norm.data.p,x);
        batch_q8(lm_head,x,(float*)d_logits.p,rows);
        if (greedy) {
            for (int r = 0; r < rows; ++r) argmax_row(r);
            HIPCK(hipMemcpyAsync(ids,d_arg_out.p,rows*sizeof(int),hipMemcpyDeviceToHost,st));
        } else {
            glimmer_top64((float*)d_logits.p,rows,kVocab,(float*)d_ffn_h.p,16384,scores,ids,st);
        }
        HIPCK(hipStreamSynchronize(st));
    }

    void commit_block(int rows, int keep) {
        if (keep == rows) return;
        // Attention, sparse index and draft KV past pos are overwritten
        // causally. Only the recurrent tensors need explicit rollback.
        auto restore = [&](DevBuf& dst, const DevBuf& prefixes) {
            HIPCK(hipMemcpyAsync(dst.p,prefixes.p+(keep-1)*dst.bytes,dst.bytes,hipMemcpyDeviceToDevice,st));
        };
        restore(d_conv,prefix_conv);
        restore(d_state,prefix_state);
        pos -= rows-keep;
    }

    void run_head() {
        head_input((float*)d_x.p);
        launch_q8(lm_head, (const float*)d_x.p, (float*)d_logits.p);
    }

    int step(int id, Vec* logits_out, bool argmax = true) {
        step_no_head(id);
        if (!logits_out) return 0;
        run_head();
        read_sampled(*logits_out, nullptr);
        if (!argmax) return 0;
        return (int)(std::max_element(logits_out->begin(), logits_out->end()) - logits_out->begin());
    }

    void step_sampled(int id, Vec& logits, int* top_ids) {
        step_no_head(id);
        run_head();
        read_sampled(logits, top_ids);
    }

    void read_sampled(Vec& logits, int* top_ids) {
        const auto t_h = profile_decode ? clk::now() : clk::time_point{};
        if (!top_ids) {
            logits.resize(kVocab);
            HIPCK(hipMemcpyAsync(logits.data(), d_logits.p, kVocab * sizeof(float), hipMemcpyDeviceToHost, st));
            HIPCK(hipStreamSynchronize(st));
            if (profile_decode) dec_prof.head_wait_ms += since(t_h);
            return;
        }
        // The dense FFN is idle here. Its 16384 floats cover 4096 value/ID pairs.
        logits.resize(64);
        glimmer_top64((float*)d_logits.p, 1, kVocab, (float*)d_ffn_h.p, 12288,
                      logits.data(), top_ids, st);
        HIPCK(hipStreamSynchronize(st));
        if (profile_decode) dec_prof.head_wait_ms += since(t_h);
    }

    void argmax_row(int row) {
        k_argmax_p1<<<256,256,0,st>>>((float*)d_logits.p+row*kVocab,(int*)d_arg_i.p,(float*)d_arg_v.p);
        k_argmax_p2<<<1,256,0,st>>>((int*)d_arg_i.p,(float*)d_arg_v.p,(int*)d_arg_out.p+row);
    }

    // Verify a proposal and compute its bonus distribution in one vocabulary pass.
    void verify_pair(int anchor, int guess, bool greedy, float* scores, int* ids) {
        auto* x = (float*)d_pair.p;
        // Row 1 writes its recurrent state to separate buffers. Only commit
        // those buffers when the target accepts the draft.
        step_no_head(anchor, guess, true);
        head_input(x);
        head_input(x+kEmb, 1);
        k_q8_gemv<3072,false,false,false,2><<<kVocab/8,256,0,st>>>(
            (int4*)lm_head.codes.p, (_Float16*)lm_head.scales.p, x, kVocab, kEmb,
            nullptr, (float*)d_logits.p, nullptr);
        if (greedy) {
            argmax_row(0);
            argmax_row(1);
            HIPCK(hipMemcpyAsync(ids,d_arg_out.p,2*sizeof(int),hipMemcpyDeviceToHost,st));
        } else {
            glimmer_top64((float*)d_logits.p,2,kVocab,(float*)d_ffn_h.p,16384,scores,ids,st);
        }
        HIPCK(hipStreamSynchronize(st));
    }

    int step_greedy_only(int id, bool need_next) {
        step_no_head(id);
        if (!need_next) return 0;
        run_head();
        return read_greedy();
    }

    int read_greedy() {
        const auto t_h = profile_decode ? clk::now() : clk::time_point{};
        argmax_row(0);
        int next = 0;
        HIPCK(hipMemcpyAsync(&next, d_arg_out.p, sizeof(int), hipMemcpyDeviceToHost, st));
        HIPCK(hipStreamSynchronize(st));
        if (profile_decode) dec_prof.head_wait_ms += since(t_h);
        return next;
    }
};

}  // namespace

int run_nano(const char* path, const std::vector<int>& ids, int gen, const char* dump, bool quiet) try {
    for (int id : ids) if (id < 0 || id >= kVocab)
        throw std::runtime_error("token ID outside [0, 262144)");
    NanoEngine model(load_nano(path), (int)ids.size()+gen);
    std::ofstream file;
    if (dump) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(dump, std::ios::binary);
    }
    int next = 0;
    const bool need_all_logits = (!quiet || dump != nullptr);
    auto t_pf0 = clk::now();
    Vec logits;
    for (size_t p = 0; p < ids.size(); ++p) {
        if (need_all_logits) {
            next = model.step(ids[p], &logits);
            if (dump) file.write((const char*)logits.data(), logits.size() * sizeof(float));
            if (!quiet) {
                std::vector<int> order(logits.size());
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                    [&](int i, int j) { return logits[i] > logits[j]; });
                printf("pos %3zu tok %6d -> top5", p, ids[p]);
                for (int i = 0; i < 5; ++i) printf(" %d:%.4f", order[i], logits[order[i]]);
                puts("");
            }
        } else {
            next = model.step_greedy_only(ids[p], p + 1 == ids.size());
        }
    }
    double pf_ms = std::chrono::duration<double, std::milli>(clk::now() - t_pf0).count();
    if (model.profile_decode) model.dec_prof = {};
    if (dump) file.close();

    double dec_ms = 0.0;
    if (gen) {
        auto t_d0 = clk::now();
        printf("generated:");
        for (int i = 0; i < gen; ++i) {
            printf(" %d", next);
            fflush(stdout);
            if (i + 1 < gen) next = model.step_greedy_only(next, true);
        }
        puts("");
        dec_ms = std::chrono::duration<double, std::milli>(clk::now() - t_d0).count();
    }
    model.print_summary("run", (int)ids.size(), pf_ms, gen, dec_ms);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "NemoChonk: %s\n", e.what());
    return 1;
}

static int sample_logits(const Vec& logits, float temp, float top_p, int k, std::mt19937_64& rng, bool sorted) {
    if (temp <= 0) return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    if (k <= 0 || k > int(order.size())) k = (int)order.size();
    if (!sorted)
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
    Vec probs(k);
    float sum = 0;
    for (int i = 0; i < k; ++i) {
        probs[i] = expf((logits[order[i]] - logits[order[0]]) / temp);
        sum += probs[i];
    }
    float target = sum * top_p;
    int count = 0;
    do { target -= probs[count++]; } while (count < k && target > 0);
    return order[std::discrete_distribution<int>(probs.begin(), probs.begin() + count)(rng)];
}

// Match the longest recent suffix. Never use a token beyond the consumed history.
static int lookup_draft(const std::vector<int>& history, int* guesses, int limit) {
    int n = (int)history.size(), best = 7, source = -1;
    for (int end = n-1; end >= std::max(8,n-8192); --end) {
        if (history[end] < 0 || history[end-1] != history.back()) continue;
        int len = 1;
        while (len < std::min(end,64) && history[end-1-len] == history[n-1-len]) ++len;
        if (len > best) { best = len; source = end; }
        if (best == 64) break;
    }
    if (source < 0) return 0;
    // Spend more verification work only on longer suffixes.
    limit = std::min(limit, best >= 24 ? 15 : best >= 16 ? 7 : best >= 12 ? 3 : 1);
    int count = 0;
    // Allow a matched phrase to repeat across the history boundary.
    for (; count < limit; ++count) {
        int token = history[source + count%(n-source)];
        if (token < 0) break;
        guesses[count] = token;
    }
    return count;
}

int serve_nano(const char* path, int ctx, bool (*cancel)(), bool lookup, const char* adapter, bool kv_stream) try {
    if (ctx < 2 || ctx > kMaxCtx) throw std::runtime_error("expected context between 2 and 524288");
    NanoEngine model(load_nano(path), ctx, adapter, kv_stream);
    auto elapsed = [](auto start) {
        return std::chrono::duration<double, std::milli>(clk::now() - start).count();
    };
    // The final emitted token hasn't been consumed. Clients may also strip
    // reasoning from history, so retain one checkpoint at the prompt boundary.
    // Attention KV is append-only. Only GDN and convolution need a backup.
    struct ImageSpan { int end_row = 0; std::string hash; };
    std::string pending_image;
    std::vector<int> live, checkpoint;
    std::vector<ImageSpan> live_images, checkpoint_images;
    live.reserve(ctx);
    const char* pair_env = std::getenv("SCORIA_NANO_PAIR_PREFILL");
    const bool paired_prefill = !model.trace_cache && (!pair_env || std::atoi(pair_env) != 0);
    const char* reuse_env = std::getenv("SCORIA_NANO_REUSE");
    const bool reuse = !reuse_env || std::atoi(reuse_env) != 0;
    DevBuf saved_conv(reuse ? model.d_conv.bytes : 0), saved_state(reuse ? model.d_state.bytes : 0);
    DevBuf saved_logits(reuse ? kVocab * sizeof(float) : 0);
    int batch = model.max_prefill_rows;
    if (const char* value = std::getenv("SCORIA_NANO_PREFILL_ROWS"))
        batch = std::min<size_t>(model.max_prefill_rows, parse_nonneg_env("SCORIA_NANO_PREFILL_ROWS", value));
    if (!paired_prefill || !model.hip_mapped || model.fp16_5060m ||
        (model.cache.cap && !model.cache.async_enabled)) batch = 0;
    int verify_rows = kMaxVerify;
    if (const char* value = std::getenv("SCORIA_NANO_VERIFY_ROWS")) {
        verify_rows = parse_nonneg_env("SCORIA_NANO_VERIFY_ROWS",value);
        if (verify_rows != 2 && verify_rows != 4 && verify_rows != 8 && verify_rows != 16)
            throw std::runtime_error("SCORIA_NANO_VERIFY_ROWS expects 2, 4, 8 or 16");
    }
    if (!model.hip_mapped || model.fp16_5060m || model.trace_cache ||
        (model.cache.cap && !model.cache.async_enabled)) verify_rows = 2;
    bool checkpoint_has_logits = false;
    if (lookup || model.draft) {
        model.proposal_conv = DevBuf(model.d_conv.bytes);
        model.proposal_state = DevBuf(model.d_state.bytes);
        // Preserve room for the driver on constrained devices.
        size_t free_bytes, total_bytes;
        HIPCK(hipMemGetInfo(&free_bytes,&total_bytes));
        const size_t snapshot = model.d_conv.bytes + model.d_state.bytes;
        while (verify_rows > 2 && (verify_rows-1)*snapshot + 256*kMiB > free_bytes)
            verify_rows /= 2;
        if (verify_rows > 2) {
            model.prefix_conv = DevBuf((verify_rows-1)*model.d_conv.bytes);
            model.prefix_state = DevBuf((verify_rows-1)*model.d_state.bytes);
            model.d_logits = DevBuf(verify_rows*kVocab*sizeof(float));
            model.d_arg_out = DevBuf(verify_rows*sizeof(int));
        }
    }
    std::cout << "READY " << ctx << std::endl;
    auto copy_state = [&](bool restore) {
        auto copy = [&](DevBuf& saved, DevBuf& current) {
            HIPCK(hipMemcpyAsync(restore ? current.p : saved.p, restore ? saved.p : current.p,
                                 current.bytes, hipMemcpyDeviceToDevice, model.st));
        };
        copy(saved_conv, model.d_conv);
        copy(saved_state, model.d_state);
    };
    int pending_prefix = 0;
    string line;
    while (std::getline(std::cin, line)) try {
        if (line.empty() || line[0] == 'C') continue;
        if (line == "Q") break;
        if (line[0] == 'P') {
            // One checkpoint slot. Hints select where to save, never what to reuse.
            pending_prefix = 0;
            std::istringstream hints(line.substr(1));
            int count, prefix;
            if (hints >> count && count == 1 && hints >> prefix && prefix > 0 && prefix < ctx)
                pending_prefix = prefix;
            continue;
        }
        if (line[0] == 'V') {
            pending_image = line.substr(1);
            continue;
        }
        if (line[0] == 'S') {
            std::cout << "S 0 0 0 0 0 0" << std::endl;
            continue;
        }
        std::string image_request;
        image_request.swap(pending_image);
        std::istringstream ss(line);
        string cmd;
        int limit, k, stops, n;
        float temp, p;
        uint64_t seed;
        if (!(ss >> cmd >> limit >> temp >> p >> k >> seed >> stops) || cmd != "G" ||
            stops < 0 || stops > 256 || limit < 1)
            throw std::runtime_error("invalid generation header");
        std::vector<int> stop(stops);
        for (auto& id : stop) ss >> id;
        if (!(ss >> n) || n < 1 || n >= ctx) throw std::runtime_error("invalid prompt length");
        std::vector<int> prompt(n);
        int n_rows = 0;
        for (auto& id : prompt) {
            if (!(ss >> id)) throw std::runtime_error("invalid prompt token");
            if (id < 0) {
                if (id != -(++n_rows)) throw std::runtime_error("invalid image row index");
            } else if (id >= kVocab) {
                throw std::runtime_error("invalid prompt token");
            }
        }
        std::vector<ImageSpan> req_images;
        std::vector<float> vis_buf;
        if (n_rows || !image_request.empty()) {
            std::string img_path, image_key;
            std::istringstream meta(image_request);
            if (!n_rows || !(meta >> img_path >> image_key)) throw std::runtime_error("missing image data");
            int end_row = 0;
            if (image_key.find(',') == std::string::npos && image_key.find(':') == std::string::npos) {
                req_images.push_back({n_rows, image_key});
                end_row = n_rows;
            } else {
                size_t kpos = 0;
                while (kpos <= image_key.size()) {
                    const size_t comma = image_key.find(',', kpos);
                    const std::string item = image_key.substr(kpos, comma == std::string::npos ? std::string::npos : comma - kpos);
                    const size_t colon = item.find(':');
                    if (colon == std::string::npos || colon == 0 || colon + 1 >= item.size())
                        throw std::runtime_error("invalid image metadata");
                    int len = 0;
                    try {
                        size_t used = 0;
                        len = std::stoi(item.substr(0, colon), &used);
                        if (used != colon) len = 0;
                    } catch (...) {
                        len = 0;
                    }
                    if (len <= 0 || len > n_rows - end_row)
                        throw std::runtime_error("invalid image metadata");
                    end_row += len;
                    req_images.push_back({end_row, item.substr(colon + 1)});
                    if (comma == std::string::npos) break;
                    kpos = comma + 1;
                }
            }
            if (end_row != n_rows) throw std::runtime_error("invalid image metadata");
            std::ifstream in(img_path, std::ios::binary | std::ios::ate);
            const size_t count = (size_t)n_rows * (size_t)kEmb;
            if (!in || in.tellg() != (std::streamoff)(count * sizeof(float)))
                throw std::runtime_error("invalid image embedding size");
            vis_buf.resize(count);
            in.seekg(0);
            if (!in.read(reinterpret_cast<char*>(vis_buf.data()), count * sizeof(float)))
                throw std::runtime_error("cannot read image embeddings");
        }
        const int boundary = pending_prefix > 0 && pending_prefix < n ? pending_prefix : n;
        pending_prefix = 0;
        auto extends = [&](const std::vector<int>& prefix, const std::vector<ImageSpan>& prefix_images) {
            if (prefix.empty() || prefix.size() > prompt.size()) return false;
            size_t pi = 0, ri = 0;
            for (size_t idx = 0; idx < prefix.size(); ++idx) {
                const int tok = prefix[idx];
                if (tok != prompt[idx]) return false;
                if (tok < 0) {
                    const int row = -1 - tok;
                    while (pi < prefix_images.size() && row >= prefix_images[pi].end_row) ++pi;
                    while (ri < req_images.size() && row >= req_images[ri].end_row) ++ri;
                    if (pi >= prefix_images.size() || ri >= req_images.size() ||
                        prefix_images[pi].end_row != req_images[ri].end_row ||
                        prefix_images[pi].hash != req_images[ri].hash) {
                        return false;
                    }
                }
            }
            return true;
        };
        auto start = clk::now();
        // Preserve the shared checkpoint while processing sibling requests.
        // If a longer live match bypasses the requested boundary, keep the
        // existing matching snapshot or save the full prompt instead.
        const bool retry = checkpoint_has_logits && checkpoint.size() == prompt.size() &&
                           extends(checkpoint, checkpoint_images) &&
                           (!model.draft || model.pos - n + verify_rows-1 <= glimmer::rewind_guard);
        if (retry) {
            copy_state(true);
            model.pos = n;
            HIPCK(hipMemcpyAsync(model.d_logits.p, saved_logits.p, saved_logits.bytes,
                                 hipMemcpyDeviceToDevice, model.st));
        } else if (live.size() == prompt.size() || !extends(live, live_images)) {
            if (checkpoint.size() < prompt.size() && extends(checkpoint, checkpoint_images) && (!model.draft || model.pos - (int)checkpoint.size() + verify_rows-1 <= glimmer::rewind_guard)) {
                copy_state(true);
                model.pos = (int)checkpoint.size();
            } else {
                model.reset_state();
            }
        }
        const int reused = model.pos;
        live.clear();
        live_images.clear();
        const bool kept = retry || (reuse && boundary <= reused &&
                                    (int)checkpoint.size() == boundary && extends(checkpoint, checkpoint_images));
        if (!kept) {
            checkpoint.clear();
            checkpoint_images.clear();
            checkpoint_has_logits = false;
        }
        Vec logits;
        int top_ids[64];
        int* compact = temp > 0 && k > 0 && k <= 64 ? top_ids : nullptr;
        int next_greedy = 0;
        bool cancelled = false;
        model.vis_rows = vis_buf.empty() ? nullptr : vis_buf.data();
        model.vis_n_rows = n_rows;
        for (int i = reused; i < n; ++i) {
            // Keep the final token on the scalar head path only for draft mode;
            // otherwise run lm_head directly on the last prefill row. Never cross a
            // requested recurrent-state snapshot, even for an odd prefix.
            const int end_pos = model.draft ? n - 1 : n;
            const int limit = i < boundary ? std::min(boundary, end_pos) : end_pos;
            const int tile = model.cache.n_used < model.cache.cap/2 ? std::min(batch, 16) : batch;
            const int rows = std::min(tile, limit - i) / 4 * 4;
            if (rows >= 4) {
                model.prefill(prompt.data()+i, rows);
                i += rows-1;
                if (i + 1 == n) {
                    model.head_input((float*)model.d_x.p, rows - 1);
                    model.launch_q8(model.lm_head, (const float*)model.d_x.p, (float*)model.d_logits.p);
                }
            } else if (i + 1 == n) {
                model.step_no_head(prompt[i]);
                model.run_head();
            } else if (i+2 < n && i+1 != boundary && paired_prefill) {
                model.step_no_head(prompt[i],prompt[i+1]);
                ++i;
            } else {
                model.step_no_head(prompt[i]);
            }
            if ((cancelled = cancel())) break;
            if (reuse && i + 1 == boundary && boundary < n) {
                copy_state(false);
                checkpoint.assign(prompt.begin(), prompt.begin() + boundary);
                checkpoint_images = req_images;
            }
        }
        if (!cancelled) {
            // Top-k selection overwrites the logits. Preserve the raw row first
            // so an identical prompt can change temperature, seed or top-k.
            if (reuse && checkpoint.empty()) {
                HIPCK(hipMemcpyAsync(saved_logits.p, model.d_logits.p, saved_logits.bytes,
                                     hipMemcpyDeviceToDevice, model.st));
                checkpoint_has_logits = true;
            }
            if (temp <= 0) next_greedy = model.read_greedy();
            else model.read_sampled(logits, compact);
        }
        model.vis_rows = nullptr;
        model.vis_n_rows = 0;
        if (!cancelled && reuse) {
            live = prompt;
            live_images = req_images;
            if (checkpoint.empty()) {
                copy_state(false);
                checkpoint = prompt;
                checkpoint_images = req_images;
            }
        }
        double pf_ms = elapsed(start);
        // Exclude scalar prompt tails, retries and the initial logits from decode.
        if (model.profile_decode) model.dec_prof = {};
        if (model.print_stats && (model.wait_ms > 0 || model.cpu_ms > 0 || model.pf_host_ms > 0)) {
            fprintf(stderr, "Nano batch host time: waits %.1f ms (lat %.1f, promo %.1f), host %.1f ms, miss experts %.1f ms, RTX %.1f ms\n",
                    model.wait_ms, model.wait_latent_ms, model.wait_promo_ms,
                    model.pf_host_ms, model.cpu_ms, model.cuda_ms);
            model.wait_ms = model.wait_latent_ms = model.wait_promo_ms = model.pf_host_ms = model.cpu_ms = model.cuda_ms = 0;
        }
        std::cout << "R " << reused << " " << n - reused << " " << pf_ms << std::endl;
        start = clk::now();
        std::mt19937_64 rng(seed);
        int draft_slot = 1, consecutive_rejections = 0, neural_pause = 0;
        int generated = 0, drafted = 0, accepted = 0, cooldown = 0;
        const int budget = std::min(limit,ctx-n);
        const bool speculate = (lookup || model.draft) && (temp <= 0 || compact);
        if (speculate && !reuse) live = prompt;
        bool stopped = false;
        auto draw = [&]() {
            if (temp <= 0) return next_greedy;
            int idx = sample_logits(logits,temp,p,k,rng,compact!=nullptr);
            return compact ? compact[idx] : idx;
        };
        int id = cancelled ? 0 : draw();
        while (!cancelled && generated < budget) {
            std::cout << "T " << id << std::endl;
            ++generated;
            stopped = std::find(stop.begin(),stop.end(),id) != stop.end();
            if (stopped || generated == budget || (cancelled = cancel())) break;
            if (reuse || speculate) live.push_back(id);
            int tokens[kMaxVerify] = {id};
            int count = 0;
            const int remaining = budget-generated;
            bool neural = false;
            if (neural_pause) --neural_pause;
            if (cooldown) --cooldown;
            else if (speculate && remaining >= 2) {
                int width = std::min(verify_rows,remaining);
                if (lookup || verify_rows > 2)
                    count = lookup_draft(live,tokens+1,width-1);
                if (!count && model.draft && !neural_pause) {
                    neural = true;
                    count = width >= 4 ? 3 : 1;
                    if (!model.propose(id,draft_slot,tokens+1,count)) count = 0;
                }
                for (int j = 1; j <= count; ++j)
                    if (std::find(stop.begin(),stop.end(),tokens[j]) != stop.end()) {
                        count = j-1;
                        break;
                    }
            }
            if (count) {
                int rows = count >= 15 ? 16 : count >= 7 ? 8 : count >= 3 ? 4 : 2;
                drafted += rows-1;
                float scores[kMaxVerify*64];
                int ids[kMaxVerify*64];
                if (rows == 2) model.verify_pair(id,tokens[1],temp<=0,scores,ids);
                else model.verify_block(tokens,rows,temp<=0,scores,ids);
                auto verified = [&](int row) {
                    if (temp <= 0) return ids[row];
                    logits.assign(scores+64*row,scores+64*(row+1));
                    return ids[64*row+sample_logits(logits,temp,p,k,rng,true)];
                };
                int keep = 1;
                id = verified(0);
                while (keep < rows && id == tokens[keep]) {
                    ++accepted;
                    ++generated;
                    live.push_back(id);
                    std::cout << "T " << id << std::endl;
                    id = verified(keep++);
                }
                if (rows > 2) model.commit_block(rows,keep);
                else if (keep == 2) {
                    std::swap(model.d_conv, model.proposal_conv);
                    std::swap(model.d_state, model.proposal_state);
                } else --model.pos;
                draft_slot = neural && rows == 2 && keep == 2 && draft_slot == 1 ? 3 : 1;
                if (!neural) {
                    if (keep < rows) cooldown = 8;
                } else if (keep == rows) {
                    consecutive_rejections = 0;
                } else if (++consecutive_rejections >= 2) {
                    // Lookup can still predict repeats while the neural
                    // drafter is paused on a low-acceptance passage.
                    neural_pause = consecutive_rejections == 2 ? 17 : 65;
                }
            } else {
                draft_slot = 1;
                if (temp <= 0) next_greedy = model.step_greedy_only(id,true);
                else model.step_sampled(id,logits,compact);
                id = draw();
            }
        }
        if (!reuse) { live.clear(); live_images.clear(); }
        if (cancelled) { live.clear(); live_images.clear(); checkpoint.clear(); checkpoint_images.clear(); }
        double dec_ms = elapsed(start);
        printf("D %s %d %.1f %d %d %d\n", stopped ? "stop" : cancelled ? "cancel" : "length",
               generated, dec_ms, generated-accepted, drafted, accepted);
        fflush(stdout);
        model.print_summary("serve", n - reused, pf_ms, generated, dec_ms);
    } catch (const std::exception& e) {
        model.vis_rows = nullptr;
        model.vis_n_rows = 0;
        pending_prefix = 0;
        pending_image.clear();
        live.clear();
        live_images.clear();
        checkpoint.clear();
        checkpoint_images.clear();
        model.cache.drain_promotions();
        (void)hipDeviceSynchronize();
        std::cout << "E " << e.what() << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "NemoChonk: %s\n", e.what());
    return 1;
}

}  // namespace scoria
