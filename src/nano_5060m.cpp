// Optional RTX 5060M (Blackwell) static MoE layer vault for NemoChonk Nano.
// Uses lossless SoA uint4 MXFP4 repack, NVRTC branchless __byte_perm LUT kernels,
// cudaDeviceScheduleSpin, and zero-copy mapped host I/O shared with HIP.
#include "nano_5060m.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace scoria {
namespace {

#define CUCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA ") + #x + ": " + cudaGetErrorString(e_)); } while (0)
#define DRCK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); \
    throw std::runtime_error(std::string("CU ") + #x + ": " + (m_ ? m_ : "?")); } } while (0)

static const char* kCudaMxfp4Src = R"CUDA(
__device__ __forceinline__ float e8m0_to_f32(unsigned char e) {
    unsigned int bits = (e == 0) ? 0x00400000u : ((unsigned int)e << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_e2m1_2x(unsigned int nib) {
    unsigned int mag = __byte_perm(0x03020100u, 0x0c080604u, nib & 7u);
    unsigned int fbits = __float_as_uint((float)mag) ^ ((nib & 8u) << 28);
    return __uint_as_float(fbits);
}

__device__ __forceinline__ float dot_word_mxfp4(unsigned int w, float4 xlo, float4 xhi) {
    float s = 0.0f;
    s = fmaf(decode_e2m1_2x((w      ) & 15u), xlo.x, s);
    s = fmaf(decode_e2m1_2x((w >>  4) & 15u), xhi.x, s);
    s = fmaf(decode_e2m1_2x((w >>  8) & 15u), xlo.y, s);
    s = fmaf(decode_e2m1_2x((w >> 12) & 15u), xhi.y, s);
    s = fmaf(decode_e2m1_2x((w >> 16) & 15u), xlo.z, s);
    s = fmaf(decode_e2m1_2x((w >> 20) & 15u), xhi.z, s);
    s = fmaf(decode_e2m1_2x((w >> 24) & 15u), xlo.w, s);
    s = fmaf(decode_e2m1_2x((w >> 28) & 15u), xhi.w, s);
    return s;
}

__device__ __forceinline__ float dot_mxfp4_block_u4(uint4 c, unsigned char eb, const float4* x4) {
    float bsum = dot_word_mxfp4(c.x, x4[0], x4[4])
               + dot_word_mxfp4(c.y, x4[1], x4[5])
               + dot_word_mxfp4(c.z, x4[2], x4[6])
               + dot_word_mxfp4(c.w, x4[3], x4[7]);
    return bsum * (0.5f * e8m0_to_f32(eb));
}

extern "C" __global__ void moe_up_act_v2(
    const uint4* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ x_in,
    const int* __restrict__ expert_ids,
    int k_exp,
    float* __restrict__ h_out, const int* order) {
    __shared__ __align__(16) float xs[768];
    const int slot = order ? order[blockIdx.y] : blockIdx.y;
    const int tok = slot / k_exp;
    const int e = expert_ids[slot];
    const float* x = x_in + (size_t)tok * 768;
    for (int i = threadIdx.x; i < 768; i += 256) xs[i] = x[i];
    __syncthreads();

    const int lane8 = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const size_t base_blk = ((size_t)e * 4096 + (size_t)row) * 24;
    const float4* xs4 = reinterpret_cast<const float4*>(xs);

    float sum = 0.0f;
    #pragma unroll
    for (int b = lane8; b < 24; b += 8) {
        sum += dot_mxfp4_block_u4(up_codes[base_blk + b], up_scales[base_blk + b], xs4 + b * 8);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 4, 32);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2, 32);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1, 32);
    if (lane8 == 0) {
        float t = 16.0f * tanhf(fmaxf(0.0f, sum) * 0.0625f);
        h_out[(size_t)slot * 4096 + row] = t * t;
    }
}

extern "C" __global__ void moe_down_combine_v2(
    const uint4* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ h_in,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    int k_exp,
    float* __restrict__ d_out, const int* order) {
    __shared__ __align__(16) float hs[4096];
    const int slot = order ? order[blockIdx.y] : blockIdx.y;
    const int tok = slot / k_exp;
    const int e = expert_ids[slot];
    const float w = expert_wts[slot];
    const float4* h_in4 = reinterpret_cast<const float4*>(h_in + (size_t)slot * 4096);
    float4* hs4 = reinterpret_cast<float4*>(hs);
    for (int i = threadIdx.x; i < 1024; i += 256) hs4[i] = h_in4[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;
    const size_t exp_blk = (size_t)e * 768 * 128;

    #pragma unroll
    for (int r_off = 0; r_off < 2; ++r_off) {
        const int row = row0 + r_off;
        const size_t base_blk = exp_blk + (size_t)row * 128;
        float sum = 0.0f;
        #pragma unroll
        for (int b = lane; b < 128; b += 32) {
            sum += dot_mxfp4_block_u4(down_codes[base_blk + b], down_scales[base_blk + b], hs4 + b * 8);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16, 32);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8, 32);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 32);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 32);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 32);
        if (lane == 0) {
            if (order) d_out[(size_t)slot * 768 + row] = sum * w;
            else atomicAdd(&d_out[(size_t)tok * 768 + row], sum * w);
        }
    }
}

// Exact E2M1 -> FP16x2 bits: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign from bit 3.
__device__ __forceinline__ unsigned int e2m1_pair_f16x2(unsigned int n0, unsigned int n1) {
    unsigned int h0 = ((__byte_perm(0x3e3c3800u, 0x46444240u, n0 & 7u) & 0xffu) << 8) | ((n0 & 8u) << 12);
    unsigned int h1 = ((__byte_perm(0x3e3c3800u, 0x46444240u, n1 & 7u) & 0xffu) << 8) | ((n1 & 8u) << 12);
    return h0 | (h1 << 16);
}

// Blackwell/Ada Tensor Core grouped-expert MXFP4 up+act: m16n8k16 FP16xFP16->FP32 with per-block FP32 E8M0 scaling.
// Reads each expert's weights once for up to 8 sorted routes; 8 warps/CTA = 128 output rows -> Grid (32, n_grp), Block 256.
// Note: e2m1_pair_f16x2 produces exact 1x E2M1 values, so scales use 1.0f * e8m0_to_f32 (unlike decode_e2m1_2x's 0.5f).
extern "C" __global__ void moe_up_tc_g8(
    const uint4* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ x_in,
    const int* __restrict__ expert_ids,
    int k_exp,
    float* __restrict__ h_out,
    const int* __restrict__ order,
    const int* __restrict__ grp_off) {
    __shared__ __align__(16) unsigned int xs[8][384];
    const int grp = blockIdx.y;
    const int g0 = grp_off[grp];
    const int cnt = grp_off[grp + 1] - g0;
    const int e = expert_ids[order[g0]];
    for (int r = 0; r < cnt; ++r) {
        const int tok = order[g0 + r] / k_exp;
        const float2* src = reinterpret_cast<const float2*>(x_in + (size_t)tok * 768);
        unsigned int* dst = xs[r];
        for (int i = threadIdx.x; i < 384; i += 256) {
            float2 v = src[i];
            unsigned int h2;
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(v.x), "f"(v.y));
            dst[i] = h2;
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16;
    const int r_lo = row0 + gid;
    const int r_hi = row0 + gid + 8;
    const size_t base_lo = ((size_t)e * 4096 + (size_t)r_lo) * 24;
    const size_t base_hi = ((size_t)e * 4096 + (size_t)r_hi) * 24;
    const unsigned int* x_row = (gid < cnt) ? xs[gid] : xs[0];

    const int sh_pair = (tid & 1) * 16;
    const int q0 = tid >> 1;
    const int q1 = 2 + q0;
    const unsigned int* u_lo = reinterpret_cast<const unsigned int*>(up_codes + base_lo);
    const unsigned int* u_hi = reinterpret_cast<const unsigned int*>(up_codes + base_hi);
    const unsigned char* s_lo = up_scales + base_lo;
    const unsigned char* s_hi = up_scales + base_hi;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int b = 0; b < 24; ++b) {
        const unsigned int w_lo0 = u_lo[b * 4 + q0] >> sh_pair;
        const unsigned int w_lo1 = u_lo[b * 4 + q1] >> sh_pair;
        const unsigned int w_hi0 = u_hi[b * 4 + q0] >> sh_pair;
        const unsigned int w_hi1 = u_hi[b * 4 + q1] >> sh_pair;
        const float sc_lo = e8m0_to_f32(s_lo[b]);
        const float sc_hi = e8m0_to_f32(s_hi[b]);

        unsigned int a0 = e2m1_pair_f16x2(w_lo0, w_lo0 >> 8);
        unsigned int a1 = e2m1_pair_f16x2(w_hi0, w_hi0 >> 8);
        unsigned int a2 = e2m1_pair_f16x2(w_lo1, w_lo1 >> 8);
        unsigned int a3 = e2m1_pair_f16x2(w_hi1, w_hi1 >> 8);
        unsigned int b0 = x_row[b * 16 + tid];
        unsigned int b1 = x_row[b * 16 + 4 + tid];
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

        a0 = e2m1_pair_f16x2(w_lo0 >> 4, w_lo0 >> 12);
        a1 = e2m1_pair_f16x2(w_hi0 >> 4, w_hi0 >> 12);
        a2 = e2m1_pair_f16x2(w_lo1 >> 4, w_lo1 >> 12);
        a3 = e2m1_pair_f16x2(w_hi1 >> 4, w_hi1 >> 12);
        b0 = x_row[b * 16 + 8 + tid];
        b1 = x_row[b * 16 + 12 + tid];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

        acc0 = fmaf(d0, sc_lo, acc0);
        acc1 = fmaf(d1, sc_lo, acc1);
        acc2 = fmaf(d2, sc_hi, acc2);
        acc3 = fmaf(d3, sc_hi, acc3);
    }
    const int c0 = 2 * tid, c1 = 2 * tid + 1;
    if (c0 < cnt) {
        const int sl = order[g0 + c0];
        float t0 = 16.f * tanhf(fmaxf(0.f, acc0) * 0.0625f);
        float t2 = 16.f * tanhf(fmaxf(0.f, acc2) * 0.0625f);
        h_out[(size_t)sl * 4096 + r_lo] = t0 * t0;
        h_out[(size_t)sl * 4096 + r_hi] = t2 * t2;
    }
    if (c1 < cnt) {
        const int sl = order[g0 + c1];
        float t1 = 16.f * tanhf(fmaxf(0.f, acc1) * 0.0625f);
        float t3 = 16.f * tanhf(fmaxf(0.f, acc3) * 0.0625f);
        h_out[(size_t)sl * 4096 + r_lo] = t1 * t1;
        h_out[(size_t)sl * 4096 + r_hi] = t3 * t3;
    }
}

// Blackwell/Ada Tensor Core grouped-expert MXFP4 down: 4 warps/CTA = 64 output rows -> Grid (12, n_grp), Block 128.
// Tiles K=4096 in 8 passes of 16 blocks (512 f16 -> 8 KiB smem).
extern "C" __global__ void moe_dn_tc_g8(
    const uint4* __restrict__ dn_codes,
    const unsigned char* __restrict__ dn_scales,
    const float* __restrict__ h_in,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    float* __restrict__ d_out,
    const int* __restrict__ order,
    const int* __restrict__ grp_off) {
    __shared__ __align__(16) unsigned int hs[8][256];
    const int grp = blockIdx.y;
    const int g0 = grp_off[grp];
    const int cnt = grp_off[grp + 1] - g0;
    const int e = expert_ids[order[g0]];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int row0 = blockIdx.x * 64 + warp * 16;
    const int r_lo = row0 + gid;
    const int r_hi = row0 + gid + 8;
    const size_t base_lo = ((size_t)e * 768 + (size_t)r_lo) * 128;
    const size_t base_hi = ((size_t)e * 768 + (size_t)r_hi) * 128;
    const unsigned int* u_lo = reinterpret_cast<const unsigned int*>(dn_codes + base_lo);
    const unsigned int* u_hi = reinterpret_cast<const unsigned int*>(dn_codes + base_hi);
    const unsigned char* s_lo = dn_scales + base_lo;
    const unsigned char* s_hi = dn_scales + base_hi;
    const unsigned int* h_row = (gid < cnt) ? hs[gid] : hs[0];
    const int sh_pair = (tid & 1) * 16;
    const int q0 = tid >> 1, q1 = 2 + q0;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    for (int kt = 0; kt < 128; kt += 16) {
        for (int r = 0; r < cnt; ++r) {
            const int sl = order[g0 + r];
            const float2* src = reinterpret_cast<const float2*>(h_in + (size_t)sl * 4096 + kt * 32);
            unsigned int* dst = hs[r];
            for (int i = threadIdx.x; i < 256; i += 128) {
                float2 v = src[i];
                unsigned int h2;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(v.x), "f"(v.y));
                dst[i] = h2;
            }
        }
        __syncthreads();
        #pragma unroll 4
        for (int bi = 0; bi < 16; ++bi) {
            const int b = kt + bi;
            const unsigned int w_lo0 = u_lo[b * 4 + q0] >> sh_pair;
            const unsigned int w_lo1 = u_lo[b * 4 + q1] >> sh_pair;
            const unsigned int w_hi0 = u_hi[b * 4 + q0] >> sh_pair;
            const unsigned int w_hi1 = u_hi[b * 4 + q1] >> sh_pair;
            const float sc_lo = e8m0_to_f32(s_lo[b]);
            const float sc_hi = e8m0_to_f32(s_hi[b]);

            unsigned int a0 = e2m1_pair_f16x2(w_lo0, w_lo0 >> 8);
            unsigned int a1 = e2m1_pair_f16x2(w_hi0, w_hi0 >> 8);
            unsigned int a2 = e2m1_pair_f16x2(w_lo1, w_lo1 >> 8);
            unsigned int a3 = e2m1_pair_f16x2(w_hi1, w_hi1 >> 8);
            unsigned int b0 = h_row[bi * 16 + tid];
            unsigned int b1 = h_row[bi * 16 + 4 + tid];
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            a0 = e2m1_pair_f16x2(w_lo0 >> 4, w_lo0 >> 12);
            a1 = e2m1_pair_f16x2(w_hi0 >> 4, w_hi0 >> 12);
            a2 = e2m1_pair_f16x2(w_lo1 >> 4, w_lo1 >> 12);
            a3 = e2m1_pair_f16x2(w_hi1 >> 4, w_hi1 >> 12);
            b0 = h_row[bi * 16 + 8 + tid];
            b1 = h_row[bi * 16 + 12 + tid];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            acc0 = fmaf(d0, sc_lo, acc0);
            acc1 = fmaf(d1, sc_lo, acc1);
            acc2 = fmaf(d2, sc_hi, acc2);
            acc3 = fmaf(d3, sc_hi, acc3);
        }
        __syncthreads();
    }
    const int c0 = 2 * tid, c1 = 2 * tid + 1;
    if (c0 < cnt) {
        const int sl = order[g0 + c0];
        const float w = expert_wts[sl];
        d_out[(size_t)sl * 768 + r_lo] = acc0 * w;
        d_out[(size_t)sl * 768 + r_hi] = acc2 * w;
    }
    if (c1 < cnt) {
        const int sl = order[g0 + c1];
        const float w = expert_wts[sl];
        d_out[(size_t)sl * 768 + r_lo] = acc1 * w;
        d_out[(size_t)sl * 768 + r_hi] = acc3 * w;
    }
}

// Restore the router order after grouping the batch by expert.
extern "C" __global__ void combine_routes(const float* parts, float* out, int k) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int token = blockIdx.y;
    float sum = 0;
    for (int j = 0; j < k; ++j) sum += parts[(token*k+j)*768+d];
    out[token*768+d] = sum;
}

extern "C" __global__ void copy_f32(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

extern "C" __global__ void f16_to_f32(const unsigned short* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned short h = in[i];
        float f;
        asm volatile("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
        out[i] = f;
    }
}

extern "C" __global__ void f32_to_f16(const float* __restrict__ in, unsigned short* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = in[i];
        unsigned short h;
        asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
        out[i] = h;
    }
}
)CUDA";

constexpr size_t kNumBlocksPerTensor = 4096ull * 768ull / 32ull * 512ull; // 50,331,648
constexpr size_t kCodesBytes = kNumBlocksPerTensor * 16ull;               // 768 MiB
constexpr size_t kScalesBytes = kNumBlocksPerTensor;                      //  48 MiB
constexpr int kMaxLayers = 4;
constexpr int kKexp = 10;
constexpr int kMaxBatchRows = 512;

void repack_soa(const uint8_t* src, uint8_t* dst_c, uint8_t* dst_s) {
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < kNumBlocksPerTensor; ++b) {
        const uint8_t* s = src + b * 17;
        dst_s[b] = s[0];
        std::memcpy(dst_c + b * 16, s + 1, 16);
    }
}

struct State {
    cudaStream_t st = nullptr;
    CUmodule mod = nullptr;
    CUfunction fn_up = nullptr;
    CUfunction fn_down = nullptr;
    CUfunction fn_up_g8 = nullptr;
    CUfunction fn_down_g8 = nullptr;
    CUfunction fn_combine = nullptr;
    CUfunction fn_copy_f32 = nullptr;
    CUfunction fn_f16_to_f32 = nullptr;
    CUfunction fn_f32_to_f16 = nullptr;

    uint8_t* d_up_c[kMaxLayers] = {};
    uint8_t* d_up_s[kMaxLayers] = {};
    uint8_t* d_dn_c[kMaxLayers] = {};
    uint8_t* d_dn_s[kMaxLayers] = {};
    int n_layers = 0;

    uint8_t* scratch_c = nullptr;
    uint8_t* scratch_s = nullptr;

    float* d_h = nullptr;
    float* d_out = nullptr;
    float* d_x = nullptr;
    int* d_ids = nullptr;
    int* d_order = nullptr;
    int* d_grp = nullptr;
    float* d_wts = nullptr;
    std::vector<int> h_grp;

    void* h_base = nullptr;
    void* h_dev_base = nullptr;
    bool mapped_ok = false;

    cudaGraph_t graphs[kMaxLayers][2] = {};
    cudaGraphExec_t execs[kMaxLayers][2] = {};
    bool graph_ready[kMaxLayers][2] = {};

    void enqueue(int slot, bool fp16_io) {
        int n = 768;
        int k_exp = kKexp;
        int* order = nullptr;
        CUCK(cudaMemsetAsync(d_out, 0, (size_t)n * sizeof(float), st));
        float* x_ptr = d_x;
        int* ids_ptr = d_ids;
        float* wts_ptr = d_wts;
        if (mapped_ok) {
            char* hb = (char*)h_dev_base;
            ids_ptr = (int*)(hb + kNanoOffIds);
            wts_ptr = (float*)(hb + kNanoOffWts);
            if (fp16_io) {
                uint16_t* hx16 = (uint16_t*)(hb + kNanoOffLatF16);
                void* args[] = {&hx16, &d_x, &n};
                DRCK(cuLaunchKernel(fn_f16_to_f32, 3, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
                x_ptr = d_x;
            } else {
                x_ptr = (float*)(hb + kNanoOffLatF32);
            }
        } else {
            char* host = (char*)h_base;
            CUCK(cudaMemcpyAsync(d_ids, host + kNanoOffIds, kKexp * sizeof(int), cudaMemcpyHostToDevice, st));
            CUCK(cudaMemcpyAsync(d_wts, host + kNanoOffWts, kKexp * sizeof(float), cudaMemcpyHostToDevice, st));
            CUCK(cudaMemcpyAsync(d_x, host + kNanoOffLatF32, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, st));
        }
        {
            void* args[] = {&d_up_c[slot], &d_up_s[slot], &x_ptr, &ids_ptr, &k_exp, &d_h, &order};
            DRCK(cuLaunchKernel(fn_up, 4096 / 32, k_exp, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
        }
        {
            void* args[] = {&d_dn_c[slot], &d_dn_s[slot], &d_h, &ids_ptr, &wts_ptr, &k_exp, &d_out, &order};
            DRCK(cuLaunchKernel(fn_down, 768 / 16, k_exp, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
        }
        if (mapped_ok) {
            char* hb = (char*)h_dev_base;
            if (fp16_io) {
                uint16_t* ho16 = (uint16_t*)(hb + kNanoOffOutF16);
                void* args[] = {&d_out, &ho16, &n};
                DRCK(cuLaunchKernel(fn_f32_to_f16, 3, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
            } else {
                float* ho = (float*)(hb + kNanoOffOutF32);
                void* args[] = {&d_out, &ho, &n};
                DRCK(cuLaunchKernel(fn_copy_f32, 3, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
            }
        } else {
            CUCK(cudaMemcpyAsync((char*)h_base + kNanoOffOutF32, d_out, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
    }
};

}  // namespace

Nano5060m::Nano5060m() {
    cudaError_t fe = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
    (void)fe; // tolerates cudaErrorSetOnActiveProcess
    auto* s = new State();
    CUCK(cudaSetDevice(0));
    CUCK(cudaFree(0));
    CUCK(cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking));

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, kCudaMxfp4Src, "nano_5060m.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
        throw std::runtime_error("nvrtcCreateProgram failed");
    const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
    if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
        size_t ls = 0; nvrtcGetProgramLogSize(prog, &ls);
        std::string log(ls, '\0'); nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error("NVRTC compile failed:\n" + log);
    }
    size_t psz = 0; nvrtcGetPTXSize(prog, &psz);
    std::string ptx(psz, '\0'); nvrtcGetPTX(prog, ptx.data());
    nvrtcDestroyProgram(&prog);

    char err[4096] = {};
    CUjit_option jopts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* jvals[] = {err, (void*)sizeof(err)};
    if (cuModuleLoadDataEx(&s->mod, ptx.c_str(), 2, jopts, jvals) != CUDA_SUCCESS)
        throw std::runtime_error(std::string("cuModuleLoadDataEx failed: ") + err);

    DRCK(cuModuleGetFunction(&s->fn_combine, s->mod, "combine_routes"));
    DRCK(cuModuleGetFunction(&s->fn_up, s->mod, "moe_up_act_v2"));
    DRCK(cuModuleGetFunction(&s->fn_down, s->mod, "moe_down_combine_v2"));
    DRCK(cuModuleGetFunction(&s->fn_up_g8, s->mod, "moe_up_tc_g8"));
    DRCK(cuModuleGetFunction(&s->fn_down_g8, s->mod, "moe_dn_tc_g8"));
    DRCK(cuModuleGetFunction(&s->fn_copy_f32, s->mod, "copy_f32"));
    DRCK(cuModuleGetFunction(&s->fn_f16_to_f32, s->mod, "f16_to_f32"));
    DRCK(cuModuleGetFunction(&s->fn_f32_to_f16, s->mod, "f32_to_f16"));

    CUCK(cudaMalloc(&s->d_h, (size_t)kMaxBatchRows * kKexp * 4096 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_out, (size_t)kMaxBatchRows * kKexp * 768 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_x, (size_t)kMaxBatchRows * 768 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_order, (size_t)kMaxBatchRows * kKexp * sizeof(int)));
    CUCK(cudaMalloc(&s->d_grp, ((size_t)kMaxBatchRows * kKexp + 1) * sizeof(int)));
    CUCK(cudaMalloc(&s->d_ids, (size_t)kMaxBatchRows * kKexp * sizeof(int)));
    CUCK(cudaMalloc(&s->d_wts, (size_t)kMaxBatchRows * kKexp * sizeof(float)));
    s->h_grp.reserve((size_t)kMaxBatchRows * kKexp + 1);
    state_ = s;
}

Nano5060m::~Nano5060m() {
    if (!state_) return;
    auto* s = (State*)state_;
    finish_upload();
    (void)cudaSetDevice(0);
    for (int l = 0; l < kMaxLayers; ++l) {
        for (int m = 0; m < 2; ++m) {
            if (s->graph_ready[l][m]) {
                (void)cudaGraphExecDestroy(s->execs[l][m]);
                (void)cudaGraphDestroy(s->graphs[l][m]);
            }
        }
        if (s->d_up_c[l]) (void)cudaFree(s->d_up_c[l]);
        if (s->d_up_s[l]) (void)cudaFree(s->d_up_s[l]);
        if (s->d_dn_c[l]) (void)cudaFree(s->d_dn_c[l]);
        if (s->d_dn_s[l]) (void)cudaFree(s->d_dn_s[l]);
    }
    if (s->h_base) (void)cudaHostUnregister(s->h_base);
    if (s->d_h) (void)cudaFree(s->d_h);
    if (s->d_out) (void)cudaFree(s->d_out);
    if (s->d_x) (void)cudaFree(s->d_x);
    if (s->d_order) (void)cudaFree(s->d_order);
    if (s->d_grp) (void)cudaFree(s->d_grp);
    if (s->d_ids) (void)cudaFree(s->d_ids);
    if (s->d_wts) (void)cudaFree(s->d_wts);
    if (s->st) (void)cudaStreamDestroy(s->st);
    if (s->mod) (void)cuModuleUnload(s->mod);
    delete s;
    state_ = nullptr;
}

int Nano5060m::max_fit_layers(int requested) const {
    if (requested <= 0) return 0;
    if (requested > kMaxLayers) requested = kMaxLayers;
    size_t f = 0, t = 0;
    CUCK(cudaSetDevice(0));
    CUCK(cudaMemGetInfo(&f, &t));
    size_t free_mib = f >> 20;
    for (int n = requested; n >= 1; --n) {
        if (free_mib >= (size_t)(n * 1650 + 512)) return n;
    }
    return 0;
}

int Nano5060m::upload_layer(const uint8_t* up_host, const uint8_t* down_host) {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    if (s->n_layers >= kMaxLayers) throw std::runtime_error("Nano5060m max layers exceeded");
    if (!s->scratch_c) {
        s->scratch_c = (uint8_t*)std::malloc(kCodesBytes);
        s->scratch_s = (uint8_t*)std::malloc(kScalesBytes);
        if (!s->scratch_c || !s->scratch_s) throw std::runtime_error("Nano5060m scratch alloc failed");
    }
    int idx = s->n_layers;
    CUCK(cudaMalloc(&s->d_up_c[idx], kCodesBytes));
    CUCK(cudaMalloc(&s->d_up_s[idx], kScalesBytes));
    CUCK(cudaMalloc(&s->d_dn_c[idx], kCodesBytes));
    CUCK(cudaMalloc(&s->d_dn_s[idx], kScalesBytes));
    repack_soa(up_host, s->scratch_c, s->scratch_s);
    CUCK(cudaMemcpy(s->d_up_c[idx], s->scratch_c, kCodesBytes, cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(s->d_up_s[idx], s->scratch_s, kScalesBytes, cudaMemcpyHostToDevice));
    repack_soa(down_host, s->scratch_c, s->scratch_s);
    CUCK(cudaMemcpy(s->d_dn_c[idx], s->scratch_c, kCodesBytes, cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(s->d_dn_s[idx], s->scratch_s, kScalesBytes, cudaMemcpyHostToDevice));
    return s->n_layers++;
}

void Nano5060m::finish_upload() {
    auto* s = (State*)state_;
    if (s->scratch_c) { std::free(s->scratch_c); s->scratch_c = nullptr; }
    if (s->scratch_s) { std::free(s->scratch_s); s->scratch_s = nullptr; }
}

bool Nano5060m::register_staging(void* host_ptr, size_t bytes) {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    if (cudaHostRegister(host_ptr, bytes, cudaHostRegisterMapped) != cudaSuccess) return false;
    s->h_base = host_ptr;
    void* devp = nullptr;
    if (cudaHostGetDevicePointer(&devp, host_ptr, 0) == cudaSuccess && devp) {
        s->h_dev_base = devp;
        s->mapped_ok = true;
    }
    return true;
}

void Nano5060m::capture_graphs() {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    for (int l = 0; l < s->n_layers; ++l) {
        for (int m = 0; m < 2; ++m) {
            if (s->graph_ready[l][m]) continue;
            s->enqueue(l, m == 1);
            CUCK(cudaStreamSynchronize(s->st));
            CUCK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal));
            s->enqueue(l, m == 1);
            CUCK(cudaStreamEndCapture(s->st, &s->graphs[l][m]));
            CUCK(cudaGraphInstantiate(&s->execs[l][m], s->graphs[l][m], nullptr, nullptr, 0));
            s->graph_ready[l][m] = true;
        }
    }
}

void Nano5060m::launch_layer(int slot, bool fp16_io) {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    CUCK(cudaGraphLaunch(s->execs[slot][fp16_io ? 1 : 0], s->st));
}

// Both CUDA kernels already index their inputs by token. Copy the full
// contiguous tile once instead of reading host-mapped activations per CTA,
// and pack consecutive same-expert sorted routes into groups of up to 8 so
// each expert's MXFP4 weights are read once per group.
void Nano5060m::launch_batch(int slot, int rows, const float* latent, const int* ids,
                             const float* weights, const int* order, float* output) {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    int k = kKexp;
    const int routes = rows * k;
    const size_t bytes = (size_t)rows * 768 * sizeof(float);
    s->h_grp.clear();
    int i = 0;
    while (i < routes) {
        s->h_grp.push_back(i);
        const int e = ids[order[i]];
        int j = i + 1;
        while (j < routes && j - i < 8 && ids[order[j]] == e) ++j;
        i = j;
    }
    s->h_grp.push_back(routes);
    const int n_grp = (int)s->h_grp.size() - 1;
    CUCK(cudaMemcpyAsync(s->d_x, latent, bytes, cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_ids, ids, (size_t)routes * sizeof(int), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_wts, weights, (size_t)routes * sizeof(float), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_order, order, (size_t)routes * sizeof(int), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_grp, s->h_grp.data(), s->h_grp.size() * sizeof(int), cudaMemcpyHostToDevice, s->st));
    void* up[] = {&s->d_up_c[slot], &s->d_up_s[slot], &s->d_x, &s->d_ids, &k, &s->d_h, &s->d_order, &s->d_grp};
    DRCK(cuLaunchKernel(s->fn_up_g8, 32, n_grp, 1, 256, 1, 1, 0, (CUstream)s->st, up, nullptr));
    void* down[] = {&s->d_dn_c[slot], &s->d_dn_s[slot], &s->d_h, &s->d_ids, &s->d_wts, &s->d_out, &s->d_order, &s->d_grp};
    DRCK(cuLaunchKernel(s->fn_down_g8, 12, n_grp, 1, 128, 1, 1, 0, (CUstream)s->st, down, nullptr));
    void* reduce[] = {&s->d_out, &s->d_x, &k};
    DRCK(cuLaunchKernel(s->fn_combine, 3, rows, 1, 256, 1, 1, 0, (CUstream)s->st, reduce, nullptr));
    CUCK(cudaMemcpyAsync(output, s->d_x, bytes, cudaMemcpyDeviceToHost, s->st));
}

void Nano5060m::sync() {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    CUCK(cudaStreamSynchronize(s->st));
}

int Nano5060m::n_layers() const { return ((const State*)state_)->n_layers; }
bool Nano5060m::mapped() const { return ((const State*)state_)->mapped_ok; }

}  // namespace scoria
