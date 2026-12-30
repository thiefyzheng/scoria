// Standalone RTX 5060M (Blackwell sm_120) Vision Encoder for Muse Glimmer 1.5.
// Compiled as a plain C++20 shared library (libscoria_glimmer_vision_5060m.so) with
// zero nvcc and zero llama.cpp / libmtmd.so dependencies:
//   - Pure-CPU GGUF mmproj parser, Lanczos-3 resize, pos-emb interp, sparse perms
//   - NVRTC for LayerNorm, 2D RoPE (d_head=96), sparse/global FlashAttention, erf GELU,
//     pixel-shuffle downsample, and FP8/BF16/NVFP4 quantizers + epilogues
//   - cuBLASLt FP8 E4M3 (default) or BF16 Tensor Cores for all linear layers
//   - PTX 8.7 NVFP4 (mxf4nvf4 m16n8k64) via driver JIT for optional ViT block accel
#include "glimmer_vision_preproc.h"

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace scoria::glimmer_vis;

thread_local std::string g_error;

#define CUCK(e) do { cudaError_t _r = (e); if (_r != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(_r)); } while (0)
#define DRCK(e) do { CUresult _r = (e); if (_r != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(_r, &s); throw std::runtime_error(std::string("CU: ") + (s ? s : "?")); } } while (0)
#define LTCK(e) do { cublasStatus_t _r = (e); if (_r != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLASLt error " + std::to_string((int)_r)); } while (0)

inline uint16_t host_f2bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint8_t host_f2e4m3(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 24) & 0x80u;
    int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 7;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -3) return static_cast<uint8_t>(sign);
        mant |= 0x800000u;
        int sh = 21 - exp;
        uint32_t m = (mant + (1u << (sh - 1))) >> sh;
        return static_cast<uint8_t>(sign | (m & 7u));
    }
    if (exp > 15) return static_cast<uint8_t>(sign | 0x7eu);
    uint32_t m = (mant + (1u << 19)) >> 20;
    if (m >= 8u) { m = 0; ++exp; }
    if (exp > 15 || (exp == 15 && m >= 7u)) return static_cast<uint8_t>(sign | 0x7eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | m);
}

inline uint8_t host_f2ue4m3(float x) { return x <= 0.f ? 0 : (host_f2e4m3(x) & 0x7fu); }
inline float host_ue4m3_to_f(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? ldexpf(static_cast<float>(m) * 0.125f, -6)
                  : ldexpf(1.f + static_cast<float>(m) * 0.125f, e - 7);
}
inline uint8_t host_f2e2m1(float x) {
    uint8_t s = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    uint8_t q = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3 :
                (a < 2.5f)  ? 4 : (a < 3.5f)  ? 5 : (a < 5.0f)  ? 6 : 7;
    return s | q;
}

template <typename T>
T* cdalloc(size_t n) {
    T* p = nullptr;
    CUCK(cudaMalloc(&p, n * sizeof(T)));
    CUCK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

template <typename T>
T* cdupload(const T* src, size_t n) {
    T* p = nullptr;
    CUCK(cudaMalloc(&p, n * sizeof(T)));
    CUCK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// ---- PTX 8.7 NVFP4 dense GEMM kernel (sm_120a, mxf4nvf4 m16n8k64) ----
// Reused from src/vision_5060m.cpp.
// Computes Y[m, n] = (A_e2m1[m, K] @ W_e2m1[n, K]^T) * (1/64) + bias[n] (+ optional res[m, n]).
static const char* kNvfp4DensePtx = R"PTX(
.version 8.7
.target sm_120a
.address_size 64

.visible .entry nvfp4_dense_gemm(
    .param .u64 pA,        // uint8_t [M, K/2]
    .param .u64 pSa,       // uint8_t [M, K/16]
    .param .u64 pW,        // uint8_t [N_pad, K/2]
    .param .u64 pSw,       // uint8_t [N_pad, K/16]
    .param .u64 pBias,     // float   [N_out]
    .param .u64 pRes,      // float   [M, N_out] (optional residual to add if mode==2)
    .param .u64 pY,        // float   [M, N_out]
    .param .u32 pM,
    .param .u32 pNout,
    .param .u32 pK,        // multiple of 64
    .param .u32 pMode      // 0 = +bias, 2 = +bias + res
)
{
    .reg .u64 %rd<24>;
    .reg .u32 %r<32>;
    .reg .b32 %b<10>;
    .reg .f32 %f<16>;
    .reg .pred %p<10>;

    ld.param.u32 %r0, [pM];
    ld.param.u32 %r1, [pNout];
    ld.param.u32 %r2, [pK];
    ld.param.u32 %r3, [pMode];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r7, %r5, 1;
    and.b32 %r8, %r5, 1;
    shl.b32 %r7, %r7, 4;
    shl.b32 %r8, %r8, 4;

    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 5;
    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 5;
    add.u32 %r10, %r10, %r8;

    shr.u32 %r11, %r6, 2;
    and.b32 %r12, %r6, 3;

    add.u32 %r13, %r9, %r7;
    add.u32 %r13, %r13, %r11;
    add.u32 %r14, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    setp.lt.u32 %p1, %r14, %r0;

    shr.u32 %r15, %r2, 1;
    shr.u32 %r16, %r2, 4;
    shr.u32 %r17, %r2, 6;

    ld.param.u64 %rd0, [pA];
    ld.param.u64 %rd1, [pSa];
    shl.b32 %r18, %r12, 2;
    cvt.u64.u32 %rd2, %r18;

    mul.wide.u32 %rd3, %r13, %r15;
    add.u64 %rd3, %rd0, %rd3;
    add.u64 %rd3, %rd3, %rd2;

    mul.wide.u32 %rd4, %r14, %r15;
    add.u64 %rd4, %rd0, %rd4;
    add.u64 %rd4, %rd4, %rd2;

    and.b32 %r19, %r12, 1;
    setp.eq.u32 %p2, %r19, 0;
    selp.u32 %r20, %r13, %r14, %p2;
    @%p2 mov.pred %p3, %p0;
    @!%p2 mov.pred %p3, %p1;
    mul.wide.u32 %rd5, %r20, %r16;
    add.u64 %rd5, %rd1, %rd5;

    add.u32 %r21, %r10, %r11;
    mul.wide.u32 %rd6, %r21, %r15;
    add.u64 %rd6, %rd6, %rd2;
    ld.param.u64 %rd7, [pW];
    add.u64 %rd6, %rd7, %rd6;

    mul.wide.u32 %rd8, %r21, %r16;
    ld.param.u64 %rd9, [pSw];
    add.u64 %rd8, %rd9, %rd8;

    shl.b32 %r22, %r15, 3;
    cvt.u64.u32 %rd10, %r22;
    shl.b32 %r23, %r16, 3;
    cvt.u64.u32 %rd11, %r23;
    add.u64 %rd12, %rd6, %rd10;
    add.u64 %rd13, %rd8, %rd11;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r24, 0;
KLOOP:
    mov.b32 %b0, 0; mov.b32 %b1, 0; mov.b32 %b2, 0; mov.b32 %b3, 0; mov.b32 %b6, 0;
    @%p0 ld.global.b32 %b0, [%rd3];
    @%p0 ld.global.b32 %b2, [%rd3 + 16];
    @%p1 ld.global.b32 %b1, [%rd4];
    @%p1 ld.global.b32 %b3, [%rd4 + 16];
    @%p3 ld.global.b32 %b6, [%rd5];

    ld.global.b32 %b4, [%rd6];
    ld.global.b32 %b5, [%rd6 + 16];
    ld.global.b32 %b7, [%rd8];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f0, %f1, %f2, %f3}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f0, %f1, %f2, %f3}, %b6, {0, 0}, %b7, {0, 0};

    ld.global.b32 %b4, [%rd12];
    ld.global.b32 %b5, [%rd12 + 16];
    ld.global.b32 %b7, [%rd13];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f4, %f5, %f6, %f7}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f4, %f5, %f6, %f7}, %b6, {0, 0}, %b7, {0, 0};

    add.u64 %rd3, %rd3, 32;
    add.u64 %rd4, %rd4, 32;
    add.u64 %rd5, %rd5, 4;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd8, %rd8, 4;
    add.u64 %rd12, %rd12, 32;
    add.u64 %rd13, %rd13, 4;

    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p4, %r24, %r17;
    @%p4 bra KLOOP;

    // Undo 64x weight * 1x act UE4M3 pre-scale -> * (1/64 = 0f3C800000)
    mul.f32 %f0, %f0, 0f3C800000; mul.f32 %f1, %f1, 0f3C800000;
    mul.f32 %f2, %f2, 0f3C800000; mul.f32 %f3, %f3, 0f3C800000;
    mul.f32 %f4, %f4, 0f3C800000; mul.f32 %f5, %f5, 0f3C800000;
    mul.f32 %f6, %f6, 0f3C800000; mul.f32 %f7, %f7, 0f3C800000;

    shl.b32 %r25, %r12, 1;
    add.u32 %r25, %r10, %r25;
    add.u32 %r26, %r25, 8;
    setp.lt.u32 %p5, %r25, %r1;
    setp.lt.u32 %p6, %r26, %r1;

    ld.param.u64 %rd14, [pBias];
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd14, %rd15;
    @%p5 ld.global.f32 %f8, [%rd15];
    @%p5 ld.global.f32 %f9, [%rd15 + 4];
    @%p6 ld.global.f32 %f10, [%rd15 + 32];
    @%p6 ld.global.f32 %f11, [%rd15 + 36];

    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9;
    add.f32 %f2, %f2, %f8; add.f32 %f3, %f3, %f9;
    add.f32 %f4, %f4, %f10; add.f32 %f5, %f5, %f11;
    add.f32 %f6, %f6, %f10; add.f32 %f7, %f7, %f11;

    ld.param.u64 %rd16, [pY];
    ld.param.u64 %rd17, [pRes];
    setp.eq.u32 %p7, %r3, 2;
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;

    @!%p0 bra R1;
    mul.wide.u32 %rd19, %r13, %r1; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd16, %rd19; add.u64 %rd20, %rd20, %rd18;
    @!%p7 bra R0_ST;
    add.u64 %rd21, %rd17, %rd19; add.u64 %rd21, %rd21, %rd18;
    @%p5 ld.global.f32 %f12, [%rd21];      @%p5 add.f32 %f0, %f0, %f12;
    @%p5 ld.global.f32 %f12, [%rd21 + 4];  @%p5 add.f32 %f1, %f1, %f12;
    @%p6 ld.global.f32 %f12, [%rd21 + 32]; @%p6 add.f32 %f4, %f4, %f12;
    @%p6 ld.global.f32 %f12, [%rd21 + 36]; @%p6 add.f32 %f5, %f5, %f12;
R0_ST:
    @%p5 st.global.f32 [%rd20], %f0;
    @%p5 st.global.f32 [%rd20 + 4], %f1;
    @%p6 st.global.f32 [%rd20 + 32], %f4;
    @%p6 st.global.f32 [%rd20 + 36], %f5;

R1:
    @!%p1 bra DONE;
    mul.wide.u32 %rd19, %r14, %r1; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd16, %rd19; add.u64 %rd20, %rd20, %rd18;
    @!%p7 bra R1_ST;
    add.u64 %rd21, %rd17, %rd19; add.u64 %rd21, %rd21, %rd18;
    @%p5 ld.global.f32 %f12, [%rd21];      @%p5 add.f32 %f2, %f2, %f12;
    @%p5 ld.global.f32 %f12, [%rd21 + 4];  @%p5 add.f32 %f3, %f3, %f12;
    @%p6 ld.global.f32 %f12, [%rd21 + 32]; @%p6 add.f32 %f6, %f6, %f12;
    @%p6 ld.global.f32 %f12, [%rd21 + 36]; @%p6 add.f32 %f7, %f7, %f12;
R1_ST:
    @%p5 st.global.f32 [%rd20], %f2;
    @%p5 st.global.f32 [%rd20 + 4], %f3;
    @%p6 st.global.f32 [%rd20 + 32], %f6;
    @%p6 st.global.f32 [%rd20 + 36], %f7;

DONE:
    ret;
}
)PTX";

// ---- NVRTC CUDA C++ kernels for Muse Glimmer 1.5 Vision Transformer ----
static const char* kGlimmerNvrtcSrc = R"CUDA(
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

__device__ __forceinline__ uint8_t f2e4m3(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 24) & 0x80u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 7;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -3) return (uint8_t)sign;
        mant |= 0x800000u;
        int sh = 21 - exp;
        uint32_t m = (mant + (1u << (sh - 1))) >> sh;
        return (uint8_t)(sign | (m & 7u));
    }
    if (exp > 15) return (uint8_t)(sign | 0x7eu);
    uint32_t m = (mant + (1u << 19)) >> 20;
    if (m >= 8u) { m = 0; ++exp; }
    if (exp > 15 || (exp == 15 && m >= 7u)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | m);
}
__device__ __forceinline__ uint8_t f2ue4m3(float x) { return x <= 0.f ? 0 : (f2e4m3(x) & 0x7fu); }
__device__ __forceinline__ float ue4m3_to_f(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? ldexpf((float)m * 0.125f, -6) : ldexpf(1.f + (float)m * 0.125f, e - 7);
}
__device__ __forceinline__ uint8_t f2e2m1(float x) {
    uint8_t s = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    uint8_t q = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3 :
                (a < 2.5f)  ? 4 : (a < 3.5f)  ? 5 : (a < 5.0f)  ? 6 : 7;
    return s | q;
}

extern "C" {

__global__ void f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        uint32_t u = __float_as_uint(src[i]);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[i] = (uint16_t)(u >> 16);
    }
}

__global__ void bf16_epilogue(const float* __restrict__ Yraw, const float* __restrict__ bias,
                              const float* __restrict__ res, float* __restrict__ Y,
                              int N, int has_bias, int add_res) {
    int m = blockIdx.y, n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float v = Yraw[(size_t)m * N + n];
    if (has_bias) v += bias[n];
    if (add_res)  v += res[(size_t)m * N + n];
    Y[(size_t)m * N + n] = v;
}

__global__ void quant_fp8_row(const float* __restrict__ X, uint8_t* __restrict__ X8,
                              float* __restrict__ sx, int K) {
    __shared__ float red[8];
    int m = blockIdx.x, t = threadIdx.x;
    const float* xm = X + (size_t)m * K;
    float am = 0.f;
    for (int i = t; i < K; i += 256) am = fmaxf(am, fabsf(xm[i]));
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    if ((t & 31) == 0) red[t >> 5] = am;
    __syncthreads();
    if (t == 0) {
        float mx = 0.f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
        red[0] = mx > 0.f ? mx / 448.f : 1.f;
        sx[m] = mx > 0.f ? mx : 1.f;
    }
    __syncthreads();
    float inv = 1.f / red[0];
    uint8_t* dm = X8 + (size_t)m * K;
    for (int i = t; i < K; i += 256) dm[i] = f2e4m3(xm[i] * inv);
}

__global__ void fp8_epilogue(const float* __restrict__ Yraw, const float* __restrict__ sx,
                             const float* __restrict__ sw, const float* __restrict__ bias,
                             const float* __restrict__ res, float* __restrict__ Y,
                             int N, int has_bias, int add_res) {
    int m = blockIdx.y, n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float v = Yraw[(size_t)m * N + n] * (sx[m] * sw[n]);
    if (has_bias) v += bias[n];
    if (add_res)  v += res[(size_t)m * N + n];
    Y[(size_t)m * N + n] = v;
}

__global__ void quant_nvfp4_pad(const float* __restrict__ X, int K_in, uint8_t* __restrict__ X4,
                                uint8_t* __restrict__ Sx, int K_pad) {
    int g = blockIdx.x * 16 + (threadIdx.x >> 4);
    int lane16 = threadIdx.x & 15;
    if (g >= (K_pad >> 4)) return;
    int m = blockIdx.y;
    int col = (g << 4) + lane16;
    float v = (col < K_in) ? X[(size_t)m * K_in + col] : 0.f;
    float am = fabsf(v);
    for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    uint8_t su = f2ue4m3(am / 6.f);
    if (su == 0 && am > 0.f) su = 1;
    float sc = ue4m3_to_f(su);
    float inv = sc > 0.f ? (1.f / sc) : 0.f;
    uint8_t q = f2e2m1(v * inv);
    uint8_t q_hi = (uint8_t)__shfl_down_sync(0xffffffff, (unsigned)q, 1);
    if ((lane16 & 1) == 0) X4[(size_t)m * (K_pad >> 1) + (g << 3) + (lane16 >> 1)] = (uint8_t)(q | (q_hi << 4));
    if (lane16 == 0) Sx[(size_t)m * (K_pad >> 4) + g] = su;
}

// Fused (patch_out + pos_emb) gather into sparse window order.
// Grid: ((D + 255) / 256, N), Block: 256
__global__ void add_and_gather_sp(const float* __restrict__ patch_out, const float* __restrict__ pos_emb,
                                  const int32_t* __restrict__ sp_perm, float* __restrict__ x_sp,
                                  int N, int D) {
    int i = blockIdx.y;
    int d = blockIdx.x * 256 + threadIdx.x;
    if (i >= N || d >= D) return;
    int orig = sp_perm[i];
    size_t src = (size_t)orig * D + d;
    x_sp[(size_t)i * D + d] = patch_out[src] + pos_emb[src];
}

// LayerNorm(D=1536, eps=1e-5): Grid N, Block 256
__global__ void layernorm_1536(const float* __restrict__ x, const float* __restrict__ w,
                               const float* __restrict__ b, float* __restrict__ y, float eps) {
    __shared__ float sm[8], sv[8];
    int m = blockIdx.x, t = threadIdx.x;
    const float* xm = x + (size_t)m * 1536;
    float* ym = y + (size_t)m * 1536;
    float sum = 0.f, sq = 0.f;
    for (int i = t; i < 1536; i += 256) {
        float v = xm[i];
        sum += v;
        sq += v * v;
    }
    for (int o = 16; o; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, o);
        sq  += __shfl_xor_sync(0xffffffff, sq, o);
    }
    if ((t & 31) == 0) { sm[t >> 5] = sum; sv[t >> 5] = sq; }
    __syncthreads();
    float mean = 0.f, m2 = 0.f;
    for (int k = 0; k < 8; ++k) { mean += sm[k]; m2 += sv[k]; }
    mean *= (1.f / 1536.f);
    float rstd = rsqrtf(fmaxf(m2 * (1.f / 1536.f) - mean * mean, 0.f) + eps);
    for (int i = t; i < 1536; i += 256) {
        ym[i] = (xm[i] - mean) * rstd * w[i] + b[i];
    }
}

// Exact erf GELU in-place: 0.5 * x * (1 + erf(x / sqrt(2)))
__global__ void gelu_erf_inplace(float* __restrict__ x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
}

// 2D RoPE matching llama.cpp build_rope_2d(..., interleave_freq=false, GGML_ROPE_TYPE_NORMAL):
// d_head=96, interleaved pairs (2i, 2i+1). Dims [0..47] use pos_w, dims [48..95] use pos_h.
// Splits fused qkv[N, 3, 16, 96] -> Q, K, V [N, 16, 96].
// Grid: (16, N), Block: 48 (one thread per rotated pair).
__global__ void glimmer_rope_split(const float* __restrict__ qkv,
                                   const int32_t* __restrict__ pos_w,
                                   const int32_t* __restrict__ pos_h,
                                   float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V,
                                   float theta) {
    int h = blockIdx.x, m = blockIdx.y, p = threadIdx.x;
    int half = p < 24 ? 0 : 1;
    int idx = half ? (p - 24) : p;
    float pos = (float)(half ? pos_h[m] : pos_w[m]);
    float freq = powf(theta, -2.0f * (float)idx * (1.0f / 48.0f));
    float s, c;
    __sincosf(pos * freq, &s, &c);

    int d0 = p * 2;
    const float* base = qkv + (size_t)m * 4608 + h * 96 + d0;
    float q0 = base[0],        q1 = base[1];
    float k0 = base[1536],     k1 = base[1537];
    float v0 = base[3072],     v1 = base[3073];

    size_t out_idx = ((size_t)m * 16 + h) * 96 + d0;
    Q[out_idx]     = q0 * c - q1 * s;
    Q[out_idx + 1] = q0 * s + q1 * c;
    K[out_idx]     = k0 * c - k1 * s;
    K[out_idx + 1] = k0 * s + k1 * c;
    V[out_idx]     = v0;
    V[out_idx + 1] = v1;
}

// Tiled Bidirectional FlashAttention for Glimmer ViT: 16 heads x 96 dim (6 dims/thread, exact).
// Grid: (16, (len + 15) / 16), Block: 256 (16 queries x 16 threads/query, 32-key shared tiles).
__global__ void glimmer_attn(const float* __restrict__ Q, const float* __restrict__ K,
                             const float* __restrict__ V, float* __restrict__ O, int off, int len) {
    __shared__ float sK[32][96], sV[32][96];
    int h = blockIdx.x;
    int q_rel = blockIdx.y * 16 + (threadIdx.x >> 4);
    int lane16 = threadIdx.x & 15;
    int t = threadIdx.x;
    bool q_valid = (q_rel < len);
    int q_pos = off + (q_valid ? q_rel : 0);
    const float scale = 0.1020620726f; // 1 / sqrt(96)

    float qv[6], av[6];
    const float* qp = Q + ((size_t)q_pos * 16 + h) * 96;
#pragma unroll
    for (int r = 0; r < 6; ++r) {
        qv[r] = q_valid ? qp[lane16 + r * 16] * scale : 0.f;
        av[r] = 0.f;
    }
    float mx = -1e30f, l = 0.f;

    for (int k0 = 0; k0 < len; k0 += 32) {
        int tlen = (k0 + 32 <= len) ? 32 : (len - k0);
        int tot = tlen * 96;
        for (int idx = t; idx < tot; idx += 256) {
            int j = idx / 96;
            int d = idx - j * 96;
            size_t kv_off = ((size_t)(off + k0 + j) * 16 + h) * 96 + d;
            sK[j][d] = K[kv_off];
            sV[j][d] = V[kv_off];
        }
        __syncthreads();
        if (q_valid) {
            for (int j = 0; j < tlen; ++j) {
                float dot = qv[0] * sK[j][lane16]      + qv[1] * sK[j][lane16 + 16] +
                            qv[2] * sK[j][lane16 + 32] + qv[3] * sK[j][lane16 + 48] +
                            qv[4] * sK[j][lane16 + 64] + qv[5] * sK[j][lane16 + 80];
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float mn = fmaxf(mx, dot);
                float sc = __expf(mx - mn);
                float p  = __expf(dot - mn);
                l = l * sc + p;
                av[0] = av[0] * sc + p * sV[j][lane16];
                av[1] = av[1] * sc + p * sV[j][lane16 + 16];
                av[2] = av[2] * sc + p * sV[j][lane16 + 32];
                av[3] = av[3] * sc + p * sV[j][lane16 + 48];
                av[4] = av[4] * sc + p * sV[j][lane16 + 64];
                av[5] = av[5] * sc + p * sV[j][lane16 + 80];
                mx = mn;
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        float inv_l = 1.f / l;
        float* op = O + ((size_t)q_pos * 16 + h) * 96;
        op[lane16]      = av[0] * inv_l;
        op[lane16 + 16] = av[1] * inv_l;
        op[lane16 + 32] = av[2] * inv_l;
        op[lane16 + 48] = av[3] * inv_l;
        op[lane16 + 64] = av[4] * inv_l;
        op[lane16 + 80] = av[5] * inv_l;
    }
}

// Fused inv_perm + ds_perm + channel-outer 2x2 pixel-shuffle downsample:
// out[o * (D * 4) + c * 4 + s] = in_sp[ds_in_sp[o * 4 + s] * D + c]
// Grid: ((D + 255) / 256, n_out), Block: 256
__global__ void glimmer_pixel_shuffle(const float* __restrict__ in_sp,
                                      const int32_t* __restrict__ ds_in_sp,
                                      float* __restrict__ out, int n_out, int D) {
    int o = blockIdx.y;
    int c = blockIdx.x * 256 + threadIdx.x;
    if (o >= n_out || c >= D) return;
    int i0 = ds_in_sp[o * 4 + 0];
    int i1 = ds_in_sp[o * 4 + 1];
    int i2 = ds_in_sp[o * 4 + 2];
    int i3 = ds_in_sp[o * 4 + 3];
    float4 v;
    v.x = in_sp[(size_t)i0 * D + c];
    v.y = in_sp[(size_t)i1 * D + c];
    v.z = in_sp[(size_t)i2 * D + c];
    v.w = in_sp[(size_t)i3 * D + c];
    float4* dst = reinterpret_cast<float4*>(out + (size_t)o * (D * 4) + c * 4);
    *dst = v;
}

} // extern "C"
)CUDA";

struct BF16Linear {
    uint16_t* w = nullptr;
    float* bias = nullptr;
    int N = 0, K = 0;
};

struct FP8Linear {
    uint8_t* w = nullptr;
    float* sw = nullptr;
    float* bias = nullptr;
    int N = 0, K = 0;
};

struct NVFP4Linear {
    uint8_t* w = nullptr;
    uint8_t* sw = nullptr;
    float* bias = nullptr;
    int N_out = 0, N_pad = 0, K_in = 0, K_pad = 0;
};

struct LayerNormW {
    float* w = nullptr;
    float* b = nullptr;
};

struct GlimmerBlock {
    LayerNormW ln1, ln2;
    BF16Linear qkv_16, out_16, up_16, down_16;
    FP8Linear qkv_f8, out_f8, up_f8, down_f8;
    NVFP4Linear qkv_f4, out_f4, up_f4, down_f4;
};

struct AlgoKey {
    int is_fp8, N, K, M;
    bool operator==(const AlgoKey& o) const {
        return is_fp8 == o.is_fp8 && N == o.N && K == o.K && M == o.M;
    }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const {
        size_t h = std::hash<int>{}(k.is_fp8);
        h ^= std::hash<int>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.M) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

int parse_vision_mode() {
    const char* env = std::getenv("SCORIA_GLIMMER_VISION_MODE");
    if (!env || !*env) return 1; // default fp8
    std::string s(env);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "bf16" || s == "0") return 0;
    if (s == "fp8"  || s == "1") return 1;
    if (s == "nvfp4" || s == "fp4" || s == "2") return 2;
    throw std::runtime_error("invalid SCORIA_GLIMMER_VISION_MODE (expected fp8|bf16|nvfp4): " + s);
}

int pick_5060m_device() {
    int ndev = 0;
    CUCK(cudaGetDeviceCount(&ndev));
    if (ndev <= 0) throw std::runtime_error("no CUDA devices available");
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp prop{};
        CUCK(cudaGetDeviceProperties(&prop, i));
        if (std::string(prop.name).find("5060") != std::string::npos) return i;
    }
    if (ndev == 1) return 0;
    throw std::runtime_error("RTX 5060M not found among CUDA devices");
}

} // namespace

struct Encoder {
    static constexpr int DEPTH = 50;
    static constexpr int D_MODEL = 1536;
    static constexpr int N_HEAD = 16;
    static constexpr int D_HEAD = 96;
    static constexpr int PATCH_SIZE = 14;
    static constexpr int K_PATCH_IN = 3 * 14 * 14; // 588
    static constexpr int K_PATCH_PAD = 608;        // aligned to 32

    int mode = 1; // 0 = bf16, 1 = fp8, 2 = nvfp4 (blocks only; fp8 for patch & mm)
    int width = 6656;
    int d_ff = 8960;
    int mm_hidden = 4096;
    int merge_ds = 2;
    int sparse_factor = 4;
    int pos_per_side = 32;
    int max_tokens = 1024;
    float ln_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};

    std::vector<float> pos_embd_host; // [pos_per_side * pos_per_side * D_MODEL]
    std::vector<float> rows;          // output embedding buffer owned by Encoder

    CUcontext cu_ctx = nullptr;
    cudaStream_t st = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 16 * 1024 * 1024;
    std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache;

    CUmodule mod_nvrtc = nullptr, mod_ptx = nullptr;
    CUfunction fn_f32_to_bf16 = nullptr, fn_bf16_ep = nullptr;
    CUfunction fn_quant_fp8 = nullptr, fn_fp8_ep = nullptr, fn_quant_nvfp4 = nullptr;
    CUfunction fn_add_gather = nullptr, fn_ln = nullptr, fn_gelu_erf = nullptr;
    CUfunction fn_rope_split = nullptr, fn_attn = nullptr, fn_pixel_shuffle = nullptr;
    CUfunction fn_nvfp4_gemm = nullptr;

    LayerNormW pre_ln, post_ln;
    BF16Linear patch_16, mm0_16, mm1_16, mm2_16;
    FP8Linear patch_f8, mm0_f8, mm1_f8, mm2_f8;
    GlimmerBlock blk[DEPTH];

    // Dynamic scratch buffers
    int cap_N = 0;
    float *d_pix = nullptr, *d_pos = nullptr, *d_patch_out = nullptr;
    float *d_x = nullptr, *d_xn = nullptr, *d_qkv = nullptr;
    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_att = nullptr;
    float *d_mlp = nullptr, *d_shuf = nullptr, *d_m0 = nullptr, *d_m1 = nullptr, *d_out = nullptr;
    float *d_lt_out = nullptr, *d_sx = nullptr;
    uint16_t* d_x16 = nullptr;
    uint8_t *d_x8 = nullptr, *d_x4 = nullptr, *d_sx4 = nullptr;
    int32_t *d_sp_perm = nullptr, *d_pos_w = nullptr, *d_pos_h = nullptr, *d_ds_in_sp = nullptr;

    ~Encoder() {
        if (cu_ctx) cuCtxSetCurrent(cu_ctx);
        trim_scratch();
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto flin = [&](BF16Linear& f16, FP8Linear& f8, NVFP4Linear* f4 = nullptr) {
            fp(f16.w); fp(f8.w); fp(f8.sw);
            if (f4) { fp(f4->w); fp(f4->sw); }
            if (f16.bias) {
                cudaFree(f16.bias);
                f16.bias = f8.bias = nullptr;
                if (f4) f4->bias = nullptr;
            }
        };
        fp(pre_ln.w); fp(pre_ln.b);
        fp(post_ln.w); fp(post_ln.b);
        flin(patch_16, patch_f8);
        flin(mm0_16, mm0_f8);
        flin(mm1_16, mm1_f8);
        flin(mm2_16, mm2_f8);
        for (int l = 0; l < DEPTH; ++l) {
            auto& b = blk[l];
            fp(b.ln1.w); fp(b.ln1.b);
            fp(b.ln2.w); fp(b.ln2.b);
            flin(b.qkv_16, b.qkv_f8, &b.qkv_f4);
            flin(b.out_16, b.out_f8, &b.out_f4);
            flin(b.up_16, b.up_f8, &b.up_f4);
            flin(b.down_16, b.down_f8, &b.down_f4);
        }
        fp(lt_ws);
        if (lt) cublasLtDestroy(lt);
        if (st) cudaStreamDestroy(st);
        if (mod_nvrtc) cuModuleUnload(mod_nvrtc);
        if (mod_ptx) cuModuleUnload(mod_ptx);
    }

    void trim_scratch() {
        if (!cap_N) return;
        if (cu_ctx) cuCtxSetCurrent(cu_ctx);
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_pix); fp(d_pos); fp(d_patch_out);
        fp(d_x); fp(d_xn); fp(d_qkv);
        fp(d_Q); fp(d_K); fp(d_V); fp(d_att);
        fp(d_mlp); fp(d_shuf); fp(d_m0); fp(d_m1); fp(d_out);
        fp(d_lt_out); fp(d_sx);
        fp(d_x16); fp(d_x8); fp(d_x4); fp(d_sx4);
        fp(d_sp_perm); fp(d_pos_w); fp(d_pos_h); fp(d_ds_in_sp);
        cap_N = 0;
    }

    void ensure_scratch(int N) {
        if (N <= cap_N) return;
        trim_scratch();
        const int np = (N + 15) & ~15;
        const int n_out_p = ((np / 4) + 15) & ~15;
        const int max_k = std::max({d_ff, D_MODEL * 4, width, mm_hidden});
        const int max_k4 = (max_k + 63) & ~63;

        d_pix       = cdalloc<float>(static_cast<size_t>(np) * K_PATCH_PAD);
        d_pos       = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_patch_out = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_x         = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_xn        = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_qkv       = cdalloc<float>(static_cast<size_t>(np) * D_MODEL * 3);
        d_Q         = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_K         = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_V         = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_att       = cdalloc<float>(static_cast<size_t>(np) * D_MODEL);
        d_mlp       = cdalloc<float>(static_cast<size_t>(np) * d_ff);
        d_shuf      = cdalloc<float>(static_cast<size_t>(n_out_p) * D_MODEL * 4);
        d_m0        = cdalloc<float>(static_cast<size_t>(n_out_p) * mm_hidden);
        d_m1        = cdalloc<float>(static_cast<size_t>(n_out_p) * mm_hidden);
        d_out       = cdalloc<float>(static_cast<size_t>(n_out_p) * width);
        d_lt_out    = cdalloc<float>(static_cast<size_t>(np) * max_k);
        d_sx        = cdalloc<float>(np);
        d_x16       = cdalloc<uint16_t>(static_cast<size_t>(np) * max_k);
        d_x8        = cdalloc<uint8_t>(static_cast<size_t>(np) * max_k);
        d_x4        = cdalloc<uint8_t>(static_cast<size_t>(np) * (max_k4 / 2));
        d_sx4       = cdalloc<uint8_t>(static_cast<size_t>(np) * (max_k4 / 16));
        d_sp_perm   = cdalloc<int32_t>(np);
        d_pos_w     = cdalloc<int32_t>(np);
        d_pos_h     = cdalloc<int32_t>(np);
        d_ds_in_sp  = cdalloc<int32_t>(np);
        cap_N = np;
    }

    FP8Linear upload_fp8_rows(const float* src, int N_out, int K_in, int K_pad) {
        std::vector<uint8_t> w(static_cast<size_t>(N_out) * K_pad, 0);
        std::vector<float> sw(N_out);
        for (int n = 0; n < N_out; ++n) {
            const float* row = src + static_cast<size_t>(n) * K_in;
            float am = 0.f;
            for (int k = 0; k < K_in; ++k) am = std::max(am, fabsf(row[k]));
            float s = am > 0.f ? am / 448.f : 1.f;
            float inv = 1.f / s;
            sw[n] = am > 0.f ? am : 1.f;
            uint8_t* dst = w.data() + static_cast<size_t>(n) * K_pad;
            for (int k = 0; k < K_in; ++k) dst[k] = host_f2e4m3(row[k] * inv);
        }
        return FP8Linear{cdupload(w.data(), w.size()), cdupload(sw.data(), sw.size()), nullptr, N_out, K_pad};
    }

    BF16Linear upload_bf16_rows(const float* src, int N_out, int K_in, int K_pad) {
        std::vector<uint16_t> w(static_cast<size_t>(N_out) * K_pad, 0);
        for (int n = 0; n < N_out; ++n) {
            const float* row = src + static_cast<size_t>(n) * K_in;
            uint16_t* dst = w.data() + static_cast<size_t>(n) * K_pad;
            for (int k = 0; k < K_in; ++k) dst[k] = host_f2bf16(row[k]);
        }
        return BF16Linear{cdupload(w.data(), w.size()), nullptr, N_out, K_pad};
    }

    NVFP4Linear upload_nvfp4_rows(const float* src, int N_out, int K_in) {
        int N_pad = (N_out + 31) & ~31;
        int K_pad = (K_in + 63) & ~63;
        std::vector<uint8_t> w(static_cast<size_t>(N_pad) * (K_pad / 2), 0);
        std::vector<uint8_t> sw(static_cast<size_t>(N_pad) * (K_pad / 16), 0);
        float buf[16];
        for (int n = 0; n < N_out; ++n) {
            const float* row = src + static_cast<size_t>(n) * K_in;
            for (int g = 0; g < K_pad / 16; ++g) {
                float am = 0.f;
                for (int j = 0; j < 16; ++j) {
                    int k = g * 16 + j;
                    buf[j] = (k < K_in) ? row[k] : 0.f;
                    am = std::max(am, fabsf(buf[j]));
                }
                uint8_t su = host_f2ue4m3(am * 64.f / 6.f);
                if (su == 0 && am > 0.f) su = 1;
                float inv = su ? (64.f / host_ue4m3_to_f(su)) : 0.f;
                sw[static_cast<size_t>(n) * (K_pad / 16) + g] = su;
                for (int j = 0; j < 8; ++j) {
                    uint8_t q0 = host_f2e2m1(buf[2 * j] * inv);
                    uint8_t q1 = host_f2e2m1(buf[2 * j + 1] * inv);
                    w[static_cast<size_t>(n) * (K_pad / 2) + g * 8 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        }
        return NVFP4Linear{cdupload(w.data(), w.size()), cdupload(sw.data(), sw.size()), nullptr, N_out, N_pad, K_in, K_pad};
    }

    void upload_linear(BF16Linear& f16, FP8Linear& f8, NVFP4Linear* f4,
                       const std::vector<float>& w, int N_out, int K_in, int K_pad,
                       const std::vector<float>* bias, bool allow_nvfp4) {
        float* d_bias = bias ? cdupload(bias->data(), bias->size()) : nullptr;
        if (mode == 0) {
            f16 = upload_bf16_rows(w.data(), N_out, K_in, K_pad);
            f16.bias = d_bias;
        } else if (allow_nvfp4 && mode == 2 && f4) {
            *f4 = upload_nvfp4_rows(w.data(), N_out, K_in);
            f4->bias = d_bias;
        } else {
            f8 = upload_fp8_rows(w.data(), N_out, K_in, K_pad);
            f8.bias = d_bias;
        }
    }

    void load_from_gguf(const std::string& path) {
        GlimmerMmprojGguf gguf;
        gguf.open(path);
        const auto& hp = gguf.hparams;
        if (hp.n_embd != D_MODEL || hp.n_head != N_HEAD || hp.n_layer != DEPTH ||
            hp.patch_size != PATCH_SIZE || hp.spatial_merge_size != 2) {
            throw std::runtime_error("unexpected Glimmer mmproj geometry: embd=" + std::to_string(hp.n_embd) +
                                     " head=" + std::to_string(hp.n_head) +
                                     " layer=" + std::to_string(hp.n_layer) +
                                     " patch=" + std::to_string(hp.patch_size) +
                                     " merge=" + std::to_string(hp.spatial_merge_size));
        }
        d_ff = hp.n_ff;
        width = hp.projection_dim;
        ln_eps = hp.layer_norm_eps;
        rope_theta = hp.rope_theta;
        sparse_factor = hp.sparse_factor;
        max_tokens = hp.max_tokens;
        for (int c = 0; c < 3; ++c) {
            image_mean[c] = hp.image_mean[c];
            image_std[c] = hp.image_std[c];
        }

        const auto& t_pos = gguf.require("v.position_embd.weight");
        int n_pos = static_cast<int>(t_pos.ne.at(1));
        pos_per_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(n_pos))));
        if (pos_per_side * pos_per_side != n_pos || t_pos.ne.at(0) != D_MODEL)
            throw std::runtime_error("unexpected v.position_embd.weight shape");
        pos_embd_host = gguf.dequant_f32(t_pos);

        auto load_ln = [&](const std::string& prefix) -> LayerNormW {
            auto w = gguf.dequant_f32(prefix + ".weight");
            auto b = gguf.dequant_f32(prefix + ".bias");
            return LayerNormW{cdupload(w.data(), w.size()), cdupload(b.data(), b.size())};
        };
        pre_ln = load_ln("v.pre_ln");
        post_ln = load_ln("v.post_ln");

        // Patch embedding: [14, 14, 3, 1536] -> rows [1536, 588], padded to [1536, 608]
        {
            const auto& tp = gguf.require("v.patch_embd.weight");
            if (tp.numel() != static_cast<int64_t>(D_MODEL) * K_PATCH_IN)
                throw std::runtime_error("unexpected v.patch_embd.weight size");
            auto wp = gguf.dequant_f32(tp);
            std::vector<float> bp;
            const std::vector<float>* bp_ptr = nullptr;
            if (gguf.tensors.count("v.patch_embd.bias")) {
                bp = gguf.dequant_f32("v.patch_embd.bias");
                bp_ptr = &bp;
            }
            upload_linear(patch_16, patch_f8, nullptr, wp, D_MODEL, K_PATCH_IN, K_PATCH_PAD, bp_ptr, false);
        }

        // 50 ViT blocks (fusing Q, K, V into one [4608, 1536] linear per block)
        std::vector<float> qkv_w(static_cast<size_t>(D_MODEL * 3) * D_MODEL);
        std::vector<float> qkv_b(static_cast<size_t>(D_MODEL * 3));
        for (int l = 0; l < DEPTH; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto& b = blk[l];
            b.ln1 = load_ln(p + "ln1");
            b.ln2 = load_ln(p + "ln2");

            auto qw = gguf.dequant_f32(p + "attn_q.weight");
            auto kw = gguf.dequant_f32(p + "attn_k.weight");
            auto vw = gguf.dequant_f32(p + "attn_v.weight");
            auto qb = gguf.dequant_f32(p + "attn_q.bias");
            auto kb = gguf.dequant_f32(p + "attn_k.bias");
            auto vb = gguf.dequant_f32(p + "attn_v.bias");
            const size_t qsz = static_cast<size_t>(D_MODEL) * D_MODEL;
            std::memcpy(qkv_w.data(),           qw.data(), qsz * 4);
            std::memcpy(qkv_w.data() + qsz,     kw.data(), qsz * 4);
            std::memcpy(qkv_w.data() + qsz * 2, vw.data(), qsz * 4);
            std::memcpy(qkv_b.data(),               qb.data(), D_MODEL * 4);
            std::memcpy(qkv_b.data() + D_MODEL,     kb.data(), D_MODEL * 4);
            std::memcpy(qkv_b.data() + D_MODEL * 2, vb.data(), D_MODEL * 4);
            upload_linear(b.qkv_16, b.qkv_f8, &b.qkv_f4, qkv_w, D_MODEL * 3, D_MODEL, D_MODEL, &qkv_b, true);

            auto ow = gguf.dequant_f32(p + "attn_out.weight");
            auto ob = gguf.dequant_f32(p + "attn_out.bias");
            upload_linear(b.out_16, b.out_f8, &b.out_f4, ow, D_MODEL, D_MODEL, D_MODEL, &ob, true);

            auto uw = gguf.dequant_f32(p + "ffn_up.weight");
            auto ub = gguf.dequant_f32(p + "ffn_up.bias");
            upload_linear(b.up_16, b.up_f8, &b.up_f4, uw, d_ff, D_MODEL, D_MODEL, &ub, true);

            auto dw = gguf.dequant_f32(p + "ffn_down.weight");
            auto db = gguf.dequant_f32(p + "ffn_down.bias");
            upload_linear(b.down_16, b.down_f8, &b.down_f4, dw, D_MODEL, d_ff, d_ff, &db, true);
        }

        // Adapter MLP + LLM projection (no biases, FP8/BF16 only)
        auto load_mm = [&](const char* name, BF16Linear& f16, FP8Linear& f8) -> std::pair<int, int> {
            const auto& t = gguf.require(name);
            int K = static_cast<int>(t.ne.at(0));
            int N = static_cast<int>(t.ne.at(1));
            auto w = gguf.dequant_f32(t);
            upload_linear(f16, f8, nullptr, w, N, K, K, nullptr, false);
            return {N, K};
        };
        auto [mm0_n, mm0_k] = load_mm("mm.0.weight", mm0_16, mm0_f8);
        auto [mm1_n, mm1_k] = load_mm("mm.1.weight", mm1_16, mm1_f8);
        auto [mm2_n, mm2_k] = load_mm("mm.2.weight", mm2_16, mm2_f8);
        if (mm0_k != D_MODEL * 4 || mm1_k != mm0_n || mm2_k != mm1_n || mm0_n != mm1_n)
            throw std::runtime_error("unexpected Glimmer adapter MLP dimensions");
        mm_hidden = mm0_n;
        width = mm2_n;
    }

    cublasLtMatmulAlgo_t get_algo(int is_fp8, int N, int K, int M,
                                  cublasLtMatmulDesc_t desc,
                                  cublasLtMatrixLayout_t lA,
                                  cublasLtMatrixLayout_t lB,
                                  cublasLtMatrixLayout_t lC) {
        AlgoKey key{is_fp8, N, K, M};
        if (auto it = algo_cache.find(key); it != algo_cache.end()) return it->second;
        cublasLtMatmulPreference_t pref;
        LTCK(cublasLtMatmulPreferenceCreate(&pref));
        LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &lt_ws_bytes, sizeof(lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t hr{};
        int found = 0;
        LTCK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &hr, &found));
        cublasLtMatmulPreferenceDestroy(pref);
        if (!found) throw std::runtime_error("Glimmer vision cuBLASLt: no algo found");
        algo_cache.emplace(key, hr.algo);
        return hr.algo;
    }

    void run_bf16_linear(const BF16Linear& lin, const float* X, int M, float* Y, const float* res = nullptr) {
        int nel = M * lin.K;
        {
            void* args[3] = {const_cast<float**>(&X), &d_x16, &nel};
            DRCK(cuLaunchKernel(fn_f32_to_bf16, (nel + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        cublasLtMatmulDesc_t desc;
        LTCK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtMatrixLayout_t lA, lB, lC;
        LTCK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_16BF, lin.K, lin.N, lin.K));
        LTCK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, lin.K, M, lin.K));
        LTCK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, lin.N, M, lin.N));
        auto algo = get_algo(0, lin.N, lin.K, M, desc, lA, lB, lC);
        float alpha = 1.f, beta = 0.f;
        LTCK(cublasLtMatmul(lt, desc, &alpha, lin.w, lA, d_x16, lB, &beta, d_lt_out, lC, d_lt_out, lC,
                            &algo, lt_ws, lt_ws_bytes, st));
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);

        int has_bias = lin.bias ? 1 : 0;
        int add_res = res ? 1 : 0;
        void* args[7] = {&d_lt_out, const_cast<float**>(&lin.bias), const_cast<float**>(&res),
                         &Y, const_cast<int*>(&lin.N), &has_bias, &add_res};
        DRCK(cuLaunchKernel(fn_bf16_ep, (lin.N + 255) / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    void run_fp8_linear(const FP8Linear& lin, const float* X, int M, float* Y, const float* res = nullptr) {
        int Mp = (M + 15) & ~15;
        if (Mp > M) CUCK(cudaMemsetAsync(d_x8 + static_cast<size_t>(M) * lin.K, 0,
                                         static_cast<size_t>(Mp - M) * lin.K, st));
        {
            void* args[4] = {const_cast<float**>(&X), &d_x8, &d_sx, const_cast<int*>(&lin.K)};
            DRCK(cuLaunchKernel(fn_quant_fp8, M, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        cublasLtMatmulDesc_t desc;
        LTCK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtMatrixLayout_t lA, lB, lC;
        LTCK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, lin.K, lin.N, lin.K));
        LTCK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, lin.K, Mp, lin.K));
        LTCK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, lin.N, Mp, lin.N));
        auto algo = get_algo(1, lin.N, lin.K, Mp, desc, lA, lB, lC);
        float alpha = 1.f / (448.f * 448.f), beta = 0.f;
        LTCK(cublasLtMatmul(lt, desc, &alpha, lin.w, lA, d_x8, lB, &beta, d_lt_out, lC, d_lt_out, lC,
                            &algo, lt_ws, lt_ws_bytes, st));
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);

        int has_bias = lin.bias ? 1 : 0;
        int add_res = res ? 1 : 0;
        void* args[9] = {&d_lt_out, &d_sx, const_cast<float**>(&lin.sw),
                         const_cast<float**>(&lin.bias), const_cast<float**>(&res),
                         &Y, const_cast<int*>(&lin.N), &has_bias, &add_res};
        DRCK(cuLaunchKernel(fn_fp8_ep, (lin.N + 255) / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    void run_nvfp4_linear(const NVFP4Linear& lin, const float* X, int M, float* Y, const float* res = nullptr) {
        {
            void* args[5] = {const_cast<float**>(&X), const_cast<int*>(&lin.K_in),
                             &d_x4, &d_sx4, const_cast<int*>(&lin.K_pad)};
            DRCK(cuLaunchKernel(fn_quant_nvfp4, (lin.K_pad / 16 + 15) / 16, M, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        uint32_t uM = static_cast<uint32_t>(M);
        uint32_t uN = static_cast<uint32_t>(lin.N_out);
        uint32_t uK = static_cast<uint32_t>(lin.K_pad);
        uint32_t uMode = res ? 2u : 0u;
        void* args[11] = {&d_x4, &d_sx4, const_cast<uint8_t**>(&lin.w), const_cast<uint8_t**>(&lin.sw),
                          const_cast<float**>(&lin.bias), const_cast<float**>(&res),
                          &Y, &uM, &uN, &uK, &uMode};
        DRCK(cuLaunchKernel(fn_nvfp4_gemm, (lin.N_out + 31) / 32, (M + 31) / 32, 1, 128, 1, 1, 0, st, args, nullptr));
    }

    void run_block_linear(const BF16Linear& f16, const FP8Linear& f8, const NVFP4Linear& f4,
                          const float* X, int M, float* Y, const float* res = nullptr) {
        if (mode == 0)      run_bf16_linear(f16, X, M, Y, res);
        else if (mode == 2) run_nvfp4_linear(f4, X, M, Y, res);
        else                run_fp8_linear(f8, X, M, Y, res);
    }

    void encode(int img_w, int img_h, const unsigned char* rgb, int* n_out_ptr) {
        if (img_w <= 0 || img_h <= 0 || !rgb || !n_out_ptr)
            throw std::runtime_error("invalid arguments to glimmer_vision_encode");

        const ImageSize target = muse_glimmer_grid_size(img_w, img_h, PATCH_SIZE * merge_ds, max_tokens);
        const int grid_w = target.width / PATCH_SIZE;
        const int grid_h = target.height / PATCH_SIZE;
        const int N = grid_w * grid_h;
        const auto perms = build_glimmer_perms(grid_w, grid_h, pos_per_side, merge_ds);

        std::vector<float> img_chw(static_cast<size_t>(3) * target.width * target.height);
        lanczos3_resize_rgb(rgb, img_w, img_h, target.width, target.height,
                            img_chw.data(), image_mean, image_std);

        std::vector<float> patches(static_cast<size_t>(N) * K_PATCH_PAD);
        extract_patches_padded(img_chw.data(), grid_w, grid_h, PATCH_SIZE, K_PATCH_PAD, patches.data());

        std::vector<float> pos_emb(static_cast<size_t>(N) * D_MODEL);
        resize_pos_embd_glimmer(pos_embd_host.data(), D_MODEL, grid_w, grid_h, pos_emb.data(), pos_per_side);

        cuCtxSetCurrent(cu_ctx);
        ensure_scratch(N);

        CUCK(cudaMemcpyAsync(d_pix, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_pos, pos_emb.data(), pos_emb.size() * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_sp_perm, perms.sp_perm.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_pos_w, perms.pos_w.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_pos_h, perms.pos_h.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_ds_in_sp, perms.ds_in_sp.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st));

        // 1. Patch embed + pos_emb + sparse window gather + pre_ln
        if (mode == 0) run_bf16_linear(patch_16, d_pix, N, d_patch_out);
        else           run_fp8_linear(patch_f8, d_pix, N, d_patch_out);
        {
            int d = D_MODEL, n = N;
            void* args[6] = {&d_patch_out, &d_pos, &d_sp_perm, &d_x, &n, &d};
            DRCK(cuLaunchKernel(fn_add_gather, (D_MODEL + 255) / 256, N, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        {
            void* args[5] = {&d_x, &pre_ln.w, &pre_ln.b, &d_x, &ln_eps};
            DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 2. 50 ViT blocks (sparse window attention, global every 4th + last layer)
        for (int l = 0; l < DEPTH; ++l) {
            auto& b = blk[l];
            {
                void* args[5] = {&d_x, &b.ln1.w, &b.ln1.b, &d_xn, &ln_eps};
                DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_block_linear(b.qkv_16, b.qkv_f8, b.qkv_f4, d_xn, N, d_qkv);
            {
                void* args[7] = {&d_qkv, &d_pos_w, &d_pos_h, &d_Q, &d_K, &d_V, &rope_theta};
                DRCK(cuLaunchKernel(fn_rope_split, N_HEAD, N, 1, 48, 1, 1, 0, st, args, nullptr));
            }
            const bool is_global = (l == DEPTH - 1) || ((l + 1) % sparse_factor == 0);
            if (is_global) {
                int off = 0, len = N;
                void* args[6] = {&d_Q, &d_K, &d_V, &d_att, &off, &len};
                DRCK(cuLaunchKernel(fn_attn, N_HEAD, (len + 15) / 16, 1, 256, 1, 1, 0, st, args, nullptr));
            } else {
                int off = 0;
                for (int len : perms.sp_slens) {
                    void* args[6] = {&d_Q, &d_K, &d_V, &d_att, &off, &len};
                    DRCK(cuLaunchKernel(fn_attn, N_HEAD, (len + 15) / 16, 1, 256, 1, 1, 0, st, args, nullptr));
                    off += len;
                }
            }
            run_block_linear(b.out_16, b.out_f8, b.out_f4, d_att, N, d_x, d_x);

            {
                void* args[5] = {&d_x, &b.ln2.w, &b.ln2.b, &d_xn, &ln_eps};
                DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_block_linear(b.up_16, b.up_f8, b.up_f4, d_xn, N, d_mlp);
            {
                int n_el = N * d_ff;
                void* args[2] = {&d_mlp, &n_el};
                DRCK(cuLaunchKernel(fn_gelu_erf, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_block_linear(b.down_16, b.down_f8, b.down_f4, d_mlp, N, d_x, d_x);
        }

        // 3. post_ln + fused inv_perm/ds_perm/channel-outer pixel-shuffle downsample
        {
            void* args[5] = {&d_x, &post_ln.w, &post_ln.b, &d_xn, &ln_eps};
            DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        int n_out = perms.n_out;
        {
            int d = D_MODEL;
            void* args[5] = {&d_xn, &d_ds_in_sp, &d_shuf, &n_out, &d};
            DRCK(cuLaunchKernel(fn_pixel_shuffle, (D_MODEL + 255) / 256, n_out, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 4. Adapter MLP (6144 -> 4096 -> 4096, exact erf GELU) + projection (4096 -> 6656)
        if (mode == 0) run_bf16_linear(mm0_16, d_shuf, n_out, d_m0);
        else           run_fp8_linear(mm0_f8, d_shuf, n_out, d_m0);
        {
            int n_el = n_out * mm_hidden;
            void* args[2] = {&d_m0, &n_el};
            DRCK(cuLaunchKernel(fn_gelu_erf, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        if (mode == 0) run_bf16_linear(mm1_16, d_m0, n_out, d_m1);
        else           run_fp8_linear(mm1_f8, d_m0, n_out, d_m1);
        {
            int n_el = n_out * mm_hidden;
            void* args[2] = {&d_m1, &n_el};
            DRCK(cuLaunchKernel(fn_gelu_erf, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        if (mode == 0) run_bf16_linear(mm2_16, d_m1, n_out, d_out);
        else           run_fp8_linear(mm2_f8, d_m1, n_out, d_out);

        rows.resize(static_cast<size_t>(n_out) * width);
        CUCK(cudaMemcpyAsync(rows.data(), d_out, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CUCK(cudaStreamSynchronize(st));
        *n_out_ptr = n_out;
    }
};

extern "C" const char* glimmer_vision_error() { return g_error.c_str(); }
extern "C" void glimmer_vision_free(Encoder* e) { delete e; }
extern "C" void glimmer_vision_trim_scratch(Encoder* e) {
    if (e) e->trim_scratch();
}

extern "C" Encoder* glimmer_vision_init(const char* /*target*/, const char* projector, bool gpu, int* width_out) {
    try {
        if (!gpu) {
            throw std::runtime_error("libscoria_glimmer_vision_5060m.so is CUDA-only; pass --vision-device 5060m or use libscoria_glimmer_vision.so");
        }
        if (!projector || !width_out) {
            throw std::runtime_error("missing projector path or width pointer");
        }
        auto e = std::make_unique<Encoder>();
        e->mode = parse_vision_mode();
        const int dev = pick_5060m_device();
        CUCK(cudaSetDevice(dev));
        CUCK(cudaFree(0));
        DRCK(cuCtxGetCurrent(&e->cu_ctx));
        CUCK(cudaStreamCreate(&e->st));
        LTCK(cublasLtCreate(&e->lt));
        CUCK(cudaMalloc(&e->lt_ws, e->lt_ws_bytes));

        // Compile NVRTC kernels
        {
            nvrtcProgram prog;
            if (nvrtcCreateProgram(&prog, kGlimmerNvrtcSrc, "glimmer_vision.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
                throw std::runtime_error("nvrtcCreateProgram failed");
            const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
            if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
                size_t ls = 0;
                nvrtcGetProgramLogSize(prog, &ls);
                std::string log(ls, '\0');
                nvrtcGetProgramLog(prog, log.data());
                nvrtcDestroyProgram(&prog);
                throw std::runtime_error("Glimmer vision NVRTC failed:\n" + log);
            }
            size_t ps = 0;
            nvrtcGetPTXSize(prog, &ps);
            std::string ptx(ps, '\0');
            nvrtcGetPTX(prog, ptx.data());
            nvrtcDestroyProgram(&prog);
            DRCK(cuModuleLoadDataEx(&e->mod_nvrtc, ptx.c_str(), 0, nullptr, nullptr));
        }

        // Load PTX 8.7 NVFP4 dense GEMM kernel when requested
        if (e->mode == 2) {
            char errlog[4096] = {};
            CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
            void* vals[2] = {errlog, reinterpret_cast<void*>(static_cast<size_t>(sizeof(errlog)))};
            if (cuModuleLoadDataEx(&e->mod_ptx, kNvfp4DensePtx, 2, opts, vals) != CUDA_SUCCESS)
                throw std::runtime_error(std::string("Glimmer vision PTX 8.7 JIT failed: ") + errlog);
        }

        auto gf = [&](CUmodule m, const char* nm) {
            CUfunction f;
            DRCK(cuModuleGetFunction(&f, m, nm));
            return f;
        };
        e->fn_f32_to_bf16    = gf(e->mod_nvrtc, "f32_to_bf16");
        e->fn_bf16_ep        = gf(e->mod_nvrtc, "bf16_epilogue");
        e->fn_quant_fp8      = gf(e->mod_nvrtc, "quant_fp8_row");
        e->fn_fp8_ep         = gf(e->mod_nvrtc, "fp8_epilogue");
        e->fn_quant_nvfp4    = gf(e->mod_nvrtc, "quant_nvfp4_pad");
        e->fn_add_gather     = gf(e->mod_nvrtc, "add_and_gather_sp");
        e->fn_ln             = gf(e->mod_nvrtc, "layernorm_1536");
        e->fn_gelu_erf       = gf(e->mod_nvrtc, "gelu_erf_inplace");
        e->fn_rope_split     = gf(e->mod_nvrtc, "glimmer_rope_split");
        e->fn_attn           = gf(e->mod_nvrtc, "glimmer_attn");
        e->fn_pixel_shuffle  = gf(e->mod_nvrtc, "glimmer_pixel_shuffle");
        if (e->mode == 2) e->fn_nvfp4_gemm = gf(e->mod_ptx, "nvfp4_dense_gemm");

        e->load_from_gguf(projector);
        *width_out = e->width;
        return e.release();
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return nullptr;
    }
}

extern "C" const float* glimmer_vision_encode(Encoder* e, int w, int h, const unsigned char* rgb, int* n) {
    try {
        if (!e) throw std::runtime_error("null Glimmer vision encoder");
        e->encode(w, h, rgb, n);
        return e->rows.data();
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return nullptr;
    }
}
