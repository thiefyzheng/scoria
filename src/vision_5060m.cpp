// Standalone RTX 5060M (Blackwell sm_120) Vision Encoder for Qwen4-35B-A3B (qwen4_moe_vision).
// Compiled as a plain C++ shared library (libscoria_vision.so) with zero nvcc dependency:
//   - NVRTC for LayerNorm, 2D Vision RoPE, Bidirectional Multi-Head Attention, GELU, quantizers
//   - cuBLASLt FP8 E4M3 (68 TFLOPS) for patch_embed, merger, and optional FP8 ViT blocks
//   - PTX 8.7 NVFP4 (mxf4nvf4 m16n8k64, 282 TFLOPS) via driver JIT for accelerated 27-layer ViT blocks
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <nvrtc.h>

#include <algorithm>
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

#define CUCK(e) do { cudaError_t _r = (e); if (_r != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(_r)); } while (0)
#define DRCK(e) do { CUresult _r = (e); if (_r != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(_r, &s); throw std::runtime_error(std::string("CU: ") + (s ? s : "?")); } } while (0)
#define LTCK(e) do { cublasStatus_t _r = (e); if (_r != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLASLt error " + std::to_string((int)_r)); } while (0)

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}

inline uint8_t host_f2e4m3(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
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

inline uint8_t host_f2ue4m3(float x) { return x <= 0.f ? 0 : (host_f2e4m3(x) & 0x7fu); }
inline float host_ue4m3_to_f(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? ldexpf((float)m * 0.125f, -6) : ldexpf(1.f + (float)m * 0.125f, e - 7);
}
inline uint8_t host_f2e2m1(float x) {
    uint8_t s = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    uint8_t q = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3 :
                (a < 2.5f) ? 4 : (a < 3.5f) ? 5 : (a < 5.0f) ? 6 : 7;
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
// Computes Y[m, n] = (A_e2m1[m, K] @ W_e2m1[n, K]^T) * (1/512) + bias[n] (optional gelu_tanh / residual add)
// K must be a multiple of 64; N_pad must be a multiple of 32; outputs written only for m < M and n < N_out.
// Grid: ((N_out + 31) / 32, (M + 31) / 32), Block: 128 (4 warps = 2 M-warps x 2 N-warps -> 32x32 tile).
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
    .param .u32 pMode      // 0 = +bias, 1 = +bias + gelu_tanh, 2 = +bias + res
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
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31
    shr.u32 %r7, %r5, 1;          // mw 0..1
    and.b32 %r8, %r5, 1;          // nw 0..1
    shl.b32 %r7, %r7, 4;          // wm = mw * 16
    shl.b32 %r8, %r8, 4;          // wn = nw * 16

    mov.u32 %r9, %ctaid.y;
    shl.b32 %r9, %r9, 5;          // m0 = blockIdx.y * 32
    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 5;        // n0 = blockIdx.x * 32
    add.u32 %r10, %r10, %r8;      // col_base = n0 + wn

    shr.u32 %r11, %r6, 2;         // group 0..7
    and.b32 %r12, %r6, 3;         // t4 0..3

    add.u32 %r13, %r9, %r7;
    add.u32 %r13, %r13, %r11;     // row0 = m0 + wm + group
    add.u32 %r14, %r13, 8;        // row1 = row0 + 8
    setp.lt.u32 %p0, %r13, %r0;   // valid0
    setp.lt.u32 %p1, %r14, %r0;   // valid1

    shr.u32 %r15, %r2, 1;         // K_bytes = K / 2
    shr.u32 %r16, %r2, 4;         // K_sc    = K / 16
    shr.u32 %r17, %r2, 6;         // k_steps = K / 64

    ld.param.u64 %rd0, [pA];
    ld.param.u64 %rd1, [pSa];
    shl.b32 %r18, %r12, 2;        // t4 * 4
    cvt.u64.u32 %rd2, %r18;

    mul.wide.u32 %rd3, %r13, %r15;
    add.u64 %rd3, %rd0, %rd3;
    add.u64 %rd3, %rd3, %rd2;     // pA0

    mul.wide.u32 %rd4, %r14, %r15;
    add.u64 %rd4, %rd0, %rd4;
    add.u64 %rd4, %rd4, %rd2;     // pA1

    and.b32 %r19, %r12, 1;
    setp.eq.u32 %p2, %r19, 0;
    selp.u32 %r20, %r13, %r14, %p2;
    @%p2 mov.pred %p3, %p0;
    @!%p2 mov.pred %p3, %p1;
    mul.wide.u32 %rd5, %r20, %r16;
    add.u64 %rd5, %rd1, %rd5;     // pSa_row

    // W pointers: row_w0 = col_base + group, row_w1 = row_w0 + 8
    add.u32 %r21, %r10, %r11;
    mul.wide.u32 %rd6, %r21, %r15;
    add.u64 %rd6, %rd6, %rd2;
    ld.param.u64 %rd7, [pW];
    add.u64 %rd6, %rd7, %rd6;     // pW0

    mul.wide.u32 %rd8, %r21, %r16;
    ld.param.u64 %rd9, [pSw];
    add.u64 %rd8, %rd9, %rd8;     // pSw0

    // Stride to +8 rows in W and Sw
    shl.b32 %r22, %r15, 3;        // 8 * (K/2)
    cvt.u64.u32 %rd10, %r22;
    shl.b32 %r23, %r16, 3;        // 8 * (K/16)
    cvt.u64.u32 %rd11, %r23;
    add.u64 %rd12, %rd6, %rd10;   // pW1
    add.u64 %rd13, %rd8, %rd11;   // pSw1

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
    add.u32 %r25, %r10, %r25;     // col0 = col_base + t4*2
    add.u32 %r26, %r25, 8;        // col8 = col0 + 8
    setp.lt.u32 %p5, %r25, %r1;   // col0 valid (col0+1 also valid since N_out is multiple of 16)
    setp.lt.u32 %p6, %r26, %r1;   // col8 valid

    // Load bias[col0, col0+1, col8, col8+1] into f8..f11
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
    setp.eq.u32 %p7, %r3, 2;      // mode == 2 (residual add)
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;

    // Row 0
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

// ---- NVRTC CUDA C++ kernels for Vision Transformer ----
static const char* kVisionNvrtcSrc = R"CUDA(
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float h2f(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}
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
                (a < 2.5f) ? 4 : (a < 3.5f) ? 5 : (a < 5.0f) ? 6 : 7;
    return s | q;
}

extern "C" {

// Convert f32[n] -> bf16[n] (round to nearest)
__global__ void f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        uint32_t u = __float_as_uint(src[i]);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[i] = (uint16_t)(u >> 16);
    }
}

// Add bias[N] (+ optional res[M, N]) to f32 Yraw[M, N] -> Y[M, N]
__global__ void bf16_epilogue(const float* __restrict__ Yraw, const float* __restrict__ bias,
                              const float* __restrict__ res, float* __restrict__ Y, int N, int add_res) {
    int m = blockIdx.y, n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float v = Yraw[(size_t)m * N + n] + bias[n];
    if (add_res) v += res[(size_t)m * N + n];
    Y[(size_t)m * N + n] = v;
}

// Quantize f32 X[M, K] -> fp8 E4M3 X8[M, K] + sx[M] = amax
__global__ void quant_fp8_row(const float* __restrict__ X, uint8_t* __restrict__ X8, float* __restrict__ sx, int K) {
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

// Scale cuBLASLt f32 Yraw[M, N] * sx[m] * sw[n] + bias[n] (+ optional res[m, n]) -> f32 Y[M, N]
__global__ void fp8_epilogue(const float* __restrict__ Yraw, const float* __restrict__ sx,
                             const float* __restrict__ sw, const float* __restrict__ bias,
                             const float* __restrict__ res, float* __restrict__ Y, int N, int add_res) {
    int m = blockIdx.y, n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    float v = Yraw[(size_t)m * N + n] * (sx[m] * sw[n]) + bias[n];
    if (add_res) v += res[(size_t)m * N + n];
    Y[(size_t)m * N + n] = v;
}

// Quantize f32 X[M, K_in] -> NVFP4 X4[M, K_pad/2] + Sx[M, K_pad/16] (zero-pads K_in..K_pad, 1x act scale for ViT outliers)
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

// Add pos_emb[N, 1152] in-place to x[N, 1152]
__global__ void add_vec(float* __restrict__ x, const float* __restrict__ b, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] += b[i];
}

// LayerNorm(D=1152, eps=1e-6): Grid M, Block 256
__global__ void layernorm_1152(const float* __restrict__ x, const float* __restrict__ w,
                               const float* __restrict__ b, float* __restrict__ y) {
    __shared__ float sm[8], sv[8];
    int m = blockIdx.x, t = threadIdx.x;
    const float* xm = x + (size_t)m * 1152;
    float* ym = y + (size_t)m * 1152;
    float sum = 0.f, sq = 0.f;
    for (int i = t; i < 1152; i += 256) { float v = xm[i]; sum += v; sq += v * v; }
    for (int o = 16; o; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, o);
        sq  += __shfl_xor_sync(0xffffffff, sq, o);
    }
    if ((t & 31) == 0) { sm[t >> 5] = sum; sv[t >> 5] = sq; }
    __syncthreads();
    float mean = 0.f, m2 = 0.f;
    for (int k = 0; k < 8; ++k) { mean += sm[k]; m2 += sv[k]; }
    mean /= 1152.f;
    float rstd = rsqrtf(fmaxf(m2 / 1152.f - mean * mean, 0.f) + 1e-6f);
    for (int i = t; i < 1152; i += 256) ym[i] = (xm[i] - mean) * rstd * w[i] + b[i];
}

// GELU tanh approx in-place: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__global__ void gelu_tanh_inplace(float* __restrict__ x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    x[i] = 0.5f * v * (1.f + tanhf(inner));
}

// Exact GELU in-place: 0.5 * x * (1 + erf(x / sqrt(2)))
__global__ void gelu_exact_inplace(float* __restrict__ x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.f + erff(v * 0.7071067812f));
}

// Apply 2D Vision RoPE in-place to Q and K inside qkv[N, 3, 16, 72] -> split Q, K, V [N, 16, 72]
// Grid: (16, N), Block: 72
__global__ void vision_rope_split(const float* __restrict__ qkv, const float* __restrict__ cos_t,
                                  const float* __restrict__ sin_t,
                                  float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V) {
    __shared__ float sq[72], sk[72];
    int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    const float* base = qkv + (size_t)m * 3456;
    sq[d] = base[h * 72 + d];
    sk[d] = base[1152 + h * 72 + d];
    float v = base[2304 + h * 72 + d];
    __syncthreads();
    float c = cos_t[(size_t)m * 72 + d];
    float s = sin_t[(size_t)m * 72 + d];
    int od = (d < 36) ? (d + 36) : (d - 36);
    float sgn = (d < 36) ? -1.f : 1.f;
    size_t out_idx = ((size_t)m * 16 + h) * 72 + d;
    Q[out_idx] = sq[d] * c + sgn * sq[od] * s;
    K[out_idx] = sk[d] * c + sgn * sk[od] * s;
    V[out_idx] = v;
}

// Tiled Bidirectional FlashAttention for ViT: 16 heads x 72 dim.
// Grid: (16, (len + 15) / 16), Block: 256 (16 queries x 16 threads/query, 5 dims/thread; 32-key shared tiles).
__global__ void vision_attn(const float* __restrict__ Q, const float* __restrict__ K,
                            const float* __restrict__ V, float* __restrict__ O, int off, int len) {
    __shared__ float sK[32][72], sV[32][72];
    int h = blockIdx.x, q_rel = blockIdx.y * 16 + (threadIdx.x >> 4);
    int lane16 = threadIdx.x & 15, t = threadIdx.x;
    bool q_valid = (q_rel < len);
    int q_pos = off + (q_valid ? q_rel : 0);
    const float scale = 0.1178511302f; // 1 / sqrt(72)

    float qv[5], av[5];
    const float* qp = Q + ((size_t)q_pos * 16 + h) * 72;
#pragma unroll
    for (int r = 0; r < 5; ++r) {
        int d = lane16 + r * 16;
        qv[r] = (q_valid && d < 72) ? qp[d] * scale : 0.f;
        av[r] = 0.f;
    }
    float mx = -1e30f, l = 0.f;

    for (int k0 = 0; k0 < len; k0 += 32) {
        int tlen = (k0 + 32 <= len) ? 32 : (len - k0);
        int tot = tlen * 72;
        for (int idx = t; idx < tot; idx += 256) {
            int j = idx / 72, d = idx - j * 72;
            size_t kv_off = ((size_t)(off + k0 + j) * 16 + h) * 72 + d;
            sK[j][d] = K[kv_off];
            sV[j][d] = V[kv_off];
        }
        __syncthreads();
        if (q_valid) {
            for (int j = 0; j < tlen; ++j) {
                float dot = qv[0] * sK[j][lane16] + qv[1] * sK[j][lane16 + 16] +
                            qv[2] * sK[j][lane16 + 32] + qv[3] * sK[j][lane16 + 48];
                if (lane16 < 8) dot += qv[4] * sK[j][lane16 + 64];
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float mn = fmaxf(mx, dot);
                float sc = __expf(mx - mn), p = __expf(dot - mn);
                l = l * sc + p;
                av[0] = av[0] * sc + p * sV[j][lane16];
                av[1] = av[1] * sc + p * sV[j][lane16 + 16];
                av[2] = av[2] * sc + p * sV[j][lane16 + 32];
                av[3] = av[3] * sc + p * sV[j][lane16 + 48];
                if (lane16 < 8) av[4] = av[4] * sc + p * sV[j][lane16 + 64];
                mx = mn;
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        float inv_l = 1.f / l;
        float* op = O + ((size_t)q_pos * 16 + h) * 72;
        op[lane16] = av[0] * inv_l;
        op[lane16 + 16] = av[1] * inv_l;
        op[lane16 + 32] = av[2] * inv_l;
        op[lane16 + 48] = av[3] * inv_l;
        if (lane16 < 8) op[lane16 + 64] = av[4] * inv_l;
    }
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

struct VisionBlock {
    LayerNormW norm1, norm2;
    BF16Linear qkv_16, proj_16, fc1_16, fc2_16;
    FP8Linear qkv_f8, proj_f8, fc1_f8, fc2_f8;
    NVFP4Linear qkv_f4, proj_f4, fc1_f4, fc2_f4;
};

struct VisionCtx {
    static constexpr int DEPTH = 27;
    int mode = 0; // 0 = BF16, 1 = FP8, 2 = NVFP4
    CUcontext cu_ctx = nullptr;
    cudaStream_t st = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 4 * 1024 * 1024;

    CUmodule mod_nvrtc = nullptr, mod_ptx = nullptr;
    CUfunction fn_f32_to_bf16 = nullptr, fn_bf16_ep = nullptr;
    CUfunction fn_quant_fp8 = nullptr, fn_fp8_ep = nullptr, fn_quant_nvfp4 = nullptr;
    CUfunction fn_add_vec = nullptr, fn_ln = nullptr, fn_gelu_tanh = nullptr, fn_gelu_exact = nullptr;
    CUfunction fn_rope_split = nullptr, fn_attn = nullptr, fn_nvfp4_gemm = nullptr;

    BF16Linear patch_16, merger_fc1_16, merger_fc2_16;
    FP8Linear patch_embed, merger_fc1, merger_fc2;
    LayerNormW merger_norm;
    VisionBlock blk[DEPTH];

    // Dynamic scratch buffers (grown on demand to max_N)
    int cap_N = 0;
    float *d_pix = nullptr, *d_pos = nullptr, *d_cos = nullptr, *d_sin = nullptr;
    float *d_x = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    float *d_att = nullptr, *d_mlp = nullptr, *d_m1 = nullptr, *d_out = nullptr, *d_sx = nullptr;
    float* d_lt_out = nullptr;
    uint16_t* d_x16 = nullptr;
    uint8_t *d_x8 = nullptr, *d_x4 = nullptr, *d_sx4 = nullptr;

    void trim_scratch() {
        if (!cap_N) return;
        cuCtxSetCurrent(cu_ctx);
        auto free_if = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        free_if(d_pix); free_if(d_pos); free_if(d_cos); free_if(d_sin);
        free_if(d_x); free_if(d_xn); free_if(d_qkv); free_if(d_Q); free_if(d_K); free_if(d_V);
        free_if(d_att); free_if(d_mlp); free_if(d_m1); free_if(d_out); free_if(d_sx);
        free_if(d_lt_out); free_if(d_x16); free_if(d_x8); free_if(d_x4); free_if(d_sx4);
        cap_N = 0;
    }

    void ensure_scratch(int N) {
        if (N <= cap_N) return;
        trim_scratch();
        int np = (N + 15) & ~15;

        d_pix    = cdalloc<float>((size_t)np * 1536);
        d_pos    = cdalloc<float>((size_t)np * 1152);
        d_cos    = cdalloc<float>((size_t)np * 72);
        d_sin    = cdalloc<float>((size_t)np * 72);
        d_x      = cdalloc<float>((size_t)np * 1152);
        d_xn     = cdalloc<float>((size_t)np * 1152);
        d_qkv    = cdalloc<float>((size_t)np * 3456);
        d_Q      = cdalloc<float>((size_t)np * 1152);
        d_K      = cdalloc<float>((size_t)np * 1152);
        d_V      = cdalloc<float>((size_t)np * 1152);
        d_att    = cdalloc<float>((size_t)np * 1152);
        d_mlp    = cdalloc<float>((size_t)np * 4304);
        d_m1     = cdalloc<float>((size_t)(np / 4 + 16) * 4608);
        d_out    = cdalloc<float>((size_t)(np / 4 + 16) * 2048);
        d_sx     = cdalloc<float>(np);
        d_lt_out = cdalloc<float>((size_t)np * 4608);
        d_x16    = cdalloc<uint16_t>((size_t)np * 4608);
        d_x8     = cdalloc<uint8_t>((size_t)np * 4608);
        d_x4     = cdalloc<uint8_t>((size_t)np * (4352 / 2));
        d_sx4    = cdalloc<uint8_t>((size_t)np * (4352 / 16));
        cap_N = np;
    }

    FP8Linear upload_fp8(const uint16_t* bf16, int N, int K) {
        std::vector<uint8_t> w((size_t)N * K);
        std::vector<float> sw(N);
        for (int n = 0; n < N; ++n) {
            float am = 0.f;
            for (int k = 0; k < K; ++k) am = std::max(am, fabsf(bf16_to_f32(bf16[(size_t)n * K + k])));
            float s = am > 0.f ? am / 448.f : 1.f;
            float inv = 1.f / s;
            sw[n] = am > 0.f ? am : 1.f;
            for (int k = 0; k < K; ++k) w[(size_t)n * K + k] = host_f2e4m3(bf16_to_f32(bf16[(size_t)n * K + k]) * inv);
        }
        return FP8Linear{cdupload(w.data(), w.size()), cdupload(sw.data(), sw.size()), nullptr, N, K};
    }

    NVFP4Linear upload_nvfp4(const uint16_t* bf16, int N_out, int K_in) {
        int N_pad = (N_out + 31) & ~31;
        int K_pad = (K_in + 63) & ~63;
        std::vector<uint8_t> w((size_t)N_pad * (K_pad / 2), 0);
        std::vector<uint8_t> sw((size_t)N_pad * (K_pad / 16), 0);
        float buf[16];
        for (int n = 0; n < N_out; ++n) {
            for (int g = 0; g < K_pad / 16; ++g) {
                float am = 0.f;
                for (int j = 0; j < 16; ++j) {
                    int k = g * 16 + j;
                    buf[j] = (k < K_in) ? bf16_to_f32(bf16[(size_t)n * K_in + k]) : 0.f;
                    am = std::max(am, fabsf(buf[j]));
                }
                uint8_t su = host_f2ue4m3(am * 64.f / 6.f);
                if (su == 0 && am > 0.f) su = 1;
                float inv = su ? (64.f / host_ue4m3_to_f(su)) : 0.f;
                sw[(size_t)n * (K_pad / 16) + g] = su;
                for (int j = 0; j < 8; ++j) {
                    uint8_t q0 = host_f2e2m1(buf[2 * j] * inv);
                    uint8_t q1 = host_f2e2m1(buf[2 * j + 1] * inv);
                    w[(size_t)n * (K_pad / 2) + g * 8 + j] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
        return NVFP4Linear{cdupload(w.data(), w.size()), cdupload(sw.data(), sw.size()), nullptr, N_out, N_pad, K_in, K_pad};
    }

    float* upload_bf16_as_f32(const uint16_t* bf16, int n) {
        std::vector<float> f(n);
        for (int i = 0; i < n; ++i) f[i] = bf16_to_f32(bf16[i]);
        return cdupload(f.data(), n);
    }

    void run_bf16_linear(const BF16Linear& lin, const float* X, int M, float* Y, const float* res = nullptr) {
        int nel = M * lin.K;
        {
            void* args[3] = {(void*)&X, &d_x16, &nel};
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
        cublasLtMatmulPreference_t pref;
        LTCK(cublasLtMatmulPreferenceCreate(&pref));
        LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t hr{};
        int found = 0;
        LTCK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &hr, &found));
        if (!found) throw std::runtime_error("vision cuBLASLt BF16: no algo found");
        float alpha = 1.f, beta = 0.f;
        LTCK(cublasLtMatmul(lt, desc, &alpha, lin.w, lA, d_x16, lB, &beta, d_lt_out, lC, d_lt_out, lC, &hr.algo, lt_ws, lt_ws_bytes, st));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);

        int add_res = res ? 1 : 0;
        void* args[6] = {&d_lt_out, (void*)&lin.bias, (void*)&res, &Y, (void*)&lin.N, &add_res};
        DRCK(cuLaunchKernel(fn_bf16_ep, (lin.N + 255) / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    void run_fp8_linear(const FP8Linear& lin, const float* X, int M, float* Y, const float* res = nullptr) {
        int Mp = (M + 15) & ~15;
        if (Mp > M) CUCK(cudaMemsetAsync(d_x8 + (size_t)M * lin.K, 0, (size_t)(Mp - M) * lin.K, st));
        {
            void* args[4] = {(void*)&X, &d_x8, &d_sx, (void*)&lin.K};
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
        cublasLtMatmulPreference_t pref;
        LTCK(cublasLtMatmulPreferenceCreate(&pref));
        LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t hr{};
        int found = 0;
        LTCK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &hr, &found));
        if (!found) throw std::runtime_error("vision cuBLASLt FP8: no algo found");
        float alpha = 1.f / (448.f * 448.f), beta = 0.f;
        LTCK(cublasLtMatmul(lt, desc, &alpha, lin.w, lA, d_x8, lB, &beta, d_lt_out, lC, d_lt_out, lC, &hr.algo, lt_ws, lt_ws_bytes, st));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);

        int add_res = res ? 1 : 0;
        void* args[8] = {&d_lt_out, &d_sx, (void*)&lin.sw, (void*)&lin.bias, (void*)&res, &Y, (void*)&lin.N, &add_res};
        DRCK(cuLaunchKernel(fn_fp8_ep, (lin.N + 255) / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    void run_nvfp4_linear(const NVFP4Linear& lin, const float* X, int M, float* Y, const float* res = nullptr) {
        {
            void* args[5] = {(void*)&X, (void*)&lin.K_in, &d_x4, &d_sx4, (void*)&lin.K_pad};
            DRCK(cuLaunchKernel(fn_quant_nvfp4, (lin.K_pad / 16 + 15) / 16, M, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        uint32_t uM = (uint32_t)M, uN = (uint32_t)lin.N_out, uK = (uint32_t)lin.K_pad, uMode = res ? 2u : 0u;
        void* args[11] = {&d_x4, &d_sx4, (void*)&lin.w, (void*)&lin.sw, (void*)&lin.bias, (void*)&res, &Y, &uM, &uN, &uK, &uMode};
        DRCK(cuLaunchKernel(fn_nvfp4_gemm, (lin.N_out + 31) / 32, (M + 31) / 32, 1, 128, 1, 1, 0, st, args, nullptr));
    }

    void forward(int N, int n_img, const float* pixels, const float* pos_emb,
                 const float* cos_h, const float* sin_h, const int* cu_seqlens, float* out) {
        cuCtxSetCurrent(cu_ctx);
        ensure_scratch(N);
        CUCK(cudaMemcpyAsync(d_pix, pixels, (size_t)N * 1536 * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_pos, pos_emb, (size_t)N * 1152 * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_cos, cos_h, (size_t)N * 72 * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_sin, sin_h, (size_t)N * 72 * 4, cudaMemcpyHostToDevice, st));

        // 1. Patch embed + pos_embed
        if (mode == 0) run_bf16_linear(patch_16, d_pix, N, d_x);
        else           run_fp8_linear(patch_embed, d_pix, N, d_x);
        {
            int n_el = N * 1152;
            void* args[3] = {&d_x, &d_pos, &n_el};
            DRCK(cuLaunchKernel(fn_add_vec, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 2. 27 ViT blocks
        const bool dbg = getenv("SCORIA_VISION_DBG") != nullptr;
        auto pr4 = [&](const char* tag, const float* p) {
            if (!dbg) return;
            CUCK(cudaStreamSynchronize(st));
            float h[4]; CUCK(cudaMemcpy(h, p, 16, cudaMemcpyDeviceToHost));
            fprintf(stderr, "[VIS DBG] %-14s: %.4f %.4f %.4f %.4f\n", tag, h[0], h[1], h[2], h[3]);
        };
        pr4("after_pe", d_x);
        for (int l = 0; l < DEPTH; ++l) {
            auto& b = blk[l];
            // norm1 -> qkv -> rope -> attn -> proj + res
            {
                void* args[4] = {&d_x, &b.norm1.w, &b.norm1.b, &d_xn};
                DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            if (l == 0) pr4("b0_ln1", d_xn);
            if (mode == 0)      run_bf16_linear(b.qkv_16, d_xn, N, d_qkv);
            else if (mode == 2) run_nvfp4_linear(b.qkv_f4, d_xn, N, d_qkv);
            else                run_fp8_linear(b.qkv_f8, d_xn, N, d_qkv);
            if (l == 0) pr4("b0_qkv", d_qkv);
            {
                void* args[6] = {&d_qkv, &d_cos, &d_sin, &d_Q, &d_K, &d_V};
                DRCK(cuLaunchKernel(fn_rope_split, 16, N, 1, 72, 1, 1, 0, st, args, nullptr));
            }
            for (int img = 0; img < n_img; ++img) {
                int off = cu_seqlens[img], len = cu_seqlens[img + 1] - off;
                void* args[6] = {&d_Q, &d_K, &d_V, &d_att, &off, &len};
                DRCK(cuLaunchKernel(fn_attn, 16, (len + 15) / 16, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            if (l == 0) pr4("b0_att", d_att);
            if (mode == 0)      run_bf16_linear(b.proj_16, d_att, N, d_x, d_x);
            else if (mode == 2) run_nvfp4_linear(b.proj_f4, d_att, N, d_x, d_x);
            else                run_fp8_linear(b.proj_f8, d_att, N, d_x, d_x);
            if (l == 0) pr4("b0_after_attn", d_x);

            // norm2 -> fc1 -> gelu_tanh -> fc2 + res
            {
                void* args[4] = {&d_x, &b.norm2.w, &b.norm2.b, &d_xn};
                DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            if (mode == 0)      run_bf16_linear(b.fc1_16, d_xn, N, d_mlp);
            else if (mode == 2) run_nvfp4_linear(b.fc1_f4, d_xn, N, d_mlp);
            else                run_fp8_linear(b.fc1_f8, d_xn, N, d_mlp);
            {
                int n_el = N * 4304;
                void* args[2] = {&d_mlp, &n_el};
                DRCK(cuLaunchKernel(fn_gelu_tanh, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            if (mode == 0)      run_bf16_linear(b.fc2_16, d_mlp, N, d_x, d_x);
            else if (mode == 2) run_nvfp4_linear(b.fc2_f4, d_mlp, N, d_x, d_x);
            else                run_fp8_linear(b.fc2_f8, d_mlp, N, d_x, d_x);
            if (l == 0) pr4("b0_out", d_x);
            if (l == 26) pr4("b26_out", d_x);
        }

        // 3. Merger: norm(1152) -> reshape [N/4, 4608] -> fc1(4608->4608) -> gelu -> fc2(4608->2048)
        {
            void* args[4] = {&d_x, &merger_norm.w, &merger_norm.b, &d_xn};
            DRCK(cuLaunchKernel(fn_ln, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        int Nm = N / 4;
        if (mode == 0) run_bf16_linear(merger_fc1_16, d_xn, Nm, d_m1);
        else           run_fp8_linear(merger_fc1, d_xn, Nm, d_m1);
        {
            int n_el = Nm * 4608;
            void* args[2] = {&d_m1, &n_el};
            DRCK(cuLaunchKernel(fn_gelu_exact, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        if (mode == 0) run_bf16_linear(merger_fc2_16, d_m1, Nm, d_out);
        else           run_fp8_linear(merger_fc2, d_m1, Nm, d_out);

        CUCK(cudaMemcpyAsync(out, d_out, (size_t)Nm * 2048 * 4, cudaMemcpyDeviceToHost, st));
        CUCK(cudaStreamSynchronize(st));
    }
};

}  // namespace

extern "C" {

void* scoria_vision_create(int mode) {
    try {
        auto* ctx = new VisionCtx();
        ctx->mode = mode; // 0 = BF16, 1 = FP8, 2 = NVFP4
        CUCK(cudaSetDevice(0));
        CUCK(cudaFree(0));
        DRCK(cuCtxGetCurrent(&ctx->cu_ctx));
        CUCK(cudaStreamCreate(&ctx->st));
        LTCK(cublasLtCreate(&ctx->lt));
        CUCK(cudaMalloc(&ctx->lt_ws, ctx->lt_ws_bytes));

        // Compile NVRTC kernels
        {
            nvrtcProgram prog;
            if (nvrtcCreateProgram(&prog, kVisionNvrtcSrc, "vision.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
                throw std::runtime_error("nvrtcCreateProgram failed");
            const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
            if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
                size_t ls = 0; nvrtcGetProgramLogSize(prog, &ls);
                std::string log(ls, '\0'); nvrtcGetProgramLog(prog, log.data());
                nvrtcDestroyProgram(&prog);
                throw std::runtime_error("vision NVRTC failed:\n" + log);
            }
            size_t ps = 0; nvrtcGetPTXSize(prog, &ps);
            std::string ptx(ps, '\0'); nvrtcGetPTX(prog, ptx.data());
            nvrtcDestroyProgram(&prog);
            DRCK(cuModuleLoadDataEx(&ctx->mod_nvrtc, ptx.c_str(), 0, nullptr, nullptr));
        }
        // Load PTX 8.7 NVFP4 dense GEMM kernel
        {
            char errlog[4096] = {};
            CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
            void* vals[2] = {errlog, (void*)(size_t)sizeof(errlog)};
            if (cuModuleLoadDataEx(&ctx->mod_ptx, kNvfp4DensePtx, 2, opts, vals) != CUDA_SUCCESS)
                throw std::runtime_error(std::string("vision PTX 8.7 JIT failed: ") + errlog);
        }
        auto gf = [&](CUmodule m, const char* nm) { CUfunction f; DRCK(cuModuleGetFunction(&f, m, nm)); return f; };
        ctx->fn_f32_to_bf16 = gf(ctx->mod_nvrtc, "f32_to_bf16");
        ctx->fn_bf16_ep     = gf(ctx->mod_nvrtc, "bf16_epilogue");
        ctx->fn_quant_fp8   = gf(ctx->mod_nvrtc, "quant_fp8_row");
        ctx->fn_fp8_ep      = gf(ctx->mod_nvrtc, "fp8_epilogue");
        ctx->fn_quant_nvfp4 = gf(ctx->mod_nvrtc, "quant_nvfp4_pad");
        ctx->fn_add_vec     = gf(ctx->mod_nvrtc, "add_vec");
        ctx->fn_ln          = gf(ctx->mod_nvrtc, "layernorm_1152");
        ctx->fn_gelu_tanh   = gf(ctx->mod_nvrtc, "gelu_tanh_inplace");
        ctx->fn_gelu_exact  = gf(ctx->mod_nvrtc, "gelu_exact_inplace");
        ctx->fn_rope_split  = gf(ctx->mod_nvrtc, "vision_rope_split");
        ctx->fn_attn        = gf(ctx->mod_nvrtc, "vision_attn");
        ctx->fn_nvfp4_gemm  = gf(ctx->mod_ptx,   "nvfp4_dense_gemm");
        return ctx;
    } catch (const std::exception& e) {
        fprintf(stderr, "scoria_vision_create error: %s\n", e.what());
        return nullptr;
    }
}

void scoria_vision_trim_scratch(void* p) {
    if (p) static_cast<VisionCtx*>(p)->trim_scratch();
}

void scoria_vision_destroy(void* p) {
    auto* ctx = static_cast<VisionCtx*>(p);
    if (!ctx) return;
    cuCtxSetCurrent(ctx->cu_ctx);
    ctx->trim_scratch();
    auto fp = [](auto*& q) { if (q) { cudaFree(q); q = nullptr; } };
    auto flin = [&](BF16Linear& f16, FP8Linear& f8, NVFP4Linear& f4) {
        fp(f16.w); fp(f8.w); fp(f8.sw); fp(f4.w); fp(f4.sw);
        if (f16.bias) { cudaFree(f16.bias); f16.bias = f8.bias = f4.bias = nullptr; }
    };
    NVFP4Linear dummy;
    flin(ctx->patch_16, ctx->patch_embed, dummy);
    flin(ctx->merger_fc1_16, ctx->merger_fc1, dummy);
    flin(ctx->merger_fc2_16, ctx->merger_fc2, dummy);
    fp(ctx->merger_norm.w); fp(ctx->merger_norm.b);
    for (int l = 0; l < VisionCtx::DEPTH; ++l) {
        auto& b = ctx->blk[l];
        fp(b.norm1.w); fp(b.norm1.b); fp(b.norm2.w); fp(b.norm2.b);
        flin(b.qkv_16, b.qkv_f8, b.qkv_f4);
        flin(b.proj_16, b.proj_f8, b.proj_f4);
        flin(b.fc1_16, b.fc1_f8, b.fc1_f4);
        flin(b.fc2_16, b.fc2_f8, b.fc2_f4);
    }
    fp(ctx->lt_ws);
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    if (ctx->st) cudaStreamDestroy(ctx->st);
    if (ctx->mod_nvrtc) cuModuleUnload(ctx->mod_nvrtc);
    if (ctx->mod_ptx) cuModuleUnload(ctx->mod_ptx);
    delete ctx;
}

int scoria_vision_load_bf16(void* p, const char* name_c, const uint16_t* data, int n0, int n1) {
    try {
        auto* ctx = static_cast<VisionCtx*>(p);
        cuCtxSetCurrent(ctx->cu_ctx);
        std::string nm(name_c);
        auto set_lin = [&](BF16Linear& f16, FP8Linear& f8, NVFP4Linear& f4, bool is_bias, bool allow_nvfp4) {
            if (is_bias) {
                float* b = ctx->upload_bf16_as_f32(data, n0);
                f16.bias = b; f8.bias = b; f4.bias = b;
            } else if (ctx->mode == 0) {
                float* old_b = f16.bias;
                f16 = BF16Linear{cdupload(data, (size_t)n0 * n1), old_b, n0, n1};
            } else if (allow_nvfp4 && ctx->mode == 2) {
                float* old_b = f4.bias;
                f4 = ctx->upload_nvfp4(data, n0, n1);
                f4.bias = old_b;
            } else {
                float* old_b = f8.bias;
                f8 = ctx->upload_fp8(data, n0, n1);
                f8.bias = old_b;
            }
        };
        if (nm == "model.visual.patch_embed.proj.weight") {
            NVFP4Linear dummy; set_lin(ctx->patch_16, ctx->patch_embed, dummy, false, false);
        } else if (nm == "model.visual.patch_embed.proj.bias") {
            NVFP4Linear dummy; set_lin(ctx->patch_16, ctx->patch_embed, dummy, true, false);
        } else if (nm == "model.visual.merger.norm.weight") {
            ctx->merger_norm.w = ctx->upload_bf16_as_f32(data, n0);
        } else if (nm == "model.visual.merger.norm.bias") {
            ctx->merger_norm.b = ctx->upload_bf16_as_f32(data, n0);
        } else if (nm == "model.visual.merger.linear_fc1.weight") {
            NVFP4Linear dummy; set_lin(ctx->merger_fc1_16, ctx->merger_fc1, dummy, false, false);
        } else if (nm == "model.visual.merger.linear_fc1.bias") {
            NVFP4Linear dummy; set_lin(ctx->merger_fc1_16, ctx->merger_fc1, dummy, true, false);
        } else if (nm == "model.visual.merger.linear_fc2.weight") {
            NVFP4Linear dummy; set_lin(ctx->merger_fc2_16, ctx->merger_fc2, dummy, false, false);
        } else if (nm == "model.visual.merger.linear_fc2.bias") {
            NVFP4Linear dummy; set_lin(ctx->merger_fc2_16, ctx->merger_fc2, dummy, true, false);
        } else if (nm.rfind("model.visual.blocks.", 0) == 0) {
            size_t dot = nm.find('.', 20);
            int l = std::stoi(nm.substr(20, dot - 20));
            std::string rest = nm.substr(dot + 1);
            auto& b = ctx->blk[l];
            if (rest == "norm1.weight") b.norm1.w = ctx->upload_bf16_as_f32(data, n0);
            else if (rest == "norm1.bias") b.norm1.b = ctx->upload_bf16_as_f32(data, n0);
            else if (rest == "norm2.weight") b.norm2.w = ctx->upload_bf16_as_f32(data, n0);
            else if (rest == "norm2.bias") b.norm2.b = ctx->upload_bf16_as_f32(data, n0);
            else if (rest == "attn.qkv.weight") set_lin(b.qkv_16, b.qkv_f8, b.qkv_f4, false, true);
            else if (rest == "attn.qkv.bias")   set_lin(b.qkv_16, b.qkv_f8, b.qkv_f4, true,  true);
            else if (rest == "attn.proj.weight") set_lin(b.proj_16, b.proj_f8, b.proj_f4, false, true);
            else if (rest == "attn.proj.bias")   set_lin(b.proj_16, b.proj_f8, b.proj_f4, true,  true);
            else if (rest == "mlp.linear_fc1.weight") set_lin(b.fc1_16, b.fc1_f8, b.fc1_f4, false, true);
            else if (rest == "mlp.linear_fc1.bias")   set_lin(b.fc1_16, b.fc1_f8, b.fc1_f4, true,  true);
            else if (rest == "mlp.linear_fc2.weight") set_lin(b.fc2_16, b.fc2_f8, b.fc2_f4, false, true);
            else if (rest == "mlp.linear_fc2.bias")   set_lin(b.fc2_16, b.fc2_f8, b.fc2_f4, true,  true);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "scoria_vision_load_bf16(%s) error: %s\n", name_c, e.what());
        return -1;
    }
}

int scoria_vision_forward(void* p, int N, int n_img,
                          const float* pixels, const float* pos_emb,
                          const float* cos_h, const float* sin_h,
                          const int* cu_seqlens, float* out) {
    try {
        static_cast<VisionCtx*>(p)->forward(N, n_img, pixels, pos_emb, cos_h, sin_h, cu_seqlens, out);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "scoria_vision_forward error: %s\n", e.what());
        return -1;
    }
}

}  // extern "C"
