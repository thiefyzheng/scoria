// Standalone RTX 5060M (Blackwell sm_120) Vision Encoder for NemoChonk Nano (Mistral 5 Nano).
// Compiled as a plain C++20 shared library (libscoria_nano_vision_5060m.so) with
// zero nvcc and zero llama.cpp / libmtmd.so dependencies:
//   - Shared pure-CPU GGUF mmproj parser & bicubic_opencv preprocessor (nano_vision_preproc.h)
//   - NVRTC for RMSNorm, Pixtral 2D RoPE (interleave_freq=true), tiled FlashAttention,
//     SwiGLU, tanh GELU, 2D unfold patch merger, [IMG_BREAK] insertion, and FP8/BF16 epilogues
//   - cuBLASLt FP8 E4M3 (default, ~1.7 GiB weights) or BF16 Tensor Cores (~3.3 GiB weights)
#include "nano_vision_preproc.h"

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

using namespace scoria::nano_vis;

thread_local std::string g_error;

#define CUCK(e) do { cudaError_t _r = (e); if (_r != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(_r)); } while (0)
#define DRCK(e) do { CUresult _r = (e); if (_r != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(_r, &s); throw std::runtime_error(std::string("CU: ") + (s ? s : "?")); } } while (0)
#define LTCK(e) do { cublasStatus_t _r = (e); if (_r != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLASLt error " + std::to_string(static_cast<int>(_r))); } while (0)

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

// ---- NVRTC CUDA C++ kernels for NemoChonk Nano Pixtral Vision Transformer ----
static const char* kNanoNvrtcSrc = R"CUDA(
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

// RMSNorm over arbitrary row width D: Grid N, Block 256
__global__ void rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ y, int D, float eps) {
    __shared__ float sq_sm[8];
    int m = blockIdx.x, t = threadIdx.x;
    const float* xm = x + (size_t)m * D;
    float* ym = y + (size_t)m * D;
    float sq = 0.f;
    for (int i = t; i < D; i += 256) {
        float v = xm[i];
        sq += v * v;
    }
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    if ((t & 31) == 0) sq_sm[t >> 5] = sq;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < 8; ++k) tot += sq_sm[k];
    float inv = rsqrtf(tot / (float)D + eps);
    for (int i = t; i < D; i += 256) {
        ym[i] = xm[i] * inv * w[i];
    }
}

// Pixtral 2D RoPE matching llama.cpp build_rope_2d(..., interleave_freq=true):
//   - First half [0 .. d_head/2): pos_h with even powers -4p / d_head
//   - Second half [d_head/2 .. d_head): pos_w with odd powers -(4p+2) / d_head
//   - Adjacent pairs (2p, 2p+1) (GGML_ROPE_TYPE_NORMAL)
// Splits fused qkv[N, 3, H, d_head] -> Q, K, V [N, H, d_head].
// Grid: (H, N), Block: d_head / 2
__global__ void pixtral_rope_split(const float* __restrict__ qkv,
                                   const int32_t* __restrict__ pos_h,
                                   const int32_t* __restrict__ pos_w,
                                   float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V,
                                   int H, int d_head, float theta) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int p = threadIdx.x;
    int pairs_per_half = d_head >> 2;
    int is_w = p >= pairs_per_half;
    int idx = is_w ? (p - pairs_per_half) : p;
    float exp_num = is_w ? -(4.f * (float)idx + 2.f) : -(4.f * (float)idx);
    float freq = powf(theta, exp_num / (float)d_head);
    float pos = (float)(is_w ? pos_w[m] : pos_h[m]);
    float s, c;
    __sincosf(pos * freq, &s, &c);

    int D = H * d_head;
    int d0 = p * 2;
    const float* base = qkv + (size_t)m * (3 * D) + h * d_head + d0;
    float q0 = base[0],         q1 = base[1];
    float k0 = base[D],         k1 = base[D + 1];
    float v0 = base[2 * D],     v1 = base[2 * D + 1];

    size_t out_idx = ((size_t)m * H + h) * d_head + d0;
    Q[out_idx]     = q0 * c - q1 * s;
    Q[out_idx + 1] = q0 * s + q1 * c;
    K[out_idx]     = k0 * c - k1 * s;
    K[out_idx + 1] = k0 * s + k1 * c;
    V[out_idx]     = v0;
    V[out_idx + 1] = v1;
}

// Tiled Bidirectional FlashAttention for Pixtral ViT with d_head=128 (8 dims/thread, exact).
// Grid: (H, (N + 15) / 16), Block: 256 (16 queries x 16 threads/query, 32-key shared tiles = 32 KiB).
__global__ void pixtral_attn_d128(const float* __restrict__ Q, const float* __restrict__ K,
                                  const float* __restrict__ V, float* __restrict__ O, int N, int H) {
    __shared__ float sK[32][128], sV[32][128];
    int h = blockIdx.x;
    int q_pos = blockIdx.y * 16 + (threadIdx.x >> 4);
    int lane16 = threadIdx.x & 15;
    int t = threadIdx.x;
    bool q_valid = (q_pos < N);
    const float scale = 0.0883883476f; // 1 / sqrt(128)
    int D = H * 128;

    float qv[8], av[8];
    const float* qp = Q + (size_t)(q_valid ? q_pos : 0) * D + h * 128;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        qv[r] = q_valid ? qp[lane16 + r * 16] * scale : 0.f;
        av[r] = 0.f;
    }
    float mx = -1e30f, l = 0.f;

    for (int k0 = 0; k0 < N; k0 += 32) {
        int tlen = (k0 + 32 <= N) ? 32 : (N - k0);
        int tot = tlen * 128;
        for (int idx = t; idx < tot; idx += 256) {
            int j = idx >> 7;
            int d = idx & 127;
            size_t kv_off = (size_t)(k0 + j) * D + h * 128 + d;
            sK[j][d] = K[kv_off];
            sV[j][d] = V[kv_off];
        }
        __syncthreads();
        if (q_valid) {
            for (int j = 0; j < tlen; ++j) {
                float dot = qv[0] * sK[j][lane16]       + qv[1] * sK[j][lane16 + 16] +
                            qv[2] * sK[j][lane16 + 32]  + qv[3] * sK[j][lane16 + 48] +
                            qv[4] * sK[j][lane16 + 64]  + qv[5] * sK[j][lane16 + 80] +
                            qv[6] * sK[j][lane16 + 96]  + qv[7] * sK[j][lane16 + 112];
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float mn = fmaxf(mx, dot);
                float sc = __expf(mx - mn);
                float p  = __expf(dot - mn);
                l = l * sc + p;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    av[r] = av[r] * sc + p * sV[j][lane16 + r * 16];
                }
                mx = mn;
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        float inv_l = 1.f / l;
        float* op = O + (size_t)q_pos * D + h * 128;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            op[lane16 + r * 16] = av[r] * inv_l;
        }
    }
}

// Generic fallback bidirectional FlashAttention for arbitrary d_head.
// Grid: (H, N), Block: 64
__global__ void pixtral_attn_generic(const float* __restrict__ Q, const float* __restrict__ K,
                                     const float* __restrict__ V, float* __restrict__ O,
                                     int N, int H, int d_head) {
    int h = blockIdx.x;
    int q_pos = blockIdx.y;
    int t = threadIdx.x;
    int D = H * d_head;
    float scale = rsqrtf((float)d_head);
    const float* qp = Q + (size_t)q_pos * D + h * d_head;
    float* op = O + (size_t)q_pos * D + h * d_head;
    float mx = -1e30f, l = 0.f;
    for (int d = t; d < d_head; d += 64) op[d] = 0.f;
    __syncthreads();
    for (int j = 0; j < N; ++j) {
        const float* kp = K + (size_t)j * D + h * d_head;
        const float* vp = V + (size_t)j * D + h * d_head;
        float dot = 0.f;
        for (int d = t; d < d_head; d += 64) dot += qp[d] * kp[d];
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
        __shared__ float warp_dot[2];
        if ((t & 31) == 0) warp_dot[t >> 5] = dot;
        __syncthreads();
        float s = (warp_dot[0] + warp_dot[1]) * scale;
        float mn = fmaxf(mx, s);
        float sc = __expf(mx - mn);
        float p  = __expf(s - mn);
        l = l * sc + p;
        for (int d = t; d < d_head; d += 64) op[d] = op[d] * sc + p * vp[d];
        mx = mn;
        __syncthreads();
    }
    float inv_l = 1.f / l;
    for (int d = t; d < d_head; d += 64) op[d] *= inv_l;
}

__global__ void swiglu_mul_inplace(float* __restrict__ gate, const float* __restrict__ up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    gate[i] = (g / (1.f + __expf(-g))) * up[i];
}

__global__ void gelu_tanh_inplace(float* __restrict__ x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

// Matching torch.nn.functional.unfold / ggml_im2col in llama.cpp pixtral.cpp:
//   out[(oy * p_x + ox) * (D * m2) + c * m2 + ky * n_merge + kx]
//     = in[((oy * n_merge + ky) * grid_w + (ox * n_merge + kx)) * D + c]
// Grid: ((D + 255) / 256, p_x * p_y), Block: 256
__global__ void pixtral_unfold_2d(const float* __restrict__ in, float* __restrict__ out,
                                  int grid_w, int p_x, int p_y, int D, int n_merge) {
    int o = blockIdx.y;
    int c = blockIdx.x * 256 + threadIdx.x;
    if (o >= p_x * p_y || c >= D) return;
    int oy = o / p_x;
    int ox = o - oy * p_x;
    int m2 = n_merge * n_merge;
    float* dst = out + (size_t)o * (D * m2) + (size_t)c * m2;
    for (int ky = 0; ky < n_merge; ++ky) {
        int iy = oy * n_merge + ky;
        for (int kx = 0; kx < n_merge; ++kx) {
            int ix = ox * n_merge + kx;
            dst[ky * n_merge + kx] = in[((size_t)iy * grid_w + ix) * D + c];
        }
    }
}

// Insert [IMG_BREAK] row between image rows.
// Grid: ((width + 255) / 256, p_x * p_y + p_y - 1), Block: 256
__global__ void pixtral_insert_img_break(const float* __restrict__ proj,
                                         const float* __restrict__ img_break,
                                         float* __restrict__ out,
                                         int p_x, int p_y, int width) {
    int r = blockIdx.y;
    int d = blockIdx.x * 256 + threadIdx.x;
    int n_out = p_x * p_y + p_y - 1;
    if (r >= n_out || d >= width) return;
    int stride = p_x + 1;
    int oy = r / stride;
    int ox = r - oy * stride;
    if (ox == p_x) {
        out[(size_t)r * width + d] = img_break[d];
    } else {
        out[(size_t)r * width + d] = proj[(size_t)(oy * p_x + ox) * width + d];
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

struct NanoBlock {
    float* ln1_w = nullptr;
    float* ln2_w = nullptr;
    BF16Linear qkv_16, out_16, gate_16, up_16, down_16;
    FP8Linear qkv_f8, out_f8, gate_f8, up_f8, down_f8;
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
    const char* env = std::getenv("SCORIA_NANO_VISION_MODE");
    if (!env || !*env) return 1; // default fp8 (~1.7 GiB weights)
    std::string s(env);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "bf16" || s == "0") return 0;
    if (s == "fp8"  || s == "1") return 1;
    throw std::runtime_error("invalid SCORIA_NANO_VISION_MODE (expected fp8|bf16): " + s);
}

int pick_5060m_device() {
    int ndev = 0;
    CUCK(cudaGetDeviceCount(&ndev));
    if (ndev <= 0) throw std::runtime_error("no CUDA devices available");
    if (const char* env = std::getenv("SCORIA_CUDA_DEVICE")) {
        int idx = std::atoi(env);
        if (idx >= 0 && idx < ndev) return idx;
    }
    for (int i = 0; i < ndev; ++i) {
        cudaDeviceProp prop{};
        CUCK(cudaGetDeviceProperties(&prop, i));
        if (std::string(prop.name).find("RTX 5060") != std::string::npos ||
            std::string(prop.name).find("5060") != std::string::npos) {
            return i;
        }
    }
    if (ndev == 1) return 0;
    throw std::runtime_error("RTX 5060M not found among CUDA devices");
}

} // namespace

struct Encoder {
    NanoHparams hp;
    int mode = 1; // 0 = bf16, 1 = fp8
    int D = 0;
    int n_head = 0;
    int d_head = 0;
    int n_layer = 0;
    int d_ff = 0;
    int patch_size = 14;
    int k_patch_in = 0;
    int k_patch_pad = 0;
    int n_merge = 1;
    int width = 0;
    int mm1_n = 0;
    bool has_pre_ln = false;
    bool has_post_ln = false;
    bool has_merger = false;
    bool has_img_break = false;

    std::vector<float> rows;

    CUcontext cu_ctx = nullptr;
    cudaStream_t st = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 16 * 1024 * 1024;
    std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache;

    CUmodule mod_nvrtc = nullptr;
    CUfunction fn_f32_to_bf16 = nullptr, fn_bf16_ep = nullptr;
    CUfunction fn_quant_fp8 = nullptr, fn_fp8_ep = nullptr;
    CUfunction fn_rmsnorm = nullptr, fn_rope_split = nullptr;
    CUfunction fn_attn_d128 = nullptr, fn_attn_gen = nullptr;
    CUfunction fn_swiglu = nullptr, fn_gelu_tanh = nullptr;
    CUfunction fn_unfold = nullptr, fn_img_break = nullptr;

    float* d_pre_ln = nullptr;
    float* d_post_ln = nullptr;
    float* d_mm_input_norm = nullptr;
    float* d_img_break = nullptr;

    BF16Linear patch_16, merger_16, mm1_16, mm2_16;
    FP8Linear patch_f8, merger_f8, mm1_f8, mm2_f8;
    std::vector<NanoBlock> blk;

    // Dynamic scratch buffers
    int cap_N = 0;
    int cap_tok = 0;
    float *d_pix = nullptr, *d_x = nullptr, *d_xn = nullptr;
    float *d_qkv = nullptr; // sized max(3*D, d_ff); reused as d_gate during FFN
    float *d_up = nullptr;
    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_att = nullptr;
    float *d_merged = nullptr, *d_y_tmp = nullptr, *d_m1 = nullptr, *d_m2 = nullptr, *d_out = nullptr;
    float *d_lt_out = nullptr, *d_sx = nullptr;
    uint16_t* d_x16 = nullptr;
    uint8_t* d_x8 = nullptr;
    int32_t *d_pos_h = nullptr, *d_pos_w = nullptr;

    ~Encoder() {
        if (cu_ctx) cuCtxSetCurrent(cu_ctx);
        trim_scratch();
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto flin = [&](BF16Linear& f16, FP8Linear& f8) {
            fp(f16.w); fp(f8.w); fp(f8.sw);
            if (f16.bias) { cudaFree(f16.bias); f16.bias = f8.bias = nullptr; }
        };
        fp(d_pre_ln); fp(d_post_ln); fp(d_mm_input_norm); fp(d_img_break);
        flin(patch_16, patch_f8);
        flin(merger_16, merger_f8);
        flin(mm1_16, mm1_f8);
        flin(mm2_16, mm2_f8);
        for (auto& b : blk) {
            fp(b.ln1_w); fp(b.ln2_w);
            flin(b.qkv_16, b.qkv_f8);
            flin(b.out_16, b.out_f8);
            flin(b.gate_16, b.gate_f8);
            flin(b.up_16, b.up_f8);
            flin(b.down_16, b.down_f8);
        }
        fp(lt_ws);
        if (lt) cublasLtDestroy(lt);
        if (st) cudaStreamDestroy(st);
        if (mod_nvrtc) cuModuleUnload(mod_nvrtc);
    }

    void trim_scratch() {
        if (!cap_N && !cap_tok) return;
        if (cu_ctx) cuCtxSetCurrent(cu_ctx);
        auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fp(d_pix); fp(d_x); fp(d_xn); fp(d_qkv); fp(d_up);
        fp(d_Q); fp(d_K); fp(d_V); fp(d_att);
        fp(d_merged); fp(d_y_tmp); fp(d_m1); fp(d_m2); fp(d_out);
        fp(d_lt_out); fp(d_sx);
        fp(d_x16); fp(d_x8);
        fp(d_pos_h); fp(d_pos_w);
        cap_N = 0;
        cap_tok = 0;
    }

    void ensure_scratch(int N, int n_tok, int n_out) {
        if (N <= cap_N && n_tok <= cap_tok) return;
        trim_scratch();
        const int np = (N + 15) & ~15;
        const int tp = (n_tok + 15) & ~15;
        const int op = (n_out + 15) & ~15;
        const int m2 = n_merge * n_merge;
        const int qkv_or_ff = std::max(3 * D, d_ff);
        const size_t lt_elems = std::max({
            static_cast<size_t>(np) * qkv_or_ff,
            static_cast<size_t>(tp) * std::max({D * m2, mm1_n, width}),
        });
        const size_t x_elems = std::max({
            static_cast<size_t>(np) * std::max({k_patch_pad, D, d_ff}),
            static_cast<size_t>(tp) * std::max({D * m2, mm1_n, width}),
        });

        d_pix    = cdalloc<float>(static_cast<size_t>(np) * k_patch_pad);
        d_x      = cdalloc<float>(static_cast<size_t>(np) * D);
        d_xn     = cdalloc<float>(static_cast<size_t>(np) * D);
        d_qkv    = cdalloc<float>(static_cast<size_t>(np) * qkv_or_ff);
        d_up     = cdalloc<float>(static_cast<size_t>(np) * d_ff);
        d_Q      = cdalloc<float>(static_cast<size_t>(np) * D);
        d_K      = cdalloc<float>(static_cast<size_t>(np) * D);
        d_V      = cdalloc<float>(static_cast<size_t>(np) * D);
        d_att    = cdalloc<float>(static_cast<size_t>(np) * D);
        if (has_merger) {
            d_merged = cdalloc<float>(static_cast<size_t>(tp) * D * m2);
            d_y_tmp  = cdalloc<float>(static_cast<size_t>(tp) * D);
        }
        d_m1     = cdalloc<float>(static_cast<size_t>(tp) * mm1_n);
        d_m2     = cdalloc<float>(static_cast<size_t>(tp) * width);
        if (has_img_break) {
            d_out = cdalloc<float>(static_cast<size_t>(op) * width);
        }
        d_lt_out = cdalloc<float>(lt_elems);
        d_sx     = cdalloc<float>(np);
        d_x16    = (mode == 0) ? cdalloc<uint16_t>(x_elems) : nullptr;
        d_x8     = (mode == 1) ? cdalloc<uint8_t>(x_elems) : nullptr;
        d_pos_h  = cdalloc<int32_t>(np);
        d_pos_w  = cdalloc<int32_t>(np);
        cap_N = np;
        cap_tok = tp;
    }

    FP8Linear upload_fp8_rows(const float* src, int N_out, int K_in, int K_pad) {
        std::vector<uint8_t> w(static_cast<size_t>(N_out) * K_pad, 0);
        std::vector<float> sw(static_cast<size_t>(N_out));
        for (int n = 0; n < N_out; ++n) {
            const float* row = src + static_cast<size_t>(n) * K_in;
            float am = 0.f;
            for (int k = 0; k < K_in; ++k) am = std::max(am, fabsf(row[k]));
            float s = am > 0.f ? am / 448.f : 1.f;
            float inv = 1.f / s;
            sw[static_cast<size_t>(n)] = am > 0.f ? am : 1.f;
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
            for (int k = 0; k < K_in; ++k) dst[k] = f32_to_bf16(row[k]);
        }
        return BF16Linear{cdupload(w.data(), w.size()), nullptr, N_out, K_pad};
    }

    void upload_linear(BF16Linear& f16, FP8Linear& f8,
                       const std::vector<float>& w, int N_out, int K_in, int K_pad,
                       const std::vector<float>* bias) {
        float* d_bias = (bias && !bias->empty()) ? cdupload(bias->data(), bias->size()) : nullptr;
        if (mode == 0) {
            f16 = upload_bf16_rows(w.data(), N_out, K_in, K_pad);
            f16.bias = d_bias;
        } else {
            f8 = upload_fp8_rows(w.data(), N_out, K_in, K_pad);
            f8.bias = d_bias;
        }
    }

    void load_from_gguf(const std::string& path) {
        NanoMmprojGguf gguf;
        gguf.open(path);
        hp = gguf.hparams;
        if (hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_embd % hp.n_head != 0 || hp.n_layer <= 0 || hp.patch_size <= 0)
            throw std::runtime_error("invalid Nano mmproj hyperparameters");
        if (!hp.use_silu)
            throw std::runtime_error("unsupported non-SiLU Pixtral FFN activation in Nano mmproj");

        D = hp.n_embd;
        n_head = hp.n_head;
        d_head = D / n_head;
        n_layer = hp.n_layer;
        d_ff = hp.n_ff;
        patch_size = hp.patch_size;
        k_patch_in = 3 * patch_size * patch_size;
        k_patch_pad = (k_patch_in + 15) & ~15;

        auto load_opt_bias = [&](const std::string& name) -> std::vector<float> {
            return gguf.has(name) ? gguf.dequant_f32(name) : std::vector<float>{};
        };

        // Patch embedding
        {
            const auto& tp = gguf.require("v.patch_embd.weight");
            if (tp.numel() != static_cast<int64_t>(D) * k_patch_in)
                throw std::runtime_error("unexpected v.patch_embd.weight size");
            auto wp = gguf.dequant_f32(tp);
            auto bp = load_opt_bias("v.patch_embd.bias");
            upload_linear(patch_16, patch_f8, wp, D, k_patch_in, k_patch_pad, &bp);
        }

        if (gguf.has("v.pre_ln.weight")) {
            auto w = gguf.dequant_f32("v.pre_ln.weight");
            d_pre_ln = cdupload(w.data(), w.size());
            has_pre_ln = true;
        }
        if (gguf.has("v.post_ln.weight")) {
            auto w = gguf.dequant_f32("v.post_ln.weight");
            d_post_ln = cdupload(w.data(), w.size());
            has_post_ln = true;
        }

        blk.resize(static_cast<size_t>(n_layer));
        std::vector<float> qkv_w(static_cast<size_t>(3 * D) * D);
        std::vector<float> qkv_b;
        for (int l = 0; l < n_layer; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto& b = blk[static_cast<size_t>(l)];

            auto ln1 = gguf.dequant_f32(p + "ln1.weight");
            auto ln2 = gguf.dequant_f32(p + "ln2.weight");
            b.ln1_w = cdupload(ln1.data(), ln1.size());
            b.ln2_w = cdupload(ln2.data(), ln2.size());

            auto qw = gguf.dequant_f32(p + "attn_q.weight");
            auto kw = gguf.dequant_f32(p + "attn_k.weight");
            auto vw = gguf.dequant_f32(p + "attn_v.weight");
            const size_t qsz = static_cast<size_t>(D) * D;
            std::memcpy(qkv_w.data(),           qw.data(), qsz * 4);
            std::memcpy(qkv_w.data() + qsz,     kw.data(), qsz * 4);
            std::memcpy(qkv_w.data() + qsz * 2, vw.data(), qsz * 4);

            qkv_b.clear();
            if (gguf.has(p + "attn_q.bias") || gguf.has(p + "attn_k.bias") || gguf.has(p + "attn_v.bias")) {
                qkv_b.assign(static_cast<size_t>(3 * D), 0.f);
                auto qb = load_opt_bias(p + "attn_q.bias");
                auto kb = load_opt_bias(p + "attn_k.bias");
                auto vb = load_opt_bias(p + "attn_v.bias");
                if (!qb.empty()) std::memcpy(qkv_b.data(), qb.data(), static_cast<size_t>(D) * 4);
                if (!kb.empty()) std::memcpy(qkv_b.data() + D, kb.data(), static_cast<size_t>(D) * 4);
                if (!vb.empty()) std::memcpy(qkv_b.data() + 2 * D, vb.data(), static_cast<size_t>(D) * 4);
            }
            upload_linear(b.qkv_16, b.qkv_f8, qkv_w, 3 * D, D, D, &qkv_b);

            auto ow = gguf.dequant_f32(p + "attn_out.weight");
            auto ob = load_opt_bias(p + "attn_out.bias");
            upload_linear(b.out_16, b.out_f8, ow, D, D, D, &ob);

            auto gw = gguf.dequant_f32(p + "ffn_gate.weight");
            auto gb = load_opt_bias(p + "ffn_gate.bias");
            upload_linear(b.gate_16, b.gate_f8, gw, d_ff, D, D, &gb);

            auto uw = gguf.dequant_f32(p + "ffn_up.weight");
            auto ub = load_opt_bias(p + "ffn_up.bias");
            upload_linear(b.up_16, b.up_f8, uw, d_ff, D, D, &ub);

            auto dw = gguf.dequant_f32(p + "ffn_down.weight");
            auto db = load_opt_bias(p + "ffn_down.bias");
            upload_linear(b.down_16, b.down_f8, dw, D, d_ff, d_ff, &db);
        }

        if (gguf.has("mm.patch_merger.weight")) {
            has_merger = true;
            n_merge = std::max(1, hp.spatial_merge_size);
            auto inw = gguf.dequant_f32("mm.input_norm.weight");
            d_mm_input_norm = cdupload(inw.data(), inw.size());
            auto mw = gguf.dequant_f32("mm.patch_merger.weight");
            auto mb = load_opt_bias("mm.patch_merger.bias");
            upload_linear(merger_16, merger_f8, mw, D, D * n_merge * n_merge, D * n_merge * n_merge, &mb);
        }

        {
            const auto& t1 = gguf.require("mm.1.weight");
            int k1 = static_cast<int>(t1.ne.at(0));
            mm1_n = static_cast<int>(t1.ne.at(1));
            auto w1 = gguf.dequant_f32(t1);
            auto b1 = load_opt_bias("mm.1.bias");
            upload_linear(mm1_16, mm1_f8, w1, mm1_n, k1, k1, &b1);
        }
        {
            const auto& t2 = gguf.require("mm.2.weight");
            int k2 = static_cast<int>(t2.ne.at(0));
            width = static_cast<int>(t2.ne.at(1));
            if (k2 != mm1_n) throw std::runtime_error("unexpected mm.1/mm.2 shapes");
            auto w2 = gguf.dequant_f32(t2);
            auto b2 = load_opt_bias("mm.2.bias");
            upload_linear(mm2_16, mm2_f8, w2, width, k2, k2, &b2);
        }
        if (gguf.has("v.token_embd.img_break")) {
            auto ib = gguf.dequant_f32("v.token_embd.img_break");
            if (static_cast<int>(ib.size()) != width)
                throw std::runtime_error("unexpected v.token_embd.img_break size");
            d_img_break = cdupload(ib.data(), ib.size());
            has_img_break = true;
        }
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
        if (!found) throw std::runtime_error("Nano vision cuBLASLt: no algo found");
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

    void run_linear(const BF16Linear& f16, const FP8Linear& f8,
                    const float* X, int M, float* Y, const float* res = nullptr) {
        if (mode == 0) run_bf16_linear(f16, X, M, Y, res);
        else           run_fp8_linear(f8, X, M, Y, res);
    }

    void encode(int img_w, int img_h, const uint8_t* rgb, int* n_out_ptr) {
        if (img_w <= 0 || img_h <= 0 || !rgb || !n_out_ptr)
            throw std::runtime_error("invalid arguments to nano_vision_encode");

        const ImageSize target = pixtral_target_size(img_w, img_h, hp);
        const int grid_w = target.width / patch_size;
        const int grid_h = target.height / patch_size;
        const int N = grid_w * grid_h;
        const int p_x = grid_w / n_merge;
        const int p_y = grid_h / n_merge;
        const int n_tok = has_merger ? (p_x * p_y) : N;
        const int n_out = has_img_break ? (p_x * p_y + p_y - 1) : n_tok;

        std::vector<float> img_chw(static_cast<size_t>(3) * target.width * target.height);
        resize_bicubic_opencv(rgb, img_w, img_h, target.width, target.height,
                              img_chw.data(), hp.image_mean, hp.image_std);

        std::vector<float> patches(static_cast<size_t>(N) * k_patch_pad);
        extract_patches(img_chw.data(), grid_w, grid_h, patch_size, k_patch_pad, patches.data());

        std::vector<int32_t> pos_h, pos_w;
        build_pos_hw(grid_w, grid_h, pos_h, pos_w);

        cuCtxSetCurrent(cu_ctx);
        ensure_scratch(N, n_tok, n_out);

        CUCK(cudaMemcpyAsync(d_pix, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_pos_h, pos_h.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaMemcpyAsync(d_pos_w, pos_w.data(), static_cast<size_t>(N) * 4, cudaMemcpyHostToDevice, st));

        float eps = hp.layer_norm_eps;
        float theta = hp.rope_theta;

        // 1. Patch embed + optional pre_ln RMSNorm
        run_linear(patch_16, patch_f8, d_pix, N, d_x);
        if (has_pre_ln) {
            void* args[5] = {&d_x, &d_pre_ln, &d_x, &D, &eps};
            DRCK(cuLaunchKernel(fn_rmsnorm, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 2. ViT blocks
        for (int l = 0; l < n_layer; ++l) {
            auto& b = blk[static_cast<size_t>(l)];
            {
                void* args[5] = {&d_x, &b.ln1_w, &d_xn, &D, &eps};
                DRCK(cuLaunchKernel(fn_rmsnorm, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_linear(b.qkv_16, b.qkv_f8, d_xn, N, d_qkv);
            {
                void* args[9] = {&d_qkv, &d_pos_h, &d_pos_w, &d_Q, &d_K, &d_V, &n_head, &d_head, &theta};
                DRCK(cuLaunchKernel(fn_rope_split, n_head, N, 1, d_head / 2, 1, 1, 0, st, args, nullptr));
            }
            if (d_head == 128) {
                int nN = N;
                void* args[6] = {&d_Q, &d_K, &d_V, &d_att, &nN, &n_head};
                DRCK(cuLaunchKernel(fn_attn_d128, n_head, (N + 15) / 16, 1, 256, 1, 1, 0, st, args, nullptr));
            } else {
                int nN = N;
                void* args[7] = {&d_Q, &d_K, &d_V, &d_att, &nN, &n_head, &d_head};
                DRCK(cuLaunchKernel(fn_attn_gen, n_head, N, 1, 64, 1, 1, 0, st, args, nullptr));
            }
            run_linear(b.out_16, b.out_f8, d_att, N, d_x, d_x);

            {
                void* args[5] = {&d_x, &b.ln2_w, &d_xn, &D, &eps};
                DRCK(cuLaunchKernel(fn_rmsnorm, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_linear(b.gate_16, b.gate_f8, d_xn, N, d_qkv);
            run_linear(b.up_16, b.up_f8, d_xn, N, d_up);
            {
                int n_el = N * d_ff;
                void* args[3] = {&d_qkv, &d_up, &n_el};
                DRCK(cuLaunchKernel(fn_swiglu, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_linear(b.down_16, b.down_f8, d_qkv, N, d_x, d_x);
        }

        if (has_post_ln) {
            void* args[5] = {&d_x, &d_post_ln, &d_x, &D, &eps};
            DRCK(cuLaunchKernel(fn_rmsnorm, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 3. Optional patch merger
        float* proj_in = d_x;
        if (has_merger) {
            {
                void* args[5] = {&d_x, &d_mm_input_norm, &d_xn, &D, &eps};
                DRCK(cuLaunchKernel(fn_rmsnorm, N, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            {
                int gw = grid_w, px = p_x, py = p_y, nm = n_merge;
                void* args[7] = {&d_xn, &d_merged, &gw, &px, &py, &D, &nm};
                DRCK(cuLaunchKernel(fn_unfold, (D + 255) / 256, px * py, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            run_linear(merger_16, merger_f8, d_merged, n_tok, d_y_tmp);
            proj_in = d_y_tmp;
        }

        // 4. Projector MLP (mm.1 -> tanh GELU -> mm.2)
        run_linear(mm1_16, mm1_f8, proj_in, n_tok, d_m1);
        {
            int n_el = n_tok * mm1_n;
            void* args[2] = {&d_m1, &n_el};
            DRCK(cuLaunchKernel(fn_gelu_tanh, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        run_linear(mm2_16, mm2_f8, d_m1, n_tok, d_m2);

        // 5. Optional [IMG_BREAK] insertion
        float* final_dev = d_m2;
        if (has_img_break) {
            int px = p_x, py = p_y, w = width;
            void* args[6] = {&d_m2, &d_img_break, &d_out, &px, &py, &w};
            DRCK(cuLaunchKernel(fn_img_break, (w + 255) / 256, n_out, 1, 256, 1, 1, 0, st, args, nullptr));
            final_dev = d_out;
        }

        rows.resize(static_cast<size_t>(n_out) * width);
        CUCK(cudaMemcpyAsync(rows.data(), final_dev, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CUCK(cudaStreamSynchronize(st));
        *n_out_ptr = n_out;
    }
};

extern "C" const char* nano_vision_error() { return g_error.c_str(); }
extern "C" void nano_vision_free(Encoder* e) { delete e; }
extern "C" void nano_vision_trim_scratch(Encoder* e) {
    if (e) e->trim_scratch();
}

// Pure-CPU NVRTC compilation check (NO cuInit, NO cudaSetDevice, NO GPU access).
extern "C" int nano_vision_5060m_check_nvrtc(char* err_buf, int err_cap) {
    auto write_err = [&](const std::string& msg) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, static_cast<size_t>(err_cap), "%s", msg.c_str());
        }
    };
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, kNanoNvrtcSrc, "nano_vision.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
        write_err("nvrtcCreateProgram failed");
        return 1;
    }
    const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
    nvrtcResult res = nvrtcCompileProgram(prog, 2, opts);
    if (res != NVRTC_SUCCESS) {
        size_t ls = 0;
        nvrtcGetProgramLogSize(prog, &ls);
        std::string log(ls, '\0');
        nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        write_err("Nano vision NVRTC failed:\n" + log);
        return 2;
    }
    size_t ps = 0;
    if (nvrtcGetPTXSize(prog, &ps) != NVRTC_SUCCESS || ps == 0) {
        nvrtcDestroyProgram(&prog);
        write_err("Nano vision NVRTC produced empty PTX");
        return 3;
    }
    nvrtcDestroyProgram(&prog);
    return 0;
}

extern "C" Encoder* nano_vision_init(const char* /*target*/, const char* projector, bool gpu, int* width_out) {
    try {
        if (!gpu) {
            throw std::runtime_error("libscoria_nano_vision_5060m.so is CUDA-only; pass --vision-device 5060m/cuda or use libscoria_nano_vision_cpu.so");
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
            if (nvrtcCreateProgram(&prog, kNanoNvrtcSrc, "nano_vision.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
                throw std::runtime_error("nvrtcCreateProgram failed");
            const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
            if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
                size_t ls = 0;
                nvrtcGetProgramLogSize(prog, &ls);
                std::string log(ls, '\0');
                nvrtcGetProgramLog(prog, log.data());
                nvrtcDestroyProgram(&prog);
                throw std::runtime_error("Nano vision NVRTC failed:\n" + log);
            }
            size_t ps = 0;
            nvrtcGetPTXSize(prog, &ps);
            std::string ptx(ps, '\0');
            nvrtcGetPTX(prog, ptx.data());
            nvrtcDestroyProgram(&prog);
            DRCK(cuModuleLoadDataEx(&e->mod_nvrtc, ptx.c_str(), 0, nullptr, nullptr));
        }

        auto gf = [&](const char* nm) {
            CUfunction f;
            DRCK(cuModuleGetFunction(&f, e->mod_nvrtc, nm));
            return f;
        };
        e->fn_f32_to_bf16 = gf("f32_to_bf16");
        e->fn_bf16_ep     = gf("bf16_epilogue");
        e->fn_quant_fp8   = gf("quant_fp8_row");
        e->fn_fp8_ep      = gf("fp8_epilogue");
        e->fn_rmsnorm     = gf("rmsnorm_rows");
        e->fn_rope_split  = gf("pixtral_rope_split");
        e->fn_attn_d128   = gf("pixtral_attn_d128");
        e->fn_attn_gen    = gf("pixtral_attn_generic");
        e->fn_swiglu      = gf("swiglu_mul_inplace");
        e->fn_gelu_tanh   = gf("gelu_tanh_inplace");
        e->fn_unfold      = gf("pixtral_unfold_2d");
        e->fn_img_break   = gf("pixtral_insert_img_break");

        e->load_from_gguf(projector);
        *width_out = e->width;
        return e.release();
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return nullptr;
    }
}

extern "C" const float* nano_vision_encode(Encoder* e, int w, int h, const unsigned char* rgb, int* n_out) {
    try {
        if (!e) throw std::runtime_error("null Nano vision encoder");
        e->encode(w, h, rgb, n_out);
        return e->rows.data();
    } catch (const std::exception& ex) {
        g_error = ex.what();
        return nullptr;
    }
}
