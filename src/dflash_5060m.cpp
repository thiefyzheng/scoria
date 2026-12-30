// DFlash2 speculative drafter on secondary NVIDIA RTX 5060M (Blackwell, CUDA).
// Uses cuBLASLt FP8 E4M3 for all GEMMs (fc, 5 layers, hidden_projection, draft lm_head),
// BF16 selector codebooks, NVRTC-compiled CUDA kernels for conv/norm/rope/attention/topk/select,
// and per-n_ctx CUDA Graphs (n_ctx = 1..8) for sub-1.5 ms draft rounds.
#include "dflash_5060m.h"
#include "pack.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <nvrtc.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"

#define CUCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("DFlash5060M CUDA ") + #x + ": " + cudaGetErrorString(e_)); } while (0)
#define LTCK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) \
    throw std::runtime_error(std::string("DFlash5060M cuBLASLt ") + #x + ": status " + std::to_string((int)s_)); } while (0)
#define DRCK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m = nullptr; cuGetErrorString(r_, &m); \
    throw std::runtime_error(std::string("DFlash5060M CU ") + #x + ": " + (m ? m : "?")); } } while (0)

namespace scoria {

namespace {

static const char* kDFlashKernelsSrc = R"CUDA(
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;

static __device__ __forceinline__ float d_f16f(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

static __device__ __forceinline__ uint16_t d_f2bf16(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ float d_bf16f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

extern "C" {

__global__ void df_copy_i32(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n) {
    int i = threadIdx.x;
    if (i < n) dst[i] = ((const volatile int32_t*)src)[i];
}

__global__ void df_fp16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = d_f16f(src[i]);
}

__global__ void df_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = d_bf16f(src[i]);
}

__global__ void df_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = d_f2bf16(src[i]);
}

// RMSNorm: grid(M), block(256), H = 2048
__global__ void df_rmsnorm(const float* __restrict__ X, const float* __restrict__ W,
                           float* __restrict__ Y, int H, float eps) {
    const int m = blockIdx.x, tid = threadIdx.x;
    const float* xr = X + (size_t)m * H;
    float ss = 0.f;
    for (int i = tid; i < H; i += 256) { float v = xr[i]; ss += v * v; }
    __shared__ float sm[8];
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float g = 0.f;
        for (int i = 0; i < 8; ++i) g += sm[i];
        sm[0] = rsqrtf(g / (float)H + eps);
    }
    __syncthreads();
    const float sc = sm[0];
    float* yr = Y + (size_t)m * H;
    for (int i = tid; i < H; i += 256) yr[i] = xr[i] * sc * W[i];
}

// Grouped dynamic 2-tap conv over B=8 rows: grid((B*H+255)/256), block(256)
__global__ void df_conv(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_off,
                        int dyn_stride, const float* __restrict__ base, const float* __restrict__ resid,
                        float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.f;
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t)b * dyn_stride + dyn_off + o * groups + c / group];
        acc = fmaf(k, x[(size_t)(b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

// Per-head RMSNorm + NeoX RoPE (HD=128) + store into ring KV cache (slot = pos % 2064)
// grid(n * NKV), block(64)
__global__ void df_kv_ring(const float* __restrict__ K_in, const float* __restrict__ V_in,
                           const float* __restrict__ knorm, const int32_t* __restrict__ pos_arr,
                           int pos_off, int pos_base_add, int NKV, int ring_slots, float eps,
                           float* __restrict__ kring, float* __restrict__ vring,
                           int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, int write_tag) {
    const int idx = blockIdx.x, j = threadIdx.x;  // j in 0..63
    const int r = idx / NKV, h = idx % NKV;
    const int pos = pos_arr ? pos_arr[pos_off + r] : (pos_base_add + r);
    const int slot = pos % ring_slots;
    const float* kr = K_in + ((size_t)r * NKV + h) * 128;
    const float* vr = V_in + ((size_t)r * NKV + h) * 128;
    float x0 = kr[j], x1 = kr[j + 64];
    float ss = x0 * x0 + x1 * x1;
    __shared__ float sm[2];
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((j & 31) == 0) sm[j >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((sm[0] + sm[1]) / 128.f + eps);
    x0 = x0 * inv_rms * knorm[j];
    x1 = x1 * inv_rms * knorm[j + 64];
    const double freq = pow(10000000.0, -(double)(2 * j) / 128.0);
    double ang = (double)pos * freq;
    ang -= 6.283185307179586476925286766559 * rint(ang / 6.283185307179586476925286766559);
    float s, c;
    sincosf((float)ang, &s, &c);
    float* kd = kring + ((size_t)h * ring_slots + slot) * 128;
    float* vd = vring + ((size_t)h * ring_slots + slot) * 128;
    kd[j]      = x0 * c - x1 * s;
    kd[j + 64] = x0 * s + x1 * c;
    vd[j]      = vr[j];
    vd[j + 64] = vr[j + 64];
    if (write_tag && h == 0 && j == 0) {
        tag[slot] = ((int64_t)(*epoch_ptr) << 32) | (int64_t)pos;
    }
}

// Per-head RMSNorm + NeoX RoPE on block Q (16 heads) and K (2 heads), B=8
// grid(B * (NH + NKV)), block(64)
__global__ void df_qk_blk(const float* __restrict__ Q_in, const float* __restrict__ K_in,
                          const float* __restrict__ qnorm, const float* __restrict__ knorm,
                          const int32_t* __restrict__ anchor_pos_ptr,
                          int NH, int NKV, float eps,
                          float* __restrict__ Q_out, float* __restrict__ K_out) {
    const int idx = blockIdx.x, j = threadIdx.x;
    const int tot = NH + NKV;
    const int r = idx / tot, u = idx % tot;
    const int pos = (*anchor_pos_ptr) + r;
    const bool is_q = (u < NH);
    const int h = is_q ? u : (u - NH);
    const float* src = is_q ? (Q_in + ((size_t)r * NH + h) * 128) : (K_in + ((size_t)r * NKV + h) * 128);
    const float* nw  = is_q ? qnorm : knorm;
    float* dst       = is_q ? (Q_out + ((size_t)r * NH + h) * 128) : (K_out + ((size_t)r * NKV + h) * 128);
    float x0 = src[j], x1 = src[j + 64];
    float ss = x0 * x0 + x1 * x1;
    __shared__ float sm[2];
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((j & 31) == 0) sm[j >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((sm[0] + sm[1]) / 128.f + eps);
    x0 = x0 * inv_rms * nw[j];
    x1 = x1 * inv_rms * nw[j + 64];
    const double freq = pow(10000000.0, -(double)(2 * j) / 128.0);
    double ang = (double)pos * freq;
    ang -= 6.283185307179586476925286766559 * rint(ang / 6.283185307179586476925286766559);
    float s, c;
    sincosf((float)ang, &s, &c);
    dst[j]      = x0 * c - x1 * s;
    dst[j + 64] = x0 * s + x1 * c;
}

// Split-K (8 chunks) causal sliding-window GQA attention over ring [lo..anchor_pos) + block [0..r]
// grid(B * NH, 8), block(128): 1 thread per head_dim element d in 0..127.
// Partials layout: part_m/part_l [B*NH, 8], part_o [B*NH, 8, 128].
__global__ void df_attn_part(const float* __restrict__ Q, const float* __restrict__ kring,
                             const float* __restrict__ vring, const float* __restrict__ kblk,
                             const float* __restrict__ vblk, const int32_t* __restrict__ anchor_pos_ptr,
                             const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr,
                             int NH, int NKV, int ring_slots, int window,
                             float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o) {
    const int idx = blockIdx.x, ch = blockIdx.y, d = threadIdx.x;  // ch in 0..7, d in 0..127
    const int r = idx / NH, h = idx % NH;
    const int kvh = h / (NH / NKV);
    const int s = *anchor_pos_ptr;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int csz = (nctx + 7) / 8;
    const int p0 = lo + ch * csz;
    const int p1 = (p0 + csz < s) ? (p0 + csz) : s;
    const int64_t ep = ((int64_t)(*epoch_ptr)) << 32;
    const float qv = Q[((size_t)r * NH + h) * 128 + d] * 0.08838834764831844f;
    const float* kr_base = kring + (size_t)kvh * ring_slots * 128;
    const float* vr_base = vring + (size_t)kvh * ring_slots * 128;

    __shared__ float sm[4];
    float m = -1e30f, l = 0.f, acc = 0.f;

    auto step_key = [&](const float* kp, const float* vp) {
        float dot = qv * kp[d];
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((d & 31) == 0) sm[d >> 5] = dot;
        __syncthreads();
        float sc = sm[0] + sm[1] + sm[2] + sm[3];
        __syncthreads();
        float mn = fmaxf(m, sc);
        float alpha = __expf(m - mn);
        float w = __expf(sc - mn);
        l = l * alpha + w;
        acc = acc * alpha + w * vp[d];
        m = mn;
    };

    for (int p = p0; p < p1; ++p) {
        const int slot = p % ring_slots;
        if (tag[slot] != (ep | (int64_t)p)) continue;
        step_key(kr_base + (size_t)slot * 128, vr_base + (size_t)slot * 128);
    }
    if (ch == 7) {
        for (int b = 0; b <= r; ++b) {
            step_key(kblk + ((size_t)b * NKV + kvh) * 128, vblk + ((size_t)b * NKV + kvh) * 128);
        }
    }
    const int slot = idx * 8 + ch;
    if (d == 0) { part_m[slot] = m; part_l[slot] = l; }
    part_o[(size_t)slot * 128 + d] = acc;
}

__global__ void df_attn_reduce(const float* __restrict__ part_m, const float* __restrict__ part_l,
                               const float* __restrict__ part_o, float* __restrict__ O) {
    const int idx = blockIdx.x, d = threadIdx.x;
    float gm = -1e30f;
    for (int ch = 0; ch < 8; ++ch) {
        if (part_l[idx * 8 + ch] > 0.f) gm = fmaxf(gm, part_m[idx * 8 + ch]);
    }
    float gl = 0.f, gacc = 0.f;
    for (int ch = 0; ch < 8; ++ch) {
        float l = part_l[idx * 8 + ch];
        if (l <= 0.f) continue;
        float sc = __expf(part_m[idx * 8 + ch] - gm);
        gl += l * sc;
        gacc += part_o[(size_t)(idx * 8 + ch) * 128 + d] * sc;
    }
    O[(size_t)idx * 128 + d] = (gl > 0.f) ? (gacc / gl) : 0.f;
}

__global__ void df_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                          float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gate[i];
        out[i] = (g / (1.f + __expf(-g))) * up[i];
    }
}

// Top-16 per draft row (rows = 7): grid(7), block(256).
// Each thread scans V/256 elements to keep its top-16? Better: 16 passes of wave-reduced argmax!
// Wait: V <= 65536 (or 248320): 256 threads * 256 elements = 65536 -> 16 passes takes ~25 us!
__global__ void df_topk16(const float* __restrict__ logits, int V, const int32_t* __restrict__ dvocab,
                          float* __restrict__ topval, int32_t* __restrict__ toptok) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* row = logits + (size_t)r * V;
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int chosen[16];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = tid; i < V; i += 256) {
            bool skip = false;
            for (int c = 0; c < k; ++c) if (i == chosen[c]) { skip = true; break; }
            if (skip) continue;
            float v = row[i];
            if (v > bv) { bv = v; bi = i; }
        }
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sv[0]; int gi = si[0];
            for (int w = 1; w < 8; ++w)
                if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
            chosen[k] = gi;
            topval[r * 16 + k] = gv;
            toptok[r * 16 + k] = dvocab ? dvocab[gi] : gi;
        }
        __syncthreads();
    }
}

// Candidate selector walk: 1 block of 256 threads (8 warps x 2 candidates = 16 candidates)
__global__ void df_select(const float* __restrict__ hp, const float* __restrict__ unary,
                          const int32_t* __restrict__ tok, const uint16_t* __restrict__ pred_cb,
                          const uint16_t* __restrict__ succ_cb, int rank, int rows,
                          const int32_t* __restrict__ anchor_tok_ptr,
                          int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float vp[256];
    __shared__ float sc[16];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok_ptr;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        vp[tid] = d_bf16f(pred_cb[(size_t)prev * rank + tid]) * hp[(size_t)i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * 16 + j];
            float acc = 0.f;
            const uint16_t* sr = succ_cb + (size_t)t * rank + lane * 8;
            for (int e = 0; e < 8; ++e) acc = fmaf(d_bf16f(sr[e]), vp[lane * 8 + e], acc);
            for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) sc[j] = unary[i * 16 + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0; float bv = sc[0];
            for (int j = 1; j < 16; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.f;
            for (int j = 0; j < 16; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * 16 + bj];
            out_prob[i] = 1.f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

} // extern "C"
)CUDA";

inline uint8_t host_f2e4m3(float x) {
    if (x > 448.f) x = 448.f;
    if (x < -448.f) x = -448.f;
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
    if (exp >= 15) return (uint8_t)(sign | 0x7eu);
    uint32_t m = (mant + (1u << 19)) >> 20;
    if (m >= 8u) { m = 0; ++exp; if (exp >= 15) return (uint8_t)(sign | 0x7eu); }
    return (uint8_t)(sign | ((uint32_t)exp << 3) | m);
}

inline float bf16_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}
inline float f16_f32(uint16_t h) {
    _Float16 x; std::memcpy(&x, &h, 2);
    return (float)x;
}

struct BF16Mat {
    uint16_t* w = nullptr;
    int N = 0, K = 0;
};

struct LayerW {
    float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *attn_base = nullptr, *mlp_base = nullptr;
    BF16Mat attn_kp, mlp_kp, q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
};

} // namespace

struct DFlash5060M::Impl {
    static constexpr int H = 2048, I = 6144, NH = 16, NKV = 2, HD = 128, L = 5;
    static constexpr int kRing = 2064, kWin = 2048, kGroup = 16, kRank = 256, kB = 8, kD = 7;

    cudaStream_t st = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 16ull << 20;

    CUmodule mod = nullptr;
    CUfunction fn_copy_i32, fn_fp16_to_f32, fn_bf16_to_f32, fn_f32_to_bf16;
    CUfunction fn_rmsnorm, fn_conv, fn_kv_ring, fn_qk_blk, fn_attn_part, fn_attn_red, fn_swiglu, fn_topk16, fn_select;

    // Weights
    BF16Mat fc, hidden_proj, dhead;
    float *hidden_norm = nullptr, *final_norm = nullptr;
    uint16_t *pred_cb = nullptr, *succ_cb = nullptr;
    int32_t* d_dvocab = nullptr;
    int n_dvocab = 0;
    LayerW layers[L];

    // KV ring [L][NKV * kRing * HD]
    float *kring[L] = {}, *vring[L] = {};
    int64_t* d_tag = nullptr;
    int32_t epoch = 1;

    // Mapped pinned host/device staging
    int32_t *h_meta = nullptr, *m_meta = nullptr, *d_meta = nullptr;
    // meta[0..7] = ctx positions, meta[8] = anchor_pos, meta[9] = anchor_tok, meta[10] = epoch
    uint16_t *h_taps = nullptr, *m_taps = nullptr;     // [64][5 * H] fp16
    uint16_t *h_anchor = nullptr, *m_anchor = nullptr; // [H] bf16
    int32_t *h_out_tok = nullptr, *m_out_tok = nullptr;
    float *h_out_prob = nullptr, *m_out_prob = nullptr;

    // Scratch buffers
    float *d_ctx_taps = nullptr, *d_fcy = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    float *d_h = nullptr, *d_xn = nullptr, *d_dyn = nullptr, *d_q = nullptr, *d_qn = nullptr;
    float *d_k = nullptr, *d_v = nullptr, *d_kblk = nullptr, *d_o = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_mlp = nullptr, *d_fn = nullptr;
    float *d_logits = nullptr, *d_topval = nullptr, *d_hsel = nullptr;
    int32_t* d_toptok = nullptr;
    uint16_t* d_xbf16 = nullptr;
    float* d_mask_emb = nullptr;  // [7 * H] f32 pre-expanded mask rows

    cudaGraphExec_t graphs[9] = {};
    size_t vram = 0;

    template <class T> T* dalloc(size_t n) {
        T* p = nullptr;
        CUCK(cudaMalloc(&p, n * sizeof(T)));
        CUCK(cudaMemset(p, 0, n * sizeof(T)));
        vram += n * sizeof(T);
        return p;
    }
    template <class T> T* dupload(const T* h, size_t n) {
        T* p = nullptr;
        CUCK(cudaMalloc(&p, n * sizeof(T)));
        CUCK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
        vram += n * sizeof(T);
        return p;
    }

    BF16Mat upload_bf16(const uint16_t* src, int N, int K) {
        return BF16Mat{dupload(src, (size_t)N * K), N, K};
    }

    float* upload_bf16_as_f32(const uint16_t* src, size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = bf16_f32(src[i]);
        return dupload(v.data(), n);
    }

    void fp8_gemm(const BF16Mat& mat, const float* X, int xs, float* Y, int M) {
        const int Mp = (M + 15) & ~15;
        if (Mp > M) CUCK(cudaMemsetAsync(d_xbf16 + (size_t)M * mat.K, 0, (size_t)(Mp - M) * mat.K * 2, st));
        int tot = M * mat.K;
        {
            void* args[3] = {(void*)&X, (void*)&d_xbf16, &tot};
            DRCK(cuLaunchKernel(fn_f32_to_bf16, (tot + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        cublasLtMatmulDesc_t desc;
        cublasLtMatrixLayout_t lA, lB, lC;
        LTCK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        LTCK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_16BF, mat.K, mat.N, mat.K));
        LTCK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, mat.K, Mp, mat.K));
        LTCK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, mat.N, Mp, mat.N));
        cublasLtMatmulPreference_t pref;
        LTCK(cublasLtMatmulPreferenceCreate(&pref));
        LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t res;
        int found = 0;
        LTCK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &res, &found));
        if (!found) throw std::runtime_error("DFlash5060M cuBLASLt BF16: no algo for N=" + std::to_string(mat.N) + " K=" + std::to_string(mat.K));
        float alpha = 1.f, beta = 0.f;
        LTCK(cublasLtMatmul(lt, desc, &alpha, mat.w, lA, d_xbf16, lB, &beta, Y, lC, Y, lC, &res.algo, lt_ws, lt_ws_bytes, st));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
    }

    void record_context(int n, const int32_t* d_pos_arr, int pos_base_add) {
        const int tap_n = 5 * H;
        const int tot = n * tap_n;
        {
            void* args[3] = {(void*)&m_taps, (void*)&d_ctx_taps, (void*)&tot};
            DRCK(cuLaunchKernel(fn_fp16_to_f32, (tot + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        fp8_gemm(fc, d_ctx_taps, tap_n, d_fcy, n);
        float eps = 1e-6f;
        int hdim = H;
        {
            void* args[5] = {(void*)&d_fcy, (void*)&hidden_norm, (void*)&d_fcy, &hdim, &eps};
            DRCK(cuLaunchKernel(fn_rmsnorm, n, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        int nkv = NKV, rslots = kRing, zero = 0;
        const int32_t* ep_ptr = d_meta + 10;
        for (int l = 0; l < L; ++l) {
            fp8_gemm(layers[l].k_proj, d_fcy, H, d_kc, n);
            fp8_gemm(layers[l].v_proj, d_fcy, H, d_vc, n);
            int wtag = (l == L - 1) ? 1 : 0;
            void* args[14] = {(void*)&d_kc, (void*)&d_vc, (void*)&layers[l].k_norm, (void*)&d_pos_arr,
                              &zero, &pos_base_add, &nkv, &rslots, &eps,
                              (void*)&kring[l], (void*)&vring[l], (void*)&d_tag, (void*)&ep_ptr, &wtag};
            DRCK(cuLaunchKernel(fn_kv_ring, n * NKV, 1, 1, 64, 1, 1, 0, st, args, nullptr));
        }
    }

    void record_block() {
        int hdim = H;
        float eps = 1e-6f;
        // Row 0 = anchor bf16 -> f32; rows 1..7 = pre-expanded mask embedding
        {
            void* args[3] = {(void*)&m_anchor, (void*)&d_h, &hdim};
            DRCK(cuLaunchKernel(fn_bf16_to_f32, (H + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        CUCK(cudaMemcpyAsync(d_h + H, d_mask_emb, (size_t)kD * H * 4, cudaMemcpyDeviceToDevice, st));

        int B = kB, grp = kGroup, dstride = 512, off0 = 0, off1 = 256;
        int nh = NH, nkv = NKV, rslots = kRing, win = kWin;
        const int32_t* apos_ptr = d_meta + 8;
        const int32_t* atok_ptr = d_meta + 9;
        const int32_t* ep_ptr   = d_meta + 10;
        const float* null_f = nullptr;

        for (int l = 0; l < L; ++l) {
            auto& W = layers[l];
            {
                void* args[5] = {(void*)&d_h, (void*)&W.in_norm, (void*)&d_xn, &hdim, &eps};
                DRCK(cuLaunchKernel(fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(W.attn_kp, d_xn, H, d_dyn, B);
            {
                void* args[10] = {(void*)&d_xn, (void*)&d_dyn, &off0, &dstride, (void*)&W.attn_base,
                                  (void*)&null_f, (void*)&d_o, &B, &hdim, &grp};
                DRCK(cuLaunchKernel(fn_conv, (B * H + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(W.q_proj, d_o, H, d_q, B);
            fp8_gemm(W.k_proj, d_o, H, d_k, B);
            fp8_gemm(W.v_proj, d_o, H, d_v, B);
            {
                void* args[10] = {(void*)&d_q, (void*)&d_k, (void*)&W.q_norm, (void*)&W.k_norm,
                                  (void*)&apos_ptr, &nh, &nkv, &eps, (void*)&d_qn, (void*)&d_kblk};
                DRCK(cuLaunchKernel(fn_qk_blk, B * (NH + NKV), 1, 1, 64, 1, 1, 0, st, args, nullptr));
            }
            {
                void* args[15] = {(void*)&d_qn, (void*)&kring[l], (void*)&vring[l], (void*)&d_kblk, (void*)&d_v,
                                  (void*)&apos_ptr, (void*)&d_tag, (void*)&ep_ptr, &nh, &nkv, &rslots, &win,
                                  (void*)&d_pm, (void*)&d_pl, (void*)&d_po};
                DRCK(cuLaunchKernel(fn_attn_part, B * NH, 8, 1, 128, 1, 1, 0, st, args, nullptr));
            }
            {
                void* args[4] = {(void*)&d_pm, (void*)&d_pl, (void*)&d_po, (void*)&d_o};
                DRCK(cuLaunchKernel(fn_attn_red, B * NH, 1, 1, 128, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(W.o_proj, d_o, H, d_mlp, B);
            const float* abase_post = W.attn_base + 2 * H;
            {
                void* args[10] = {(void*)&d_mlp, (void*)&d_dyn, &off1, &dstride, (void*)&abase_post,
                                  (void*)&d_h, (void*)&d_h, &B, &hdim, &grp};
                DRCK(cuLaunchKernel(fn_conv, (B * H + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            {
                void* args[5] = {(void*)&d_h, (void*)&W.post_norm, (void*)&d_xn, &hdim, &eps};
                DRCK(cuLaunchKernel(fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(W.mlp_kp, d_xn, H, d_dyn, B);
            {
                void* args[10] = {(void*)&d_xn, (void*)&d_dyn, &off0, &dstride, (void*)&W.mlp_base,
                                  (void*)&null_f, (void*)&d_o, &B, &hdim, &grp};
                DRCK(cuLaunchKernel(fn_conv, (B * H + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(W.gate_proj, d_o, H, d_gate, B);
            fp8_gemm(W.up_proj, d_o, H, d_up, B);
            int bi = B * I;
            {
                void* args[4] = {(void*)&d_gate, (void*)&d_up, (void*)&d_gate, &bi};
                DRCK(cuLaunchKernel(fn_swiglu, (bi + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(W.down_proj, d_gate, I, d_mlp, B);
            const float* mbase_post = W.mlp_base + 2 * H;
            {
                void* args[10] = {(void*)&d_mlp, (void*)&d_dyn, &off1, &dstride, (void*)&mbase_post,
                                  (void*)&d_h, (void*)&d_h, &B, &hdim, &grp};
                DRCK(cuLaunchKernel(fn_conv, (B * H + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }
        }
        // Final norm on rows 1..7 (the 7 draft positions)
        const float* h1 = d_h + H;
        int D = kD;
        {
            void* args[5] = {(void*)&h1, (void*)&final_norm, (void*)&d_fn, &hdim, &eps};
            DRCK(cuLaunchKernel(fn_rmsnorm, D, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        // Draft lm_head + top-16 + candidate selector
        fp8_gemm(dhead, d_fn, H, d_logits, D);
        {
            void* args[5] = {(void*)&d_logits, (void*)&n_dvocab, (void*)&d_dvocab, (void*)&d_topval, (void*)&d_toptok};
            DRCK(cuLaunchKernel(fn_topk16, D, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        fp8_gemm(hidden_proj, d_fn, H, d_hsel, D);
        int rnk = kRank;
        {
            void* args[10] = {(void*)&d_hsel, (void*)&d_topval, (void*)&d_toptok, (void*)&pred_cb, (void*)&succ_cb,
                              &rnk, &D, (void*)&atok_ptr, (void*)&m_out_tok, (void*)&m_out_prob};
            DRCK(cuLaunchKernel(fn_select, 1, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
    }

    void ensure_graph(int n_ctx) {
        if (graphs[n_ctx]) return;
        CUCK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        int nmeta = 16;
        {
            void* args[3] = {(void*)&m_meta, (void*)&d_meta, &nmeta};
            DRCK(cuLaunchKernel(fn_copy_i32, 1, 1, 1, 32, 1, 1, 0, st, args, nullptr));
        }
        if (n_ctx > 0) record_context(n_ctx, d_meta, 0);
        record_block();
        cudaGraph_t g = nullptr;
        CUCK(cudaStreamEndCapture(st, &g));
        CUCK(cudaGraphInstantiate(&graphs[n_ctx], g, 0));
        CUCK(cudaGraphDestroy(g));
        CUCK(cudaGraphUpload(graphs[n_ctx], st));
        CUCK(cudaStreamSynchronize(st));
    }

    ~Impl() {
        if (st) (void)cudaStreamSynchronize(st);
        for (auto& g : graphs) if (g) (void)cudaGraphExecDestroy(g);
        auto fr = [](void* p) { if (p) (void)cudaFree(p); };
        auto frm = [&](BF16Mat& m) { fr(m.w); };
        frm(fc); frm(hidden_proj); frm(dhead);
        fr(hidden_norm); fr(final_norm); fr(pred_cb); fr(succ_cb); fr(d_dvocab);
        for (int l = 0; l < L; ++l) {
            fr(layers[l].in_norm); fr(layers[l].post_norm); fr(layers[l].q_norm); fr(layers[l].k_norm);
            fr(layers[l].attn_base); fr(layers[l].mlp_base);
            frm(layers[l].attn_kp); frm(layers[l].mlp_kp); frm(layers[l].q_proj); frm(layers[l].k_proj);
            frm(layers[l].v_proj); frm(layers[l].o_proj); frm(layers[l].gate_proj); frm(layers[l].up_proj);
            frm(layers[l].down_proj);
            fr(kring[l]); fr(vring[l]);
        }
        fr(d_tag); fr(d_meta); fr(d_ctx_taps); fr(d_fcy); fr(d_kc); fr(d_vc);
        fr(d_h); fr(d_xn); fr(d_dyn); fr(d_q); fr(d_qn); fr(d_k); fr(d_v); fr(d_kblk); fr(d_o);
        fr(d_pm); fr(d_pl); fr(d_po);
        fr(d_gate); fr(d_up); fr(d_mlp); fr(d_fn); fr(d_logits); fr(d_topval); fr(d_hsel);
        fr(d_toptok); fr(d_xbf16); fr(d_mask_emb); fr(lt_ws);
        if (h_meta) (void)cudaFreeHost(h_meta);
        if (h_taps) (void)cudaFreeHost(h_taps);
        if (h_anchor) (void)cudaFreeHost(h_anchor);
        if (h_out_tok) (void)cudaFreeHost(h_out_tok);
        if (h_out_prob) (void)cudaFreeHost(h_out_prob);
        if (mod) (void)cuModuleUnload(mod);
        if (lt) (void)cublasLtDestroy(lt);
        if (st) (void)cudaStreamDestroy(st);
    }
};

DFlash5060M::DFlash5060M(const std::string& dflash_dir, const Pack& pack, const std::vector<int>& draft_vocab)
    : impl_(std::make_unique<Impl>()) {
    auto t0 = std::chrono::steady_clock::now();
    CUCK(cudaSetDevice(0));
    CUCK(cudaStreamCreateWithFlags(&impl_->st, cudaStreamNonBlocking));
    LTCK(cublasLtCreate(&impl_->lt));
    impl_->lt_ws = impl_->dalloc<uint8_t>(impl_->lt_ws_bytes);

    // 1. Compile NVRTC kernels (compute_89 PTX JITs cleanly to sm_120 Blackwell)
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, kDFlashKernelsSrc, "dflash_5060m.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
        throw std::runtime_error("DFlash5060M: nvrtcCreateProgram failed");
    const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
    nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
    if (rc != NVRTC_SUCCESS) {
        size_t log_sz = 0; nvrtcGetProgramLogSize(prog, &log_sz);
        std::string log(log_sz, '\0'); nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error("DFlash5060M NVRTC compile failed:\n" + log);
    }
    size_t ptx_sz = 0; nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0'); nvrtcGetPTX(prog, ptx.data());
    nvrtcDestroyProgram(&prog);
    DRCK(cuModuleLoadData(&impl_->mod, ptx.data()));
    auto get_fn = [&](const char* nm) -> CUfunction {
        CUfunction fn; DRCK(cuModuleGetFunction(&fn, impl_->mod, nm)); return fn;
    };
    impl_->fn_copy_i32    = get_fn("df_copy_i32");
    impl_->fn_fp16_to_f32 = get_fn("df_fp16_to_f32");
    impl_->fn_bf16_to_f32 = get_fn("df_bf16_to_f32");
    impl_->fn_f32_to_bf16 = get_fn("df_f32_to_bf16");
    impl_->fn_rmsnorm     = get_fn("df_rmsnorm");
    impl_->fn_conv        = get_fn("df_conv");
    impl_->fn_kv_ring     = get_fn("df_kv_ring");
    impl_->fn_qk_blk      = get_fn("df_qk_blk");
    impl_->fn_attn_part   = get_fn("df_attn_part");
    impl_->fn_attn_red    = get_fn("df_attn_reduce");
    impl_->fn_swiglu      = get_fn("df_swiglu");
    impl_->fn_topk16      = get_fn("df_topk16");
    impl_->fn_select      = get_fn("df_select");

    // 2. mmap model.safetensors & load weights
    const std::string st_path = dflash_dir + "/model.safetensors";
    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("DFlash5060M: cannot open " + st_path);
    struct stat sb{}; fstat(fd, &sb);
    uint8_t* mp = (uint8_t*)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) { ::close(fd); throw std::runtime_error("DFlash5060M: mmap failed"); }
    struct Unmap { uint8_t* p; size_t n; int fd; ~Unmap() { munmap(p, n); ::close(fd); } } um{mp, (size_t)sb.st_size, fd};

    uint64_t hlen = 0; std::memcpy(&hlen, mp, 8);
    auto hdr = nlohmann::json::parse(mp + 8, mp + 8 + hlen);
    const uint8_t* base = mp + 8 + hlen;

    auto ptr_bf16 = [&](const std::string& nm) -> const uint16_t* {
        uint64_t o0 = hdr.at(nm).at("data_offsets").at(0).get<uint64_t>();
        return reinterpret_cast<const uint16_t*>(base + o0);
    };
    auto load_fp8 = [&](const std::string& nm, int N, int K) {
        return impl_->upload_bf16(ptr_bf16(nm), N, K);
    };
    auto load_f32 = [&](const std::string& nm, size_t n) {
        return impl_->upload_bf16_as_f32(ptr_bf16(nm), n);
    };

    impl_->fc          = load_fp8("fc.weight", Impl::H, 5 * Impl::H);
    impl_->hidden_norm = load_f32("hidden_norm.weight", Impl::H);
    impl_->final_norm  = load_f32("norm.weight", Impl::H);
    impl_->hidden_proj = load_fp8("candidate_selector.hidden_projection.weight", Impl::kRank, Impl::H);
    impl_->pred_cb     = impl_->dupload(ptr_bf16("candidate_selector.predecessor_codebook"), (size_t)248320 * Impl::kRank);
    impl_->succ_cb     = impl_->dupload(ptr_bf16("candidate_selector.successor_codebook"), (size_t)248320 * Impl::kRank);

    for (int l = 0; l < Impl::L; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& W = impl_->layers[l];
        W.in_norm   = load_f32(p + "input_layernorm.weight", Impl::H);
        W.post_norm = load_f32(p + "post_attention_layernorm.weight", Impl::H);
        W.q_norm    = load_f32(p + "self_attn.q_norm.weight", Impl::HD);
        W.k_norm    = load_f32(p + "self_attn.k_norm.weight", Impl::HD);
        W.attn_base = load_f32(p + "attention_conv.base_kernel", 4 * Impl::H);
        W.mlp_base  = load_f32(p + "mlp_conv.base_kernel", 4 * Impl::H);
        W.attn_kp   = load_fp8(p + "attention_conv.kernel_projection.weight", 512, Impl::H);
        W.mlp_kp    = load_fp8(p + "mlp_conv.kernel_projection.weight", 512, Impl::H);
        W.q_proj    = load_fp8(p + "self_attn.q_proj.weight", Impl::H, Impl::H);
        W.k_proj    = load_fp8(p + "self_attn.k_proj.weight", Impl::NKV * Impl::HD, Impl::H);
        W.v_proj    = load_fp8(p + "self_attn.v_proj.weight", Impl::NKV * Impl::HD, Impl::H);
        W.o_proj    = load_fp8(p + "self_attn.o_proj.weight", Impl::H, Impl::H);
        W.gate_proj = load_fp8(p + "mlp.gate_proj.weight", Impl::I, Impl::H);
        W.up_proj   = load_fp8(p + "mlp.up_proj.weight", Impl::I, Impl::H);
        W.down_proj = load_fp8(p + "mlp.down_proj.weight", Impl::H, Impl::I);
        impl_->kring[l] = impl_->dalloc<float>((size_t)Impl::NKV * Impl::kRing * Impl::HD);
        impl_->vring[l] = impl_->dalloc<float>((size_t)Impl::NKV * Impl::kRing * Impl::HD);
    }

    // 3. Build FP8 draft lm_head from Pack's lm_head.weight (restricted to draft_vocab if provided)
    {
        const Tensor& hd = pack.t("lm_head.weight");
        const int V = (int)hd.shape[0], K = (int)hd.shape[1];
        std::vector<int32_t> dv;
        if (!draft_vocab.empty()) {
            for (int id : draft_vocab) if (id >= 0 && id < V) dv.push_back(id);
            while (dv.size() % 16 != 0) dv.push_back(0);
        } else {
            dv.resize(V);
            for (int i = 0; i < V; ++i) dv[i] = i;
        }
        const int Nd = (int)dv.size();
        impl_->n_dvocab = Nd;
        if (!draft_vocab.empty()) impl_->d_dvocab = impl_->dupload(dv.data(), Nd);

        std::vector<uint16_t> w16((size_t)Nd * K);
        const bool is_q6 = (hd.enc == "q6g32");
        const uint8_t* hc = hd.part("codes").host;
        const uint8_t* hh = is_q6 ? hd.part("hbits").host : nullptr;
        const uint16_t* hs = (const uint16_t*)hd.part("scales").host;
        if (!hc || !hs) throw std::runtime_error("DFlash5060M: lm_head.weight has no host copy");

        constexpr int NT = 8;
        std::thread th[NT];
        for (int t = 0; t < NT; ++t) {
            int r0 = Nd * t / NT, r1 = Nd * (t + 1) / NT;
            th[t] = std::thread([&, r0, r1]() {
                for (int i = r0; i < r1; ++i) {
                    const size_t r = (size_t)dv[i];
                    uint16_t* dr = w16.data() + (size_t)i * K;
                    if (is_q6) {
                        const uint8_t* cr = hc + r * (K / 2);
                        const uint8_t* hr = hh + r * (K / 4);
                        const uint16_t* sr = hs + r * (K / 32);
                        for (int k = 0; k < K; ++k) {
                            const int lo = (k & 1) ? (cr[k >> 1] >> 4) : (cr[k >> 1] & 15);
                            const int hi = (hr[k >> 2] >> (2 * (k & 3))) & 3;
                            float v = (float)(((lo | (hi << 4)) - 32)) * f16_f32(sr[k >> 5]);
                            uint32_t u; std::memcpy(&u, &v, 4); u += 0x7fffu + ((u >> 16) & 1u);
                            dr[k] = (uint16_t)(u >> 16);
                        }
                    } else {
                        const int8_t* cr = (const int8_t*)hc + r * K;
                        const uint16_t* sr = hs + r * (K / 64);
                        for (int k = 0; k < K; ++k) {
                            float v = (float)cr[k] * f16_f32(sr[k >> 6]);
                            uint32_t u; std::memcpy(&u, &v, 4); u += 0x7fffu + ((u >> 16) & 1u);
                            dr[k] = (uint16_t)(u >> 16);
                        }
                    }
                }
            });
        }
        for (auto& x : th) x.join();
        impl_->dhead = BF16Mat{impl_->dupload(w16.data(), w16.size()), Nd, K};
    }

    // 4. Pre-expand mask token embedding (7 rows)
    {
        const uint16_t* E = (const uint16_t*)pack.t("embed_tokens.weight").part("data").host;
        const uint16_t* me = E + (size_t)mask_token_id_ * Impl::H;
        std::vector<float> rows((size_t)Impl::kD * Impl::H);
        for (int k = 0; k < Impl::H; ++k) {
            float v = bf16_f32(me[k]);
            for (int r = 0; r < Impl::kD; ++r) rows[(size_t)r * Impl::H + k] = v;
        }
        impl_->d_mask_emb = impl_->dupload(rows.data(), rows.size());
    }

    // 5. Scratch & mapped pinned buffers
    impl_->d_tag      = impl_->dalloc<int64_t>(Impl::kRing);
    CUCK(cudaMemset(impl_->d_tag, 0xff, (size_t)Impl::kRing * 8));
    impl_->d_meta     = impl_->dalloc<int32_t>(16);
    impl_->d_ctx_taps = impl_->dalloc<float>((size_t)64 * 5 * Impl::H);
    impl_->d_fcy      = impl_->dalloc<float>((size_t)64 * Impl::H);
    impl_->d_kc       = impl_->dalloc<float>((size_t)64 * Impl::NKV * Impl::HD);
    impl_->d_vc       = impl_->dalloc<float>((size_t)64 * Impl::NKV * Impl::HD);
    impl_->d_h        = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_xn       = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_dyn      = impl_->dalloc<float>((size_t)16 * 512);
    impl_->d_q        = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_qn       = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_k        = impl_->dalloc<float>((size_t)16 * Impl::NKV * Impl::HD);
    impl_->d_v        = impl_->dalloc<float>((size_t)16 * Impl::NKV * Impl::HD);
    impl_->d_kblk     = impl_->dalloc<float>((size_t)16 * Impl::NKV * Impl::HD);
    impl_->d_o        = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_pm       = impl_->dalloc<float>((size_t)Impl::kB * Impl::NH * 8);
    impl_->d_pl       = impl_->dalloc<float>((size_t)Impl::kB * Impl::NH * 8);
    impl_->d_po       = impl_->dalloc<float>((size_t)Impl::kB * Impl::NH * 8 * Impl::HD);
    impl_->d_gate     = impl_->dalloc<float>((size_t)16 * Impl::I);
    impl_->d_up       = impl_->dalloc<float>((size_t)16 * Impl::I);
    impl_->d_mlp      = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_fn       = impl_->dalloc<float>((size_t)16 * Impl::H);
    impl_->d_logits   = impl_->dalloc<float>((size_t)16 * impl_->n_dvocab);
    impl_->d_topval   = impl_->dalloc<float>((size_t)Impl::kD * 16);
    impl_->d_toptok   = impl_->dalloc<int32_t>((size_t)Impl::kD * 16);
    impl_->d_hsel     = impl_->dalloc<float>((size_t)16 * Impl::kRank);
    impl_->d_xbf16    = impl_->dalloc<uint16_t>((size_t)64 * 5 * Impl::H);

    auto map_alloc = [](size_t bytes, auto** h, auto** d) {
        void *hp = nullptr, *dp = nullptr;
        CUCK(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped));
        std::memset(hp, 0, bytes);
        CUCK(cudaHostGetDevicePointer(&dp, hp, 0));
        *h = reinterpret_cast<std::remove_reference_t<decltype(*h)>>(hp);
        *d = reinterpret_cast<std::remove_reference_t<decltype(*d)>>(dp);
    };
    map_alloc(16 * 4, &impl_->h_meta, &impl_->m_meta);
    map_alloc((size_t)64 * 5 * Impl::H * 2, &impl_->h_taps, &impl_->m_taps);
    map_alloc((size_t)Impl::H * 2, &impl_->h_anchor, &impl_->m_anchor);
    map_alloc(16 * 4, &impl_->h_out_tok, &impl_->m_out_tok);
    map_alloc(16 * 4, &impl_->h_out_prob, &impl_->m_out_prob);

    vram_bytes_ = impl_->vram;
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "DFlash2 (RTX 5060M BF16): loaded in %.2f s, %.0f MiB VRAM (%d-tok draft head)\n",
            load_s_, vram_bytes_ / 1048576.0, impl_->n_dvocab);
}

DFlash5060M::~DFlash5060M() = default;

void DFlash5060M::reset() {
    impl_->epoch += 1;
}

void DFlash5060M::feed_context(const uint16_t* h_taps_fp16, int n, int pos0) {
    if (n <= 0) return;
    CUCK(cudaSetDevice(0));
    // Only the last 2048 tokens matter for the sliding window
    if (n > Impl::kWin) {
        const int skip = n - Impl::kWin;
        h_taps_fp16 += (size_t)skip * 5 * Impl::H;
        pos0 += skip;
        n -= skip;
    }
    impl_->h_meta[10] = impl_->epoch;
    int nmeta = 16;
    {
        void* args[3] = {(void*)&impl_->m_meta, (void*)&impl_->d_meta, &nmeta};
        DRCK(cuLaunchKernel(impl_->fn_copy_i32, 1, 1, 1, 32, 1, 1, 0, impl_->st, args, nullptr));
    }
    for (int o = 0; o < n; o += 64) {
        const int m = std::min(64, n - o);
        std::memcpy(impl_->h_taps, h_taps_fp16 + (size_t)o * 5 * Impl::H, (size_t)m * 5 * Impl::H * 2);
        impl_->record_context(m, nullptr, pos0 + o);
        CUCK(cudaStreamSynchronize(impl_->st));
    }
}

void DFlash5060M::draft_round(const uint16_t* h_taps_fp16, int n_ctx, int ctx_pos0,
                              int anchor_tok, int anchor_pos, const uint16_t* anchor_emb_bf16,
                              int* out_tok, float* out_prob) {
    if (n_ctx < 0 || n_ctx > 8) throw std::runtime_error("DFlash5060M: n_ctx out of range");
    CUCK(cudaSetDevice(0));
    impl_->ensure_graph(n_ctx);
    for (int i = 0; i < n_ctx; ++i) impl_->h_meta[i] = ctx_pos0 + i;
    impl_->h_meta[8]  = anchor_pos;
    impl_->h_meta[9]  = anchor_tok;
    impl_->h_meta[10] = impl_->epoch;
    if (n_ctx > 0) std::memcpy(impl_->h_taps, h_taps_fp16, (size_t)n_ctx * 5 * Impl::H * 2);
    std::memcpy(impl_->h_anchor, anchor_emb_bf16, (size_t)Impl::H * 2);
    CUCK(cudaGraphLaunch(impl_->graphs[n_ctx], impl_->st));
    CUCK(cudaStreamSynchronize(impl_->st));
    for (int i = 0; i < Impl::kD; ++i) {
        out_tok[i] = impl_->h_out_tok[i];
        out_prob[i] = impl_->h_out_prob[i];
    }
    if (getenv("SCORIA_DF_DEBUG")) {
        fprintf(stderr, "df_dbg n_ctx=%d pos0=%d anchor=%d@%d -> tok=[%d,%d,%d,%d,%d,%d,%d] p=[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f]\n",
                n_ctx, ctx_pos0, anchor_tok, anchor_pos,
                out_tok[0], out_tok[1], out_tok[2], out_tok[3], out_tok[4], out_tok[5], out_tok[6],
                out_prob[0], out_prob[1], out_prob[2], out_prob[3], out_prob[4], out_prob[5], out_prob[6]);
    }
}

}  // namespace scoria
