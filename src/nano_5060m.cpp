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
    float* d_wts = nullptr;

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
    DRCK(cuModuleGetFunction(&s->fn_copy_f32, s->mod, "copy_f32"));
    DRCK(cuModuleGetFunction(&s->fn_f16_to_f32, s->mod, "f16_to_f32"));
    DRCK(cuModuleGetFunction(&s->fn_f32_to_f16, s->mod, "f32_to_f16"));

    CUCK(cudaMalloc(&s->d_h, kNanoPrefillRows * (size_t)kKexp * 4096 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_out, kNanoPrefillRows * kKexp * 768 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_x, kNanoPrefillRows * 768 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_order, kNanoPrefillRows * kKexp * sizeof(int)));
    CUCK(cudaMalloc(&s->d_ids, kNanoPrefillRows * kKexp * sizeof(int)));
    CUCK(cudaMalloc(&s->d_wts, kNanoPrefillRows * kKexp * sizeof(float)));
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
// contiguous tile once instead of reading host-mapped activations per CTA.
void Nano5060m::launch_batch(int slot, int rows, const float* latent, const int* ids,
                             const float* weights, const int* order, float* output) {
    auto* s = (State*)state_;
    CUCK(cudaSetDevice(0));
    int k = kKexp;
    const int routes = rows*k;
    const size_t bytes = rows*768*sizeof(float);
    CUCK(cudaMemcpyAsync(s->d_x, latent, bytes, cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_ids, ids, routes*sizeof(int), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_wts, weights, routes*sizeof(float), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_order, order, routes*sizeof(int), cudaMemcpyHostToDevice, s->st));
    void* up[] = {&s->d_up_c[slot], &s->d_up_s[slot], &s->d_x, &s->d_ids, &k, &s->d_h, &s->d_order};
    DRCK(cuLaunchKernel(s->fn_up, 128, routes, 1, 256, 1, 1, 0, (CUstream)s->st, up, nullptr));
    void* down[] = {&s->d_dn_c[slot], &s->d_dn_s[slot], &s->d_h, &s->d_ids, &s->d_wts, &k, &s->d_out, &s->d_order};
    DRCK(cuLaunchKernel(s->fn_down, 48, routes, 1, 256, 1, 1, 0, (CUstream)s->st, down, nullptr));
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
