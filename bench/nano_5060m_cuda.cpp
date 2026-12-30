// RTX 5060M (Blackwell) CUDA + NVRTC wrapper v2 for 4-layer static Mistral 5 Nano MoE offload.
// Upgrades vs v1:
//   - Lossless SoA repack at upload (16-byte-aligned uint4 codes + separate uint8 E8M0 scales, 0 extra VRAM)
//   - Coalesced uint4 loads + branchless __byte_perm E2M1 LUT + SMEM activation reuse across 16 rows
//   - cudaDeviceScheduleSpin + cudaHostRegisterMapped zero-copy latent/ids/wts/out (no cudaMemcpyAsync in Graph)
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

// Branchless __byte_perm E2M1 LUT returning 2 * E2M1 (multiply block sum by 0.5f * scale).
__device__ __forceinline__ float decode_e2m1_2x(unsigned int nib) {
    // 0x03020100 byte 0 is 0x00, so selector (nib & 7) zeros upper 3 bytes automatically -> 1 PRMT!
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

// Pass 1 (SoA v2): Up projection [4096, 768] MXFP4 + (16 * tanh(max(0, v)/16))^2.
// Grid: (4096 / 32, M * K_exp) = (128, slots), Block: 256 (8 lanes/row, 32 rows/block).
extern "C" __global__ void moe_up_act_v2(
    const uint4* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ x_in,
    const int* __restrict__ expert_ids,
    int k_exp,
    float* __restrict__ h_out) {
    __shared__ __align__(16) float xs[768];
    const int slot = blockIdx.y;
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

// Pass 2 (SoA v2): Down projection [768, 4096] MXFP4 + weighted atomicAdd into device-local d_out.
// Grid: (768 / 16, M * K_exp) = (48, slots), Block: 256 (8 warps, 2 rows/warp = 16 rows/block).
extern "C" __global__ void moe_down_combine_v2(
    const uint4* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ h_in,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    int k_exp,
    float* __restrict__ d_out) {
    __shared__ __align__(16) float hs[4096];
    const int slot = blockIdx.y;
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
            atomicAdd(&d_out[(size_t)tok * 768 + row], sum * w);
        }
    }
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

constexpr size_t kNumBlocksPerTensor = 4096ull * 768ull / 32ull * 512ull; // 50,331,648 blocks
constexpr size_t kCodesBytes = kNumBlocksPerTensor * 16ull;               // 805,306,368 B (768 MiB)
constexpr size_t kScalesBytes = kNumBlocksPerTensor;                      //  50,331,648 B ( 48 MiB)
constexpr int kMaxLayers = 4;
constexpr int kMaxM = 8;
constexpr int kKexp = 10;

void repack_mxfp4_soa(const uint8_t* src, uint8_t* dst_codes, uint8_t* dst_scales) {
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < kNumBlocksPerTensor; ++b) {
        const uint8_t* s = src + b * 17;
        dst_scales[b] = s[0];
        std::memcpy(dst_codes + b * 16, s + 1, 16);
    }
}

struct CudaProtoState {
    CUcontext ctx = nullptr;
    cudaStream_t st = nullptr;
    CUmodule mod = nullptr;
    CUfunction fn_up = nullptr;
    CUfunction fn_down = nullptr;
    CUfunction fn_copy_f32 = nullptr;
    CUfunction fn_f16_to_f32 = nullptr;
    CUfunction fn_f32_to_f16 = nullptr;

    uint8_t* d_up_codes[kMaxLayers] = {};
    uint8_t* d_up_scales[kMaxLayers] = {};
    uint8_t* d_down_codes[kMaxLayers] = {};
    uint8_t* d_down_scales[kMaxLayers] = {};
    int n_layers = 0;

    // Reusable repack scratch (allocated on first upload, freed after finalize_upload)
    uint8_t* scratch_codes = nullptr;
    uint8_t* scratch_scales = nullptr;

    // Device scratch
    float* d_h = nullptr;          // [kMaxM * kKexp * 4096]
    float* d_out = nullptr;        // [kMaxM * 768]
    float* d_x = nullptr;          // [kMaxM * 768]
    int* d_ids = nullptr;          // [kMaxM * kKexp]
    float* d_wts = nullptr;        // [kMaxM * kKexp]

    // Registered zero-copy host staging pointers (same allocation registered with HIP)
    void* h_base = nullptr;
    void* h_dev_base = nullptr;
    size_t h_bytes = 0;
    bool mapped_ok = false;

    // Captured CUDA graphs: [layer][mode] where mode 0=M1 f32, 1=M1 f16, 2=M4 f32, 3=M8 f32
    cudaGraph_t graphs[kMaxLayers][4] = {};
    cudaGraphExec_t execs[kMaxLayers][4] = {};
    bool graph_ready[kMaxLayers][4] = {};

    static constexpr size_t kOffLatF32 = 0x00000;
    static constexpr size_t kOffLatF16 = 0x06000;
    static constexpr size_t kOffIds    = 0x09000;
    static constexpr size_t kOffWts    = 0x09400;
    static constexpr size_t kOffOutF32 = 0x10000;
    static constexpr size_t kOffOutF16 = 0x16000;

    void enqueue_layer(int layer, int M, int k_exp, bool fp16_io, bool direct_no_copy) {
        int slots = M * k_exp;
        int n = M * 768;

        // Overlap clearing device-local d_out with pass 1 inside CUDA Graph / stream.
        CUCK(cudaMemsetAsync(d_out, 0, (size_t)n * sizeof(float), st));

        float* x_ptr = d_x;
        int* ids_ptr = d_ids;
        float* wts_ptr = d_wts;
        float* h_dev_out32 = nullptr;
        uint16_t* h_dev_out16 = nullptr;

        if (!direct_no_copy) {
            char* hb = mapped_ok ? (char*)h_dev_base : nullptr;
            if (mapped_ok) {
                ids_ptr = (int*)(hb + kOffIds);
                wts_ptr = (float*)(hb + kOffWts);
                h_dev_out32 = (float*)(hb + kOffOutF32);
                h_dev_out16 = (uint16_t*)(hb + kOffOutF16);
                if (fp16_io) {
                    uint16_t* hx16 = (uint16_t*)(hb + kOffLatF16);
                    void* args[] = {&hx16, &d_x, &n};
                    DRCK(cuLaunchKernel(fn_f16_to_f32, (n + 255) / 256, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
                    x_ptr = d_x;
                } else {
                    x_ptr = (float*)(hb + kOffLatF32);
                }
            } else {
                char* host = (char*)h_base;
                CUCK(cudaMemcpyAsync(d_ids, host + kOffIds, (size_t)slots * sizeof(int), cudaMemcpyHostToDevice, st));
                CUCK(cudaMemcpyAsync(d_wts, host + kOffWts, (size_t)slots * sizeof(float), cudaMemcpyHostToDevice, st));
                CUCK(cudaMemcpyAsync(d_x, host + kOffLatF32, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, st));
            }
        }

        {
            void* args[] = {&d_up_codes[layer], &d_up_scales[layer], &x_ptr, &ids_ptr, &k_exp, &d_h};
            DRCK(cuLaunchKernel(fn_up, 4096 / 32, slots, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
        }
        {
            void* args[] = {&d_down_codes[layer], &d_down_scales[layer], &d_h, &ids_ptr, &wts_ptr, &k_exp, &d_out};
            DRCK(cuLaunchKernel(fn_down, 768 / 16, slots, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
        }

        if (!direct_no_copy) {
            if (mapped_ok) {
                if (fp16_io) {
                    void* args[] = {&d_out, &h_dev_out16, &n};
                    DRCK(cuLaunchKernel(fn_f32_to_f16, (n + 255) / 256, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
                } else {
                    void* args[] = {&d_out, &h_dev_out32, &n};
                    DRCK(cuLaunchKernel(fn_copy_f32, (n + 255) / 256, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr));
                }
            } else {
                CUCK(cudaMemcpyAsync((char*)h_base + kOffOutF32, d_out, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, st));
            }
        }
    }
};

}  // namespace

extern "C" {

void* nano_cuda_init(size_t* free_before, size_t* total_out, char* dev_name, int name_cap) {
    // Must be called BEFORE cudaFree(0) / context initialization.
    cudaError_t fe = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
    if (fe != cudaSuccess && fe != cudaErrorSetOnActiveProcess) {
        fprintf(stderr, "[WARN] cudaSetDeviceFlags(Spin|MapHost): %s\n", cudaGetErrorString(fe));
    }
    auto* s = new CudaProtoState();
    CUCK(cudaSetDevice(0));
    CUCK(cudaFree(0));
    DRCK(cuCtxGetCurrent(&s->ctx));
    cudaDeviceProp prop{};
    CUCK(cudaGetDeviceProperties(&prop, 0));
    if (dev_name && name_cap > 0) std::snprintf(dev_name, name_cap, "%s", prop.name);
    size_t f = 0, t = 0;
    CUCK(cudaMemGetInfo(&f, &t));
    if (free_before) *free_before = f;
    if (total_out) *total_out = t;

    CUCK(cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking));

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, kCudaMxfp4Src, "nano_mxfp4_v2.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
        throw std::runtime_error("nvrtcCreateProgram failed");
    const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
    nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
    if (rc != NVRTC_SUCCESS) {
        size_t ls = 0;
        nvrtcGetProgramLogSize(prog, &ls);
        std::string log(ls, '\0');
        nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error("NVRTC compile failed:\n" + log);
    }
    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    nvrtcGetPTX(prog, ptx.data());
    nvrtcDestroyProgram(&prog);

    char errlog[4096] = {};
    CUjit_option jopts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* jvals[] = {errlog, (void*)sizeof(errlog)};
    CUresult lrc = cuModuleLoadDataEx(&s->mod, ptx.c_str(), 2, jopts, jvals);
    if (lrc != CUDA_SUCCESS) throw std::runtime_error(std::string("cuModuleLoadDataEx failed: ") + errlog);

    DRCK(cuModuleGetFunction(&s->fn_up, s->mod, "moe_up_act_v2"));
    DRCK(cuModuleGetFunction(&s->fn_down, s->mod, "moe_down_combine_v2"));
    DRCK(cuModuleGetFunction(&s->fn_copy_f32, s->mod, "copy_f32"));
    DRCK(cuModuleGetFunction(&s->fn_f16_to_f32, s->mod, "f16_to_f32"));
    DRCK(cuModuleGetFunction(&s->fn_f32_to_f16, s->mod, "f32_to_f16"));

    CUCK(cudaMalloc(&s->d_h, (size_t)kMaxM * kKexp * 4096 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_out, (size_t)kMaxM * 768 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_x, (size_t)kMaxM * 768 * sizeof(float)));
    CUCK(cudaMalloc(&s->d_ids, (size_t)kMaxM * kKexp * sizeof(int)));
    CUCK(cudaMalloc(&s->d_wts, (size_t)kMaxM * kKexp * sizeof(float)));
    return s;
}

int nano_cuda_upload_layer(void* handle, const uint8_t* up_host, const uint8_t* down_host) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    if (s->n_layers >= kMaxLayers) throw std::runtime_error("too many layers");
    if (!s->scratch_codes) {
        s->scratch_codes = (uint8_t*)std::malloc(kCodesBytes);
        s->scratch_scales = (uint8_t*)std::malloc(kScalesBytes);
        if (!s->scratch_codes || !s->scratch_scales) throw std::runtime_error("repack scratch malloc failed");
    }
    int idx = s->n_layers;
    CUCK(cudaMalloc(&s->d_up_codes[idx], kCodesBytes));
    CUCK(cudaMalloc(&s->d_up_scales[idx], kScalesBytes));
    CUCK(cudaMalloc(&s->d_down_codes[idx], kCodesBytes));
    CUCK(cudaMalloc(&s->d_down_scales[idx], kScalesBytes));

    repack_mxfp4_soa(up_host, s->scratch_codes, s->scratch_scales);
    CUCK(cudaMemcpy(s->d_up_codes[idx], s->scratch_codes, kCodesBytes, cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(s->d_up_scales[idx], s->scratch_scales, kScalesBytes, cudaMemcpyHostToDevice));

    repack_mxfp4_soa(down_host, s->scratch_codes, s->scratch_scales);
    CUCK(cudaMemcpy(s->d_down_codes[idx], s->scratch_codes, kCodesBytes, cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(s->d_down_scales[idx], s->scratch_scales, kScalesBytes, cudaMemcpyHostToDevice));

    s->n_layers++;
    return idx;
}

void nano_cuda_free_repack_scratch(void* handle) {
    auto* s = (CudaProtoState*)handle;
    if (s->scratch_codes) { std::free(s->scratch_codes); s->scratch_codes = nullptr; }
    if (s->scratch_scales) { std::free(s->scratch_scales); s->scratch_scales = nullptr; }
}

void nano_cuda_meminfo(size_t* free_out, size_t* total_out) {
    CUCK(cudaSetDevice(0));
    CUCK(cudaMemGetInfo(free_out, total_out));
}

int nano_cuda_register_host(void* handle, void* ptr, size_t bytes, int* mapped_out, char* err_buf, int err_cap) {
    auto* s = (CudaProtoState*)handle;
    cudaError_t e = cudaSetDevice(0);
    if (e != cudaSuccess) {
        if (err_buf) std::snprintf(err_buf, err_cap, "%s", cudaGetErrorString(e));
        return -1;
    }
    e = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
    if (e != cudaSuccess) {
        if (err_buf) std::snprintf(err_buf, err_cap, "%s", cudaGetErrorString(e));
        return -1;
    }
    s->h_base = ptr;
    s->h_bytes = bytes;
    void* devp = nullptr;
    e = cudaHostGetDevicePointer(&devp, ptr, 0);
    if (e == cudaSuccess && devp) {
        s->h_dev_base = devp;
        s->mapped_ok = true;
    } else {
        s->mapped_ok = false;
        if (err_buf) std::snprintf(err_buf, err_cap, "cudaHostGetDevicePointer: %s", cudaGetErrorString(e));
    }
    if (mapped_out) *mapped_out = s->mapped_ok ? 1 : 0;
    return 0;
}

void nano_cuda_set_inputs_direct(void* handle, const float* x, const int* ids, const float* wts, int M, int k_exp) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    CUCK(cudaMemcpyAsync(s->d_x, x, (size_t)M * 768 * sizeof(float), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_ids, ids, (size_t)M * k_exp * sizeof(int), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaMemcpyAsync(s->d_wts, wts, (size_t)M * k_exp * sizeof(float), cudaMemcpyHostToDevice, s->st));
    CUCK(cudaStreamSynchronize(s->st));
}

void nano_cuda_run_direct(void* handle, int layer, int M, int k_exp) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    s->enqueue_layer(layer, M, k_exp, false, true);
}

void nano_cuda_get_out_direct(void* handle, float* out, int M) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    CUCK(cudaMemcpyAsync(out, s->d_out, (size_t)M * 768 * sizeof(float), cudaMemcpyDeviceToHost, s->st));
    CUCK(cudaStreamSynchronize(s->st));
}

void nano_cuda_run_staged(void* handle, int layer, int M, int k_exp, int fp16_io) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    s->enqueue_layer(layer, M, k_exp, fp16_io != 0, false);
}

void nano_cuda_capture_graph(void* handle, int layer, int mode, int M, int k_exp, int fp16_io) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    if (s->graph_ready[layer][mode]) return;
    s->enqueue_layer(layer, M, k_exp, fp16_io != 0, false);
    CUCK(cudaStreamSynchronize(s->st));
    CUCK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal));
    s->enqueue_layer(layer, M, k_exp, fp16_io != 0, false);
    CUCK(cudaStreamEndCapture(s->st, &s->graphs[layer][mode]));
    CUCK(cudaGraphInstantiate(&s->execs[layer][mode], s->graphs[layer][mode], nullptr, nullptr, 0));
    s->graph_ready[layer][mode] = true;
}

void nano_cuda_launch_graph(void* handle, int layer, int mode) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    CUCK(cudaGraphLaunch(s->execs[layer][mode], s->st));
}

void nano_cuda_sync(void* handle) {
    auto* s = (CudaProtoState*)handle;
    CUCK(cudaSetDevice(0));
    CUCK(cudaStreamSynchronize(s->st));
}

void nano_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* s = (CudaProtoState*)handle;
    nano_cuda_free_repack_scratch(handle);
    (void)cudaSetDevice(0);
    for (int l = 0; l < kMaxLayers; ++l) {
        for (int m = 0; m < 4; ++m) {
            if (s->graph_ready[l][m]) {
                (void)cudaGraphExecDestroy(s->execs[l][m]);
                (void)cudaGraphDestroy(s->graphs[l][m]);
            }
        }
        if (s->d_up_codes[l]) (void)cudaFree(s->d_up_codes[l]);
        if (s->d_up_scales[l]) (void)cudaFree(s->d_up_scales[l]);
        if (s->d_down_codes[l]) (void)cudaFree(s->d_down_codes[l]);
        if (s->d_down_scales[l]) (void)cudaFree(s->d_down_scales[l]);
    }
    if (s->h_base) (void)cudaHostUnregister(s->h_base);
    if (s->d_h) (void)cudaFree(s->d_h);
    if (s->d_out) (void)cudaFree(s->d_out);
    if (s->d_x) (void)cudaFree(s->d_x);
    if (s->d_ids) (void)cudaFree(s->d_ids);
    if (s->d_wts) (void)cudaFree(s->d_wts);
    if (s->st) (void)cudaStreamDestroy(s->st);
    if (s->mod) (void)cuModuleUnload(s->mod);
    delete s;
}

}  // extern "C"
