// Standalone dual-GPU prototype & benchmark v2 for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
// Upgrades vs v1:
//   - Lossless SoA repack (16-byte-aligned uint4 codes + separate uint8 E8M0 scales, 0 extra VRAM)
//   - Coalesced uint4 loads + branchless LUT + SMEM activation reuse across 16 rows on BOTH GPUs
//   - hipDeviceScheduleSpin + cudaDeviceScheduleSpin + zero-copy mapped host latent/ids/wts/out
//   - Arrow Lake-P tuned AVX2 2-row unrolled CPU kernel + thread sweep {6, 12, 14, 16}
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" {
void nano_ref_moe_fp32(const uint8_t* up_bank, const uint8_t* down_bank,
                       const float* latent, const int* expert_ids,
                       const float* expert_weights, int k_exp, float* out);
void nano_cpu_moe_avx2(const uint8_t* up_bank, const uint8_t* down_bank,
                       const float* latent, const int* expert_ids,
                       const float* expert_wts, int M, int k_exp, int n_threads,
                       float* scratch_h, float* out);
int nano_cpu_max_threads();

void* nano_cuda_init(size_t* free_before, size_t* total_out, char* dev_name, int name_cap);
int nano_cuda_upload_layer(void* handle, const uint8_t* up_host, const uint8_t* down_host);
void nano_cuda_free_repack_scratch(void* handle);
void nano_cuda_meminfo(size_t* free_out, size_t* total_out);
int nano_cuda_register_host(void* handle, void* ptr, size_t bytes, int* mapped_out, char* err_buf, int err_cap);
void nano_cuda_set_inputs_direct(void* handle, const float* x, const int* ids, const float* wts, int M, int k_exp);
void nano_cuda_run_direct(void* handle, int layer, int M, int k_exp);
void nano_cuda_get_out_direct(void* handle, float* out, int M);
void nano_cuda_run_staged(void* handle, int layer, int M, int k_exp, int fp16_io);
void nano_cuda_capture_graph(void* handle, int layer, int mode, int M, int k_exp, int fp16_io);
void nano_cuda_launch_graph(void* handle, int layer, int mode);
void nano_cuda_sync(void* handle);
void nano_cuda_destroy(void* handle);
}

namespace {

#define HIPCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(std::string("HIP ") + #x + ": " + hipGetErrorString(e_)); } while (0)

constexpr size_t kHidden = 768;
constexpr size_t kInter = 4096;
constexpr size_t kExperts = 512;
constexpr size_t kKexp = 10;
constexpr size_t kMaxM = 8;
constexpr size_t kExpBytes = 4096ull * 768ull / 32ull * 17ull;           // 1,671,168 B
constexpr size_t kExpBlocks = 4096ull * 768ull / 32ull;                  //    98,304 blocks
constexpr size_t kExpCodesBytes = kExpBlocks * 16ull;                    // 1,572,864 B
constexpr size_t kExpScalesBytes = kExpBlocks;                           //    98,304 B
constexpr size_t kLayerBlocks = kExpBlocks * kExperts;                   // 50,331,648 blocks
constexpr size_t kLayerCodesBytes = kLayerBlocks * 16ull;                // 805,306,368 B (768 MiB)
constexpr size_t kLayerScalesBytes = kLayerBlocks;                       //  50,331,648 B ( 48 MiB)
constexpr size_t kLayerTensorBytes = kExpBytes * kExperts;               // 855,638,016 B

// Staging buffer layout (matches nano_5060m_cuda.cpp)
constexpr size_t kOffLatF32 = 0x00000;
constexpr size_t kOffLatF16 = 0x06000;
constexpr size_t kOffIds    = 0x09000;
constexpr size_t kOffWts    = 0x09400;
constexpr size_t kOffOutF32 = 0x10000;
constexpr size_t kOffOutF16 = 0x16000;
constexpr size_t kStageBytes = 1u << 20;

// ---- Minimal GGUF v3 mmap reader ----
struct MmapFile {
    int fd = -1;
    uint8_t* data = nullptr;
    size_t len = 0;
    explicit MmapFile(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open failed: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        len = (size_t)st.st_size;
        void* p = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        data = (uint8_t*)p;
    }
    ~MmapFile() {
        if (data) munmap(data, len);
        if (fd >= 0) close(fd);
    }
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
};

struct BufReader {
    const uint8_t* p;
    const uint8_t* end;
    template <class T> T read() {
        if (p + sizeof(T) > end) throw std::runtime_error("GGUF EOF");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        if (p + n > end) throw std::runtime_error("GGUF str EOF");
        std::string s((const char*)p, (size_t)n);
        p += n;
        return s;
    }
    void skip_val(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3: p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 10: case 11: case 12: p += 8; break;
            case 8: (void)read_str(); break;
            case 9: {
                uint32_t et = read<uint32_t>();
                uint64_t cnt = read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default: throw std::runtime_error("unsupported GGUF kv type " + std::to_string(t));
        }
        if (p > end) throw std::runtime_error("GGUF skip EOF");
    }
};

struct TensorView {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type = 0;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

void parse_gguf_shard(const MmapFile& f, std::map<std::string, TensorView>& out) {
    BufReader br{f.data, f.data + f.len};
    if (std::memcmp(br.p, "GGUF", 4) != 0) throw std::runtime_error("bad GGUF magic");
    br.p += 4;
    uint32_t ver = br.read<uint32_t>();
    if (ver != 3) throw std::runtime_error("expected GGUF v3");
    uint64_t n_tensors = br.read<uint64_t>();
    uint64_t n_kv = br.read<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = br.read_str();
        uint32_t vt = br.read<uint32_t>();
        if (k == "general.alignment" && (vt == 4 || vt == 10)) {
            align = (vt == 4) ? (uint64_t)br.read<uint32_t>() : br.read<uint64_t>();
        } else {
            br.skip_val(vt);
        }
    }
    struct RawInfo { std::string name; std::vector<uint64_t> ne; uint32_t type; uint64_t off; };
    std::vector<RawInfo> infos;
    infos.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawInfo ri;
        ri.name = br.read_str();
        uint32_t nd = br.read<uint32_t>();
        ri.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) ri.ne[d] = br.read<uint64_t>();
        ri.type = br.read<uint32_t>();
        ri.off = br.read<uint64_t>();
        infos.push_back(std::move(ri));
    }
    size_t hdr_end = (size_t)(br.p - f.data);
    size_t data_off = (hdr_end + align - 1) / align * align;
    for (auto& ri : infos) {
        if (ri.type != 39) continue;
        uint64_t nelem = 1;
        for (auto d : ri.ne) nelem *= d;
        size_t nb = (size_t)(nelem / 32) * 17;
        if (data_off + ri.off + nb > f.len) throw std::runtime_error("tensor OOB: " + ri.name);
        out[ri.name] = TensorView{ri.name, ri.ne, ri.type, f.data + data_off + ri.off, nb};
    }
}

void host_repack_soa(const uint8_t* src, size_t n_blocks, uint8_t* dst_codes, uint8_t* dst_scales) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* s = src + b * 17;
        dst_scales[b] = s[0];
        std::memcpy(dst_codes + b * 16, s + 1, 16);
    }
}

// ---- HIP Coalesced SoA uint4 MXFP4 Kernels for RX 7900 XTX (gfx1100, wave32) ----
__device__ __forceinline__ float hip_e8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : ((uint32_t)e << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float hip_decode_e2m1_2x(uint32_t nib) {
    constexpr uint64_t kLut = 0x0c08060403020100ull;
    uint32_t mag = (uint32_t)((kLut >> ((nib & 7u) << 3)) & 0xffu);
    uint32_t fbits = __float_as_uint((float)mag) ^ ((nib & 8u) << 28);
    return __uint_as_float(fbits);
}

__device__ __forceinline__ float hip_dot_word_mxfp4(uint32_t w, float4 xlo, float4 xhi) {
    float s = 0.0f;
    s = fmaf(hip_decode_e2m1_2x((w      ) & 15u), xlo.x, s);
    s = fmaf(hip_decode_e2m1_2x((w >>  4) & 15u), xhi.x, s);
    s = fmaf(hip_decode_e2m1_2x((w >>  8) & 15u), xlo.y, s);
    s = fmaf(hip_decode_e2m1_2x((w >> 12) & 15u), xhi.y, s);
    s = fmaf(hip_decode_e2m1_2x((w >> 16) & 15u), xlo.z, s);
    s = fmaf(hip_decode_e2m1_2x((w >> 20) & 15u), xhi.z, s);
    s = fmaf(hip_decode_e2m1_2x((w >> 24) & 15u), xlo.w, s);
    s = fmaf(hip_decode_e2m1_2x((w >> 28) & 15u), xhi.w, s);
    return s;
}

__device__ __forceinline__ float hip_dot_mxfp4_block_u4(uint4 c, uint8_t eb, const float4* x4) {
    float bsum = hip_dot_word_mxfp4(c.x, x4[0], x4[4])
               + hip_dot_word_mxfp4(c.y, x4[1], x4[5])
               + hip_dot_word_mxfp4(c.z, x4[2], x4[6])
               + hip_dot_word_mxfp4(c.w, x4[3], x4[7]);
    return bsum * (0.5f * hip_e8m0_to_f32(eb));
}

// Grid: (4096 / 32, slots) = (128, slots), Block: 256 (8 lanes/row, 32 rows/block).
__global__ void hip_moe_up_act_v2(const uint4* __restrict__ up_codes,
                                  const uint8_t* __restrict__ up_scales,
                                  const float* __restrict__ x_in,
                                  const int* __restrict__ expert_ids,
                                  int k_exp,
                                  bool packed_staged,
                                  float* __restrict__ h_out) {
    __shared__ __align__(16) float xs[768];
    const int slot = blockIdx.y;
    const int tok = slot / k_exp;
    const int e = packed_staged ? slot : expert_ids[slot];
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
        sum += hip_dot_mxfp4_block_u4(up_codes[base_blk + b], up_scales[base_blk + b], xs4 + b * 8);
    }
    sum += __shfl_xor(sum, 4, 32);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 1, 32);
    if (lane8 == 0) {
        float t = 16.0f * tanhf(fmaxf(0.0f, sum) * 0.0625f);
        h_out[(size_t)slot * 4096 + row] = t * t;
    }
}

// Grid: (768 / 16, slots) = (48, slots), Block: 256 (8 warps, 2 rows/warp = 16 rows/block).
__global__ void hip_moe_down_combine_v2(const uint4* __restrict__ down_codes,
                                        const uint8_t* __restrict__ down_scales,
                                        const float* __restrict__ h_in,
                                        const int* __restrict__ expert_ids,
                                        const float* __restrict__ expert_wts,
                                        int k_exp,
                                        bool packed_staged,
                                        float* __restrict__ out) {
    __shared__ __align__(16) float hs[4096];
    const int slot = blockIdx.y;
    const int tok = slot / k_exp;
    const int e = packed_staged ? slot : expert_ids[slot];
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
            sum += hip_dot_mxfp4_block_u4(down_codes[base_blk + b], down_scales[base_blk + b], hs4 + b * 8);
        }
        sum += __shfl_xor(sum, 16, 32);
        sum += __shfl_xor(sum, 8, 32);
        sum += __shfl_xor(sum, 4, 32);
        sum += __shfl_xor(sum, 2, 32);
        sum += __shfl_xor(sum, 1, 32);
        if (lane == 0) {
            atomicAdd(&out[(size_t)tok * 768 + row], sum * w);
        }
    }
}

__global__ void hip_copy_f32(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}
__global__ void hip_f32_to_f16(const float* __restrict__ in, _Float16* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (_Float16)in[i];
}
__global__ void hip_f16_to_f32(const _Float16* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)in[i];
}

__global__ void hip_busy_wait(uint64_t cycles, uint64_t* sink) {
    uint64_t t0 = clock64();
    while (clock64() - t0 < cycles) {}
    if (threadIdx.x == 0 && blockIdx.x == 0) *sink = clock64() - t0;
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    size_t idx = (size_t)std::clamp(p * (double)(v.size() - 1), 0.0, (double)(v.size() - 1));
    return v[idx];
}

double rel_l2(const float* a, const float* b, size_t n, float& max_abs) {
    double num = 0.0, den = 0.0;
    max_abs = 0.f;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
        max_abs = std::max(max_abs, (float)std::abs(d));
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

void fill_random_step(std::mt19937& rng, int M, int k_exp,
                      std::vector<int>& ids, std::vector<float>& wts) {
    std::uniform_int_distribution<int> ed(0, (int)kExperts - 1);
    std::uniform_real_distribution<float> wd(0.2f, 1.0f);
    ids.resize(M * k_exp);
    wts.resize(M * k_exp);
    for (int t = 0; t < M; ++t) {
        float sum = 0.f;
        for (int j = 0; j < k_exp; ++j) {
            int cand;
            bool dup;
            do {
                cand = ed(rng);
                dup = false;
                for (int q = 0; q < j; ++q) if (ids[t * k_exp + q] == cand) { dup = true; break; }
            } while (dup);
            ids[t * k_exp + j] = cand;
            float w = wd(rng);
            wts[t * k_exp + j] = w;
            sum += w;
        }
        for (int j = 0; j < k_exp; ++j) wts[t * k_exp + j] *= 3.16f / sum;
    }
}

uint64_t calibrate_xtx_cycles(double target_us, hipStream_t st, uint64_t* d_sink) {
    uint64_t probe = 200000;
    HIPCK(hipStreamSynchronize(st));
    auto t0 = std::chrono::steady_clock::now();
    hip_busy_wait<<<1, 32, 0, st>>>(probe, d_sink);
    HIPCK(hipStreamSynchronize(st));
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    uint64_t probe2 = probe * 10;
    t0 = std::chrono::steady_clock::now();
    hip_busy_wait<<<1, 32, 0, st>>>(probe2, d_sink);
    HIPCK(hipStreamSynchronize(st));
    double us2 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    double cyc_per_us = (double)(probe2 - probe) / std::max(us2 - us, 1.0);
    return (uint64_t)std::max(1000.0, target_us * cyc_per_us);
}

}  // namespace

int main() try {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](auto t0) {
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    };
    auto us_since = [](auto t0) {
        return std::chrono::duration<double, std::micro>(clk::now() - t0).count();
    };

    // Enable low-latency spin sync BEFORE any HIP/CUDA context creation!
    hipError_t hfe = hipSetDeviceFlags(hipDeviceScheduleSpin);
    if (hfe != hipSuccess) {
        fprintf(stderr, "[WARN] hipSetDeviceFlags(Spin): %s\n", hipGetErrorString(hfe));
    }

    const std::string dir = "/home/weizhenghuang/qwen4/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/";
    const std::vector<std::string> shards = {
        dir + "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        dir + "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf",
    };

    printf("=== Mistral 5 Nano (UD-Q4_K_XL) RTX 5060M 4-Layer Prototype v2 (SoA uint4 + Spin + Mapped IO) ===\n");
    std::vector<std::unique_ptr<MmapFile>> mmaps;
    std::map<std::string, TensorView> tensors;
    for (const auto& p : shards) {
        mmaps.push_back(std::make_unique<MmapFile>(p));
        parse_gguf_shard(*mmaps.back(), tensors);
    }

    const int kLayers[4] = {3, 4, 5, 7};
    std::vector<const uint8_t*> up_ptrs(4), down_ptrs(4);
    for (int i = 0; i < 4; ++i) {
        std::string su = "blk." + std::to_string(kLayers[i]) + ".ffn_up_exps.weight";
        std::string sd = "blk." + std::to_string(kLayers[i]) + ".ffn_down_exps.weight";
        const auto& tu = tensors.at(su);
        const auto& td = tensors.at(sd);
        if (tu.ne.size() < 3 || tu.ne[0] != kHidden || tu.ne[1] != kInter || tu.ne[2] != kExperts ||
            tu.nbytes != kLayerTensorBytes)
            throw std::runtime_error("unexpected shape/size for " + su);
        if (td.ne.size() < 3 || td.ne[0] != kInter || td.ne[1] != kHidden || td.ne[2] != kExperts ||
            td.nbytes != kLayerTensorBytes)
            throw std::runtime_error("unexpected shape/size for " + sd);
        up_ptrs[i] = tu.data;
        down_ptrs[i] = td.data;
    }
    printf("[OK] Verified 8 real MXFP4 expert bank tensors (blk.3, 4, 5, 7 = 6.375 GiB)\n");

    // Init CUDA BEFORE HIP context? Both set spin flags cleanly before first call.
    size_t cfree0 = 0, ctot = 0;
    char cname[256] = {};
    void* cu = nano_cuda_init(&cfree0, &ctot, cname, sizeof(cname));
    printf("CUDA device: %s (%.2f GiB free / %.2f GiB total)\n",
           cname, cfree0 / 1073741824.0, ctot / 1073741824.0);

    // Init HIP (RX 7900 XTX)
    HIPCK(hipSetDevice(0));
    hipDeviceProp_t hprop{};
    HIPCK(hipGetDeviceProperties(&hprop, 0));
    hipStream_t hst;
    HIPCK(hipStreamCreateWithFlags(&hst, hipStreamNonBlocking));
    size_t hfree0 = 0, htot = 0;
    HIPCK(hipMemGetInfo(&hfree0, &htot));
    printf("HIP  device: %s (%.2f GiB free / %.2f GiB total)\n",
           hprop.name, hfree0 / 1073741824.0, htot / 1073741824.0);

    // Test 1: SoA repack + 4-layer upload to RTX 5060M (exact same 6.375 GiB, 0 extra VRAM)
    auto tup0 = clk::now();
    for (int i = 0; i < 4; ++i) {
        int slot = nano_cuda_upload_layer(cu, up_ptrs[i], down_ptrs[i]);
        if (slot != i) throw std::runtime_error("layer slot mismatch");
    }
    nano_cuda_free_repack_scratch(cu);
    double up_ms = ms_since(tup0);
    size_t cfree1 = 0;
    nano_cuda_meminfo(&cfree1, &ctot);
    double uploaded_gib = (4.0 * 2.0 * (double)kLayerTensorBytes) / 1073741824.0;
    printf("\n[Test 1] SoA repack + 4-layer upload to RTX 5060M: %.3f GiB in %.2f s (%.2f GiB/s)\n",
           uploaded_gib, up_ms / 1000.0, uploaded_gib / (up_ms / 1000.0));
    printf("         RTX 5060M VRAM: %.2f MiB free before -> %.2f MiB free after (delta %.2f MiB)\n",
           cfree0 / 1048576.0, cfree1 / 1048576.0, (cfree0 - cfree1) / 1048576.0);

    // Repack blk.3 to SoA and upload to XTX (Tier-1 baseline)
    uint8_t *hx_up_codes = nullptr, *hx_up_scales = nullptr;
    uint8_t *hx_down_codes = nullptr, *hx_down_scales = nullptr;
    uint8_t *hx_stage_up_c = nullptr, *hx_stage_up_s = nullptr;
    uint8_t *hx_stage_down_c = nullptr, *hx_stage_down_s = nullptr;
    float *hx_h = nullptr, *hx_x = nullptr, *hx_out = nullptr;
    _Float16 *hx_x16 = nullptr, *hx_out16 = nullptr;
    int* hx_ids = nullptr;
    float* hx_wts = nullptr;
    uint64_t* hx_sink = nullptr;

    {
        uint8_t* tmp_c = (uint8_t*)std::malloc(kLayerCodesBytes);
        uint8_t* tmp_s = (uint8_t*)std::malloc(kLayerScalesBytes);
        if (!tmp_c || !tmp_s) throw std::runtime_error("XTX repack scratch malloc failed");
        HIPCK(hipMalloc(&hx_up_codes, kLayerCodesBytes));
        HIPCK(hipMalloc(&hx_up_scales, kLayerScalesBytes));
        HIPCK(hipMalloc(&hx_down_codes, kLayerCodesBytes));
        HIPCK(hipMalloc(&hx_down_scales, kLayerScalesBytes));
        host_repack_soa(up_ptrs[0], kLayerBlocks, tmp_c, tmp_s);
        HIPCK(hipMemcpy(hx_up_codes, tmp_c, kLayerCodesBytes, hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(hx_up_scales, tmp_s, kLayerScalesBytes, hipMemcpyHostToDevice));
        host_repack_soa(down_ptrs[0], kLayerBlocks, tmp_c, tmp_s);
        HIPCK(hipMemcpy(hx_down_codes, tmp_c, kLayerCodesBytes, hipMemcpyHostToDevice));
        HIPCK(hipMemcpy(hx_down_scales, tmp_s, kLayerScalesBytes, hipMemcpyHostToDevice));
        std::free(tmp_c);
        std::free(tmp_s);
    }

    HIPCK(hipMalloc(&hx_stage_up_c, kKexp * kExpCodesBytes));
    HIPCK(hipMalloc(&hx_stage_up_s, kKexp * kExpScalesBytes));
    HIPCK(hipMalloc(&hx_stage_down_c, kKexp * kExpCodesBytes));
    HIPCK(hipMalloc(&hx_stage_down_s, kKexp * kExpScalesBytes));
    HIPCK(hipMalloc(&hx_h, kMaxM * kKexp * kInter * sizeof(float)));
    HIPCK(hipMalloc(&hx_x, kMaxM * kHidden * sizeof(float)));
    HIPCK(hipMalloc(&hx_x16, kMaxM * kHidden * sizeof(_Float16)));
    HIPCK(hipMalloc(&hx_out, kMaxM * kHidden * sizeof(float)));
    HIPCK(hipMalloc(&hx_out16, kMaxM * kHidden * sizeof(_Float16)));
    HIPCK(hipMalloc(&hx_ids, kMaxM * kKexp * sizeof(int)));
    HIPCK(hipMalloc(&hx_wts, kMaxM * kKexp * sizeof(float)));
    HIPCK(hipMalloc(&hx_sink, sizeof(uint64_t)));

    // Dual-registered zero-copy mapped staging buffer
    void* stage_buf = std::aligned_alloc(4096, kStageBytes);
    if (!stage_buf) throw std::runtime_error("aligned_alloc failed");
    std::memset(stage_buf, 0, kStageBytes);
    bool hip_mapped = false;
    void* h_hip_dev_base = nullptr;
    hipError_t hr = hipHostRegister(stage_buf, kStageBytes, hipHostRegisterMapped);
    if (hr == hipSuccess) {
        hr = hipHostGetDevicePointer(&h_hip_dev_base, stage_buf, 0);
        if (hr == hipSuccess && h_hip_dev_base) hip_mapped = true;
    } else {
        printf("[WARN] hipHostRegisterMapped failed: %s\n", hipGetErrorString(hr));
    }
    int cu_mapped = 0;
    char cerr[256] = {};
    int cr = nano_cuda_register_host(cu, stage_buf, kStageBytes, &cu_mapped, cerr, sizeof(cerr));
    if (cr != 0) throw std::runtime_error(std::string("cudaHostRegister failed: ") + cerr);
    printf("Dual-registered staging buffer (1 MiB): HIP mapped=%s | CUDA mapped=%s\n",
           hip_mapped ? "YES" : "NO", cu_mapped ? "YES" : "NO");

    char* sb = (char*)stage_buf;
    float* h_lat_f32 = (float*)(sb + kOffLatF32);
    _Float16* h_lat_f16 = (_Float16*)(sb + kOffLatF16);
    int* h_ids = (int*)(sb + kOffIds);
    float* h_wts = (float*)(sb + kOffWts);
    float* h_out_f32 = (float*)(sb + kOffOutF32);
    _Float16* h_out_f16 = (_Float16*)(sb + kOffOutF16);

    char* hdb = (char*)h_hip_dev_base;
    float* hd_lat_f32 = hip_mapped ? (float*)(hdb + kOffLatF32) : nullptr;
    _Float16* hd_lat_f16 = hip_mapped ? (_Float16*)(hdb + kOffLatF16) : nullptr;
    float* hd_out_f32 = hip_mapped ? (float*)(hdb + kOffOutF32) : nullptr;
    _Float16* hd_out_f16 = hip_mapped ? (_Float16*)(hdb + kOffOutF16) : nullptr;

    // Pinned host buffers for PCIe 4.0 x4 staging baseline (SoA)
    uint8_t *pcie_pin_up_c = nullptr, *pcie_pin_up_s = nullptr;
    uint8_t *pcie_pin_dn_c = nullptr, *pcie_pin_dn_s = nullptr;
    HIPCK(hipHostMalloc(&pcie_pin_up_c, kKexp * kExpCodesBytes, hipHostMallocDefault));
    HIPCK(hipHostMalloc(&pcie_pin_up_s, kKexp * kExpScalesBytes, hipHostMallocDefault));
    HIPCK(hipHostMalloc(&pcie_pin_dn_c, kKexp * kExpCodesBytes, hipHostMallocDefault));
    HIPCK(hipHostMalloc(&pcie_pin_dn_s, kKexp * kExpScalesBytes, hipHostMallocDefault));

    auto xtx_send_f32 = [&](int n) {
        if (hip_mapped) hip_copy_f32<<<(n + 255) / 256, 256, 0, hst>>>(hx_x, hd_lat_f32, n);
        else HIPCK(hipMemcpyAsync(h_lat_f32, hx_x, (size_t)n * sizeof(float), hipMemcpyDeviceToHost, hst));
    };
    auto xtx_recv_f32 = [&](int n) {
        if (hip_mapped) hip_copy_f32<<<(n + 255) / 256, 256, 0, hst>>>(hd_out_f32, hx_out, n);
        else HIPCK(hipMemcpyAsync(hx_out, h_out_f32, (size_t)n * sizeof(float), hipMemcpyHostToDevice, hst));
    };
    auto xtx_send_f16 = [&](int n) {
        if (hip_mapped) hip_f32_to_f16<<<(n + 255) / 256, 256, 0, hst>>>(hx_x, hd_lat_f16, n);
        else {
            hip_f32_to_f16<<<(n + 255) / 256, 256, 0, hst>>>(hx_x, hx_x16, n);
            HIPCK(hipMemcpyAsync(h_lat_f16, hx_x16, (size_t)n * sizeof(_Float16), hipMemcpyDeviceToHost, hst));
        }
    };
    auto xtx_recv_f16 = [&](int n) {
        if (hip_mapped) hip_f16_to_f32<<<(n + 255) / 256, 256, 0, hst>>>(hd_out_f16, hx_out, n);
        else {
            HIPCK(hipMemcpyAsync(hx_out16, h_out_f16, (size_t)n * sizeof(_Float16), hipMemcpyHostToDevice, hst));
            hip_f16_to_f32<<<(n + 255) / 256, 256, 0, hst>>>(hx_out16, hx_out, n);
        }
    };

    // ---- Test 2: Numerical Parity Gate (blk.3, M=1, k=10 real experts) ----
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> lat(kMaxM * kHidden);
    for (float& v : lat) v = nd(rng);
    for (size_t t = 0; t < kMaxM; ++t) {
        float ss = 0.f;
        for (size_t i = 0; i < kHidden; ++i) ss += lat[t * kHidden + i] * lat[t * kHidden + i];
        float sc = 1.f / std::sqrt(ss / (float)kHidden + 1e-5f);
        for (size_t i = 0; i < kHidden; ++i) lat[t * kHidden + i] *= sc;
    }
    std::vector<int> ids;
    std::vector<float> wts;
    fill_random_step(rng, 1, (int)kKexp, ids, wts);

    std::vector<float> ref_out(kHidden), xtx_out(kHidden), cu_direct_out(kHidden),
                       cu_rt_f32_out(kHidden), cu_rt_f16_out(kHidden), cpu_avx2_out(kMaxM * kHidden);
    nano_ref_moe_fp32(up_ptrs[0], down_ptrs[0], lat.data(), ids.data(), wts.data(), (int)kKexp, ref_out.data());

    HIPCK(hipMemcpyAsync(hx_x, lat.data(), kMaxM * kHidden * sizeof(float), hipMemcpyHostToDevice, hst));
    HIPCK(hipMemcpyAsync(hx_ids, ids.data(), kKexp * sizeof(int), hipMemcpyHostToDevice, hst));
    HIPCK(hipMemcpyAsync(hx_wts, wts.data(), kKexp * sizeof(float), hipMemcpyHostToDevice, hst));
    HIPCK(hipMemsetAsync(hx_out, 0, kHidden * sizeof(float), hst));
    hip_moe_up_act_v2<<<dim3(kInter / 32, kKexp), 256, 0, hst>>>(
        (const uint4*)hx_up_codes, hx_up_scales, hx_x, hx_ids, (int)kKexp, false, hx_h);
    hip_moe_down_combine_v2<<<dim3(kHidden / 16, kKexp), 256, 0, hst>>>(
        (const uint4*)hx_down_codes, hx_down_scales, hx_h, hx_ids, hx_wts, (int)kKexp, false, hx_out);
    HIPCK(hipMemcpyAsync(xtx_out.data(), hx_out, kHidden * sizeof(float), hipMemcpyDeviceToHost, hst));
    HIPCK(hipStreamSynchronize(hst));

    nano_cuda_set_inputs_direct(cu, lat.data(), ids.data(), wts.data(), 1, (int)kKexp);
    nano_cuda_run_direct(cu, 0, 1, (int)kKexp);
    nano_cuda_sync(cu);
    nano_cuda_get_out_direct(cu, cu_direct_out.data(), 1);

    std::memcpy(h_ids, ids.data(), kKexp * sizeof(int));
    std::memcpy(h_wts, wts.data(), kKexp * sizeof(float));
    xtx_send_f32((int)kHidden);
    HIPCK(hipStreamSynchronize(hst));
    nano_cuda_run_staged(cu, 0, 1, (int)kKexp, 0);
    nano_cuda_sync(cu);
    xtx_recv_f32((int)kHidden);
    HIPCK(hipMemcpyAsync(cu_rt_f32_out.data(), hx_out, kHidden * sizeof(float), hipMemcpyDeviceToHost, hst));
    HIPCK(hipStreamSynchronize(hst));

    xtx_send_f16((int)kHidden);
    HIPCK(hipStreamSynchronize(hst));
    nano_cuda_run_staged(cu, 0, 1, (int)kKexp, 1);
    nano_cuda_sync(cu);
    xtx_recv_f16((int)kHidden);
    HIPCK(hipMemcpyAsync(cu_rt_f16_out.data(), hx_out, kHidden * sizeof(float), hipMemcpyDeviceToHost, hst));
    HIPCK(hipStreamSynchronize(hst));

    std::vector<float> cpu_scratch(kMaxM * kKexp * kInter);
    const int n_max_cpu = nano_cpu_max_threads();
    nano_cpu_moe_avx2(up_ptrs[0], down_ptrs[0], lat.data(), ids.data(), wts.data(),
                      1, (int)kKexp, n_max_cpu, cpu_scratch.data(), cpu_avx2_out.data());

    float ma1, ma2, ma3, ma4, ma5;
    double r1 = rel_l2(xtx_out.data(), ref_out.data(), kHidden, ma1);
    double r2 = rel_l2(cu_direct_out.data(), ref_out.data(), kHidden, ma2);
    double r3 = rel_l2(cu_rt_f32_out.data(), ref_out.data(), kHidden, ma3);
    double r4 = rel_l2(cu_rt_f16_out.data(), ref_out.data(), kHidden, ma4);
    double r5 = rel_l2(cpu_avx2_out.data(), ref_out.data(), kHidden, ma5);
    printf("\n[Test 2] Numerical Parity vs FP32 scalar reference (blk.3, 10 real MXFP4 experts)\n");
    printf("  XTX HIP v2 (Tier-1)    : max_abs=%.3e  rel_l2=%.3e  [%s]\n", ma1, r1, r1 < 1e-4 ? "PASS" : "FAIL");
    printf("  5060M CUDA v2 direct   : max_abs=%.3e  rel_l2=%.3e  [%s]\n", ma2, r2, r2 < 1e-4 ? "PASS" : "FAIL");
    printf("  5060M round-trip FP32  : max_abs=%.3e  rel_l2=%.3e  [%s]\n", ma3, r3, r3 < 1e-4 ? "PASS" : "FAIL");
    printf("  5060M round-trip FP16  : max_abs=%.3e  rel_l2=%.3e  [%s] (FP16 activation IO)\n", ma4, r4, r4 < 1e-2 ? "PASS" : "FAIL");
    printf("  CPU AVX2 v2 (%2dT)      : max_abs=%.3e  rel_l2=%.3e  [%s]\n", n_max_cpu, ma5, r5, r5 < 1e-4 ? "PASS" : "FAIL");
    if (r1 >= 1e-4 || r2 >= 1e-4 || r3 >= 1e-4 || r5 >= 1e-4)
        throw std::runtime_error("FP32 parity gate failed");

    // Pre-capture CUDA graphs for all 4 layers (0=M1 f32, 1=M1 f16, 2=M4 f32, 3=M8 f32)
    for (int l = 0; l < 4; ++l) {
        nano_cuda_capture_graph(cu, l, 0, 1, (int)kKexp, 0);
        nano_cuda_capture_graph(cu, l, 1, 1, (int)kKexp, 1);
        nano_cuda_capture_graph(cu, l, 2, 4, (int)kKexp, 0);
        nano_cuda_capture_graph(cu, l, 3, 8, (int)kKexp, 0);
    }

    const int kWarm = 20, kIters = 200;
    const int kTotal = kWarm + kIters;
    std::vector<std::vector<int>> step_ids(kTotal);
    std::vector<std::vector<float>> step_wts(kTotal);
    for (int i = 0; i < kTotal; ++i) fill_random_step(rng, (int)kMaxM, (int)kKexp, step_ids[i], step_wts[i]);

    const double bytes_10exp = (double)(kKexp * 2 * kExpBytes);
    auto report = [&](const char* label, std::vector<double>& times_us, double bytes = 0.0) {
        double med = percentile(times_us, 0.50);
        double p95 = percentile(times_us, 0.95);
        if (bytes > 0.0)
            printf("  %-44s med %7.1f us  p95 %7.1f us  (%5.1f GB/s)\n", label, med, p95, bytes / (med * 1e3));
        else
            printf("  %-44s med %7.1f us  p95 %7.1f us\n", label, med, p95);
        return med;
    };

    printf("\n[Test 3] Decode M=1 (k=10 experts = 33.42 MB; 5060M cycles blk.3,4,5,7)\n");
    std::vector<double> t_buf;
    t_buf.reserve(kIters);

    // 3.1 XTX VRAM resident
    t_buf.clear();
    for (int i = 0; i < kTotal; ++i) {
        HIPCK(hipMemcpyAsync(hx_ids, step_ids[i].data(), kKexp * sizeof(int), hipMemcpyHostToDevice, hst));
        HIPCK(hipMemcpyAsync(hx_wts, step_wts[i].data(), kKexp * sizeof(float), hipMemcpyHostToDevice, hst));
        HIPCK(hipStreamSynchronize(hst));
        auto t0 = clk::now();
        HIPCK(hipMemsetAsync(hx_out, 0, kHidden * sizeof(float), hst));
        hip_moe_up_act_v2<<<dim3(kInter / 32, kKexp), 256, 0, hst>>>(
            (const uint4*)hx_up_codes, hx_up_scales, hx_x, hx_ids, (int)kKexp, false, hx_h);
        hip_moe_down_combine_v2<<<dim3(kHidden / 16, kKexp), 256, 0, hst>>>(
            (const uint4*)hx_down_codes, hx_down_scales, hx_h, hx_ids, hx_wts, (int)kKexp, false, hx_out);
        HIPCK(hipStreamSynchronize(hst));
        if (i >= kWarm) t_buf.push_back(us_since(t0));
    }
    report("1) XTX VRAM resident (HIP v2)", t_buf, bytes_10exp);

    // 3.2a 5060M standalone (stream launch)
    t_buf.clear();
    for (int i = 0; i < kTotal; ++i) {
        int l = i & 3;
        nano_cuda_set_inputs_direct(cu, lat.data(), step_ids[i].data(), step_wts[i].data(), 1, (int)kKexp);
        auto t0 = clk::now();
        nano_cuda_run_direct(cu, l, 1, (int)kKexp);
        nano_cuda_sync(cu);
        if (i >= kWarm) t_buf.push_back(us_since(t0));
    }
    report("2a) 5060M standalone (stream v2)", t_buf, bytes_10exp);

    // 3.2b XTX <-> 5060M RT FP32 (stream launch)
    t_buf.clear();
    for (int i = 0; i < kTotal; ++i) {
        int l = i & 3;
        std::memcpy(h_ids, step_ids[i].data(), kKexp * sizeof(int));
        std::memcpy(h_wts, step_wts[i].data(), kKexp * sizeof(float));
        auto t0 = clk::now();
        xtx_send_f32((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        nano_cuda_run_staged(cu, l, 1, (int)kKexp, 0);
        nano_cuda_sync(cu);
        xtx_recv_f32((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        if (i >= kWarm) t_buf.push_back(us_since(t0));
    }
    double rt_stream_med = report("2b) XTX<->5060M RT FP32 (stream v2)", t_buf, bytes_10exp);

    // 3.3a XTX <-> 5060M RT FP32 (CUDA Graph)
    t_buf.clear();
    for (int i = 0; i < kTotal; ++i) {
        int l = i & 3;
        std::memcpy(h_ids, step_ids[i].data(), kKexp * sizeof(int));
        std::memcpy(h_wts, step_wts[i].data(), kKexp * sizeof(float));
        auto t0 = clk::now();
        xtx_send_f32((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        nano_cuda_launch_graph(cu, l, 0);
        nano_cuda_sync(cu);
        xtx_recv_f32((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        if (i >= kWarm) t_buf.push_back(us_since(t0));
    }
    double rt_graph_f32_med = report("3a) XTX<->5060M RT FP32 (Graph v2)", t_buf, bytes_10exp);

    // 3.3b XTX <-> 5060M RT FP16 (CUDA Graph)
    t_buf.clear();
    for (int i = 0; i < kTotal; ++i) {
        int l = i & 3;
        std::memcpy(h_ids, step_ids[i].data(), kKexp * sizeof(int));
        std::memcpy(h_wts, step_wts[i].data(), kKexp * sizeof(float));
        auto t0 = clk::now();
        xtx_send_f16((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        nano_cuda_launch_graph(cu, l, 1);
        nano_cuda_sync(cu);
        xtx_recv_f16((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        if (i >= kWarm) t_buf.push_back(us_since(t0));
    }
    report("3b) XTX<->5060M RT FP16 (Graph v2)", t_buf, bytes_10exp);

    // 3.4 Shortcut-MoE Overlap (100, 200, 400 us)
    printf("\n  Shortcut-MoE Overlap (XTX compute concurrent with 5060M Graph v2 FP32 RT):\n");
    for (double target_us : {100.0, 200.0, 400.0}) {
        uint64_t cyc = calibrate_xtx_cycles(target_us, hst, hx_sink);
        std::vector<double> t_solo, t_ovl;
        for (int i = 0; i < kTotal; ++i) {
            int l = i & 3;
            auto t0 = clk::now();
            hip_busy_wait<<<1, 32, 0, hst>>>(cyc, hx_sink);
            HIPCK(hipStreamSynchronize(hst));
            if (i >= kWarm) t_solo.push_back(us_since(t0));

            std::memcpy(h_ids, step_ids[i].data(), kKexp * sizeof(int));
            std::memcpy(h_wts, step_wts[i].data(), kKexp * sizeof(float));
            t0 = clk::now();
            xtx_send_f32((int)kHidden);
            HIPCK(hipStreamSynchronize(hst));
            hip_busy_wait<<<1, 32, 0, hst>>>(cyc, hx_sink);
            nano_cuda_launch_graph(cu, l, 0);
            nano_cuda_sync(cu);
            xtx_recv_f32((int)kHidden);
            HIPCK(hipStreamSynchronize(hst));
            if (i >= kWarm) t_ovl.push_back(us_since(t0));
        }
        double solo_med = percentile(t_solo, 0.50);
        double ovl_med = percentile(t_ovl, 0.50);
        printf("    window %3.0f us: XTX solo %6.1f us | overlapped %6.1f us | exposed 5060M overhead: %+6.1f us (%.1f%% hidden)\n",
               target_us, solo_med, ovl_med, ovl_med - solo_med,
               100.0 * std::clamp(1.0 - (ovl_med - solo_med) / rt_graph_f32_med, 0.0, 1.0));
    }

    // 3.5 CPU AVX2 thread sweep {6, 12, 14, 16} at k=10
    printf("\n  Host DDR5 CPU AVX2 v2 thread sweep (k=10, 33.42 MB, cycling 4 real layers):\n");
    int best_nt = n_max_cpu;
    double best_cpu_med = 1e18;
    for (int nt : {6, 12, 14, 16}) {
        if (nt > n_max_cpu) continue;
        t_buf.clear();
        for (int i = 0; i < 10 + 60; ++i) {
            int l = i & 3;
            auto t0 = clk::now();
            nano_cpu_moe_avx2(up_ptrs[l], down_ptrs[l], lat.data(),
                              step_ids[i].data(), step_wts[i].data(),
                              1, (int)kKexp, nt, cpu_scratch.data(), cpu_avx2_out.data());
            if (i >= 10) t_buf.push_back(us_since(t0));
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "5s) CPU AVX2 v2 nt=%2d (k=10)", nt);
        double m = report(lbl, t_buf, bytes_10exp);
        if (m < best_cpu_med) { best_cpu_med = m; best_nt = nt; }
    }
    printf("   -> Best CPU thread count: %dT (%.1f us)\n", best_nt, best_cpu_med);

    printf("\n  Host DDR5 CPU AVX2 v2 (best=%dT, cycling 4 real layers):\n", best_nt);
    for (int k : {10, 4, 3, 2}) {
        t_buf.clear();
        for (int i = 0; i < 10 + 80; ++i) {
            int l = i & 3;
            auto t0 = clk::now();
            nano_cpu_moe_avx2(up_ptrs[l], down_ptrs[l], lat.data(),
                              step_ids[i].data(), step_wts[i].data(),
                              1, k, best_nt, cpu_scratch.data(), cpu_avx2_out.data());
            if (i >= 10) t_buf.push_back(us_since(t0));
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "5) CPU AVX2 v2 k=%2d (%.2f MB)", k, (k * 2.0 * kExpBytes) / 1e6);
        report(lbl, t_buf, (double)(k * 2 * kExpBytes));
    }

    // 3.6 PCIe 4.0 x4 staging baseline (33.42 MB pinned RAM -> XTX + HIP v2 compute)
    t_buf.clear();
    for (int i = 0; i < 30; ++i) {
        int l = i & 3;
        for (size_t j = 0; j < kKexp; ++j) {
            int e = step_ids[i][j];
            host_repack_soa(up_ptrs[l] + (size_t)e * kExpBytes, kExpBlocks,
                            pcie_pin_up_c + j * kExpCodesBytes, pcie_pin_up_s + j * kExpScalesBytes);
            host_repack_soa(down_ptrs[l] + (size_t)e * kExpBytes, kExpBlocks,
                            pcie_pin_dn_c + j * kExpCodesBytes, pcie_pin_dn_s + j * kExpScalesBytes);
        }
        HIPCK(hipMemcpyAsync(hx_ids, step_ids[i].data(), kKexp * sizeof(int), hipMemcpyHostToDevice, hst));
        HIPCK(hipMemcpyAsync(hx_wts, step_wts[i].data(), kKexp * sizeof(float), hipMemcpyHostToDevice, hst));
        HIPCK(hipStreamSynchronize(hst));
        auto t0 = clk::now();
        HIPCK(hipMemcpyAsync(hx_stage_up_c, pcie_pin_up_c, kKexp * kExpCodesBytes, hipMemcpyHostToDevice, hst));
        HIPCK(hipMemcpyAsync(hx_stage_up_s, pcie_pin_up_s, kKexp * kExpScalesBytes, hipMemcpyHostToDevice, hst));
        HIPCK(hipMemcpyAsync(hx_stage_down_c, pcie_pin_dn_c, kKexp * kExpCodesBytes, hipMemcpyHostToDevice, hst));
        HIPCK(hipMemcpyAsync(hx_stage_down_s, pcie_pin_dn_s, kKexp * kExpScalesBytes, hipMemcpyHostToDevice, hst));
        HIPCK(hipMemsetAsync(hx_out, 0, kHidden * sizeof(float), hst));
        hip_moe_up_act_v2<<<dim3(kInter / 32, kKexp), 256, 0, hst>>>(
            (const uint4*)hx_stage_up_c, hx_stage_up_s, hx_x, hx_ids, (int)kKexp, true, hx_h);
        hip_moe_down_combine_v2<<<dim3(kHidden / 16, kKexp), 256, 0, hst>>>(
            (const uint4*)hx_stage_down_c, hx_stage_down_s, hx_h, hx_ids, hx_wts, (int)kKexp, true, hx_out);
        HIPCK(hipStreamSynchronize(hst));
        if (i >= 5) t_buf.push_back(us_since(t0));
    }
    double pcie_med = report("6) PCIe 4.0 x4 stage+HIP v2 (33.42 MB)", t_buf, bytes_10exp);
    printf("   -> 5060M Graph v2 RT is %.1fx faster than PCIe x4 staging, %.2fx faster than CPU %dT\n",
           pcie_med / rt_graph_f32_med, best_cpu_med / rt_graph_f32_med, best_nt);
    printf("   -> (stream v2 RT is %.1fx faster than PCIe x4 staging, %.2fx faster than CPU %dT)\n",
           pcie_med / rt_stream_med, best_cpu_med / rt_stream_med, best_nt);

    // ---- Test 4: Multi-Token Speculative Verification (M = 4, 8) ----
    printf("\n[Test 4] Multi-Token Speculative Verification (k=10 experts/tok)\n");
    for (int idx = 0; idx < 2; ++idx) {
        int M = (idx == 0) ? 4 : 8;
        int gmode = (idx == 0) ? 2 : 3;
        int slots = M * (int)kKexp;
        double mbytes = (double)(slots * 2 * kExpBytes);
        printf("  --- M = %d (%d expert calls = %.1f MB) ---\n", M, slots, mbytes / 1e6);

        t_buf.clear();
        for (int i = 0; i < 60; ++i) {
            HIPCK(hipMemcpyAsync(hx_ids, step_ids[i].data(), slots * sizeof(int), hipMemcpyHostToDevice, hst));
            HIPCK(hipMemcpyAsync(hx_wts, step_wts[i].data(), slots * sizeof(float), hipMemcpyHostToDevice, hst));
            HIPCK(hipStreamSynchronize(hst));
            auto t0 = clk::now();
            HIPCK(hipMemsetAsync(hx_out, 0, M * kHidden * sizeof(float), hst));
            hip_moe_up_act_v2<<<dim3(kInter / 32, slots), 256, 0, hst>>>(
                (const uint4*)hx_up_codes, hx_up_scales, hx_x, hx_ids, (int)kKexp, false, hx_h);
            hip_moe_down_combine_v2<<<dim3(kHidden / 16, slots), 256, 0, hst>>>(
                (const uint4*)hx_down_codes, hx_down_scales, hx_h, hx_ids, hx_wts, (int)kKexp, false, hx_out);
            HIPCK(hipStreamSynchronize(hst));
            if (i >= 10) t_buf.push_back(us_since(t0));
        }
        report("    XTX VRAM resident (HIP v2)", t_buf, mbytes);

        t_buf.clear();
        for (int i = 0; i < 60; ++i) {
            int l = i & 3;
            std::memcpy(h_ids, step_ids[i].data(), slots * sizeof(int));
            std::memcpy(h_wts, step_wts[i].data(), slots * sizeof(float));
            auto t0 = clk::now();
            xtx_send_f32(M * (int)kHidden);
            HIPCK(hipStreamSynchronize(hst));
            nano_cuda_launch_graph(cu, l, gmode);
            nano_cuda_sync(cu);
            xtx_recv_f32(M * (int)kHidden);
            HIPCK(hipStreamSynchronize(hst));
            if (i >= 10) t_buf.push_back(us_since(t0));
        }
        report("    XTX<->5060M RT FP32 (Graph v2)", t_buf, mbytes);

        t_buf.clear();
        for (int i = 0; i < 20; ++i) {
            int l = i & 3;
            auto t0 = clk::now();
            nano_cpu_moe_avx2(up_ptrs[l], down_ptrs[l], lat.data(),
                              step_ids[i].data(), step_wts[i].data(),
                              M, (int)kKexp, best_nt, cpu_scratch.data(), cpu_avx2_out.data());
            if (i >= 5) t_buf.push_back(us_since(t0));
        }
        report("    CPU AVX2 v2 (DDR5)", t_buf, mbytes);
    }

    // ---- Test 5: Sustained Thermal / Stability Check (1,000 layer calls) ----
    printf("\n[Test 5] Sustained Thermal/Stability Check (1,000 layer calls = 250 tokens x 4 layers on 5060M)\n");
    std::vector<double> t_first, t_last;
    auto ts0 = clk::now();
    for (int i = 0; i < 1000; ++i) {
        int sidx = i % kTotal;
        int l = i & 3;
        std::memcpy(h_ids, step_ids[sidx].data(), kKexp * sizeof(int));
        std::memcpy(h_wts, step_wts[sidx].data(), kKexp * sizeof(float));
        auto t0 = clk::now();
        xtx_send_f32((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        nano_cuda_launch_graph(cu, l, 0);
        nano_cuda_sync(cu);
        xtx_recv_f32((int)kHidden);
        HIPCK(hipStreamSynchronize(hst));
        double dt = us_since(t0);
        if (i < 100) t_first.push_back(dt);
        else if (i >= 900) t_last.push_back(dt);
    }
    double total_ms = ms_since(ts0);
    double med_first = percentile(t_first, 0.50);
    double med_last = percentile(t_last, 0.50);
    printf("  Total: %.1f ms (%.1f tok/s eqv for 4 layers) | first-100 med: %.1f us | last-100 med: %.1f us (delta %+.1f%%)\n",
           total_ms, 250.0 / (total_ms / 1000.0), med_first, med_last,
           100.0 * (med_last - med_first) / med_first);

    // Cleanup
    HIPCK(hipHostFree(pcie_pin_up_c));
    HIPCK(hipHostFree(pcie_pin_up_s));
    HIPCK(hipHostFree(pcie_pin_dn_c));
    HIPCK(hipHostFree(pcie_pin_dn_s));
    HIPCK(hipHostUnregister(stage_buf));
    nano_cuda_destroy(cu);
    std::free(stage_buf);
    HIPCK(hipFree(hx_up_codes));
    HIPCK(hipFree(hx_up_scales));
    HIPCK(hipFree(hx_down_codes));
    HIPCK(hipFree(hx_down_scales));
    HIPCK(hipFree(hx_stage_up_c));
    HIPCK(hipFree(hx_stage_up_s));
    HIPCK(hipFree(hx_stage_down_c));
    HIPCK(hipFree(hx_stage_down_s));
    HIPCK(hipFree(hx_h));
    HIPCK(hipFree(hx_x));
    HIPCK(hipFree(hx_x16));
    HIPCK(hipFree(hx_out));
    HIPCK(hipFree(hx_out16));
    HIPCK(hipFree(hx_ids));
    HIPCK(hipFree(hx_wts));
    HIPCK(hipFree(hx_sink));
    HIPCK(hipStreamDestroy(hst));
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
}
