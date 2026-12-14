// Experimental RTX 5060M (Blackwell) layer-pipeline prefill stage (branch exp-5060m-prefill).
// Runs layers [split_layer .. n_layers-1] on CUDA device 0 using:
//   - cuBLASLt FP8 E4M3 tensor cores (66-68 TFLOPS) for all dense projections
//   - PTX 8.7 NVFP4 (mxf4nvf4, 282 TFLOPS TC) for all routed MoE experts
//   - NVRTC-compiled CUDA kernels for hc, router, bucketing, GDN, and QSA
#include "cuda_stage.h"
#include "pack.h"
#include "kernels/cuda_stage_kernels.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <nvrtc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CUCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA ") + #x + ": " + cudaGetErrorString(e_)); } while (0)
#define LTCK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) \
    throw std::runtime_error(std::string("cuBLASLt ") + #x + ": status " + std::to_string((int)s_)); } while (0)
#define DRCK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m = nullptr; cuGetErrorString(r_, &m); \
    throw std::runtime_error(std::string("CU ") + #x + ": " + (m ? m : "?")); } } while (0)

namespace scoria {

namespace {

inline float f16_bits_to_f32(uint16_t h) {
    return (float)*reinterpret_cast<const _Float16*>(&h);
}
inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}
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
inline uint8_t host_f2ue4m3(float x) { return x <= 0.f ? 0 : (host_f2e4m3(x) & 0x7fu); }
inline float host_ue4m3_to_f(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) return std::ldexp((float)m * 0.125f, -6);
    return std::ldexp(1.f + (float)m * 0.125f, e - 7);
}
inline uint8_t host_f2e2m1(float x) {
    uint8_t s = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    uint8_t q = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3 :
                (a < 2.5f) ? 4 : (a < 3.5f) ? 5 : (a < 5.0f) ? 6 : 7;
    return s | q;
}

template <class T> T* cdalloc(size_t n) {
    T* p = nullptr;
    CUCK(cudaMalloc(&p, n * sizeof(T)));
    CUCK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T> T* cdupload(const T* h, size_t n) {
    T* p = nullptr;
    CUCK(cudaMalloc(&p, n * sizeof(T)));
    CUCK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct FP8Mat {
    uint8_t* w = nullptr;  // [N, K] FP8 E4M3
    float* s = nullptr;    // [N] per-row scale
    int N = 0, K = 0;
};

struct NVFP4Mat {
    uint8_t* w = nullptr;  // [rows, K/2] packed e2m1
    uint8_t* s = nullptr;  // [rows, K/16] ue4m3 scales
};

FP8Mat convert_f16_to_fp8(const Tensor& t) {   // e.g. hc input_mix_weight_up stored f16 (convert --hc-up f16)
    const int N = (int)t.shape[0], K = (int)t.shape[1];
    const uint16_t* h = (const uint16_t*)t.part("data").host;
    std::vector<uint8_t> w((size_t)N * K);
    std::vector<float> rs(N);
    for (int n = 0; n < N; ++n) {
        float am = 0.f;
        for (int k = 0; k < K; ++k) am = std::max(am, fabsf(f16_bits_to_f32(h[(size_t)n * K + k])));
        const float inv = am > 0.f ? 448.f / am : 1.f;
        rs[n] = am > 0.f ? am : 1.f;
        for (int k = 0; k < K; ++k) w[(size_t)n * K + k] = host_f2e4m3(f16_bits_to_f32(h[(size_t)n * K + k]) * inv);
    }
    return FP8Mat{cdupload(w.data(), w.size()), cdupload(rs.data(), rs.size()), N, K};
}

FP8Mat convert_i8g64_to_fp8(const Tensor& t) {
    if (t.enc == "f16") return convert_f16_to_fp8(t);
    const int N = (int)t.shape[0], K = (int)t.shape[1], ng = K / 64;
    const int8_t* c = (const int8_t*)t.part("codes").host;
    const uint16_t* sc = (const uint16_t*)t.part("scales").host;
    std::vector<uint8_t> w((size_t)N * K);
    std::vector<float> rs(N);
    for (int n = 0; n < N; ++n) {
        float am = 0.f;
        for (int g = 0; g < ng; ++g) {
            float sg = f16_bits_to_f32(sc[(size_t)n * ng + g]);
            for (int j = 0; j < 64; ++j) am = std::max(am, fabsf((float)c[(size_t)n * K + g * 64 + j] * sg));
        }
        float s = am > 0.f ? am / 448.f : 1.f;
        float inv = 1.f / s;
        rs[n] = am > 0.f ? am : 1.f;
        for (int g = 0; g < ng; ++g) {
            float sg = f16_bits_to_f32(sc[(size_t)n * ng + g]) * inv;
            for (int j = 0; j < 64; ++j)
                w[(size_t)n * K + g * 64 + j] = host_f2e4m3((float)c[(size_t)n * K + g * 64 + j] * sg);
        }
    }
    return FP8Mat{cdupload(w.data(), w.size()), cdupload(rs.data(), rs.size()), N, K};
}

FP8Mat convert_i8g64_list_to_fp8(const Pack& pack, const std::vector<std::string>& names) {
    int K = (int)pack.t(names[0]).shape[1], Ntot = 0;
    for (auto& nm : names) Ntot += (int)pack.t(nm).shape[0];
    std::vector<uint8_t> w((size_t)Ntot * K);
    std::vector<float> rs(Ntot);
    int row0 = 0;
    for (auto& nm : names) {
        const Tensor& t = pack.t(nm);
        const int N = (int)t.shape[0], ng = K / 64;
        const int8_t* c = (const int8_t*)t.part("codes").host;
        const uint16_t* sc = (const uint16_t*)t.part("scales").host;
        for (int n = 0; n < N; ++n) {
            float am = 0.f;
            for (int g = 0; g < ng; ++g) {
                float sg = f16_bits_to_f32(sc[(size_t)n * ng + g]);
                for (int j = 0; j < 64; ++j) am = std::max(am, fabsf((float)c[(size_t)n * K + g * 64 + j] * sg));
            }
            float s = am > 0.f ? am / 448.f : 1.f;
            float inv = 1.f / s;
            rs[row0 + n] = am > 0.f ? am : 1.f;
            for (int g = 0; g < ng; ++g) {
                float sg = f16_bits_to_f32(sc[(size_t)n * ng + g]) * inv;
                for (int j = 0; j < 64; ++j)
                    w[(size_t)(row0 + n) * K + g * 64 + j] = host_f2e4m3((float)c[(size_t)n * K + g * 64 + j] * sg);
            }
        }
        row0 += N;
    }
    return FP8Mat{cdupload(w.data(), w.size()), cdupload(rs.data(), rs.size()), Ntot, K};
}

FP8Mat convert_i8g64_t_to_fp8(const Tensor& t) {
    const int K = (int)t.shape[1], Np = 272, ng = K / 64;
    if (t.enc == "f16") {   // convert --hc-down f16: host f16 [n <= 272][K], row-major (not transposed)
        const int n = (int)t.shape[0];
        if (n > Np) throw std::runtime_error(t.name + ": f16 hc down tensor has more than 272 rows");
        const uint16_t* h = (const uint16_t*)t.part("data").host;
        std::vector<uint8_t> w((size_t)Np * K, 0);
        std::vector<float> rs(Np, 1.f);
        for (int r = 0; r < n; ++r) {
            float am = 0.f;
            for (int k = 0; k < K; ++k) am = std::max(am, fabsf(f16_bits_to_f32(h[(size_t)r * K + k])));
            const float inv = am > 0.f ? 448.f / am : 1.f;
            rs[r] = am > 0.f ? am : 1.f;
            for (int k = 0; k < K; ++k) w[(size_t)r * K + k] = host_f2e4m3(f16_bits_to_f32(h[(size_t)r * K + k]) * inv);
        }
        return FP8Mat{cdupload(w.data(), w.size()), cdupload(rs.data(), rs.size()), Np, K};
    }
    // Stored as codes [K=8192][Np=272], scales [K/64][272] -> transpose to [272, 8192] FP8
    const int8_t* c = (const int8_t*)t.part("codes").host;
    const uint16_t* sc = (const uint16_t*)t.part("scales").host;
    std::vector<uint8_t> w((size_t)Np * K, 0);
    std::vector<float> rs(Np, 1.f);
    for (int n = 0; n < 260; ++n) {
        float am = 0.f;
        for (int g = 0; g < ng; ++g) {
            float sg = f16_bits_to_f32(sc[(size_t)g * Np + n]);
            for (int j = 0; j < 64; ++j) am = std::max(am, fabsf((float)c[(size_t)(g * 64 + j) * Np + n] * sg));
        }
        float s = am > 0.f ? am / 448.f : 1.f;
        float inv = 1.f / s;
        rs[n] = am > 0.f ? am : 1.f;
        for (int g = 0; g < ng; ++g) {
            float sg = f16_bits_to_f32(sc[(size_t)g * Np + n]) * inv;
            for (int j = 0; j < 64; ++j)
                w[(size_t)n * K + g * 64 + j] = host_f2e4m3((float)c[(size_t)(g * 64 + j) * Np + n] * sg);
        }
    }
    return FP8Mat{cdupload(w.data(), w.size()), cdupload(rs.data(), rs.size()), Np, K};
}

FP8Mat convert_bf16_list_to_fp8(const Pack& pack, const std::vector<std::string>& names) {
    int K = (int)pack.t(names[0]).shape[1], Ntot = 0;
    for (auto& nm : names) Ntot += (int)pack.t(nm).shape[0];
    std::vector<uint8_t> w((size_t)Ntot * K);
    std::vector<float> rs(Ntot);
    int row0 = 0;
    for (auto& nm : names) {
        const Tensor& t = pack.t(nm);
        const int N = (int)t.shape[0];
        const uint16_t* b = (const uint16_t*)t.part("data").host;
        for (int n = 0; n < N; ++n) {
            float am = 0.f;
            for (int k = 0; k < K; ++k) am = std::max(am, fabsf(bf16_bits_to_f32(b[(size_t)n * K + k])));
            float s = am > 0.f ? am / 448.f : 1.f;
            float inv = 1.f / s;
            rs[row0 + n] = am > 0.f ? am : 1.f;
            for (int k = 0; k < K; ++k) w[(size_t)(row0 + n) * K + k] = host_f2e4m3(bf16_bits_to_f32(b[(size_t)n * K + k]) * inv);
        }
        row0 += N;
    }
    return FP8Mat{cdupload(w.data(), w.size()), cdupload(rs.data(), rs.size()), Ntot, K};
}

// ik_llama.cpp IQ5_K / IQ5_KS non-linear grid (scoria_pack.IQ5NL; +2 when the extra bit is set)
const int IQ5NL[64] = {-126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
                       -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121,
                       -124, -112, -101, -90, -81, -72, -63, -55, -48, -41, -34, -28, -22, -16, -10, -4,
                       1, 7, 13, 19, 25, 31, 38, 45, 53, 61, 70, 79, 89, 99, 111, 123};

// 16 weights [16*g16, 16*g16 + 16) of one row of an iq5ks / iq5k expert tensor (layout: docs/FORMAT.md)
struct IQ5Parts {
    const uint8_t *codes = nullptr, *hbits = nullptr, *hdr = nullptr;
    const float* rd = nullptr;   // iq5ks only
    bool ks = false;
};
IQ5Parts iq5_parts(const Tensor& t) {
    IQ5Parts p;
    p.ks = t.enc == "iq5ks";
    p.codes = t.part("codes").host;
    p.hbits = t.part("hbits").host;
    p.hdr = t.part("hdr").host;
    if (p.ks) p.rd = (const float*)t.part("rd").host;
    return p;
}
void deq_iq5_16(const IQ5Parts& t, size_t row, int K, int g16, float* out) {
    const uint8_t* cp = t.codes + row * (K / 2);
    const uint8_t* hp = t.hbits + row * (K / 8);
    float dl;
    int ex;
    if (t.ks) {   // per 32-weight chunk: scale byte b, dl = rd * ((b & 254) - 127), extra = b & 1
        const uint8_t b = t.hdr[row * (K / 32) + g16 / 2];
        const float rd = t.rd[row];
        dl = rd * (float)((int)(b & 254) - 127);
        ex = b & 1;
    } else {    // per 256-weight block: f16 d, u16 extra, 6-bit scales per 16 (hi 2 bits in bytes 4-7, lo 4 in 8-15)
        const uint8_t* h = t.hdr + (row * (K / 256) + g16 / 16) * 16;
        const int s = g16 % 16;
        uint16_t db, extra;
        std::memcpy(&db, h, 2);
        std::memcpy(&extra, h + 2, 2);
        const int sl = (h[8 + (s >> 1)] >> (4 * (s & 1))) & 15, shi = (h[4 + (s >> 2)] >> (2 * (s & 3))) & 3;
        dl = f16_bits_to_f32(db) * (float)((sl | (shi << 4)) - 32);
        ex = (extra >> s) & 1;
    }
    for (int j = 0; j < 16; ++j) {
        const int i = 16 * g16 + j;
        const int u = ((cp[i >> 1] >> (4 * (i & 1))) & 15) | (((hp[i >> 3] >> (i & 7)) & 1) << 4);
        out[j] = dl * (float)IQ5NL[u + 32 * ex];
    }
}

// Convert routed expert tensor (q4g32, q5g64, iq5ks or iq5k, shape [256, N, K]) to NVFP4 (e2m1 + ue4m3/16) in
// parallel on CPU.
NVFP4Mat convert_expert_to_nvfp4(const Tensor& t, size_t row_off, int rows_per_exp, int stride_rows) {
    const int K = (int)t.shape.back();
    const bool is_q5 = (t.enc == "q5g64");
    const bool is_iq = (t.enc == "iq5ks" || t.enc == "iq5k");
    if (t.enc != "q4g32" && t.enc != "q5g64" && !is_iq)
        throw std::runtime_error("CudaStage NVFP4: unsupported expert enc " + t.enc +
                                 " (offloaded layers take q4g32 / q5g64 / iq5ks / iq5k experts; K-quant decoder "
                                 "layers are not supported: set SCORIA_5060M_LAYERS=0)");
    const IQ5Parts iqp = is_iq ? iq5_parts(t) : IQ5Parts{};
    const uint8_t* codes = t.part("codes").host;
    const uint8_t* hbits = is_q5 ? t.part("hbits").host : nullptr;
    const uint16_t* scales = is_iq ? nullptr : (const uint16_t*)t.part("scales").host;

    const size_t tot_rows = (size_t)256 * rows_per_exp;
    std::vector<uint8_t> out_w(tot_rows * (K / 2));
    std::vector<uint8_t> out_s(tot_rows * (K / 16));

    constexpr int NT = 16;
    std::thread th[NT];
    for (int w = 0; w < NT; ++w) {
        const int e0 = 256 * w / NT, e1 = 256 * (w + 1) / NT;
        th[w] = std::thread([&, e0, e1]() {
            float buf[16];
            for (int e = e0; e < e1; ++e) {
                for (int r = 0; r < rows_per_exp; ++r) {
                    const size_t src_row = (size_t)e * stride_rows + row_off + r;
                    const size_t dst_row = (size_t)e * rows_per_exp + r;
                    const uint8_t* cp = codes + src_row * (K / 2);
                    const uint8_t* hp = is_q5 ? (hbits + src_row * (K / 8)) : nullptr;
                    const uint16_t* sp = is_iq ? nullptr : scales + src_row * (K / (is_q5 ? 64 : 32));
                    uint8_t* dw = out_w.data() + dst_row * (K / 2);
                    uint8_t* ds = out_s.data() + dst_row * (K / 16);
                    for (int g16 = 0; g16 < K / 16; ++g16) {
                        float am = 0.f;
                        if (is_iq) {
                            deq_iq5_16(iqp, src_row, K, g16, buf);
                            for (int j = 0; j < 16; ++j) am = std::max(am, fabsf(buf[j]));
                        } else if (const float sc = f16_bits_to_f32(sp[is_q5 ? (g16 >> 2) : (g16 >> 1)]); !is_q5) {
                            for (int j = 0; j < 8; ++j) {
                                uint8_t b = cp[g16 * 8 + j];
                                buf[2 * j]     = ((int)(b & 15) - 8) * sc;
                                buf[2 * j + 1] = ((int)(b >> 4) - 8) * sc;
                                am = std::max(am, std::max(fabsf(buf[2 * j]), fabsf(buf[2 * j + 1])));
                            }
                        } else {
                            uint16_t hb;
                            std::memcpy(&hb, hp + g16 * 2, 2);
                            for (int j = 0; j < 8; ++j) {
                                uint8_t b = cp[g16 * 8 + j];
                                int q0 = (int)((b & 15) | (((hb >> (2 * j)) & 1) << 4)) - 16;
                                int q1 = (int)((b >> 4) | (((hb >> (2 * j + 1)) & 1) << 4)) - 16;
                                buf[2 * j]     = q0 * sc;
                                buf[2 * j + 1] = q1 * sc;
                                am = std::max(am, std::max(fabsf(buf[2 * j]), fabsf(buf[2 * j + 1])));
                            }
                        }
                        uint8_t su = host_f2ue4m3(am * 64.f / 6.f);
                        if (su == 0 && am > 0.f) su = 1;
                        float inv = su ? (64.f / host_ue4m3_to_f(su)) : 0.f;
                        ds[g16] = su;
                        for (int j = 0; j < 8; ++j) {
                            uint8_t q0 = host_f2e2m1(buf[2 * j] * inv);
                            uint8_t q1 = host_f2e2m1(buf[2 * j + 1] * inv);
                            dw[g16 * 8 + j] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                }
            }
        });
    }
    for (int w = 0; w < NT; ++w) th[w].join();
    return NVFP4Mat{cdupload(out_w.data(), out_w.size()), cdupload(out_s.data(), out_s.size())};
}

}  // namespace

struct CudaStage::Impl {
    int split_l = 0, n_layers = 0, max_ctx = 0, max_chunk = 0;
    CUcontext ctx = nullptr;
    cudaStream_t st = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 4 * 1024 * 1024;

    CUmodule mod_nvrtc = nullptr, mod_ptx = nullptr;
    CUfunction fn_fp16_to_f32, fn_quant_fp8, fn_scale_ep, fn_quant_nvfp4;
    CUfunction fn_hc_norm, fn_hc_lo, fn_hc_gate, fn_hc_comb;
    CUfunction fn_shexp_silu, fn_router_topk, fn_bucket, fn_moe_reduce;
    CUfunction fn_gdn_conv, fn_gdn_l2, fn_gdn_rec, fn_gdn_ng;
    CUfunction fn_qsa_prep, fn_qsa_prepi, fn_qsa_scores, fn_qsa_topk, fn_qsa_attn;
    CUfunction fn_nvfp4_gu, fn_nvfp4_dn;

    struct Layer {
        bool gdn = false;
        FP8Mat ad, au, md, mu;
        float *a_gam = nullptr, *m_gam = nullptr;
        // gdn
        FP8Mat qkvz, ab, gdn_out;
        float *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *norm_w = nullptr;
        float *conv[2] = {}, *rec = nullptr;
        int conv_par = 0;
        // qsa
        FP8Mat qkvi, qsa_o;
        float *qn = nullptr, *kn = nullptr, *iqn = nullptr, *ikn = nullptr;
        uint16_t *Kc = nullptr, *Vc = nullptr, *Ik = nullptr;
        float *tail = nullptr;
        // moe
        FP8Mat router, sh_gu, sh_d;
        float *wsg = nullptr;
        NVFP4Mat eg, eu, ed;
        // Optional host-RAM backup for Path B dynamic swap (lazily populated on first suspend)
        bool suspended = false;
        std::vector<uint8_t> h_eg_w, h_eg_s, h_eu_w, h_eu_s, h_ed_w, h_ed_s;
    };
    std::vector<Layer> L;
    float* inv_freq = nullptr;

    // Scratch buffers on 5060M
    uint16_t *d_in_fp16 = nullptr, *d_lt_out = nullptr;
    uint8_t *d_x8 = nullptr, *d_x4 = nullptr, *d_sx4 = nullptr, *d_eh4 = nullptr, *d_seh4 = nullptr;
    float *d_sx = nullptr, *d_res = nullptr, *d_xn = nullptr, *d_mixed = nullptr, *d_blk = nullptr;
    float *d_lo = nullptr, *d_inject = nullptr, *d_tmp = nullptr, *d_tmp2 = nullptr;
    float *d_eh = nullptr, *d_moe_y = nullptr, *d_w = nullptr, *d_sgate = nullptr, *d_sw = nullptr;
    int *d_ids = nullptr, *d_stok = nullptr, *d_sslot = nullptr, *d_ntiles = nullptr;
    void* d_tiles = nullptr;
    float *d_iq = nullptr, *d_score = nullptr;
    int *d_selg = nullptr, *d_nsel = nullptr, *d_pos3 = nullptr;
    int last_n = 0;

    // Async worker state
    struct Job { int slot; const uint16_t* h_res; int n; int pos0; std::vector<int> pos3; int rope_delta; };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> q;
    bool slot_busy[2] = {false, false};
    int inflight = 0;
    bool stop = false;
    std::string worker_err;
    std::thread worker;

    void fp8_gemm(const FP8Mat& mat, const float* X, int xs, int M, uint16_t* Yraw_out, float* sx_out) {
        const int Mp = (M + 15) & ~15;
        // Zero padded rows of d_x8 if needed
        if (Mp > M) CUCK(cudaMemsetAsync(d_x8 + (size_t)M * mat.K, 0, (size_t)(Mp - M) * mat.K, st));
        {
            void* args[5] = {(void*)&X, (void*)&xs, (void*)&d_x8, (void*)&sx_out, (void*)&mat.K};
            DRCK(cuLaunchKernel(fn_quant_fp8, M, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        cublasLtMatmulDesc_t desc;
        cublasLtMatrixLayout_t lA, lB, lC;
        LTCK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        LTCK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, mat.K, mat.N, mat.K));
        LTCK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, mat.K, Mp, mat.K));
        LTCK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, mat.N, Mp, mat.N));
        cublasLtMatmulPreference_t pref;
        LTCK(cublasLtMatmulPreferenceCreate(&pref));
        LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));
        cublasLtMatmulHeuristicResult_t res;
        int found = 0;
        LTCK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &res, &found));
        if (!found) throw std::runtime_error("cuBLASLt FP8: no algo found");
        float alpha = 1.f / (448.f * 448.f), beta = 0.f;
        LTCK(cublasLtMatmul(lt, desc, &alpha, mat.w, lA, d_x8, lB, &beta, Yraw_out, lC, Yraw_out, lC, &res.algo, lt_ws, lt_ws_bytes, st));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
    }

    void fp8_gemm_f32(const FP8Mat& mat, const float* X, int xs, float* Y, int ys, int M, float alpha = 1.f) {
        fp8_gemm(mat, X, xs, M, d_lt_out, d_sx);
        void* args[7] = {&d_lt_out, &d_sx, (void*)&mat.s, &Y, &ys, (void*)&mat.N, &alpha};
        DRCK(cuLaunchKernel(fn_scale_ep, (mat.N + 255) / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    void run_hc_mix(int M, bool& pending, const FP8Mat& dn, const FP8Mat& up, const float* gam) {
        float* blk_p = pending ? d_blk : nullptr;
        {
            void* args[5] = {&d_res, (void*)&gam, &d_xn, &blk_p, &d_inject};
            DRCK(cuLaunchKernel(fn_hc_norm, 4, M, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        fp8_gemm(dn, d_xn, 8192, M, d_lt_out, d_sx);
        {
            void* args[5] = {&d_lt_out, &d_sx, (void*)&dn.s, &d_lo, &d_inject};
            DRCK(cuLaunchKernel(fn_hc_lo, M, 1, 1, 288, 1, 1, 0, st, args, nullptr));
        }
        fp8_gemm(up, d_lo, 256, M, d_lt_out, d_sx);
        {
            void* args[5] = {&d_xn, &d_lt_out, &d_sx, (void*)&up.s, &d_mixed};
            DRCK(cuLaunchKernel(fn_hc_gate, 2048 / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        pending = false;
    }

    void run_chunk(const Job& job) {
        const int M = job.n, pos0 = job.pos0;
        const bool use_pos3 = !job.pos3.empty();
        int* pos3_ptr = use_pos3 ? d_pos3 : nullptr;
        int rdelta = job.rope_delta;
        // 1. H2D copy of 16 MB fp16 residual (+ optional pos3), then release slot immediately so XTX can reuse it!
        CUCK(cudaMemcpyAsync(d_in_fp16, job.h_res, (size_t)M * 8192 * 2, cudaMemcpyHostToDevice, st));
        if (use_pos3) CUCK(cudaMemcpyAsync(d_pos3, job.pos3.data(), (size_t)M * 3 * 4, cudaMemcpyHostToDevice, st));
        CUCK(cudaStreamSynchronize(st));
        {
            std::lock_guard<std::mutex> lk(mu);
            slot_busy[job.slot] = false;
        }
        cv.notify_all();

        int n_el = M * 8192;
        {
            void* args[3] = {&d_in_fp16, &d_res, &n_el};
            DRCK(cuLaunchKernel(fn_fp16_to_f32, (n_el + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        const bool dbg = getenv("SCORIA_5060M_DEBUG") != nullptr;
        auto chk = [&](const char* tag, const float* p, size_t n) {
            if (!dbg) return;
            CUCK(cudaStreamSynchronize(st));
            std::vector<float> h(n);
            CUCK(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost));
            int nans = 0, infs = 0; float mn = 1e30f, mx = -1e30f;
            for (float v : h) {
                if (std::isnan(v)) ++nans;
                else if (std::isinf(v)) ++infs;
                else { if (v < mn) mn = v; if (v > mx) mx = v; }
            }
            fprintf(stderr, "[5060M DBG] %-18s n=%zu min=%.4g max=%.4g nan=%d inf=%d\n", tag, n, mn, mx, nans, infs);
        };
        chk("in_res", d_res, (size_t)M * 8192);

        bool pending = false;
        const int max_tiles = (M * 8 + 31) / 32 + 256;
        for (size_t li = 0; li < L.size(); ++li) {
            Layer& w = L[li];
            run_hc_mix(M, pending, w.ad, w.au, w.a_gam);
            if (li == 0) chk("attn_hc_mixed", d_mixed, (size_t)M * 2048);

            if (w.gdn) {
                int TS = 12288;
                fp8_gemm_f32(w.qkvz, d_mixed, 2048, d_tmp, TS, M);
                fp8_gemm_f32(w.ab, d_mixed, 2048, d_tmp2 + (size_t)M * 4096, 64, M);
                float* gq = d_xn;
                float* gk = gq + (size_t)M * 2048;
                float* gv = gk + (size_t)M * 2048;
                float* ab = d_tmp2 + (size_t)M * 4096;
                float* gg = ab + (size_t)M * 64;
                float* gb = gg + (size_t)M * 32;
                float* go = d_tmp2;
                int cin_p = w.conv_par, cout_p = cin_p ^ 1;
                {
                    void* args[9] = {(void*)&M, &d_tmp, &TS, &w.conv_w, &w.conv[cin_p], &w.conv[cout_p], &gq, &gk, &gv};
                    DRCK(cuLaunchKernel(fn_gdn_conv, 8192 / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
                }
                w.conv_par = cout_p;
                {
                    void* args[7] = {&gq, &gk, &ab, &w.A_log, &w.dt_bias, &gg, &gb};
                    DRCK(cuLaunchKernel(fn_gdn_l2, 33, M, 1, 128, 1, 1, 0, st, args, nullptr));
                }
                {
                    void* args[8] = {(void*)&M, &gq, &gk, &gv, &gg, &gb, &w.rec, &go};
                    DRCK(cuLaunchKernel(fn_gdn_rec, 32, 4, 1, 256, 1, 1, 0, st, args, nullptr));
                }
                float* z_ptr = d_tmp + 8192;
                float* gy = d_xn; // reuse xn for normed output
                {
                    void* args[5] = {&go, &z_ptr, &TS, &w.norm_w, &gy};
                    DRCK(cuLaunchKernel(fn_gdn_ng, 32, M, 1, 128, 1, 1, 0, st, args, nullptr));
                }
                fp8_gemm_f32(w.gdn_out, gy, 4096, d_blk, 2048, M);
            } else {
                int TS = 9856;
                fp8_gemm_f32(w.qkvi, d_mixed, 2048, d_tmp, TS, M);
                float* qf = d_xn;
                float* qgate = d_xn + (size_t)M * 4096;
                float* att = d_tmp2;
                {
                    void* args[12] = {&d_tmp, &TS, &w.qn, &w.kn, &inv_freq, &w.Kc, &w.Vc, (void*)&pos0, &pos3_ptr, &rdelta, &qf, &qgate};
                    DRCK(cuLaunchKernel(fn_qsa_prep, 20, M, 1, 256, 1, 1, 0, st, args, nullptr));
                }
                {
                    void* args[12] = {&d_tmp, &TS, &w.iqn, &w.ikn, &inv_freq, &w.Ik, &w.tail, (void*)&pos0, (void*)&M, &pos3_ptr, &rdelta, &d_iq};
                    DRCK(cuLaunchKernel(fn_qsa_prepi, 5, M, 1, 128, 1, 1, 0, st, args, nullptr));
                }
                int max_ng = (pos0 + M) / 4;
                int ss = max_ng + 1;
                if (max_ng > 512) {
                    void* args[5] = {&d_iq, &w.Ik, (void*)&pos0, &d_score, &ss};
                    DRCK(cuLaunchKernel(fn_qsa_scores, (max_ng + 7) / 8, M, 1, 256, 1, 1, 0, st, args, nullptr));
                }
                {
                    void* args[5] = {&d_score, (void*)&pos0, &d_selg, &d_nsel, &ss};
                    DRCK(cuLaunchKernel(fn_qsa_topk, 1, M, 1, 256, 1, 1, 0, st, args, nullptr));
                }
                {
                    void* args[8] = {&qf, &w.Kc, &w.Vc, &d_selg, &d_nsel, (void*)&pos0, &qgate, &att};
                    DRCK(cuLaunchKernel(fn_qsa_attn, 2, M, 1, 256, 1, 1, 0, st, args, nullptr));
                }
                fp8_gemm_f32(w.qsa_o, att, 4096, d_blk, 2048, M);
            }
            pending = true;
            if (li == 0) chk("attn_blk", d_blk, (size_t)M * 2048);

            run_hc_mix(M, pending, w.md, w.mu, w.m_gam);
            if (li == 0) chk("mlp_hc_mixed", d_mixed, (size_t)M * 2048);

            // Router + bucket
            fp8_gemm(w.router, d_mixed, 2048, M, d_lt_out, d_sx);
            {
                void* args[8] = {&d_lt_out, &d_sx, &w.router.s, &w.wsg, &d_mixed, &d_ids, &d_w, &d_sgate};
                DRCK(cuLaunchKernel(fn_router_topk, M, 1, 1, 32, 1, 1, 0, st, args, nullptr));
            }
            {
                void* args[8] = {(void*)&M, &d_ids, &d_w, &d_stok, &d_sslot, &d_sw, &d_tiles, &d_ntiles};
                DRCK(cuLaunchKernel(fn_bucket, 1, 1, 1, 256, 1, 1, 0, st, args, nullptr));
            }

            // Routed experts on Blackwell NVFP4 (mxf4nvf4)!
            int K2048 = 2048, K512 = 512;
            {
                void* args[5] = {&d_mixed, &K2048, &d_x4, &d_sx4, &K2048};
                DRCK(cuLaunchKernel(fn_quant_nvfp4, (K2048 / 16 + 15) / 16, M, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            {
                void* args[10] = {&w.eg.w, &w.eg.s, &w.eu.w, &w.eu.s, &d_x4, &d_sx4, &d_stok, &d_tiles, &d_ntiles, &d_eh};
                DRCK(cuLaunchKernel(fn_nvfp4_gu, 512 / 32, max_tiles, 1, 128, 1, 1, 0, st, args, nullptr));
            }
            if (li == 0) chk("moe_eh", d_eh, (size_t)M * 8 * 512);
            int np = M * 8;
            {
                void* args[5] = {&d_eh, &K512, &d_eh4, &d_seh4, &K512};
                DRCK(cuLaunchKernel(fn_quant_nvfp4, (K512 / 16 + 15) / 16, np, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            {
                void* args[10] = {&w.ed.w, &w.ed.s, &d_eh4, &d_seh4, &d_stok, &d_sslot, &d_sw, &d_tiles, &d_ntiles, &d_moe_y};
                DRCK(cuLaunchKernel(fn_nvfp4_dn, 2048 / 32, max_tiles, 1, 128, 1, 1, 0, st, args, nullptr));
            }
            if (li == 0) chk("moe_y", d_moe_y, (size_t)M * 8 * 2048);

            // Shared expert (FP8 cuBLASLt) + deterministic slot-order reduce
            fp8_gemm(w.sh_gu, d_mixed, 2048, M, d_lt_out, d_sx);
            {
                void* args[4] = {&d_lt_out, &d_sx, &w.sh_gu.s, &d_tmp2};
                DRCK(cuLaunchKernel(fn_shexp_silu, 512 / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            fp8_gemm(w.sh_d, d_tmp2, 512, M, d_lt_out, d_sx);
            {
                void* args[6] = {&d_moe_y, &d_lt_out, &d_sx, &w.sh_d.s, &d_sgate, &d_blk};
                DRCK(cuLaunchKernel(fn_moe_reduce, 2048 / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
            }
            if (li == 0) chk("mlp_blk", d_blk, (size_t)M * 2048);
            pending = true;
        }
        if (pending) {
            void* args[3] = {&d_res, &d_blk, &d_inject};
            DRCK(cuLaunchKernel(fn_hc_comb, 8192 / 256, M, 1, 256, 1, 1, 0, st, args, nullptr));
        }
        CUCK(cudaStreamSynchronize(st));
        last_n = M;
    }

    void worker_loop() {
        cuCtxSetCurrent(ctx);
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop && q.empty()) return;
                job = q.front();
                q.pop_front();
            }
            try {
                run_chunk(job);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                worker_err = e.what();
                slot_busy[job.slot] = false;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                --inflight;
            }
            cv.notify_all();
        }
    }
};

CudaStage::CudaStage(const Pack& pack, int split_layer, int n_layers, const std::vector<std::string>& layer_types,
                     int max_ctx, int max_chunk) : split_layer_(split_layer) {
    auto t0 = std::chrono::steady_clock::now();
    impl_ = std::make_unique<Impl>();
    Impl* s = impl_.get();
    s->split_l = split_layer;
    s->n_layers = n_layers;
    s->max_ctx = max_ctx;
    s->max_chunk = max_chunk;

    CUCK(cudaSetDevice(0));
    CUCK(cudaFree(0));
    DRCK(cuCtxGetCurrent(&s->ctx));
    CUCK(cudaStreamCreate(&s->st));
    LTCK(cublasLtCreate(&s->lt));
    CUCK(cudaMalloc(&s->lt_ws, s->lt_ws_bytes));

    // Compile NVRTC CUDA C++ kernels
    {
        nvrtcProgram prog;
        if (nvrtcCreateProgram(&prog, cuda_kern::kNvrtcCudaSrc, "cuda_stage.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
            throw std::runtime_error("nvrtcCreateProgram failed");
        const char* opts[] = {"--gpu-architecture=compute_89", "--use_fast_math"};
        nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
        if (rc != NVRTC_SUCCESS) {
            size_t ls = 0; nvrtcGetProgramLogSize(prog, &ls);
            std::string log(ls, '\0'); nvrtcGetProgramLog(prog, log.data());
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC compile failed:\n" + log);
        }
        size_t ptx_sz = 0; nvrtcGetPTXSize(prog, &ptx_sz);
        std::string ptx(ptx_sz, '\0'); nvrtcGetPTX(prog, ptx.data());
        nvrtcDestroyProgram(&prog);
        DRCK(cuModuleLoadDataEx(&s->mod_nvrtc, ptx.c_str(), 0, nullptr, nullptr));
    }
    // Load PTX 8.7 NVFP4 MoE kernels via driver JIT
    {
        char errlog[4096] = {};
        CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* vals[2] = {errlog, (void*)(size_t)sizeof(errlog)};
        CUresult rc = cuModuleLoadDataEx(&s->mod_ptx, cuda_kern::kNvfp4MoePtx, 2, opts, vals);
        if (rc != CUDA_SUCCESS)
            throw std::runtime_error(std::string("PTX 8.7 NVFP4 JIT failed: ") + errlog);
    }

    auto getfn = [&](CUmodule m, const char* nm) { CUfunction f; DRCK(cuModuleGetFunction(&f, m, nm)); return f; };
    s->fn_fp16_to_f32 = getfn(s->mod_nvrtc, "fp16_to_f32");
    s->fn_quant_fp8   = getfn(s->mod_nvrtc, "quant_fp8_row");
    s->fn_scale_ep    = getfn(s->mod_nvrtc, "scale_epilogue");
    s->fn_quant_nvfp4 = getfn(s->mod_nvrtc, "quant_nvfp4");
    s->fn_hc_norm     = getfn(s->mod_nvrtc, "hc_norm_combine");
    s->fn_hc_lo       = getfn(s->mod_nvrtc, "hc_lo_inject");
    s->fn_hc_gate     = getfn(s->mod_nvrtc, "hc_gate_mix");
    s->fn_hc_comb     = getfn(s->mod_nvrtc, "hc_combine");
    s->fn_shexp_silu  = getfn(s->mod_nvrtc, "shexp_silu");
    s->fn_router_topk = getfn(s->mod_nvrtc, "router_topk");
    s->fn_bucket      = getfn(s->mod_nvrtc, "bucket_experts");
    s->fn_moe_reduce  = getfn(s->mod_nvrtc, "moe_reduce");
    s->fn_gdn_conv    = getfn(s->mod_nvrtc, "gdn_conv");
    s->fn_gdn_l2      = getfn(s->mod_nvrtc, "gdn_l2_gate");
    s->fn_gdn_rec     = getfn(s->mod_nvrtc, "gdn_recurrence_m");
    s->fn_gdn_ng      = getfn(s->mod_nvrtc, "gdn_norm_gate");
    s->fn_qsa_prep    = getfn(s->mod_nvrtc, "qsa_prep");
    s->fn_qsa_prepi   = getfn(s->mod_nvrtc, "qsa_prep_index");
    s->fn_qsa_scores  = getfn(s->mod_nvrtc, "qsa_index_scores");
    s->fn_qsa_topk    = getfn(s->mod_nvrtc, "qsa_select_topk");
    s->fn_qsa_attn    = getfn(s->mod_nvrtc, "qsa_attn");
    s->fn_nvfp4_gu    = getfn(s->mod_ptx,   "nvfp4_moe_gateup");
    s->fn_nvfp4_dn    = getfn(s->mod_ptx,   "nvfp4_moe_down");

    std::vector<float> inv(32);
    for (int j = 0; j < 32; ++j) inv[j] = 1.0f / powf(1e7f, (float)(2 * j) / 64.0f);
    s->inv_freq = cdupload(inv.data(), 32);

    auto upload_f32 = [&](const std::string& nm) {
        const Part& p = pack.t(nm).part("data");
        return cdupload((const float*)p.host, p.bytes / 4);
    };
    auto upload_gam = [&](const std::string& nm) {
        const Part& p = pack.t(nm).part("data");
        std::vector<float> v((const float*)p.host, (const float*)(p.host + p.bytes));
        for (auto& x : v) x += 1.f;
        return cdupload(v.data(), v.size());
    };

    // Load layers [split_layer .. n_layers-1]
    s->L.resize(n_layers - split_layer);
    for (int l = split_layer; l < n_layers; ++l) {
        auto& w = s->L[l - split_layer];
        const std::string P = "layers." + std::to_string(l) + ".";
        w.gdn = (layer_types[l] == "linear_attention");
        w.ad = convert_i8g64_t_to_fp8(pack.t(P + "attn_hyper_connection.down_inject"));
        w.au = convert_i8g64_to_fp8(pack.t(P + "attn_hyper_connection.input_mix_weight_up.weight"));
        w.a_gam = upload_gam(P + "attn_hyper_connection.hc_norm.weight");
        w.md = convert_i8g64_t_to_fp8(pack.t(P + "mlp_hyper_connection.down_inject"));
        w.mu = convert_i8g64_to_fp8(pack.t(P + "mlp_hyper_connection.input_mix_weight_up.weight"));
        w.m_gam = upload_gam(P + "mlp_hyper_connection.hc_norm.weight");
        if (w.gdn) {
            const std::string G = P + "linear_attn.";
            w.qkvz = convert_i8g64_list_to_fp8(pack, {G + "in_proj_qkv.weight", G + "in_proj_z.weight"});
            w.ab = convert_bf16_list_to_fp8(pack, {G + "in_proj_a.weight", G + "in_proj_b.weight"});
            w.gdn_out = convert_i8g64_to_fp8(pack.t(G + "out_proj.weight"));
            w.conv_w = upload_f32(G + "conv1d.weight");
            w.A_log = upload_f32(G + "A_log");
            w.dt_bias = upload_f32(G + "dt_bias");
            w.norm_w = upload_f32(G + "norm.weight");
            w.conv[0] = cdalloc<float>(8192 * 3);
            w.conv[1] = cdalloc<float>(8192 * 3);
            w.rec = cdalloc<float>(32 * 128 * 128);
        } else {
            const std::string A = P + "self_attn.";
            w.qkvi = convert_i8g64_list_to_fp8(pack, {A + "q_proj.weight", A + "k_proj.weight",
                                                      A + "v_proj.weight", A + "indexer.index_qk_proj.weight"});
            w.qsa_o = convert_i8g64_to_fp8(pack.t(A + "o_proj.weight"));
            w.qn = upload_f32(A + "q_norm.weight");
            w.kn = upload_f32(A + "k_norm.weight");
            w.iqn = upload_f32(A + "indexer.q_layernorm.weight");
            w.ikn = upload_f32(A + "indexer.k_layernorm.weight");
            w.Kc = cdalloc<uint16_t>((size_t)max_ctx * 2 * 256);
            w.Vc = cdalloc<uint16_t>((size_t)max_ctx * 2 * 256);
            w.Ik = cdalloc<uint16_t>((size_t)(max_ctx / 4 + 1) * 128);
            w.tail = cdalloc<float>(4 * 128);
        }
        const std::string M = P + "mlp.";
        w.router = convert_bf16_list_to_fp8(pack, {M + "gate.weight"});
        {
            const uint16_t* b = (const uint16_t*)pack.t(M + "shared_expert_gate.weight").part("data").host;
            std::vector<float> vf(2048);
            for (int k = 0; k < 2048; ++k) vf[k] = bf16_bits_to_f32(b[k]);
            w.wsg = cdupload(vf.data(), 2048);
        }
        w.sh_gu = convert_i8g64_list_to_fp8(pack, {M + "shared_expert.gate_proj.weight", M + "shared_expert.up_proj.weight"});
        w.sh_d = convert_i8g64_to_fp8(pack.t(M + "shared_expert.down_proj.weight"));
        if (pack.has(M + "experts.gate_up_proj")) {
            const Tensor& gu = pack.t(M + "experts.gate_up_proj");
            w.eg = convert_expert_to_nvfp4(gu, 0, 512, 1024);
            w.eu = convert_expert_to_nvfp4(gu, 512, 512, 1024);
        } else {
            w.eg = convert_expert_to_nvfp4(pack.t(M + "experts.gate_proj"), 0, 512, 512);
            w.eu = convert_expert_to_nvfp4(pack.t(M + "experts.up_proj"), 0, 512, 512);
        }
        w.ed = convert_expert_to_nvfp4(pack.t(M + "experts.down_proj"), 0, 2048, 2048);
    }

    // Allocate activation scratch on 5060M
    const int C = max_chunk;
    s->d_lt_out  = cdalloc<uint16_t>((size_t)((C + 15) & ~15) * 12288);
    s->d_x8      = cdalloc<uint8_t>((size_t)((C + 15) & ~15) * 8192);
    s->d_sx      = cdalloc<float>(C);
    s->d_res     = cdalloc<float>((size_t)C * 8192);
    s->d_xn      = cdalloc<float>((size_t)C * 8192);
    s->d_mixed   = cdalloc<float>((size_t)C * 2048);
    s->d_blk     = cdalloc<float>((size_t)C * 2048);
    s->d_lo      = cdalloc<float>((size_t)C * 256);
    s->d_inject  = cdalloc<float>((size_t)C * 4);
    s->d_moe_y   = cdalloc<float>((size_t)C * 8 * 2048);
    s->d_tmp     = s->d_moe_y;                                  // non-overlapping: attn vs moe
    s->d_tmp2    = cdalloc<float>((size_t)C * 8192);
    s->d_in_fp16 = reinterpret_cast<uint16_t*>(s->d_tmp2);      // non-overlapping: chunk entry only
    s->d_x4      = cdalloc<uint8_t>((size_t)C * 1024);
    s->d_sx4     = cdalloc<uint8_t>((size_t)C * 128);
    s->d_eh      = s->d_xn;                                     // non-overlapping: hc_mix vs moe
    s->d_eh4     = cdalloc<uint8_t>((size_t)C * 8 * 256);
    s->d_seh4    = cdalloc<uint8_t>((size_t)C * 8 * 32);
    s->d_ids     = cdalloc<int>((size_t)C * 8);
    s->d_w       = cdalloc<float>((size_t)C * 8);
    s->d_sgate   = cdalloc<float>(C);
    s->d_stok    = cdalloc<int>((size_t)C * 8);
    s->d_sslot   = cdalloc<int>((size_t)C * 8);
    s->d_sw      = cdalloc<float>((size_t)C * 8);
    s->d_ntiles  = cdalloc<int>(1);
    s->d_tiles   = cdalloc<int>(((C * 8 + 31) / 32 + 256) * 3);
    s->d_iq      = cdalloc<float>((size_t)C * 512);
    s->d_score   = cdalloc<float>((size_t)C * (max_ctx / 4 + 1));
    s->d_selg    = cdalloc<int>((size_t)C * 512);
    s->d_nsel    = cdalloc<int>(C);
    s->d_pos3    = cdalloc<int>((size_t)C * 3);

    size_t vf = 0, vt = 0;
    cudaMemGetInfo(&vf, &vt);
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "5060M pipeline stage: layers %d..%d (%d layers, FP8 dense + NVFP4 experts) loaded in %.1f s; 5060M VRAM free %.2f / %.2f GiB\n",
            split_layer, n_layers - 1, n_layers - split_layer, load_s_, vf / 1073741824.0, vt / 1073741824.0);

    s->worker = std::thread([s]() { s->worker_loop(); });
}

CudaStage::~CudaStage() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
}

void CudaStage::reset() {
    Impl* s = impl_.get();
    {
        std::unique_lock<std::mutex> lk(s->mu);
        s->cv.wait(lk, [&] { return s->inflight == 0; });
    }
    cuCtxSetCurrent(s->ctx);
    for (auto& w : s->L) {
        if (w.gdn) {
            CUCK(cudaMemset(w.conv[0], 0, 8192 * 3 * 4));
            CUCK(cudaMemset(w.conv[1], 0, 8192 * 3 * 4));
            CUCK(cudaMemset(w.rec, 0, 32 * 128 * 128 * 4));
            w.conv_par = 0;
        }
    }
}

void CudaStage::wait_slot_free(int slot) {
    Impl* s = impl_.get();
    std::unique_lock<std::mutex> lk(s->mu);
    s->cv.wait(lk, [&] { return !s->slot_busy[slot]; });
    if (!s->worker_err.empty()) throw std::runtime_error("5060M worker: " + s->worker_err);
}

void CudaStage::submit_chunk(int slot, const uint16_t* h_res_fp16, int n, int pos0,
                             const int* pos3, int rope_delta) {
    Impl* s = impl_.get();
    Impl::Job job;
    job.slot = slot;
    job.h_res = h_res_fp16;
    job.n = n;
    job.pos0 = pos0;
    job.rope_delta = rope_delta;
    if (pos3) job.pos3.assign(pos3, pos3 + (size_t)n * 3);
    {
        std::lock_guard<std::mutex> lk(s->mu);
        if (!s->worker_err.empty()) throw std::runtime_error("5060M worker: " + s->worker_err);
        s->slot_busy[slot] = true;
        s->inflight++;
        s->q.push_back(std::move(job));
    }
    s->cv.notify_all();
}

void CudaStage::suspend_for_vision(int k) {
    Impl* s = impl_.get();
    {
        std::unique_lock<std::mutex> lk(s->mu);
        s->cv.wait(lk, [&] { return s->inflight == 0; });
    }
    cuCtxSetCurrent(s->ctx);
    const int n = std::min(k, (int)s->L.size());
    constexpr size_t GU_W = 256ull * 512 * 1024;
    constexpr size_t GU_S = 256ull * 512 * 128;
    constexpr size_t DN_W = 256ull * 2048 * 256;
    constexpr size_t DN_S = 256ull * 2048 * 32;
    for (int i = 0; i < n; ++i) {
        auto& w = s->L[i];
        if (w.suspended) continue;
        if (w.h_eg_w.empty()) {
            w.h_eg_w.resize(GU_W); w.h_eg_s.resize(GU_S);
            w.h_eu_w.resize(GU_W); w.h_eu_s.resize(GU_S);
            w.h_ed_w.resize(DN_W); w.h_ed_s.resize(DN_S);
            CUCK(cudaMemcpyAsync(w.h_eg_w.data(), w.eg.w, GU_W, cudaMemcpyDeviceToHost, s->st));
            CUCK(cudaMemcpyAsync(w.h_eg_s.data(), w.eg.s, GU_S, cudaMemcpyDeviceToHost, s->st));
            CUCK(cudaMemcpyAsync(w.h_eu_w.data(), w.eu.w, GU_W, cudaMemcpyDeviceToHost, s->st));
            CUCK(cudaMemcpyAsync(w.h_eu_s.data(), w.eu.s, GU_S, cudaMemcpyDeviceToHost, s->st));
            CUCK(cudaMemcpyAsync(w.h_ed_w.data(), w.ed.w, DN_W, cudaMemcpyDeviceToHost, s->st));
            CUCK(cudaMemcpyAsync(w.h_ed_s.data(), w.ed.s, DN_S, cudaMemcpyDeviceToHost, s->st));
            CUCK(cudaStreamSynchronize(s->st));
        }
        cudaFree(w.eg.w); w.eg.w = nullptr; cudaFree(w.eg.s); w.eg.s = nullptr;
        cudaFree(w.eu.w); w.eu.w = nullptr; cudaFree(w.eu.s); w.eu.s = nullptr;
        cudaFree(w.ed.w); w.ed.w = nullptr; cudaFree(w.ed.s); w.ed.s = nullptr;
        w.suspended = true;
    }
}

void CudaStage::resume_after_vision() {
    Impl* s = impl_.get();
    cuCtxSetCurrent(s->ctx);
    constexpr size_t GU_W = 256ull * 512 * 1024;
    constexpr size_t GU_S = 256ull * 512 * 128;
    constexpr size_t DN_W = 256ull * 2048 * 256;
    constexpr size_t DN_S = 256ull * 2048 * 32;
    for (auto& w : s->L) {
        if (!w.suspended) continue;
        CUCK(cudaMalloc(&w.eg.w, GU_W)); CUCK(cudaMalloc(&w.eg.s, GU_S));
        CUCK(cudaMalloc(&w.eu.w, GU_W)); CUCK(cudaMalloc(&w.eu.s, GU_S));
        CUCK(cudaMalloc(&w.ed.w, DN_W)); CUCK(cudaMalloc(&w.ed.s, DN_S));
        CUCK(cudaMemcpyAsync(w.eg.w, w.h_eg_w.data(), GU_W, cudaMemcpyHostToDevice, s->st));
        CUCK(cudaMemcpyAsync(w.eg.s, w.h_eg_s.data(), GU_S, cudaMemcpyHostToDevice, s->st));
        CUCK(cudaMemcpyAsync(w.eu.w, w.h_eu_w.data(), GU_W, cudaMemcpyHostToDevice, s->st));
        CUCK(cudaMemcpyAsync(w.eu.s, w.h_eu_s.data(), GU_S, cudaMemcpyHostToDevice, s->st));
        CUCK(cudaMemcpyAsync(w.ed.w, w.h_ed_w.data(), DN_W, cudaMemcpyHostToDevice, s->st));
        CUCK(cudaMemcpyAsync(w.ed.s, w.h_ed_s.data(), DN_S, cudaMemcpyHostToDevice, s->st));
        w.suspended = false;
    }
    CUCK(cudaStreamSynchronize(s->st));
}

void CudaStage::finish_and_get_last_res(float* last_res_out) {
    Impl* s = impl_.get();
    {
        std::unique_lock<std::mutex> lk(s->mu);
        s->cv.wait(lk, [&] { return s->inflight == 0; });
        if (!s->worker_err.empty()) throw std::runtime_error("5060M worker: " + s->worker_err);
    }
    cuCtxSetCurrent(s->ctx);
    CUCK(cudaMemcpy(last_res_out, s->d_res + (size_t)(s->last_n - 1) * 8192, 8192 * 4, cudaMemcpyDeviceToHost));
}

void CudaStage::export_gdn_state(int layer, float* rec_out, float* conv_out) {
    Impl* s = impl_.get();
    auto& w = s->L[layer - s->split_l];
    cuCtxSetCurrent(s->ctx);
    CUCK(cudaMemcpy(rec_out, w.rec, 32 * 128 * 128 * 4, cudaMemcpyDeviceToHost));
    CUCK(cudaMemcpy(conv_out, w.conv[w.conv_par], 8192 * 3 * 4, cudaMemcpyDeviceToHost));
}

void CudaStage::export_qsa_cache(int layer, int n_tok, uint16_t* K_out, uint16_t* V_out, uint16_t* Ik_out, float* tail_out) {
    Impl* s = impl_.get();
    auto& w = s->L[layer - s->split_l];
    cuCtxSetCurrent(s->ctx);
    CUCK(cudaMemcpy(K_out, w.Kc, (size_t)n_tok * 2 * 256 * 2, cudaMemcpyDeviceToHost));
    CUCK(cudaMemcpy(V_out, w.Vc, (size_t)n_tok * 2 * 256 * 2, cudaMemcpyDeviceToHost));
    const int ng = n_tok / 4;
    if (ng > 0) CUCK(cudaMemcpy(Ik_out, w.Ik, (size_t)ng * 128 * 2, cudaMemcpyDeviceToHost));
    CUCK(cudaMemcpy(tail_out, w.tail, 4 * 128 * 4, cudaMemcpyDeviceToHost));
}

}  // namespace scoria
