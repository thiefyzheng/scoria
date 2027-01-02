#include "gguf_loader.h"
#include "kernels/kq_repack.h"

#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "nlohmann/json.hpp"

namespace scoria {

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)

GgufShard::~GgufShard() {
    if (map) munmap(map, len);
    if (fd >= 0) ::close(fd);
}

namespace {

// ggml_type constants (matching llama.cpp/ggml/include/ggml.h)
enum GgmlType : int32_t {
    GGML_F32    = 0,
    GGML_F16    = 1,
    GGML_Q4_0   = 2,
    GGML_Q4_1   = 3,
    GGML_Q5_0   = 6,
    GGML_Q5_1   = 7,
    GGML_Q8_0   = 8,
    GGML_Q4_K   = 12,
    GGML_Q5_K   = 13,
    GGML_Q6_K   = 14,
    GGML_IQ4_NL = 20,
    GGML_IQ4_XS = 23,
    GGML_BF16   = 30,
};

struct TypeInfo {
    size_t blck;
    size_t bytes;
};

TypeInfo ggml_type_info(int32_t t) {
    switch (t) {
        case GGML_F32:    return {1, 4};
        case GGML_F16:    return {1, 2};
        case GGML_BF16:   return {1, 2};
        case GGML_Q4_0:   return {32, 18};
        case GGML_Q4_1:   return {32, 20};
        case GGML_Q5_0:   return {32, 22};
        case GGML_Q5_1:   return {32, 24};
        case GGML_Q8_0:   return {32, 34};
        case GGML_Q4_K:   return {256, 144};
        case GGML_Q5_K:   return {256, 176};
        case GGML_Q6_K:   return {256, 210};
        case GGML_IQ4_NL: return {32, 18};
        case GGML_IQ4_XS: return {256, 136};
        default: throw std::runtime_error("unsupported ggml_type: " + std::to_string(t));
    }
}

static inline float f16_to_f32(uint16_t h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}

static inline uint16_t f32_to_f16(float f) {
    _Float16 x = (_Float16)f;
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    // round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static constexpr int8_t kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Dequantize one row of K elements from GGUF tensor type into dst[K].
void dequant_row(const uint8_t* src, int32_t type, int K, float* dst) {
    switch (type) {
        case GGML_F32:
            std::memcpy(dst, src, (size_t)K * 4);
            return;
        case GGML_F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < K; ++i) dst[i] = f16_to_f32(p[i]);
            return;
        }
        case GGML_BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < K; ++i) dst[i] = bf16_to_f32(p[i]);
            return;
        }
        case GGML_Q8_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 34;
                uint16_t dh;
                std::memcpy(&dh, bp, 2);
                const float d = f16_to_f32(dh);
                const int8_t* q = reinterpret_cast<const int8_t*>(bp + 2);
                float* out = dst + b * 32;
                for (int j = 0; j < 32; ++j) out[j] = d * q[j];
            }
            return;
        }
        case GGML_Q4_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 18;
                uint16_t dh;
                std::memcpy(&dh, bp, 2);
                const float d = f16_to_f32(dh);
                const uint8_t* qs = bp + 2;
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * (int(qs[j] & 0xF) - 8);
                    out[j + 16] = d * (int(qs[j] >> 4)  - 8);
                }
            }
            return;
        }
        case GGML_Q4_1: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 20;
                uint16_t dh, mh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&mh, bp + 2, 2);
                const float d = f16_to_f32(dh), m = f16_to_f32(mh);
                const uint8_t* qs = bp + 4;
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * (qs[j] & 0xF) + m;
                    out[j + 16] = d * (qs[j] >> 4)  + m;
                }
            }
            return;
        }
        case GGML_Q5_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 22;
                uint16_t dh;
                uint32_t qh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&qh, bp + 2, 4);
                const float d = f16_to_f32(dh);
                const uint8_t* qs = bp + 6;
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (qs[j] & 0xF) | (((qh >> j) & 1) << 4);
                    const int x1 = (qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4);
                    out[j]      = d * (x0 - 16);
                    out[j + 16] = d * (x1 - 16);
                }
            }
            return;
        }
        case GGML_Q5_1: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 24;
                uint16_t dh, mh;
                uint32_t qh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&mh, bp + 2, 2);
                std::memcpy(&qh, bp + 4, 4);
                const float d = f16_to_f32(dh), m = f16_to_f32(mh);
                const uint8_t* qs = bp + 8;
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (qs[j] & 0xF) | (((qh >> j) & 1) << 4);
                    const int x1 = (qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4);
                    out[j]      = d * x0 + m;
                    out[j + 16] = d * x1 + m;
                }
            }
            return;
        }
        case GGML_IQ4_NL: {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 18;
                uint16_t dh;
                std::memcpy(&dh, bp, 2);
                const float d = f16_to_f32(dh);
                const uint8_t* qs = bp + 2;
                float* out = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * kIQ4NL[qs[j] & 0xF];
                    out[j + 16] = d * kIQ4NL[qs[j] >> 4];
                }
            }
            return;
        }
        case GGML_IQ4_XS: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 136;
                uint16_t dh, sh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&sh, bp + 2, 2);
                const float d = f16_to_f32(dh);
                const uint8_t* sl = bp + 4;
                const uint8_t* qs = bp + 8;
                float* out = dst + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    const float dl = d * (ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    float* o = out + ib * 32;
                    for (int j = 0; j < 16; ++j) {
                        o[j]      = dl * kIQ4NL[q[j] & 0xF];
                        o[j + 16] = dl * kIQ4NL[q[j] >> 4];
                    }
                }
            }
            return;
        }
        case GGML_Q4_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 144;
                uint16_t dh, mh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&mh, bp + 2, 2);
                const float d = f16_to_f32(dh), dmin = f16_to_f32(mh);
                const uint8_t* sc = bp + 4;
                const uint8_t* qs = bp + 16;
                float* out = dst + b * 256;
                auto get_sm = [&](int j, uint8_t& s, uint8_t& m) {
                    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
                    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                };
                for (int g = 0; g < 4; ++g) {
                    uint8_t s0, m0, s1, m1;
                    get_sm(2 * g, s0, m0);
                    get_sm(2 * g + 1, s1, m1);
                    const float d0 = d * s0, mn0 = dmin * m0;
                    const float d1 = d * s1, mn1 = dmin * m1;
                    const uint8_t* q = qs + g * 32;
                    float* o = out + g * 64;
                    for (int l = 0; l < 32; ++l) {
                        o[l]      = d0 * (q[l] & 0xF) - mn0;
                        o[l + 32] = d1 * (q[l] >> 4)  - mn1;
                    }
                }
            }
            return;
        }
        case GGML_Q5_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 176;
                uint16_t dh, mh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&mh, bp + 2, 2);
                const float d = f16_to_f32(dh), dmin = f16_to_f32(mh);
                const uint8_t* sc = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* qs = bp + 48;
                float* out = dst + b * 256;
                auto get_sm = [&](int j, uint8_t& s, uint8_t& m) {
                    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
                    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                };
                for (int g = 0; g < 4; ++g) {
                    uint8_t s0, m0, s1, m1;
                    get_sm(2 * g, s0, m0);
                    get_sm(2 * g + 1, s1, m1);
                    const float d0 = d * s0, mn0 = dmin * m0;
                    const float d1 = d * s1, mn1 = dmin * m1;
                    const uint8_t* q = qs + g * 32;
                    float* o = out + g * 64;
                    const uint8_t u0 = uint8_t(1u << (2 * g));
                    const uint8_t u1 = uint8_t(1u << (2 * g + 1));
                    for (int l = 0; l < 32; ++l) {
                        const int v0 = (q[l] & 0xF) + ((qh[l] & u0) ? 16 : 0);
                        const int v1 = (q[l] >> 4)  + ((qh[l] & u1) ? 16 : 0);
                        o[l]      = d0 * v0 - mn0;
                        o[l + 32] = d1 * v1 - mn1;
                    }
                }
            }
            return;
        }
        case GGML_Q6_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = src + (size_t)b * 210;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
                uint16_t dh;
                std::memcpy(&dh, bp + 208, 2);
                const float d = f16_to_f32(dh);
                float* out = dst + b * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_h = ql + n * 64;
                    const uint8_t* qh_h = qh + n * 32;
                    const int8_t* sc_h = sc + n * 8;
                    float* o = out + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = int((ql_h[l]      & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = int((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = int((ql_h[l]      >> 4)  | (((qh_h[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = int((ql_h[l + 32] >> 4)  | (((qh_h[l] >> 6) & 3) << 4)) - 32;
                        o[l]      = d * sc_h[is + 0] * q1;
                        o[l + 32] = d * sc_h[is + 2] * q2;
                        o[l + 64] = d * sc_h[is + 4] * q3;
                        o[l + 96] = d * sc_h[is + 6] * q4;
                    }
                }
            }
            return;
        }
        default:
            throw std::runtime_error("dequant_row: unsupported ggml_type " + std::to_string(type));
    }
}

// Quantize one f32 row[K] to i8g64: codes[K] int8, scales[K/64] f16
void quant_row_i8g64(const float* src, int K, int8_t* codes, uint16_t* scales) {
    const int ng = K / 64;
    for (int g = 0; g < ng; ++g) {
        const float* x = src + g * 64;
        float amax = 0.f;
        for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float sc = amax / 127.f;
        const uint16_t sh = f32_to_f16(sc);
        scales[g] = sh;
        const float sf = f16_to_f32(sh);
        const float inv = sf > 0.f ? 1.f / sf : 0.f;
        int8_t* c = codes + g * 64;
        for (int j = 0; j < 64; ++j) {
            int q = (int)std::lrintf(x[j] * inv);
            c[j] = (int8_t)std::clamp(q, -127, 127);
        }
    }
}

// Quantize one f32 row[K] to q4g32: codes[K/2] u8, scales[K/32] f16
void quant_row_q4g32(const float* src, int K, uint8_t* codes, uint16_t* scales) {
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        const float* x = src + g * 32;
        float m = 0.f, am = 0.f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(x[j]);
            if (a > am) { am = a; m = x[j]; }
        }
        const uint16_t sh = f32_to_f16(m / -8.f);
        scales[g] = sh;
        const float sf = f16_to_f32(sh);
        const float inv = sf != 0.f ? 1.f / sf : 0.f;
        uint8_t* c = codes + g * 16;
        for (int j = 0; j < 16; ++j) {
            int u0 = std::clamp((int)std::lrintf(x[2 * j]     * inv) + 8, 0, 15);
            int u1 = std::clamp((int)std::lrintf(x[2 * j + 1] * inv) + 8, 0, 15);
            c[j] = (uint8_t)(u0 | (u1 << 4));
        }
    }
}

// Quantize one f32 row[K] to q5g64: codes[K/2] u8, hbits[K/8] u8, scales[K/64] f16
void quant_row_q5g64(const float* src, int K, uint8_t* codes, uint8_t* hbits, uint16_t* scales) {
    const int ng = K / 64;
    for (int g = 0; g < ng; ++g) {
        const float* x = src + g * 64;
        float m = 0.f, am = 0.f;
        for (int j = 0; j < 64; ++j) {
            float a = std::fabs(x[j]);
            if (a > am) { am = a; m = x[j]; }
        }
        const uint16_t sh = f32_to_f16(m / -16.f);
        scales[g] = sh;
        const float sf = f16_to_f32(sh);
        const float inv = sf != 0.f ? 1.f / sf : 0.f;
        uint8_t* c = codes + g * 32;
        uint8_t* h = hbits + g * 8;
        for (int b = 0; b < 8; ++b) {
            uint8_t hb = 0;
            for (int j = 0; j < 4; ++j) {
                const int i0 = b * 8 + 2 * j;
                const int i1 = i0 + 1;
                int u0 = std::clamp((int)std::lrintf(x[i0] * inv) + 16, 0, 31);
                int u1 = std::clamp((int)std::lrintf(x[i1] * inv) + 16, 0, 31);
                c[b * 4 + j] = (uint8_t)((u0 & 15) | ((u1 & 15) << 4));
                if (u0 & 16) hb |= (uint8_t)(1u << (2 * j));
                if (u1 & 16) hb |= (uint8_t)(1u << (2 * j + 1));
            }
            h[b] = hb;
        }
    }
}

// Quantize one f32 row[K] to q6g32: codes[K/2] u8, hbits[K/4] u8, scales[K/32] f16
void quant_row_q6g32(const float* src, int K, uint8_t* codes, uint8_t* hbits, uint16_t* scales) {
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        const float* x = src + g * 32;
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const uint16_t sh = f32_to_f16(amax / 31.f);
        scales[g] = sh;
        const float sf = f16_to_f32(sh);
        const float inv = sf > 0.f ? 1.f / sf : 0.f;
        uint8_t* c = codes + g * 16;
        uint8_t* h = hbits + g * 8;
        for (int b = 0; b < 8; ++b) {
            uint8_t hb = 0;
            for (int j = 0; j < 4; ++j) {
                int u = std::clamp((int)std::lrintf(x[b * 4 + j] * inv), -31, 31) + 32;
                if ((j & 1) == 0) c[b * 2 + (j >> 1)] = (uint8_t)(u & 15);
                else c[b * 2 + (j >> 1)] |= (uint8_t)((u & 15) << 4);
                hb |= (uint8_t)(((u >> 4) & 3) << (2 * j));
            }
            h[b] = hb;
        }
    }
}

// Exact lossless kq_repack for one row of K elements (K % 256 == 0)
void kq_repack_row(const uint8_t* src, int32_t type, int K,
                   uint8_t* codes, uint8_t* hdr, uint8_t* hbits, uint16_t* d_out) {
    const int nb = K / 256;
    if (type == GGML_Q4_K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 144;
            std::memcpy(hdr + b * 16, bp, 16);
            const uint8_t* qs = bp + 16;
            uint8_t* c = codes + b * 128;
            for (int g = 0; g < 4; ++g) {
                const uint8_t* q = qs + g * 32;
                uint8_t* cg = c + g * 32;
                for (int j = 0; j < 16; ++j) {
                    cg[j]      = (uint8_t)((q[2 * j] & 0xF) | ((q[2 * j + 1] & 0xF) << 4));
                    cg[j + 16] = (uint8_t)((q[2 * j] >> 4)  | ((q[2 * j + 1] >> 4)  << 4));
                }
            }
        }
    } else if (type == GGML_Q5_K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 176;
            std::memcpy(hdr + b * 16, bp, 16);
            const uint8_t* qh = bp + 16;
            const uint8_t* qs = bp + 48;
            uint8_t* c = codes + b * 128;
            uint8_t* hb = hbits + b * 32;
            for (int g = 0; g < 4; ++g) {
                const uint8_t* q = qs + g * 32;
                uint8_t* cg = c + g * 32;
                for (int j = 0; j < 16; ++j) {
                    cg[j]      = (uint8_t)((q[2 * j] & 0xF) | ((q[2 * j + 1] & 0xF) << 4));
                    cg[j + 16] = (uint8_t)((q[2 * j] >> 4)  | ((q[2 * j + 1] >> 4)  << 4));
                }
                const int bit0 = 2 * g, bit1 = 2 * g + 1;
                uint8_t* h0 = hb + (2 * g) * 4;
                uint8_t* h1 = hb + (2 * g + 1) * 4;
                for (int by = 0; by < 4; ++by) {
                    uint8_t v0 = 0, v1 = 0;
                    for (int k = 0; k < 8; ++k) {
                        const uint8_t qhl = qh[by * 8 + k];
                        if ((qhl >> bit0) & 1) v0 |= (uint8_t)(1u << k);
                        if ((qhl >> bit1) & 1) v1 |= (uint8_t)(1u << k);
                    }
                    h0[by] = v0;
                    h1[by] = v1;
                }
            }
        }
    } else if (type == GGML_Q6_K) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 210;
            const uint8_t* ql = bp;
            const uint8_t* qh = bp + 128;
            std::memcpy(hdr + b * 16, bp + 192, 16);
            std::memcpy(d_out + b, bp + 208, 2);
            uint8_t u[256];
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql_h = ql + n * 64;
                const uint8_t* qh_h = qh + n * 32;
                uint8_t* un = u + n * 128;
                for (int l = 0; l < 32; ++l) {
                    un[l]      = (uint8_t)((ql_h[l]      & 0xF) | (((qh_h[l] >> 0) & 3) << 4));
                    un[l + 32] = (uint8_t)((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4));
                    un[l + 64] = (uint8_t)((ql_h[l]      >> 4)  | (((qh_h[l] >> 4) & 3) << 4));
                    un[l + 96] = (uint8_t)((ql_h[l + 32] >> 4)  | (((qh_h[l] >> 6) & 3) << 4));
                }
            }
            uint8_t* c = codes + b * 128;
            for (int j = 0; j < 128; ++j)
                c[j] = (uint8_t)((u[2 * j] & 0xF) | ((u[2 * j + 1] & 0xF) << 4));
            uint8_t* hb = hbits + b * 64;
            for (int ch = 0; ch < 8; ++ch) {
                uint32_t w4 = 0, w5 = 0;
                const uint8_t* uch = u + ch * 32;
                for (int j = 0; j < 32; ++j) {
                    if (uch[j] & 16) w4 |= (1u << j);
                    if (uch[j] & 32) w5 |= (1u << j);
                }
                std::memcpy(hb + ch * 8,     &w4, 4);
                std::memcpy(hb + ch * 8 + 4, &w5, 4);
            }
        }
    } else {
        throw std::runtime_error("kq_repack_row: unsupported type");
    }
}

// Persistent worker thread pool reused across all tensors during load/upload.
class WorkerPool {
public:
    WorkerPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned raw_nt = std::max<unsigned>(1, std::min<unsigned>(hw ? hw : 1, 16));
        // Skip the 2 LP-E cores on Arrow Lake-P (6P+8E+2LP-E = 16) to avoid barrier stragglers.
        n_threads_ = (raw_nt == 16) ? 14 : raw_nt;
        if (n_threads_ > 1) {
            workers_.reserve(n_threads_ - 1);
            for (size_t t = 1; t < n_threads_; ++t) {
                workers_.emplace_back([this, t] { worker_loop(t); });
            }
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) w.join();
    }

    size_t max_threads() const { return n_threads_; }

    void run(size_t total, void* ctx, void (*trampoline)(void*, size_t, size_t)) {
        const size_t nt = std::min(n_threads_, total);
        if (nt <= 1) {
            trampoline(ctx, 0, total);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            ctx_ = ctx;
            fn_ = trampoline;
            total_ = total;
            active_nt_ = nt;
            chunk_ = (total + nt - 1) / nt;
            ex_ = nullptr;
            remaining_.store(nt, std::memory_order_relaxed);
            ++gen_;
        }
        cv_work_.notify_all();

        exec_slice(0);

        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) != 1) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        }

        if (ex_) std::rethrow_exception(ex_);
    }

private:
    void exec_slice(size_t tid) {
        if (tid >= active_nt_) return;
        const size_t a = tid * chunk_;
        const size_t b = std::min(total_, a + chunk_);
        if (a < b) {
            try {
                fn_(ctx_, a, b);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!ex_) ex_ = std::current_exception();
            }
        }
    }

    void worker_loop(size_t tid) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return gen_ != seen || stop_; });
                if (stop_) return;
                seen = gen_;
            }
            exec_slice(tid);
            if (tid < active_nt_) {
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    size_t n_threads_ = 1;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    void* ctx_ = nullptr;
    void (*fn_)(void*, size_t, size_t) = nullptr;
    size_t total_ = 0;
    size_t active_nt_ = 0;
    size_t chunk_ = 0;
    std::exception_ptr ex_;
    std::atomic<size_t> remaining_{0};
    std::vector<std::thread> workers_;
};

template <class Fn>
void par_for(size_t total, Fn&& fn) {
    static WorkerPool pool;
    thread_local bool in_par_for = false;
    if (total == 0) return;
    if (total == 1 || pool.max_threads() <= 1 || in_par_for) {
        fn(0, total);
        return;
    }
    struct Guard {
        bool& flag;
        Guard(bool& f) : flag(f) { flag = true; }
        ~Guard() { flag = false; }
    } g{in_par_for};
    using FnRef = std::remove_reference_t<Fn>;
    pool.run(total, const_cast<void*>(static_cast<const void*>(&fn)),
             [](void* p, size_t a, size_t b) { (*static_cast<FnRef*>(p))(a, b); });
}

void parallel_memcpy(void* dst, const void* src, size_t bytes) {
    constexpr size_t kParThresh = 4ull << 20;
    constexpr size_t kBlock = 256ull << 10;
    if (bytes < kParThresh) {
        std::memcpy(dst, src, bytes);
        return;
    }
    const size_t nblk = (bytes + kBlock - 1) / kBlock;
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    par_for(nblk, [&](size_t a, size_t b) {
        const size_t off = a * kBlock;
        const size_t len = std::min(bytes - off, (b - a) * kBlock);
        std::memcpy(d + off, s + off, len);
    });
}

// GDN V-head permutation: GGUF head i -> Scoria head perm[i] = 2*(i%16) + (i/16)
static inline int gdn_gguf_to_sc(int i) { return 2 * (i & 15) + (i >> 4); }
// Inverse: Scoria head h -> GGUF head (h&1)*16 + (h>>1)
static inline int gdn_sc_to_gguf(int h) { return (h & 1) * 16 + (h >> 1); }

// Minimal binary reader for GGUF header
struct BufReader {
    const uint8_t* p;
    const uint8_t* end;
    template <class T> T read() {
        if (p + sizeof(T) > end) throw std::runtime_error("GGUF truncated");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        if (p + n > end) throw std::runtime_error("GGUF string truncated");
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
};

enum GgufValType : uint32_t {
    GT_UINT8   = 0, GT_INT8   = 1, GT_UINT16 = 2, GT_INT16  = 3,
    GT_UINT32  = 4, GT_INT32  = 5, GT_FLOAT32 = 6, GT_BOOL  = 7,
    GT_STRING  = 8, GT_ARRAY  = 9, GT_UINT64 = 10, GT_INT64 = 11,
    GT_FLOAT64 = 12,
};

struct MetaVal {
    uint32_t type = 0;
    int64_t i64 = 0;
    double f64 = 0;
    std::string str;
    std::vector<int64_t> iv;
    std::vector<uint8_t> bv;
};

void skip_val(BufReader& br, uint32_t vt) {
    switch (vt) {
        case GT_UINT8: case GT_INT8: case GT_BOOL: br.p += 1; break;
        case GT_UINT16: case GT_INT16: br.p += 2; break;
        case GT_UINT32: case GT_INT32: case GT_FLOAT32: br.p += 4; break;
        case GT_UINT64: case GT_INT64: case GT_FLOAT64: br.p += 8; break;
        case GT_STRING: (void)br.read_str(); break;
        case GT_ARRAY: {
            uint32_t et = br.read<uint32_t>();
            uint64_t n = br.read<uint64_t>();
            if (et == GT_STRING || et == GT_ARRAY) {
                for (uint64_t i = 0; i < n; ++i) skip_val(br, et);
            } else {
                size_t esz = (et <= 1 || et == 7) ? 1 : (et <= 3 ? 2 : (et <= 6 ? 4 : 8));
                br.p += n * esz;
            }
            break;
        }
        default: throw std::runtime_error("unknown GGUF value type: " + std::to_string(vt));
    }
    if (br.p > br.end) throw std::runtime_error("GGUF metadata truncated");
}

MetaVal read_meta_val(BufReader& br, uint32_t vt) {
    MetaVal mv;
    mv.type = vt;
    switch (vt) {
        case GT_UINT8:   mv.i64 = br.read<uint8_t>(); break;
        case GT_INT8:    mv.i64 = br.read<int8_t>(); break;
        case GT_BOOL:    mv.i64 = br.read<uint8_t>() != 0; break;
        case GT_UINT16:  mv.i64 = br.read<uint16_t>(); break;
        case GT_INT16:   mv.i64 = br.read<int16_t>(); break;
        case GT_UINT32:  mv.i64 = br.read<uint32_t>(); break;
        case GT_INT32:   mv.i64 = br.read<int32_t>(); break;
        case GT_UINT64:  mv.i64 = (int64_t)br.read<uint64_t>(); break;
        case GT_INT64:   mv.i64 = br.read<int64_t>(); break;
        case GT_FLOAT32: mv.f64 = br.read<float>(); break;
        case GT_FLOAT64: mv.f64 = br.read<double>(); break;
        case GT_STRING:  mv.str = br.read_str(); break;
        case GT_ARRAY: {
            uint32_t et = br.read<uint32_t>();
            uint64_t n = br.read<uint64_t>();
            if (et == GT_BOOL) {
                mv.bv.resize(n);
                for (uint64_t i = 0; i < n; ++i) mv.bv[i] = br.read<uint8_t>();
            } else if (et == GT_INT64 || et == GT_UINT64 || et == GT_INT32 || et == GT_UINT32) {
                mv.iv.resize(n);
                for (uint64_t i = 0; i < n; ++i) {
                    if (et == GT_INT64) mv.iv[i] = br.read<int64_t>();
                    else if (et == GT_UINT64) mv.iv[i] = (int64_t)br.read<uint64_t>();
                    else if (et == GT_INT32) mv.iv[i] = br.read<int32_t>();
                    else mv.iv[i] = (int64_t)br.read<uint32_t>();
                }
            } else {
                for (uint64_t i = 0; i < n; ++i) skip_val(br, et);
            }
            break;
        }
        default: throw std::runtime_error("unknown GGUF value type: " + std::to_string(vt));
    }
    return mv;
}

std::vector<std::string> find_gguf_shards(const std::string& path) {
    // Pattern: ...-00001-of-00002.gguf
    const size_t p_of = path.rfind("-of-");
    if (p_of != std::string::npos && p_of >= 6 && path[p_of - 6] == '-') {
        const size_t ext = path.rfind(".gguf");
        if (ext != std::string::npos && ext == p_of + 9) {
            const int nsh = std::atoi(path.substr(p_of + 4, 5).c_str());
            if (nsh >= 2 && nsh <= 999) {
                std::string prefix = path.substr(0, p_of - 5);
                std::string suffix = path.substr(p_of);
                std::vector<std::string> out;
                char buf[16];
                for (int i = 1; i <= nsh; ++i) {
                    snprintf(buf, sizeof(buf), "%05d", i);
                    out.push_back(prefix + buf + suffix);
                }
                return out;
            }
        }
    }
    return {path};
}

// Push a buffer into owned_host and return its pointer
const uint8_t* keep_buf(GgufState& st, std::vector<uint8_t>&& v) {
    st.owned_host.push_back(std::move(v));
    return st.owned_host.back().data();
}

// Register a Tensor with precomputed Part byte sizes (host = nullptr for streamed GPU tensors)
void add_parts(Tensor& t, const std::vector<std::pair<std::string, uint64_t>>& ps) {
    for (auto& [nm, nb] : ps) {
        Part p;
        p.bytes = nb;
        t.parts[nm] = p;
    }
}

void add_gpu_job(GgufState& st, std::map<std::string, Tensor>& tensors,
                 GgufState::Job job, std::vector<int64_t> shape,
                 const std::vector<std::pair<std::string, uint64_t>>& parts) {
    Tensor t;
    t.name = job.scoria_name;
    t.enc = job.enc;
    t.res = "gpu";
    t.shape = std::move(shape);
    add_parts(t, parts);
    tensors[t.name] = std::move(t);
    st.jobs[job.scoria_name] = std::move(job);
}

// Compute parts of a single Job into out_parts[part_name] = vector<uint8_t>
void build_job_parts(const GgufState& st, const GgufState::Job& j,
                     std::map<std::string, std::vector<uint8_t>>& out) {
    out.clear();
    auto raw_of = [&](const std::string& nm) -> const GgufRawTensor& {
        auto it = st.raw.find(nm);
        if (it == st.raw.end()) throw std::runtime_error("missing GGUF tensor: " + nm);
        return it->second;
    };
    auto row_bytes = [](int32_t type, int K) -> size_t {
        auto ti = ggml_type_info(type);
        return (size_t)(K / ti.blck) * ti.bytes;
    };

    using K = GgufState::Job::Kind;
    if (j.kind == K::EXPERT_KQ) {
        const auto& rt = raw_of(j.src1);
        const size_t rows = (size_t)j.E * j.N;
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> codes(rows * (j.K / 2));
        std::vector<uint8_t> hdr(rows * (j.K / 256) * 16);
        std::vector<uint8_t> hbits;
        std::vector<uint8_t> d_buf;
        if (j.enc == "q5k") hbits.resize(rows * (j.K / 8));
        if (j.enc == "q6k") { hbits.resize(rows * (j.K / 4)); d_buf.resize(rows * (j.K / 256) * 2); }
        par_for(rows, [&](size_t a, size_t b) {
            for (size_t r = a; r < b; ++r) {
                kq_repack_row(rt.data + r * rb, rt.type, j.K,
                              codes.data() + r * (j.K / 2),
                              hdr.data() + r * (j.K / 256) * 16,
                              hbits.empty() ? nullptr : hbits.data() + r * (j.enc == "q5k" ? j.K / 8 : j.K / 4),
                              d_buf.empty() ? nullptr : reinterpret_cast<uint16_t*>(d_buf.data()) + r * (j.K / 256));
            }
        });
        out["codes"] = std::move(codes);
        out["hdr"] = std::move(hdr);
        if (!hbits.empty()) out["hbits"] = std::move(hbits);
        if (!d_buf.empty()) out["d"] = std::move(d_buf);
    } else if (j.kind == K::EXPERT_QUANT) {
        const auto& rt = raw_of(j.src1);
        const size_t rows = (size_t)j.E * j.N;
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> codes(rows * (j.K / 2));
        std::vector<uint8_t> hbits;
        const int gs = (j.enc == "q5g64") ? 64 : 32;
        if (j.enc == "q5g64") hbits.resize(rows * (j.K / 8));
        std::vector<uint8_t> scales(rows * (j.K / gs) * 2);
        par_for(rows, [&](size_t a, size_t b) {
            std::vector<float> tmp(j.K);
            for (size_t r = a; r < b; ++r) {
                dequant_row(rt.data + r * rb, rt.type, j.K, tmp.data());
                if (j.enc == "q5g64") {
                    quant_row_q5g64(tmp.data(), j.K, codes.data() + r * (j.K / 2),
                                    hbits.data() + r * (j.K / 8),
                                    reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 64));
                } else {
                    quant_row_q4g32(tmp.data(), j.K, codes.data() + r * (j.K / 2),
                                    reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 32));
                }
            }
        });
        out["codes"] = std::move(codes);
        if (!hbits.empty()) out["hbits"] = std::move(hbits);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::DENSE_I8G64) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> codes((size_t)j.N * j.K);
        std::vector<uint8_t> scales((size_t)j.N * (j.K / 64) * 2);
        par_for(j.N, [&](size_t a, size_t b) {
            std::vector<float> tmp(j.K);
            for (size_t r = a; r < b; ++r) {
                dequant_row(rt.data + r * rb, rt.type, j.K, tmp.data());
                quant_row_i8g64(tmp.data(), j.K,
                                reinterpret_cast<int8_t*>(codes.data()) + r * j.K,
                                reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 64));
            }
        });
        out["codes"] = std::move(codes);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::DENSE_I8G64_T) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        // Quantize each of the N rows along K -> i8g64, then transpose into [K, Np] / [K/64, Np]
        std::vector<int8_t> rc((size_t)j.N * j.K);
        std::vector<uint16_t> rs((size_t)j.N * (j.K / 64));
        par_for(j.N, [&](size_t a, size_t b) {
            std::vector<float> tmp(j.K);
            for (size_t r = a; r < b; ++r) {
                dequant_row(rt.data + r * rb, rt.type, j.K, tmp.data());
                quant_row_i8g64(tmp.data(), j.K, rc.data() + r * j.K, rs.data() + r * (j.K / 64));
            }
        });
        std::vector<uint8_t> codes((size_t)j.K * j.Np, 0);
        std::vector<uint8_t> scales((size_t)(j.K / 64) * j.Np * 2, 0);
        int8_t* dc = reinterpret_cast<int8_t*>(codes.data());
        uint16_t* ds = reinterpret_cast<uint16_t*>(scales.data());
        for (int r = 0; r < j.N; ++r) {
            const int8_t* sr = rc.data() + (size_t)r * j.K;
            for (int k = 0; k < j.K; ++k) dc[(size_t)k * j.Np + r] = sr[k];
            const uint16_t* ssr = rs.data() + (size_t)r * (j.K / 64);
            for (int g = 0; g < j.K / 64; ++g) ds[(size_t)g * j.Np + r] = ssr[g];
        }
        out["codes"] = std::move(codes);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::GDN_QKV || j.kind == K::GDN_Z) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> codes((size_t)j.N * j.K);
        std::vector<uint8_t> scales((size_t)j.N * (j.K / 64) * 2);
        par_for(j.N, [&](size_t a, size_t b) {
            std::vector<float> tmp(j.K);
            for (size_t r = a; r < b; ++r) {
                size_t gr;
                if (j.kind == K::GDN_QKV) {
                    if (r < 4096) gr = r;
                    else {
                        int h = (int)((r - 4096) / 128);
                        int off = (int)((r - 4096) % 128);
                        gr = 4096 + (size_t)gdn_sc_to_gguf(h) * 128 + off;
                    }
                } else {
                    int h = (int)(r / 128);
                    int off = (int)(r % 128);
                    gr = 8192 + (size_t)gdn_sc_to_gguf(h) * 128 + off;
                }
                dequant_row(rt.data + gr * rb, rt.type, j.K, tmp.data());
                quant_row_i8g64(tmp.data(), j.K,
                                reinterpret_cast<int8_t*>(codes.data()) + r * j.K,
                                reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 64));
            }
        });
        out["codes"] = std::move(codes);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::GDN_OUT) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> codes((size_t)j.N * j.K);
        std::vector<uint8_t> scales((size_t)j.N * (j.K / 64) * 2);
        par_for(j.N, [&](size_t a, size_t b) {
            std::vector<float> raw_row(j.K), perm_row(j.K);
            for (size_t r = a; r < b; ++r) {
                dequant_row(rt.data + r * rb, rt.type, j.K, raw_row.data());
                for (int h = 0; h < 32; ++h) {
                    const int gh = gdn_sc_to_gguf(h);
                    std::memcpy(perm_row.data() + h * 128, raw_row.data() + gh * 128, 128 * sizeof(float));
                }
                quant_row_i8g64(perm_row.data(), j.K,
                                reinterpret_cast<int8_t*>(codes.data()) + r * j.K,
                                reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 64));
            }
        });
        out["codes"] = std::move(codes);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::GDN_A || j.kind == K::GDN_B) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        const int base = (j.kind == K::GDN_A) ? 32 : 0;
        std::vector<uint8_t> data((size_t)j.N * j.K * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(data.data());
        std::vector<float> tmp(j.K);
        for (int h = 0; h < 32; ++h) {
            const int gh = gdn_sc_to_gguf(h);
            dequant_row(rt.data + (size_t)(base + gh) * rb, rt.type, j.K, tmp.data());
            for (int k = 0; k < j.K; ++k) dst[(size_t)h * j.K + k] = f32_to_bf16(tmp[k]);
        }
        out["data"] = std::move(data);
    } else if (j.kind == K::INDEXER_QK) {
        const auto& rq = raw_of(j.src1);
        const auto& rk = raw_of(j.src2);
        const int Nq = (int)rq.ne[1], Nk = (int)rk.ne[1];
        const size_t rbq = row_bytes(rq.type, j.K), rbk = row_bytes(rk.type, j.K);
        std::vector<uint8_t> codes((size_t)(Nq + Nk) * j.K);
        std::vector<uint8_t> scales((size_t)(Nq + Nk) * (j.K / 64) * 2);
        par_for(Nq + Nk, [&](size_t a, size_t b) {
            std::vector<float> tmp(j.K);
            for (size_t r = a; r < b; ++r) {
                if ((int)r < Nq) dequant_row(rq.data + r * rbq, rq.type, j.K, tmp.data());
                else dequant_row(rk.data + (r - Nq) * rbk, rk.type, j.K, tmp.data());
                quant_row_i8g64(tmp.data(), j.K,
                                reinterpret_cast<int8_t*>(codes.data()) + r * j.K,
                                reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 64));
            }
        });
        out["codes"] = std::move(codes);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::MTP_FC_EMB || j.kind == K::MTP_FC_HID) {
        const auto& rt = raw_of(j.src1);
        const int Kfull = j.K * 2;
        const size_t rb = row_bytes(rt.type, Kfull);
        const int col0 = (j.kind == K::MTP_FC_EMB) ? 0 : j.K;
        std::vector<uint8_t> codes((size_t)j.N * j.K);
        std::vector<uint8_t> scales((size_t)j.N * (j.K / 64) * 2);
        par_for(j.N, [&](size_t a, size_t b) {
            std::vector<float> tmp(Kfull);
            for (size_t r = a; r < b; ++r) {
                dequant_row(rt.data + r * rb, rt.type, Kfull, tmp.data());
                quant_row_i8g64(tmp.data() + col0, j.K,
                                reinterpret_cast<int8_t*>(codes.data()) + r * j.K,
                                reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 64));
            }
        });
        out["codes"] = std::move(codes);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::HEAD_Q6G32) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> codes((size_t)j.N * (j.K / 2));
        std::vector<uint8_t> hbits((size_t)j.N * (j.K / 4));
        std::vector<uint8_t> scales((size_t)j.N * (j.K / 32) * 2);
        par_for(j.N, [&](size_t a, size_t b) {
            std::vector<float> tmp(j.K);
            for (size_t r = a; r < b; ++r) {
                dequant_row(rt.data + r * rb, rt.type, j.K, tmp.data());
                quant_row_q6g32(tmp.data(), j.K,
                                codes.data() + r * (j.K / 2),
                                hbits.data() + r * (j.K / 4),
                                reinterpret_cast<uint16_t*>(scales.data()) + r * (j.K / 32));
            }
        });
        out["codes"] = std::move(codes);
        out["hbits"] = std::move(hbits);
        out["scales"] = std::move(scales);
    } else if (j.kind == K::RAW_BF16) {
        const auto& rt = raw_of(j.src1);
        const size_t rb = row_bytes(rt.type, j.K);
        std::vector<uint8_t> data((size_t)j.N * j.K * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(data.data());
        std::vector<float> tmp(j.K);
        for (int r = 0; r < j.N; ++r) {
            dequant_row(rt.data + (size_t)r * rb, rt.type, j.K, tmp.data());
            for (int k = 0; k < j.K; ++k) dst[(size_t)r * j.K + k] = f32_to_bf16(tmp[k]);
        }
        out["data"] = std::move(data);
    }
}

}  // namespace

static std::unique_ptr<GgufState> read_shards(const std::string& path, std::map<std::string, MetaVal>& meta) {
    auto st = std::make_unique<GgufState>();
    const auto shard_paths = find_gguf_shards(path);

    static const std::set<std::string> kWantMeta = {
        "general.architecture",
        "general.alignment",
        "qwen4exp.block_count",
        "qwen4exp.nextn_predict_layers",
        "qwen4exp.attention.recurrent_layers",
        "qwen4exp.ple.eos_token_id",
        "qwen4exp.ple.layer_multipliers",
        "qwen4exp.ple.head_offsets",
        "qwen4exp.ple.head_vocab_sizes",
        "muse-glimmer.block_count",
        "muse-glimmer.embedding_length",
        "muse-glimmer.feed_forward_length",
        "muse-glimmer.attention.head_count",
        "muse-glimmer.attention.head_count_kv",
        "muse-glimmer.attention.key_length",
        "muse-glimmer.attention.sliding_window",
        "muse-glimmer.attention.sliding_window_pattern",
        "muse-glimmer.rope.freq_base",
        "muse-glimmer.attention.layer_norm_rms_epsilon",
        "muse-glimmer.logit_scale",
        "muse-glimmer.final_logit_softcapping",
        "dflash.block_count",
        "dflash.embedding_length",
        "dflash.feed_forward_length",
        "dflash.attention.head_count",
        "dflash.attention.head_count_kv",
        "dflash.attention.key_length",
        "dflash.attention.sliding_window",
        "dflash.rope.freq_base",
        "dflash.attention.layer_norm_rms_epsilon",
        "dflash.block_size",
        "dflash.conv_kernel_size",
        "dflash.conv_group_size",
        "dflash.selector_rank",
        "dflash.selector_top_k",
        "dflash.target_layers",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.mask_token_id",
    };

    for (size_t si = 0; si < shard_paths.size(); ++si) {
        auto sh = std::make_unique<GgufShard>();
        sh->fd = ::open(shard_paths[si].c_str(), O_RDONLY);
        if (sh->fd < 0) throw std::runtime_error("cannot open GGUF shard: " + shard_paths[si]);
        struct stat sb{};
        fstat(sh->fd, &sb);
        sh->len = sb.st_size;
        void* m = mmap(nullptr, sh->len, PROT_READ, MAP_SHARED, sh->fd, 0);
        if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + shard_paths[si]);
        sh->map = static_cast<uint8_t*>(m);
        if (sh->len < 24 || std::memcmp(sh->map, "GGUF", 4) != 0)
            throw std::runtime_error("not a GGUF file: " + shard_paths[si]);

        BufReader br{sh->map + 4, sh->map + sh->len};
        const uint32_t ver = br.read<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("unsupported GGUF version: " + std::to_string(ver));
        const uint64_t n_tensors = br.read<uint64_t>();
        const uint64_t n_kv = br.read<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = br.read_str();
            uint32_t vt = br.read<uint32_t>();
            if (kWantMeta.count(key) || key.starts_with("nemochonk.")) {
                MetaVal mv = read_meta_val(br, vt);
                if (key == "general.alignment") align = (uint64_t)mv.i64;
                meta[key] = std::move(mv);
            } else {
                skip_val(br, vt);
            }
        }
        struct TInfo { std::string name; std::vector<uint64_t> ne; int32_t type; uint64_t off; };
        std::vector<TInfo> tinfos;
        tinfos.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TInfo ti;
            ti.name = br.read_str();
            uint32_t nd = br.read<uint32_t>();
            ti.ne.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.ne[d] = br.read<uint64_t>();
            ti.type = br.read<int32_t>();
            ti.off = br.read<uint64_t>();
            tinfos.push_back(std::move(ti));
        }
        const size_t hdr_end = (size_t)(br.p - sh->map);
        const size_t data_off = (hdr_end + align - 1) / align * align;
        for (auto& ti : tinfos) {
            GgufRawTensor rt;
            rt.name = ti.name;
            rt.type = ti.type;
            rt.ne = ti.ne;
            rt.shard_idx = si;
            uint64_t nelem = 1;
            for (auto d : ti.ne) nelem *= d;
            const bool nano = meta.count("general.architecture") && meta.at("general.architecture").str == "nemochonk";
            if (nano && ti.type != 0 && ti.type != 8 && ti.type != 39)
                throw std::runtime_error("NemoChonk requires Q8_0/MXFP4 GGUF (UD-Q4_K_XL), unsupported type " + std::to_string(ti.type));
            auto tinfo = nano && ti.type == 39 ? TypeInfo{32, 17} : ggml_type_info(ti.type);
            rt.nbytes = (size_t)(nelem / tinfo.blck) * tinfo.bytes;
            if (data_off > sh->len || ti.off > sh->len - data_off || rt.nbytes > sh->len - data_off - ti.off)
                throw std::runtime_error("GGUF tensor out of range: " + ti.name);
            rt.data = sh->map + data_off + ti.off;
            st->raw[rt.name] = std::move(rt);
        }
        st->shards.push_back(std::move(sh));
    }

    return st;
}

std::unique_ptr<GgufState> load_nano(const std::string& path) {
    std::map<std::string, MetaVal> meta;
    auto st = read_shards(path, meta);
    if (meta["general.architecture"].str != "nemochonk" ||
        meta["nemochonk.block_count"].i64 != 40 || meta["nemochonk.embedding_length"].i64 != 3072 ||
        meta["nemochonk.expert_count"].i64 != 512 || meta["nemochonk.expert_used_count"].i64 != 10 ||
        meta["nemochonk.router_bias_space"].str != "score" ||
        meta["nemochonk.hyper_connection.count"].i64 != 3 || meta["nemochonk.moe_latent_size"].i64 != 768 ||
        meta["nemochonk.expert_gating_func"].i64 != 2 || !meta["nemochonk.expert_weights_norm"].i64 ||
        std::abs(meta["nemochonk.expert_weights_scale"].f64 - 3.16) > 1e-5 ||
        meta["nemochonk.attention.indexer.top_k"].i64 != 2048)
        throw std::runtime_error("Expected NemoChonk Nano 95B A7B Preview");
    return st;
}

std::unique_ptr<GgufState> gguf_load(const std::string& path,
                                     std::string& config_json,
                                     std::map<std::string, Tensor>& tensors) {
    std::map<std::string, MetaVal> meta;
    auto st = read_shards(path, meta);
    // Detect architecture
    const std::string arch = meta.count("general.architecture") ? meta["general.architecture"].str : "qwen4exp";
    if (arch == "muse-glimmer") {
        const int n_layers = (int)meta.at("muse-glimmer.block_count").i64;
        const int n_embd   = (int)meta.at("muse-glimmer.embedding_length").i64;
        const int n_ff     = (int)meta.at("muse-glimmer.feed_forward_length").i64;
        const int n_head   = (int)meta.at("muse-glimmer.attention.head_count").i64;
        const int n_kv     = (int)meta.at("muse-glimmer.attention.head_count_kv").i64;
        const int head_dim = (int)meta.at("muse-glimmer.attention.key_length").i64;
        const int swa      = meta.count("muse-glimmer.attention.sliding_window")
                                 ? (int)meta.at("muse-glimmer.attention.sliding_window").i64 : 2048;
        const double rope_theta = meta.count("muse-glimmer.rope.freq_base")
                                      ? meta.at("muse-glimmer.rope.freq_base").f64 : 500000.0;
        const double rms_eps    = meta.count("muse-glimmer.attention.layer_norm_rms_epsilon")
                                      ? meta.at("muse-glimmer.attention.layer_norm_rms_epsilon").f64 : 1e-5;
        const double logit_scale = meta.count("muse-glimmer.logit_scale")
                                       ? meta.at("muse-glimmer.logit_scale").f64 : 1.0;
        const double softcap    = meta.count("muse-glimmer.final_logit_softcapping")
                                      ? meta.at("muse-glimmer.final_logit_softcapping").f64 : 0.0;
        const auto& emb_rt = st->raw.at("token_embd.weight");
        const int vocab = (int)emb_rt.ne[1];
        const int bos = meta.count("tokenizer.ggml.bos_token_id") ? (int)meta.at("tokenizer.ggml.bos_token_id").i64 : 200000;
        const int eos = meta.count("tokenizer.ggml.eos_token_id") ? (int)meta.at("tokenizer.ggml.eos_token_id").i64 : 200001;
        const int eot = meta.count("tokenizer.ggml.eot_token_id") ? (int)meta.at("tokenizer.ggml.eot_token_id").i64 : eos;

        std::vector<bool> swa_pat(n_layers, false);
        if (meta.count("muse-glimmer.attention.sliding_window_pattern") &&
            (int)meta["muse-glimmer.attention.sliding_window_pattern"].bv.size() == n_layers) {
            for (int l = 0; l < n_layers; ++l)
                swa_pat[l] = meta["muse-glimmer.attention.sliding_window_pattern"].bv[l] != 0;
        } else {
            for (int l = 0; l < n_layers; ++l) swa_pat[l] = (l % 4 != 3);
        }

        nlohmann::json cfg;
        cfg["arch"] = "muse-glimmer";
        cfg["text_config"] = {
            {"vocab_size", vocab},
            {"num_hidden_layers", n_layers},
            {"hidden_size", n_embd},
            {"intermediate_size", n_ff},
            {"num_attention_heads", n_head},
            {"num_key_value_heads", n_kv},
            {"head_dim", head_dim},
            {"sliding_window", swa},
            {"rope_theta", rope_theta},
            {"rms_norm_eps", rms_eps},
            {"logit_scale", logit_scale},
            {"final_logit_softcapping", softcap},
            {"bos_token_id", bos},
            {"eos_token_id", eos},
            {"eot_token_id", eot},
            {"swa_pattern", swa_pat},
            {"emb_ggml_type", emb_rt.type},
        };
        config_json = cfg.dump();

        // Keep token_embd.weight in host RAM (zero-copy mmap of the GGUF shard — 0 bytes VRAM!)
        {
            Tensor t;
            t.name = "embed_tokens.weight";
            t.enc = "ggml_raw";
            t.res = "host";
            t.shape = {vocab, n_embd};
            Part p; p.bytes = emb_rt.nbytes; p.host = emb_rt.data;
            t.parts["data"] = p;
            tensors[t.name] = std::move(t);
        }

        auto add_f32 = [&](const std::string& sc_name, const std::string& gg_name) {
            const auto& rt = st->raw.at(gg_name);
            uint64_t nelem = 1;
            for (auto d : rt.ne) nelem *= d;
            std::vector<float> v(nelem);
            dequant_row(rt.data, rt.type, (int)nelem, v.data());
            std::vector<uint8_t> bytes(nelem * 4);
            std::memcpy(bytes.data(), v.data(), bytes.size());
            const uint8_t* ptr = keep_buf(*st, std::move(bytes));
            Tensor t;
            t.name = sc_name; t.enc = "f32"; t.res = "gpu";
            for (auto it = rt.ne.rbegin(); it != rt.ne.rend(); ++it) t.shape.push_back((int64_t)*it);
            Part p; p.bytes = nelem * 4; p.host = ptr;
            t.parts["data"] = p;
            tensors[sc_name] = std::move(t);
            GgufState::Job j; j.scoria_name = sc_name; j.enc = "f32"; j.kind = GgufState::Job::OWNED_HOST_COPY;
            st->jobs[sc_name] = std::move(j);
        };

        auto reg_mat = [&](const std::string& sc_name, const std::string& gg_name) {
            const auto& rt = st->raw.at(gg_name);
            const int K = (int)rt.ne[0], N = (int)rt.ne[1];
            GgufState::Job j;
            j.scoria_name = sc_name; j.src1 = gg_name; j.E = 1; j.N = N; j.K = K;
            if (rt.type == GGML_Q4_K) {
                j.enc = "q4k"; j.kind = GgufState::Job::EXPERT_KQ;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * (K / 2)}, {"hdr", (uint64_t)N * (K / 256) * 16}});
            } else if (rt.type == GGML_Q5_K) {
                j.enc = "q5k"; j.kind = GgufState::Job::EXPERT_KQ;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * (K / 2)}, {"hbits", (uint64_t)N * (K / 8)},
                             {"hdr", (uint64_t)N * (K / 256) * 16}});
            } else if (rt.type == GGML_Q6_K) {
                j.enc = "q6k"; j.kind = GgufState::Job::EXPERT_KQ;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * (K / 2)}, {"hbits", (uint64_t)N * (K / 4)},
                             {"hdr", (uint64_t)N * (K / 256) * 16}, {"d", (uint64_t)N * (K / 256) * 2}});
            } else {
                j.enc = "i8g64"; j.kind = GgufState::Job::DENSE_I8G64;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * K}, {"scales", (uint64_t)N * (K / 64) * 2}});
            }
        };

        for (int l = 0; l < n_layers; ++l) {
            const std::string B = "blk." + std::to_string(l) + ".";
            const std::string P = "layers." + std::to_string(l) + ".";
            add_f32(P + "attn_norm",      B + "attn_norm.weight");
            add_f32(P + "attn_post_norm", B + "post_attention_norm.weight");
            add_f32(P + "q_norm",         B + "attn_q_norm.weight");
            add_f32(P + "k_norm",         B + "attn_k_norm.weight");
            add_f32(P + "ffn_norm",       B + "ffn_norm.weight");
            add_f32(P + "ffn_post_norm",  B + "post_ffw_norm.weight");
            reg_mat(P + "q_proj",    B + "attn_q.weight");
            reg_mat(P + "k_proj",    B + "attn_k.weight");
            reg_mat(P + "v_proj",    B + "attn_v.weight");
            reg_mat(P + "gate_proj", B + "attn_gate.weight");
            reg_mat(P + "o_proj",    B + "attn_output.weight");
            reg_mat(P + "ffn_gate",  B + "ffn_gate.weight");
            reg_mat(P + "ffn_up",    B + "ffn_up.weight");
            reg_mat(P + "ffn_down",  B + "ffn_down.weight");
        }
        add_f32("output_norm", "output_norm.weight");
        reg_mat("lm_head",     "output.weight");
        return st;
    }

    if (arch == "dflash") {
        const int n_layers   = (int)meta.at("dflash.block_count").i64;
        const int n_embd     = (int)meta.at("dflash.embedding_length").i64;
        const int n_ff       = (int)meta.at("dflash.feed_forward_length").i64;
        const int n_head     = (int)meta.at("dflash.attention.head_count").i64;
        const int n_kv       = (int)meta.at("dflash.attention.head_count_kv").i64;
        const int head_dim   = (int)meta.at("dflash.attention.key_length").i64;
        const int swa        = meta.count("dflash.attention.sliding_window") ? (int)meta.at("dflash.attention.sliding_window").i64 : 2048;
        const double rope_theta = meta.count("dflash.rope.freq_base") ? meta.at("dflash.rope.freq_base").f64 : 500000.0;
        const double rms_eps    = meta.count("dflash.attention.layer_norm_rms_epsilon") ? meta.at("dflash.attention.layer_norm_rms_epsilon").f64 : 1e-5;
        const int block_size = meta.count("dflash.block_size") ? (int)meta.at("dflash.block_size").i64 : 16;
        const int conv_k     = meta.count("dflash.conv_kernel_size") ? (int)meta.at("dflash.conv_kernel_size").i64 : 2;
        const int conv_g     = meta.count("dflash.conv_group_size") ? (int)meta.at("dflash.conv_group_size").i64 : 16;
        const int sel_rank   = meta.count("dflash.selector_rank") ? (int)meta.at("dflash.selector_rank").i64 : 256;
        const int sel_topk   = meta.count("dflash.selector_top_k") ? (int)meta.at("dflash.selector_top_k").i64 : 16;
        const int mask_id    = meta.count("tokenizer.ggml.mask_token_id") ? (int)meta.at("tokenizer.ggml.mask_token_id").i64 : 201818;
        const auto& tlayers  = meta.at("dflash.target_layers").iv;

        nlohmann::json cfg;
        cfg["arch"] = "dflash";
        cfg["dflash"] = {
            {"num_hidden_layers", n_layers},
            {"hidden_size", n_embd},
            {"intermediate_size", n_ff},
            {"num_attention_heads", n_head},
            {"num_key_value_heads", n_kv},
            {"head_dim", head_dim},
            {"sliding_window", swa},
            {"rope_theta", rope_theta},
            {"rms_norm_eps", rms_eps},
            {"block_size", block_size},
            {"conv_kernel_size", conv_k},
            {"conv_group_size", conv_g},
            {"selector_rank", sel_rank},
            {"selector_top_k", sel_topk},
            {"mask_token_id", mask_id},
            {"target_layers", tlayers},
        };
        config_json = cfg.dump();

        auto add_f32 = [&](const std::string& sc_name, const std::string& gg_name) {
            const auto& rt = st->raw.at(gg_name);
            uint64_t nelem = 1;
            for (auto d : rt.ne) nelem *= d;
            std::vector<float> v(nelem);
            dequant_row(rt.data, rt.type, (int)nelem, v.data());
            std::vector<uint8_t> bytes(nelem * 4);
            std::memcpy(bytes.data(), v.data(), bytes.size());
            const uint8_t* ptr = keep_buf(*st, std::move(bytes));
            Tensor t;
            t.name = sc_name; t.enc = "f32"; t.res = "gpu";
            for (auto it = rt.ne.rbegin(); it != rt.ne.rend(); ++it) t.shape.push_back((int64_t)*it);
            Part p; p.bytes = nelem * 4; p.host = ptr;
            t.parts["data"] = p;
            tensors[sc_name] = std::move(t);
            GgufState::Job j; j.scoria_name = sc_name; j.enc = "f32"; j.kind = GgufState::Job::OWNED_HOST_COPY;
            st->jobs[sc_name] = std::move(j);
        };

        auto reg_mat = [&](const std::string& sc_name, const std::string& gg_name) {
            const auto& rt = st->raw.at(gg_name);
            const int K = (int)rt.ne[0], N = (int)rt.ne[1];
            GgufState::Job j;
            j.scoria_name = sc_name; j.src1 = gg_name; j.E = 1; j.N = N; j.K = K;
            if (rt.type == GGML_Q4_K) {
                j.enc = "q4k"; j.kind = GgufState::Job::EXPERT_KQ;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * (K / 2)}, {"hdr", (uint64_t)N * (K / 256) * 16}});
            } else if (rt.type == GGML_Q5_K) {
                j.enc = "q5k"; j.kind = GgufState::Job::EXPERT_KQ;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * (K / 2)}, {"hbits", (uint64_t)N * (K / 8)},
                             {"hdr", (uint64_t)N * (K / 256) * 16}});
            } else if (rt.type == GGML_Q6_K) {
                j.enc = "q6k"; j.kind = GgufState::Job::EXPERT_KQ;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * (K / 2)}, {"hbits", (uint64_t)N * (K / 4)},
                             {"hdr", (uint64_t)N * (K / 256) * 16}, {"d", (uint64_t)N * (K / 256) * 2}});
            } else {
                j.enc = "i8g64"; j.kind = GgufState::Job::DENSE_I8G64;
                add_gpu_job(*st, tensors, std::move(j), {N, K},
                            {{"codes", (uint64_t)N * K}, {"scales", (uint64_t)N * (K / 64) * 2}});
            }
        };

        auto reg_host_raw = [&](const std::string& sc_name, const std::string& gg_name) {
            const auto& rt = st->raw.at(gg_name);
            Tensor t;
            t.name = sc_name; t.enc = "bf16"; t.res = "host";
            for (auto it = rt.ne.rbegin(); it != rt.ne.rend(); ++it) t.shape.push_back((int64_t)*it);
            Part p; p.bytes = rt.nbytes; p.host = rt.data;
            t.parts["data"] = p;
            tensors[sc_name] = std::move(t);
        };

        reg_mat("fc", "fc.weight");
        add_f32("enc_output_norm", "enc.output_norm.weight");
        add_f32("output_norm", "output_norm.weight");
        // Selector: hidden on GPU (i8g64, 1.7 MB), predecessor/successor on host mmap (206 MB saved!)
        reg_mat("selector_hidden", "selector_hidden.weight");
        reg_host_raw("selector_prev", "selector_predecessor.weight");
        reg_host_raw("selector_next", "selector_successor.weight");

        for (int l = 0; l < n_layers; ++l) {
            const std::string B = "blk." + std::to_string(l) + ".";
            const std::string P = "layers." + std::to_string(l) + ".";
            add_f32(P + "attn_norm",      B + "attn_norm.weight");
            add_f32(P + "q_norm",         B + "attn_q_norm.weight");
            add_f32(P + "k_norm",         B + "attn_k_norm.weight");
            add_f32(P + "ffn_norm",       B + "ffn_norm.weight");
            add_f32(P + "attn_conv_base", B + "attn_conv_base");
            add_f32(P + "ffn_conv_base",  B + "ffn_conv_base");
            reg_mat(P + "attn_conv_proj", B + "attn_conv_proj.weight");
            reg_mat(P + "ffn_conv_proj",  B + "ffn_conv_proj.weight");
            reg_mat(P + "q_proj",         B + "attn_q.weight");
            reg_mat(P + "k_proj",         B + "attn_k.weight");
            reg_mat(P + "v_proj",         B + "attn_v.weight");
            reg_mat(P + "o_proj",         B + "attn_output.weight");
            reg_mat(P + "ffn_gate",       B + "ffn_gate.weight");
            reg_mat(P + "ffn_up",         B + "ffn_up.weight");
            reg_mat(P + "ffn_down",       B + "ffn_down.weight");
        }
        return st;
    }

    if (arch != "qwen4exp")
        throw std::runtime_error("Scoria GGUF loader supports qwen4exp, muse-glimmer, and dflash (got " + arch + ")");

    const int n_blocks = (int)meta.at("qwen4exp.block_count").i64;
    const int n_nextn = meta.count("qwen4exp.nextn_predict_layers") ? (int)meta["qwen4exp.nextn_predict_layers"].i64 : 0;
    const int n_layers = n_blocks - n_nextn;
    const auto& emb_rt = st->raw.at("token_embd.weight");
    const int vocab = (int)emb_rt.ne[1];
    const int eos = meta.count("qwen4exp.ple.eos_token_id")
                        ? (int)meta["qwen4exp.ple.eos_token_id"].i64
                        : (int)meta.at("tokenizer.ggml.eos_token_id").i64;

    std::vector<std::string> layer_types;
    if (meta.count("qwen4exp.attention.recurrent_layers")) {
        const auto& bv = meta["qwen4exp.attention.recurrent_layers"].bv;
        for (int l = 0; l < n_layers; ++l)
            layer_types.push_back(bv[l] ? "linear_attention" : "full_attention");
    } else {
        for (int l = 0; l < n_layers; ++l)
            layer_types.push_back((l % 4 == 3) ? "full_attention" : "linear_attention");
    }

    nlohmann::json cfg;
    cfg["text_config"] = {
        {"vocab_size", vocab},
        {"num_hidden_layers", n_layers},
        {"layer_types", layer_types},
        {"eos_token_id", eos},
    };
    config_json = cfg.dump();

    // Helpers to build small host-backed f32 / i64 / mixer tensors
    auto add_f32_from_gguf = [&](const std::string& sc_name, const std::string& gg_name,
                                 float add_offset = 0.f, bool log_neg = false, bool unperm_gdn = false,
                                 bool unperm_conv_v = false) {
        const auto& rt = st->raw.at(gg_name);
        uint64_t nelem = 1;
        for (auto d : rt.ne) nelem *= d;
        std::vector<float> v(nelem);
        dequant_row(rt.data, rt.type, (int)nelem, v.data());
        if (log_neg) for (auto& x : v) x = std::log(-x);
        if (add_offset != 0.f) for (auto& x : v) x += add_offset;
        if (unperm_gdn) {
            std::vector<float> u(nelem);
            for (int i = 0; i < 32; ++i) u[gdn_gguf_to_sc(i)] = v[i];
            v.swap(u);
        }
        if (unperm_conv_v) {
            // [8192, 4]: rows 4096..8191 are 32 V-heads * 128 rows * 4 floats
            std::vector<float> u = v;
            for (int i = 0; i < 32; ++i) {
                const int sc_h = gdn_gguf_to_sc(i);
                std::memcpy(u.data() + (4096 + sc_h * 128) * 4, v.data() + (4096 + i * 128) * 4, 128 * 4 * sizeof(float));
            }
            v.swap(u);
        }
        std::vector<uint8_t> bytes(nelem * 4);
        std::memcpy(bytes.data(), v.data(), bytes.size());
        const uint8_t* ptr = keep_buf(*st, std::move(bytes));
        Tensor t;
        t.name = sc_name; t.enc = "f32"; t.res = "gpu";
        for (auto it = rt.ne.rbegin(); it != rt.ne.rend(); ++it) t.shape.push_back((int64_t)*it);
        Part p; p.bytes = nelem * 4; p.host = ptr;
        t.parts["data"] = p;
        tensors[sc_name] = std::move(t);
        GgufState::Job j; j.scoria_name = sc_name; j.enc = "f32"; j.kind = GgufState::Job::OWNED_HOST_COPY;
        st->jobs[sc_name] = std::move(j);
    };

    auto add_i64_meta = [&](const std::string& sc_name, const std::string& meta_key) {
        const auto& iv = meta.at(meta_key).iv;
        std::vector<uint8_t> bytes(iv.size() * 8);
        std::memcpy(bytes.data(), iv.data(), bytes.size());
        const uint8_t* ptr = keep_buf(*st, std::move(bytes));
        Tensor t;
        t.name = sc_name; t.enc = "i64"; t.res = "host";
        t.shape = {(int64_t)iv.size()};
        Part p; p.bytes = iv.size() * 8; p.host = ptr;
        t.parts["data"] = p;
        tensors[sc_name] = std::move(t);
    };

    auto reg_dense = [&](const std::string& sc_name, const std::string& gg_name) {
        const auto& rt = st->raw.at(gg_name);
        const int K = (int)rt.ne[0], N = (int)rt.ne[1];
        GgufState::Job j;
        j.scoria_name = sc_name; j.enc = "i8g64"; j.kind = GgufState::Job::DENSE_I8G64;
        j.src1 = gg_name; j.N = N; j.K = K;
        add_gpu_job(*st, tensors, std::move(j), {N, K},
                    {{"codes", (uint64_t)N * K}, {"scales", (uint64_t)N * (K / 64) * 2}});
    };

    auto reg_down_inject = [&](const std::string& sc_name, const std::string& gg_name, int Np, bool host_needed) {
        const auto& rt = st->raw.at(gg_name);
        const int K = (int)rt.ne[0], N = (int)rt.ne[1];
        GgufState::Job j;
        j.scoria_name = sc_name; j.enc = "i8g64_t"; j.kind = GgufState::Job::DENSE_I8G64_T;
        j.src1 = gg_name; j.N = N; j.K = K; j.Np = Np;
        if (host_needed) {
            // pad_mixer reads host codes & scales directly; materialize this tiny 2 MiB tensor now
            std::map<std::string, std::vector<uint8_t>> parts;
            build_job_parts(*st, j, parts);
            Tensor t;
            t.name = sc_name; t.enc = "i8g64_t"; t.res = "gpu"; t.shape = {N, K};
            for (auto& [pn, vec] : parts) {
                Part p; p.bytes = vec.size(); p.host = keep_buf(*st, std::move(vec));
                t.parts[pn] = p;
            }
            tensors[sc_name] = std::move(t);
            j.kind = GgufState::Job::OWNED_HOST_COPY;
            st->jobs[sc_name] = std::move(j);
        } else {
            add_gpu_job(*st, tensors, std::move(j), {N, K},
                        {{"codes", (uint64_t)K * Np}, {"scales", (uint64_t)(K / 64) * Np * 2}});
        }
    };

    auto reg_expert = [&](const std::string& sc_name, const std::string& gg_name) {
        const auto& rt = st->raw.at(gg_name);
        const int K = (int)rt.ne[0], N = (int)rt.ne[1], E = (int)rt.ne[2];
        const uint64_t rows = (uint64_t)E * N;
        GgufState::Job j;
        j.scoria_name = sc_name; j.src1 = gg_name; j.E = E; j.N = N; j.K = K;
        if (rt.type == GGML_Q4_K) {
            j.enc = "q4k"; j.kind = GgufState::Job::EXPERT_KQ;
            add_gpu_job(*st, tensors, std::move(j), {E, N, K},
                        {{"codes", rows * (K / 2)}, {"hdr", rows * (K / 256) * 16}});
        } else if (rt.type == GGML_Q5_K) {
            j.enc = "q5k"; j.kind = GgufState::Job::EXPERT_KQ;
            add_gpu_job(*st, tensors, std::move(j), {E, N, K},
                        {{"codes", rows * (K / 2)}, {"hbits", rows * (K / 8)}, {"hdr", rows * (K / 256) * 16}});
        } else if (rt.type == GGML_Q6_K) {
            j.enc = "q6k"; j.kind = GgufState::Job::EXPERT_KQ;
            add_gpu_job(*st, tensors, std::move(j), {E, N, K},
                        {{"codes", rows * (K / 2)}, {"hbits", rows * (K / 4)},
                         {"hdr", rows * (K / 256) * 16}, {"d", rows * (K / 256) * 2}});
        } else if (rt.type == GGML_IQ4_XS || rt.type == GGML_IQ4_NL || rt.type == GGML_Q4_0 || rt.type == GGML_Q4_1) {
            j.enc = "q4g32"; j.kind = GgufState::Job::EXPERT_QUANT;
            add_gpu_job(*st, tensors, std::move(j), {E, N, K},
                        {{"codes", rows * (K / 2)}, {"scales", rows * (K / 32) * 2}});
        } else {
            j.enc = "q5g64"; j.kind = GgufState::Job::EXPERT_QUANT;
            add_gpu_job(*st, tensors, std::move(j), {E, N, K},
                        {{"codes", rows * (K / 2)}, {"hbits", rows * (K / 8)}, {"scales", rows * (K / 64) * 2}});
        }
    };

    auto reg_bf16 = [&](const std::string& sc_name, const std::string& gg_name, int N, int K) {
        GgufState::Job j;
        j.scoria_name = sc_name; j.enc = "bf16"; j.kind = GgufState::Job::RAW_BF16;
        j.src1 = gg_name; j.N = N; j.K = K;
        add_gpu_job(*st, tensors, std::move(j), {N, K}, {{"data", (uint64_t)N * K * 2}});
    };

    auto reg_block = [&](int blk_id, const std::string& P, bool is_gdn) {
        const std::string B = "blk." + std::to_string(blk_id) + ".";
        // Hyper-connections
        reg_down_inject(P + "attn_hyper_connection.down_inject", B + "hc_attn_down_inject.weight", 272, false);
        reg_dense(P + "attn_hyper_connection.input_mix_weight_up.weight", B + "hc_attn_up.weight");
        add_f32_from_gguf(P + "attn_hyper_connection.hc_norm.weight", B + "hc_attn_norm.weight", -1.f);
        reg_down_inject(P + "mlp_hyper_connection.down_inject", B + "hc_ffn_down_inject.weight", 272, false);
        reg_dense(P + "mlp_hyper_connection.input_mix_weight_up.weight", B + "hc_ffn_up.weight");
        add_f32_from_gguf(P + "mlp_hyper_connection.hc_norm.weight", B + "hc_ffn_norm.weight", -1.f);

        if (is_gdn) {
            const std::string G = P + "linear_attn.";
            {
                GgufState::Job jq; jq.scoria_name = G + "in_proj_qkv.weight"; jq.enc = "i8g64";
                jq.kind = GgufState::Job::GDN_QKV; jq.src1 = B + "attn_qkv_gate.weight"; jq.N = 8192; jq.K = 2048;
                add_gpu_job(*st, tensors, std::move(jq), {8192, 2048},
                            {{"codes", 8192ull * 2048}, {"scales", 8192ull * 32 * 2}});
            }
            {
                GgufState::Job jz; jz.scoria_name = G + "in_proj_z.weight"; jz.enc = "i8g64";
                jz.kind = GgufState::Job::GDN_Z; jz.src1 = B + "attn_qkv_gate.weight"; jz.N = 4096; jz.K = 2048;
                add_gpu_job(*st, tensors, std::move(jz), {4096, 2048},
                            {{"codes", 4096ull * 2048}, {"scales", 4096ull * 32 * 2}});
            }
            {
                GgufState::Job jo; jo.scoria_name = G + "out_proj.weight"; jo.enc = "i8g64";
                jo.kind = GgufState::Job::GDN_OUT; jo.src1 = B + "ssm_out.weight"; jo.N = 2048; jo.K = 4096;
                add_gpu_job(*st, tensors, std::move(jo), {2048, 4096},
                            {{"codes", 2048ull * 4096}, {"scales", 2048ull * 64 * 2}});
            }
            {
                GgufState::Job ja; ja.scoria_name = G + "in_proj_a.weight"; ja.enc = "bf16";
                ja.kind = GgufState::Job::GDN_A; ja.src1 = B + "ssm_beta_alpha.weight"; ja.N = 32; ja.K = 2048;
                add_gpu_job(*st, tensors, std::move(ja), {32, 2048}, {{"data", 32ull * 2048 * 2}});
            }
            {
                GgufState::Job jb; jb.scoria_name = G + "in_proj_b.weight"; jb.enc = "bf16";
                jb.kind = GgufState::Job::GDN_B; jb.src1 = B + "ssm_beta_alpha.weight"; jb.N = 32; jb.K = 2048;
                add_gpu_job(*st, tensors, std::move(jb), {32, 2048}, {{"data", 32ull * 2048 * 2}});
            }
            add_f32_from_gguf(G + "conv1d.weight", B + "ssm_conv1d.weight", 0.f, false, false, true);
            add_f32_from_gguf(G + "A_log", B + "ssm_a", 0.f, true, true, false);
            add_f32_from_gguf(G + "dt_bias", B + "ssm_dt.bias", 0.f, false, true, false);
            add_f32_from_gguf(G + "norm.weight", B + "ssm_norm.weight", 0.f);
        } else {
            const std::string A = P + "self_attn.";
            reg_dense(A + "q_proj.weight", B + "attn_q.weight");
            reg_dense(A + "k_proj.weight", B + "attn_k.weight");
            reg_dense(A + "v_proj.weight", B + "attn_v.weight");
            reg_dense(A + "o_proj.weight", B + "attn_output.weight");
            {
                GgufState::Job jx; jx.scoria_name = A + "indexer.index_qk_proj.weight"; jx.enc = "i8g64";
                jx.kind = GgufState::Job::INDEXER_QK;
                jx.src1 = B + "indexer.q_proj.weight"; jx.src2 = B + "indexer.k_proj.weight";
                jx.N = 640; jx.K = 2048;
                add_gpu_job(*st, tensors, std::move(jx), {640, 2048},
                            {{"codes", 640ull * 2048}, {"scales", 640ull * 32 * 2}});
            }
            add_f32_from_gguf(A + "q_norm.weight", B + "attn_q_norm.weight", -1.f);
            add_f32_from_gguf(A + "k_norm.weight", B + "attn_k_norm.weight", -1.f);
            add_f32_from_gguf(A + "indexer.q_layernorm.weight", B + "indexer.q_norm.weight", -1.f);
            add_f32_from_gguf(A + "indexer.k_layernorm.weight", B + "indexer.k_norm.weight", -1.f);
        }

        // MoE + shared expert
        const std::string Mo = P + "mlp.";
        reg_bf16(Mo + "gate.weight", B + "ffn_gate_inp.weight", 256, 2048);
        reg_bf16(Mo + "shared_expert_gate.weight", B + "ffn_gate_inp_shexp.weight", 1, 2048);
        reg_dense(Mo + "shared_expert.gate_proj.weight", B + "ffn_gate_shexp.weight");
        reg_dense(Mo + "shared_expert.up_proj.weight", B + "ffn_up_shexp.weight");
        reg_dense(Mo + "shared_expert.down_proj.weight", B + "ffn_down_shexp.weight");
        reg_expert(Mo + "experts.gate_proj", B + "ffn_gate_exps.weight");
        reg_expert(Mo + "experts.up_proj", B + "ffn_up_exps.weight");
        reg_expert(Mo + "experts.down_proj", B + "ffn_down_exps.weight");

        // PLE (layer 1)
        if (st->raw.count(B + "ple_key.weight")) {
            reg_dense(P + "ple.key_proj.weight", B + "ple_key.weight");
            reg_dense(P + "ple.value_proj.weight", B + "ple_value.weight");
            add_f32_from_gguf(P + "ple.norm_key.weight", B + "ple_norm_key.weight", -1.f);
            add_f32_from_gguf(P + "ple.norm_query.weight", B + "ple_norm_query.weight", -1.f);
            add_f32_from_gguf(P + "ple.norm_conv.weight", B + "ple_norm_conv.weight", -1.f);
            add_f32_from_gguf(P + "ple.conv1d.weight", B + "ple_conv1d.weight", 0.f);
            add_i64_meta(P + "ple.ple_embedding.layer_multipliers", "qwen4exp.ple.layer_multipliers");
            add_i64_meta(P + "ple.ple_embedding.ngram_heads_offsets", "qwen4exp.ple.head_offsets");
            add_i64_meta(P + "ple.ple_embedding.ngram_heads_vocab_sizes", "qwen4exp.ple.head_vocab_sizes");
        }
    };

    for (int l = 0; l < n_layers; ++l)
        reg_block(l, "layers." + std::to_string(l) + ".", layer_types[l] == "linear_attention");

    // Final hyper-connection mixer
    reg_down_inject("hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight", 256, true);
    reg_dense("hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight");
    add_f32_from_gguf("hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", -1.f);

    // MTP layer (blk.<n_layers>)
    if (n_nextn > 0 && st->raw.count("blk." + std::to_string(n_layers) + ".attn_q.weight")) {
        const std::string B = "blk." + std::to_string(n_layers) + ".";
        reg_block(n_layers, "mtp.layers.0.", false);
        {
            GgufState::Job je; je.scoria_name = "mtp.fc_embedding.weight"; je.enc = "i8g64";
            je.kind = GgufState::Job::MTP_FC_EMB; je.src1 = B + "nextn.eh_proj.weight"; je.N = 2048; je.K = 2048;
            add_gpu_job(*st, tensors, std::move(je), {2048, 2048},
                        {{"codes", 2048ull * 2048}, {"scales", 2048ull * 32 * 2}});
        }
        {
            GgufState::Job jh; jh.scoria_name = "mtp.fc_hidden.weight"; jh.enc = "i8g64";
            jh.kind = GgufState::Job::MTP_FC_HID; jh.src1 = B + "nextn.eh_proj.weight"; jh.N = 2048; jh.K = 2048;
            add_gpu_job(*st, tensors, std::move(jh), {2048, 2048},
                        {{"codes", 2048ull * 2048}, {"scales", 2048ull * 32 * 2}});
        }
        add_f32_from_gguf("mtp.pre_fc_norm_embedding.weight", B + "nextn.enorm.weight", -1.f);
        add_f32_from_gguf("mtp.pre_fc_norm_hidden.weight", B + "nextn.hnorm.weight", -1.f);
        reg_down_inject("mtp.hyper_connection_mixer.input_mix_weight_down.weight", B + "nextn.hc_head_down.weight", 256, true);
        reg_dense("mtp.hyper_connection_mixer.input_mix_weight_up.weight", B + "nextn.hc_head_up.weight");
        add_f32_from_gguf("mtp.hyper_connection_mixer.hc_norm.weight", B + "nextn.hc_head_norm.weight", -1.f);
    }

    // lm_head (output.weight): use q6g32 for <=6-bit GGUFs (saves 106 MiB VRAM, faster GEMV), i8g64 for Q8_0/BF16/F16
    {
        const auto& rt = st->raw.at("output.weight");
        const int K = (int)rt.ne[0], N = (int)rt.ne[1];
        const bool use_q6 = (rt.type == GGML_Q6_K || rt.type == GGML_Q5_K || rt.type == GGML_Q4_K ||
                             rt.type == GGML_Q5_0 || rt.type == GGML_Q5_1 || rt.type == GGML_Q4_0 ||
                             rt.type == GGML_IQ4_NL || rt.type == GGML_IQ4_XS);
        GgufState::Job j;
        j.scoria_name = "lm_head.weight";
        j.src1 = "output.weight"; j.N = N; j.K = K;
        j.keep_host = true;   // MTP and DFlash2 build their draft head from lm_head host parts
        if (use_q6) {
            j.enc = "q6g32"; j.kind = GgufState::Job::HEAD_Q6G32;
            add_gpu_job(*st, tensors, std::move(j), {N, K},
                        {{"codes", (uint64_t)N * (K / 2)}, {"hbits", (uint64_t)N * (K / 4)},
                         {"scales", (uint64_t)N * (K / 32) * 2}});
        } else {
            j.enc = "i8g64"; j.kind = GgufState::Job::DENSE_I8G64;
            add_gpu_job(*st, tensors, std::move(j), {N, K},
                        {{"codes", (uint64_t)N * K}, {"scales", (uint64_t)N * (K / 64) * 2}});
        }
    }

    // Host-resident embed_tokens.weight -> decode once to bf16 (~970 MiB RAM)
    {
        const auto& rt = st->raw.at("token_embd.weight");
        const int K = (int)rt.ne[0], N = (int)rt.ne[1];
        const uint8_t* ptr = nullptr;
        if (rt.type == GGML_BF16) {
            ptr = rt.data;   // zero-copy directly from GGUF mmap!
        } else {
            const auto ti = ggml_type_info(rt.type);
            const size_t rb = (size_t)(K / ti.blck) * ti.bytes;
            std::vector<uint8_t> buf((size_t)N * K * 2);
            uint16_t* dst = reinterpret_cast<uint16_t*>(buf.data());
            par_for(N, [&](size_t a, size_t b) {
                std::vector<float> tmp(K);
                for (size_t r = a; r < b; ++r) {
                    dequant_row(rt.data + r * rb, rt.type, K, tmp.data());
                    uint16_t* dr = dst + r * K;
                    for (int k = 0; k < K; ++k) dr[k] = f32_to_bf16(tmp[k]);
                }
            });
            ptr = keep_buf(*st, std::move(buf));
        }
        Tensor t;
        t.name = "embed_tokens.weight"; t.enc = "bf16"; t.res = "host"; t.shape = {N, K};
        Part p; p.bytes = (uint64_t)N * K * 2; p.host = ptr;
        t.parts["data"] = p;
        tensors[t.name] = std::move(t);
    }

    // Host-resident PLE n-gram table: ZERO-COPY mmap directly from GGUF!
    if (st->raw.count("per_layer_token_embd.weight")) {
        const auto& rt = st->raw.at("per_layer_token_embd.weight");
        std::string enc;
        switch (rt.type) {
            case GGML_Q8_0:   enc = "q8_0"; break;
            case GGML_IQ4_NL: enc = "iq4_nl"; break;
            case GGML_Q5_1:   enc = "q5_1"; break;
            case GGML_F16:    enc = "f16"; break;
            case GGML_BF16:   enc = "bf16"; break;
            default: throw std::runtime_error("unsupported PLE table ggml_type: " + std::to_string(rt.type));
        }
        Tensor t;
        t.name = "layers.1.ple.ple_embedding.table";
        t.enc = enc;
        t.res = "host";
        t.shape = {(int64_t)rt.ne[1], (int64_t)rt.ne[0]};
        Part p; p.bytes = rt.nbytes; p.host = rt.data;
        t.parts["data"] = p;
        tensors[t.name] = std::move(t);
    }

    return st;
}

double gguf_upload(GgufState& st,
                   std::map<std::string, Tensor>& tensors,
                   void*& dev_base,
                   const std::function<bool(const Tensor&)>& want,
                   const std::vector<std::vector<std::string>>& fuse) {
    auto t0 = std::chrono::steady_clock::now();
    constexpr uint64_t kAlign = 256;
    uint64_t total = 0;

    // 1. Assign contiguous device offsets honoring fuse groups (exact same layout as Pack::upload)
    std::vector<Part*> ordered;
    std::set<const Part*> placed;
    for (auto& g : fuse) {
        const Tensor& tf = tensors.at(g.front());
        for (auto& [pname, _] : tf.parts) {
            for (size_t i = 0; i < g.size(); ++i) {
                Tensor& tt = tensors.at(g[i]);
                if (tt.res != "gpu" || (want && !want(tt)))
                    throw std::runtime_error("fuse group member not uploaded: " + g[i]);
                Part* p = &tt.parts.at(pname);
                if (i + 1 < g.size() && p->bytes % kAlign)
                    throw std::runtime_error("fuse: unaligned part in " + g[i]);
                ordered.push_back(p);
                placed.insert(p);
            }
        }
    }
    // Keep MTP experts contiguous (for bor_ borrowing in long prefill) and all other parts in deterministic order
    for (auto& [_, t] : tensors) {
        if (t.res != "gpu" || (want && !want(t))) continue;
        for (auto& [__, p] : t.parts) {
            total += (p.bytes + kAlign - 1) / kAlign * kAlign;
            if (!placed.count(&p)) ordered.push_back(&p);
        }
    }

    HIPCHECK(hipMalloc(&dev_base, total));
    uint64_t dst = 0;
    for (Part* p : ordered) {
        p->dev = static_cast<uint8_t*>(dev_base) + dst;
        dst += (p->bytes + kAlign - 1) / kAlign * kAlign;
    }

    // 2. Pipelined upload:
    //    - 4 x 32 MiB pinned host staging ring + 2 x 32 MiB raw GPU scratch buffers.
    //    - Stream EXPERT_KQ (Q4_K/Q5_K/Q6_K, !keep_host) raw bytes -> H2D -> GPU repack kernel.
    //    - Overlap host staging copies / CPU build_job_parts with async H2D DMA and GPU repack.
    struct UploadPipe {
        enum : size_t {
            kHostSlots = 4,
            kDevSlots = 2,
            kStage = 32ull << 20,
        };
        void* h_stage[kHostSlots]{};
        void* d_raw[kDevSlots]{};
        hipStream_t s_dma = nullptr;
        hipStream_t s_rep = nullptr;
        hipEvent_t ev_h2d[kHostSlots]{};
        hipEvent_t ev_rep[kDevSlots]{};
        bool h_busy[kHostSlots]{};
        bool d_busy[kDevSlots]{};
        int h_cur = 0;
        int d_cur = 0;

        UploadPipe() {
            for (int i = 0; i < kHostSlots; ++i) HIPCHECK(hipHostMalloc(&h_stage[i], kStage));
            for (int i = 0; i < kDevSlots; ++i) HIPCHECK(hipMalloc(&d_raw[i], kStage));
            HIPCHECK(hipStreamCreateWithFlags(&s_dma, hipStreamNonBlocking));
            HIPCHECK(hipStreamCreateWithFlags(&s_rep, hipStreamNonBlocking));
            for (int i = 0; i < kHostSlots; ++i) HIPCHECK(hipEventCreateWithFlags(&ev_h2d[i], hipEventDisableTiming));
            for (int i = 0; i < kDevSlots; ++i) HIPCHECK(hipEventCreateWithFlags(&ev_rep[i], hipEventDisableTiming));
        }

        ~UploadPipe() {
            if (s_dma) (void)hipStreamSynchronize(s_dma);
            if (s_rep) (void)hipStreamSynchronize(s_rep);
            for (int i = 0; i < kHostSlots; ++i) if (ev_h2d[i]) (void)hipEventDestroy(ev_h2d[i]);
            for (int i = 0; i < kDevSlots; ++i) if (ev_rep[i]) (void)hipEventDestroy(ev_rep[i]);
            if (s_rep) (void)hipStreamDestroy(s_rep);
            if (s_dma) (void)hipStreamDestroy(s_dma);
            for (int i = 0; i < kDevSlots; ++i) if (d_raw[i]) (void)hipFree(d_raw[i]);
            for (int i = 0; i < kHostSlots; ++i) if (h_stage[i]) (void)hipHostFree(h_stage[i]);
        }

        void dma_upload(void* dev_ptr, const uint8_t* src, uint64_t bytes) {
            for (uint64_t o = 0; o < bytes; o += kStage) {
                const size_t n = std::min<uint64_t>(kStage, bytes - o);
                if (h_busy[h_cur]) HIPCHECK(hipEventSynchronize(ev_h2d[h_cur]));
                parallel_memcpy(h_stage[h_cur], src + o, n);
                HIPCHECK(hipMemcpyAsync(static_cast<uint8_t*>(dev_ptr) + o, h_stage[h_cur], n,
                                        hipMemcpyHostToDevice, s_dma));
                HIPCHECK(hipEventRecord(ev_h2d[h_cur], s_dma));
                h_busy[h_cur] = true;
                h_cur = (h_cur + 1) & (kHostSlots - 1);
            }
        }

        void gpu_repack_upload(const GgufRawTensor& rt, int K, size_t rows, Tensor& t) {
            const size_t nb_row = (size_t)(K / 256);
            const size_t blk_bytes = (rt.type == GGML_Q4_K) ? 144u : (rt.type == GGML_Q5_K ? 176u : 210u);
            const size_t rb = nb_row * blk_bytes;
            if (rb == 0 || rb > kStage)
                throw std::runtime_error("GGUF row too large for staging buffer: " + rt.name);
            const size_t max_rows = std::max<size_t>(1, kStage / rb);

            uint8_t* d_codes = static_cast<uint8_t*>(t.parts.at("codes").dev);
            uint8_t* d_hdr   = static_cast<uint8_t*>(t.parts.at("hdr").dev);
            uint8_t* d_hbits = (rt.type == GGML_Q5_K || rt.type == GGML_Q6_K)
                                   ? static_cast<uint8_t*>(t.parts.at("hbits").dev) : nullptr;
            uint16_t* d_d    = (rt.type == GGML_Q6_K)
                                   ? static_cast<uint16_t*>(t.parts.at("d").dev) : nullptr;

            const size_t codes_rb = (size_t)(K / 2);
            const size_t hdr_rb   = nb_row * 16u;
            const size_t hbits_rb = (rt.type == GGML_Q5_K) ? (size_t)(K / 8) : (size_t)(K / 4);

            for (size_t r0 = 0; r0 < rows; r0 += max_rows) {
                const size_t nr = std::min(max_rows, rows - r0);
                const size_t nbytes = nr * rb;
                const size_t nblocks = nr * nb_row;

                if (h_busy[h_cur]) HIPCHECK(hipEventSynchronize(ev_h2d[h_cur]));
                parallel_memcpy(h_stage[h_cur], rt.data + r0 * rb, nbytes);

                if (d_busy[d_cur]) HIPCHECK(hipStreamWaitEvent(s_dma, ev_rep[d_cur], 0));
                HIPCHECK(hipMemcpyAsync(d_raw[d_cur], h_stage[h_cur], nbytes,
                                        hipMemcpyHostToDevice, s_dma));
                HIPCHECK(hipEventRecord(ev_h2d[h_cur], s_dma));
                h_busy[h_cur] = true;

                HIPCHECK(hipStreamWaitEvent(s_rep, ev_h2d[h_cur], 0));
                if (rt.type == GGML_Q4_K) {
                    kq_repack::launch_q4k(d_raw[d_cur],
                                          d_codes + r0 * codes_rb,
                                          d_hdr + r0 * hdr_rb,
                                          nblocks, s_rep);
                } else if (rt.type == GGML_Q5_K) {
                    kq_repack::launch_q5k(d_raw[d_cur],
                                          d_codes + r0 * codes_rb,
                                          d_hdr + r0 * hdr_rb,
                                          d_hbits + r0 * hbits_rb,
                                          nblocks, s_rep);
                } else {
                    kq_repack::launch_q6k(d_raw[d_cur],
                                          d_codes + r0 * codes_rb,
                                          d_hdr + r0 * hdr_rb,
                                          d_hbits + r0 * hbits_rb,
                                          d_d + r0 * nb_row,
                                          nblocks, s_rep);
                }
                HIPCHECK(hipEventRecord(ev_rep[d_cur], s_rep));
                d_busy[d_cur] = true;

                h_cur = (h_cur + 1) & (kHostSlots - 1);
                d_cur = (d_cur + 1) & (kDevSlots - 1);
            }
        }

        void sync_all() {
            HIPCHECK(hipStreamSynchronize(s_dma));
            HIPCHECK(hipStreamSynchronize(s_rep));
            HIPCHECK(hipGetLastError());
        }
    };

    UploadPipe pipe;

    uint64_t gpu_bytes = 0, cpu_bytes = 0, owned_bytes = 0;
    size_t n_gpu = 0, n_cpu = 0, n_owned = 0;
    double gpu_s = 0.0, cpu_s = 0.0, owned_s = 0.0;

    std::map<std::string, std::vector<uint8_t>> tmp_parts;
    for (auto& [name, t] : tensors) {
        if (t.res != "gpu" || (want && !want(t))) continue;
        const auto& job = st.jobs.at(name);
        if (job.kind == GgufState::Job::OWNED_HOST_COPY) {
            const auto ts = std::chrono::steady_clock::now();
            for (auto& [pn, p] : t.parts) {
                pipe.dma_upload(p.dev, p.host, p.bytes);
                owned_bytes += p.bytes;
            }
            owned_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            ++n_owned;
            continue;
        }
        if (job.kind == GgufState::Job::EXPERT_KQ && !job.keep_host && (job.K % 256 == 0)) {
            const auto& rt = st.raw.at(job.src1);
            if (rt.type == GGML_Q4_K || rt.type == GGML_Q5_K || rt.type == GGML_Q6_K) {
                const auto ts = std::chrono::steady_clock::now();
                const size_t rows = (size_t)job.E * job.N;
                uint64_t tb = 0;
                for (auto& [_, p] : t.parts) tb += p.bytes;
                pipe.gpu_repack_upload(rt, job.K, rows, t);
                gpu_bytes += tb;
                gpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                ++n_gpu;
                continue;
            }
        }
        const auto ts = std::chrono::steady_clock::now();
        build_job_parts(st, job, tmp_parts);
        for (auto& [pn, p] : t.parts) {
            auto& vec = tmp_parts.at(pn);
            if (vec.size() != p.bytes)
                throw std::runtime_error("GGUF repack size mismatch for " + name + "." + pn);
            pipe.dma_upload(p.dev, vec.data(), p.bytes);
            if (job.keep_host) p.host = keep_buf(st, std::move(vec));
            cpu_bytes += p.bytes;
        }
        cpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        ++n_cpu;
    }

    pipe.sync_all();

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "GGUF streaming repack + upload: %.2f GiB in %.2f s (%.2f GiB/s) "
            "[raw_dma+gpu_repack: %.2f GiB / %zu t / %.2f s, cpu_repack: %.2f GiB / %zu t / %.2f s, "
            "owned_dma: %.2f GiB / %zu t / %.2f s]\n",
            total / 1073741824.0, dt, (total / 1073741824.0) / std::max(dt, 1e-6),
            gpu_bytes / 1073741824.0, n_gpu, gpu_s,
            cpu_bytes / 1073741824.0, n_cpu, cpu_s,
            owned_bytes / 1073741824.0, n_owned, owned_s);
    return dt;
}

size_t gguf_pageout_non_ple(const GgufState& st, const std::map<std::string, Tensor>& tensors) {
    size_t dropped = 0;
    const uint8_t* keep_lo = nullptr;
    const uint8_t* keep_hi = nullptr;
    auto it = tensors.find("layers.1.ple.ple_embedding.table");
    if (it == tensors.end()) it = tensors.find("embed_tokens.weight");
    if (it != tensors.end() && it->second.res == "host") {
        const Part& p = it->second.part("data");
        keep_lo = p.host;
        keep_hi = p.host + p.bytes;
    }
    const long pg = sysconf(_SC_PAGESIZE);
    auto pageout_range = [&](const uint8_t* lo, const uint8_t* hi) {
        if (hi <= lo) return;
        uintptr_t a = ((uintptr_t)lo + pg - 1) & ~(uintptr_t)(pg - 1);
        uintptr_t b = (uintptr_t)hi & ~(uintptr_t)(pg - 1);
        if (b > a && madvise((void*)a, b - a, MADV_PAGEOUT) == 0) dropped += (b - a);
    };
    for (auto& sh : st.shards) {
        const uint8_t* s_lo = sh->map;
        const uint8_t* s_hi = sh->map + sh->len;
        if (keep_lo && keep_lo >= s_lo && keep_hi <= s_hi) {
            // Keep only the host-resident table (PLE or token_embd) in page cache; evict GPU-uploaded weights
            pageout_range(s_lo, keep_lo);
            pageout_range(keep_hi, s_hi);
            continue;
        }
        pageout_range(s_lo, s_hi);
    }
    return dropped;
}

std::string peek_arch(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return "qwen4exp";
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 24) { ::close(fd); return "qwen4exp"; }
    // Map only the first 64 MiB (enough for any GGUF header)
    const size_t map_len = std::min<size_t>((size_t)st.st_size, 64ull << 20);
    auto* m = static_cast<uint8_t*>(mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0));
    ::close(fd);
    if (m == MAP_FAILED) return "qwen4exp";
    std::string arch = "qwen4exp";
    if (std::memcmp(m, "GGUF", 4) == 0) {
        try {
            BufReader br{m + 4, m + map_len};
            (void)br.read<uint32_t>(); // ver
            (void)br.read<uint64_t>(); // n_tensors
            const uint64_t n_kv = br.read<uint64_t>();
            for (uint64_t i = 0; i < n_kv; ++i) {
                std::string k = br.read_str();
                uint32_t vt = br.read<uint32_t>();
                if (k == "general.architecture" && vt == GT_STRING) {
                    arch = br.read_str();
                    break;
                }
                skip_val(br, vt);
            }
        } catch (...) {}
    }
    munmap(m, map_len);
    return arch;
}

void gguf_dequant_row(const uint8_t* src, int32_t ggml_type, int K, float* dst) {
    dequant_row(src, ggml_type, K, dst);
}

size_t gguf_row_bytes(int32_t ggml_type, int K) {
    auto ti = ggml_type_info(ggml_type);
    return (size_t)(K / ti.blck) * ti.bytes;
}

}  // namespace scoria
