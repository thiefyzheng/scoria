// Host-side Arrow Lake-P AVX2 vpshufb MXFP4 MoE kernel and load-time SoA repacking for NemoChonk Nano.
#include "nano_cpu.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace scoria {
namespace {

constexpr size_t kHidden = 768;
constexpr size_t kInter = 4096;
constexpr size_t kBlockElems = 32;
constexpr size_t kBlockBytes = 17;
constexpr size_t kUpBlocksPerRow = kHidden / kBlockElems;      // 24
constexpr size_t kDownBlocksPerRow = kInter / kBlockElems;     // 128
constexpr size_t kUpBytesPerExp = kInter * kUpBlocksPerRow * kBlockBytes;     // 1,671,168
constexpr size_t kDownBytesPerExp = kHidden * kDownBlocksPerRow * kBlockBytes; // 1,671,168
constexpr size_t kExpBlocks = (kInter * kHidden) / kBlockElems; // 98,304

inline float e8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : ((uint32_t)e << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float act_sq_tanh_relu(float v) {
    if (v <= 0.f) return 0.f;
    float t = 16.f * tanhf(v * 0.0625f);
    return t * t;
}

inline __m256i mxfp4_lut_2x() {
    alignas(32) static const int8_t kLut[32] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    };
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(kLut));
}

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

inline void dot_mxfp4_2rows_avx2(const uint8_t* row0, const uint8_t* row1,
                                 int n_blocks, const float* x,
                                 float& out0, float& out1) {
    const __m256i lut = mxfp4_lut_2x();
    const __m128i mask_0f = _mm_set1_epi8(0x0f);
    __m256 acc0_a = _mm256_setzero_ps(), acc0_b = _mm256_setzero_ps();
    __m256 acc1_a = _mm256_setzero_ps(), acc1_b = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const size_t off = (size_t)b * kBlockBytes;
        const uint8_t* bp0 = row0 + off;
        const uint8_t* bp1 = row1 + off;
        if (b + 4 < n_blocks) {
            _mm_prefetch((const char*)(bp0 + 4 * kBlockBytes), _MM_HINT_T0);
            _mm_prefetch((const char*)(bp1 + 4 * kBlockBytes), _MM_HINT_T0);
        }

        const float* xp = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xp);
        const __m256 x1 = _mm256_loadu_ps(xp + 8);
        const __m256 x2 = _mm256_loadu_ps(xp + 16);
        const __m256 x3 = _mm256_loadu_ps(xp + 24);

        const __m256 vs0 = _mm256_set1_ps(0.5f * e8m0_to_f32(bp0[0]));
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 1));
        const __m256i q0 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_0f),
            _mm_and_si128(raw0, mask_0f)));
        const __m128i q0_lo = _mm256_castsi256_si128(q0);
        const __m128i q0_hi = _mm256_extracti128_si256(q0, 1);
        __m256 t0a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_lo)), x0);
        t0a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_lo, 8))), x1, t0a);
        __m256 t0b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_hi)), x2);
        t0b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_hi, 8))), x3, t0b);
        acc0_a = _mm256_fmadd_ps(t0a, vs0, acc0_a);
        acc0_b = _mm256_fmadd_ps(t0b, vs0, acc0_b);

        const __m256 vs1 = _mm256_set1_ps(0.5f * e8m0_to_f32(bp1[0]));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 1));
        const __m256i q1 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f),
            _mm_and_si128(raw1, mask_0f)));
        const __m128i q1_lo = _mm256_castsi256_si128(q1);
        const __m128i q1_hi = _mm256_extracti128_si256(q1, 1);
        __m256 t1a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_lo)), x0);
        t1a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_lo, 8))), x1, t1a);
        __m256 t1b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_hi)), x2);
        t1b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_hi, 8))), x3, t1b);
        acc1_a = _mm256_fmadd_ps(t1a, vs1, acc1_a);
        acc1_b = _mm256_fmadd_ps(t1b, vs1, acc1_b);
    }

    out0 = hsum256_ps(_mm256_add_ps(acc0_a, acc0_b));
    out1 = hsum256_ps(_mm256_add_ps(acc1_a, acc1_b));
}

// One decoded block feeds up to four prompt rows. Keep the two partial
// sums per row in the same order as dot_mxfp4_2rows_avx2.
template<int M, bool Up>
inline void group_strip(const uint8_t* matrix, const float* input, float* output,
                        const int* routes, int topk, int start) {
    constexpr int blocks = Up ? kUpBlocksPerRow : kDownBlocksPerRow;
    constexpr int height = Up ? 16 : 8;
    const auto lut = mxfp4_lut_2x();
    const auto mask = _mm_set1_epi8(15);
    const float* x[M];
    float* y[M];
    for (int j = 0; j < M; ++j) {
        x[j] = input + (Up ? routes[j]/topk*kHidden : routes[j]*kInter);
        y[j] = output + routes[j]*(Up ? kInter : kHidden);
    }
    for (int r = start; r < start+height; ++r) {
        __m256 lo[M] = {}, hi[M] = {};
        const auto* p = matrix + r*blocks*kBlockBytes;
        for (int b = 0; b < blocks; ++b, p += kBlockBytes) {
            const auto scale = _mm256_set1_ps(0.5f*e8m0_to_f32(*p));
            const auto raw = _mm_loadu_si128((const __m128i*)(p+1));
            const auto q = _mm256_shuffle_epi8(lut, _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(raw,4),mask), _mm_and_si128(raw,mask)));
            const auto a = _mm256_castsi256_si128(q);
            const auto c = _mm256_extracti128_si256(q,1);
            const auto w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
            const auto w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a,8)));
            const auto w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c));
            const auto w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c,8)));
            for (int j = 0; j < M; ++j) {
                const float* v = x[j]+32*b;
                auto l = _mm256_mul_ps(w0,_mm256_loadu_ps(v));
                auto h = _mm256_mul_ps(w2,_mm256_loadu_ps(v+16));
                l = _mm256_fmadd_ps(w1,_mm256_loadu_ps(v+8),l);
                h = _mm256_fmadd_ps(w3,_mm256_loadu_ps(v+24),h);
                lo[j] = _mm256_fmadd_ps(l,scale,lo[j]);
                hi[j] = _mm256_fmadd_ps(h,scale,hi[j]);
            }
        }
        for (int j = 0; j < M; ++j) {
            const float dot = hsum256_ps(_mm256_add_ps(lo[j],hi[j]));
            y[j][r] = Up ? act_sq_tanh_relu(dot) : dot;
        }
    }
}

template<bool Up>
inline void expert_strip(const uint8_t* matrix, const float* input, float* output,
                         const int* routes, int n, int topk, int start) {
    while (n >= 4) {
        group_strip<4,Up>(matrix,input,output,routes,topk,start);
        n -= 4;
        routes += 4;
    }
    if (n == 3) {
        group_strip<3,Up>(matrix,input,output,routes,topk,start);
        return;
    }
    if (n >= 2) {
        group_strip<2,Up>(matrix,input,output,routes,topk,start);
        n -= 2;
        routes += 2;
    }
    if (n) {
        constexpr int blocks = Up ? kUpBlocksPerRow : kDownBlocksPerRow;
        const float* x = input + (Up ? *routes/topk*kHidden : *routes*kInter);
        float* y = output + *routes*(Up ? kInter : kHidden);
        for (int r = start; r < start+(Up ? 16 : 8); r += 2) {
            const auto* a = matrix + r*blocks*kBlockBytes;
            float v0, v1;
            dot_mxfp4_2rows_avx2(a,a+blocks*kBlockBytes,blocks,x,v0,v1);
            y[r] = Up ? act_sq_tanh_relu(v0) : v0;
            y[r+1] = Up ? act_sq_tanh_relu(v1) : v1;
        }
    }
}

inline __m128i mxfp4_lut_128() {
#if defined(__F16C__)
    // Binary16 high bytes for MXFP4 values {0, +/-0.5, +/-1, +/-1.5, +/-2, +/-3, +/-4, +/-6}.
    // Exact powers of two / halves, paired directly with e8m0_to_f32(e) (no 0.5f factor).
    alignas(16) static const uint8_t kLut[16] = {
        0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46,
        0x00, 0xB8, 0xBC, 0xBE, 0xC0, 0xC2, 0xC4, 0xC6,
    };
#else
    alignas(16) static const int8_t kLut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    };
#endif
    return _mm_load_si128(reinterpret_cast<const __m128i*>(kLut));
}

// Exact bit-for-bit scale LUT: e8m0_to_f32(e) with F16C, or 0.5f * e8m0_to_f32(e) with int8 LUT.
inline const float* half_e8m0_lut() {
    struct Lut {
        alignas(64) float v[256];
        Lut() {
            for (int e = 0; e < 256; ++e) {
#if defined(__F16C__)
                v[e] = e8m0_to_f32((uint8_t)e);
#else
                v[e] = 0.5f * e8m0_to_f32((uint8_t)e);
#endif
            }
        }
    };
    static const Lut lut;
    return lut.v;
}

inline bool use_pf_fast() {
    static const bool enabled = []() { const char* v = std::getenv("SCORIA_NANO_PF_FAST"); return v && std::atoi(v) != 0; }();
    return enabled;
}

// Accuracy: full FP32 activations, E8M0 scales, and vector accumulators across all blocks (no
// approximations or extra quantization). 128-bit vpshufb drops cross-lane insert/extract uops,
// F16C decodes MXFP4 straight from binary16 high bytes (exact), and act_sq_tanh_relu runs after
// the strip loop so tanhf never spills hot regs. M=1,2 scale after each 32-elem dot (safe even
// for e8m0=253,254). M=3,4 pre-scale MXFP4 by exact power-of-two E8M0 scale (mantissa-exact for
// e<=252 incl. subnormals e=0,1; overflows only if e>=253) for direct FP32 FMAs sharing x across 2 rows.
template<int M, int R, bool Up, bool Compact=false>
inline void fast_group_strip(const uint8_t* matrix, const float* input, float* output,
                             const int* routes, int topk, int start, int compact_idx = 0) {
    constexpr int blocks = Up ? kUpBlocksPerRow : kDownBlocksPerRow;
    constexpr int height = Up ? 16 : 8;
    static_assert(height % R == 0 && ((M >= 5 && R == 1) || (M >= 3 && M <= 4 && R == 2) || (M <= 2)), "invalid strip blocking");
    const __m128i lut = mxfp4_lut_128(), mask = _mm_set1_epi8(0x0f);
    const float* e8m0 = half_e8m0_lut();
    const float* x[M];
    float* y[M];
    for (int j = 0; j < M; ++j) {
        if constexpr (Compact) {
            x[j] = input + (Up ? (size_t)(routes[j] / topk) * kHidden : (size_t)(compact_idx + j) * kInter);
            y[j] = output + (Up ? (size_t)(compact_idx + j) * kInter : (size_t)routes[j] * kHidden);
        } else {
            x[j] = input + (Up ? (size_t)(routes[j] / topk) * kHidden : (size_t)routes[j] * kInter);
            y[j] = output + (size_t)routes[j] * (Up ? kInter : kHidden);
        }
    }
    // Singleton DOWN: compact non-(+0.0f) 32-elem blocks once per strip. Bitwise OR keeps
    // -0.0f, subnormals, Inf, and NaN active, so skipping zero blocks is exact for finite weights.
    uint8_t active[blocks];
    int n_act = blocks;
    if constexpr (!Up && M == 1) {
        n_act = 0;
        for (int b = 0; b < blocks; ++b) {
            const float* v = x[0] + b * 32;
            const __m256i zi = _mm256_castps_si256(_mm256_or_ps(
                _mm256_or_ps(_mm256_loadu_ps(v), _mm256_loadu_ps(v + 8)),
                _mm256_or_ps(_mm256_loadu_ps(v + 16), _mm256_loadu_ps(v + 24))));
            if (!_mm256_testz_si256(zi, zi)) active[n_act++] = (uint8_t)b;
        }
        if (!n_act) { std::fill_n(y[0] + start, height, 0.f); return; }
    }
    float up_vals[Up ? height : 1][M];
#if defined(__F16C__)
    const __m128i zero = _mm_setzero_si128();
    auto decode_pair = [&](__m128i hi_bytes, __m256& w0, __m256& w1) {
        w0 = _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, hi_bytes));
        w1 = _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, hi_bytes));
    };
#else
    auto cvt8 = [](__m128i q) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)); };
#endif
    for (int r = start; r < start + height; r += R) {
        const uint8_t* p[R];
        __m256 acc[R][M];
        for (int rr = 0; rr < R; ++rr) {
            p[rr] = matrix + (size_t)(r + rr) * blocks * kBlockBytes;
            for (int j = 0; j < M; ++j) acc[rr][j] = _mm256_setzero_ps();
        }
        auto step = [&](int b, bool pf) {
            const int off = b * 32;
            const size_t boff = (size_t)b * kBlockBytes;
            if (pf && (b & 3) == 0 && b + 8 < blocks)
                for (int rr = 0; rr < R; ++rr) _mm_prefetch((const char*)(p[rr] + boff + 8 * kBlockBytes), _MM_HINT_T0);
            if constexpr (M >= 5) {
                const uint8_t* bp = p[0] + boff;
                const __m256 s = _mm256_broadcast_ss(e8m0 + *bp);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
                auto fma_r1 = [&](__m128i q_bytes, int xoff) {
                    __m256 w0, w1;
#if defined(__F16C__)
                    decode_pair(q_bytes, w0, w1);
#else
                    w0 = cvt8(q_bytes);
                    w1 = cvt8(_mm_srli_si128(q_bytes, 8));
#endif
                    w0 = _mm256_mul_ps(w0, s);
                    w1 = _mm256_mul_ps(w1, s);
                    for (int j = 0; j < M; ++j) {
                        acc[0][j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[j] + xoff), acc[0][j]);
                        acc[0][j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[j] + xoff + 8), acc[0][j]);
                    }
                };
                fma_r1(_mm_shuffle_epi8(lut, _mm_and_si128(raw, mask)), off);
                fma_r1(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask)), off + 16);
            } else if constexpr (M >= 3) {
                const uint8_t *bp0 = p[0] + boff, *bp1 = p[1] + boff;
                const __m256 s0 = _mm256_broadcast_ss(e8m0 + *bp0), s1 = _mm256_broadcast_ss(e8m0 + *bp1);
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp0 + 1));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp1 + 1));
                auto fma_w = [&](__m256 w0, __m256 w1, int xoff) {
                    w0 = _mm256_mul_ps(w0, s0);
                    w1 = _mm256_mul_ps(w1, s1);
                    for (int j = 0; j < M; ++j) {
                        const __m256 xv = _mm256_loadu_ps(x[j] + xoff);
                        acc[0][j] = _mm256_fmadd_ps(w0, xv, acc[0][j]);
                        acc[1][j] = _mm256_fmadd_ps(w1, xv, acc[1][j]);
                    }
                };
                const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(r0, mask));
                const __m128i lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(r1, mask));
#if defined(__F16C__)
                __m256 a0, a1, b0, b1;
                decode_pair(lo0, a0, a1); decode_pair(lo1, b0, b1);
                fma_w(a0, b0, off); fma_w(a1, b1, off + 8);
                const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r0, 4), mask));
                const __m128i hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r1, 4), mask));
                decode_pair(hi0, a0, a1); decode_pair(hi1, b0, b1);
                fma_w(a0, b0, off + 16); fma_w(a1, b1, off + 24);
#else
                fma_w(cvt8(lo0), cvt8(lo1), off);
                fma_w(cvt8(_mm_srli_si128(lo0, 8)), cvt8(_mm_srli_si128(lo1, 8)), off + 8);
                const __m128i hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r0, 4), mask));
                const __m128i hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(r1, 4), mask));
                fma_w(cvt8(hi0), cvt8(hi1), off + 16);
                fma_w(cvt8(_mm_srli_si128(hi0, 8)), cvt8(_mm_srli_si128(hi1, 8)), off + 24);
#endif
            } else {
                for (int rr = 0; rr < R; ++rr) {
                    const uint8_t* bp = p[rr] + boff;
                    const __m256 s = _mm256_broadcast_ss(e8m0 + *bp);
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
                    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
                    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
                    __m256 w0, w1, w2, w3;
#if defined(__F16C__)
                    decode_pair(lo, w0, w1);
                    decode_pair(hi, w2, w3);
#else
                    w0 = cvt8(lo); w1 = cvt8(_mm_srli_si128(lo, 8));
                    w2 = cvt8(hi); w3 = cvt8(_mm_srli_si128(hi, 8));
#endif
                    for (int j = 0; j < M; ++j) {
                        const float* v = x[j] + off;
                        __m256 t = _mm256_mul_ps(w0, _mm256_loadu_ps(v));
                        t = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v + 8), t);
                        t = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v + 16), t);
                        t = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v + 24), t);
                        acc[rr][j] = _mm256_fmadd_ps(t, s, acc[rr][j]);
                    }
                }
            }
        };
        if (n_act == blocks) for (int b = 0; b < blocks; ++b) step(b, true);
        else for (int i = 0; i < n_act; ++i) step(active[i], false);
        for (int rr = 0; rr < R; ++rr)
            for (int j = 0; j < M; ++j)
                if constexpr (Up) up_vals[r - start + rr][j] = hsum256_ps(acc[rr][j]);
                else y[j][r + rr] = hsum256_ps(acc[rr][j]);
    }
    if constexpr (Up)
        for (int j = 0; j < M; ++j)
            for (int rr = 0; rr < height; ++rr)
                y[j][start + rr] = act_sq_tanh_relu(up_vals[rr][j]);
}

template<bool Up, bool Compact=false>
inline void fast_expert_strip(const uint8_t* matrix, const float* input, float* output,
                              const int* routes, int n, int topk, int start, int compact_idx = 0) {
    while (n >= 8) { fast_group_strip<8, 1, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); n -= 8; routes += 8; compact_idx += 8; }
    if (n == 7) { fast_group_strip<7, 1, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); return; }
    if (n == 6) { fast_group_strip<6, 1, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); return; }
    if (n == 5) { fast_group_strip<5, 1, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); return; }
    if (n == 4) { fast_group_strip<4, 2, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); return; }
    if (n == 3) { fast_group_strip<3, 2, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); return; }
    if (n == 2) { fast_group_strip<2, 2, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx); return; }
    if (n == 1) fast_group_strip<1, 4, Up, Compact>(matrix, input, output, routes, topk, start, compact_idx);
}

}  // namespace

int nano_cpu_default_threads() {
    if (const char* env = std::getenv("SCORIA_NANO_THREADS")) {
        int v = std::atoi(env);
        if (v > 0) return v;
    }
    int mx = omp_get_max_threads();
    // Skip Arrow Lake-P's 2 slow LP-E cores when running on Core Ultra 7 255H (6P + 8E + 2LP-E = 16).
    return (mx == 16) ? 14 : mx;
}

void nano_repack_mxfp4_soa_expert(const uint8_t* src, uint8_t* dst_codes, uint8_t* dst_scales) {
    for (size_t b = 0; b < kExpBlocks; ++b) {
        const uint8_t* s = src + b * 17;
        dst_scales[b] = s[0];
        std::memcpy(dst_codes + b * 16, s + 1, 16);
    }
}

void nano_repack_q8_0_soa(const uint8_t* src, size_t n_rows, size_t width,
                          int8_t* dst_codes, uint16_t* dst_scales_f16) {
    const size_t n_blk = width / 32;
    #pragma omp parallel for schedule(static) if (n_rows >= 256)
    for (size_t r = 0; r < n_rows; ++r) {
        const uint8_t* sr = src + r * n_blk * 34;
        int8_t* dc = dst_codes + r * width;
        uint16_t* ds = dst_scales_f16 + r * n_blk;
        for (size_t b = 0; b < n_blk; ++b) {
            const uint8_t* bp = sr + b * 34;
            std::memcpy(&ds[b], bp, 2);
            std::memcpy(dc + b * 32, bp + 2, 32);
        }
    }
}

namespace {

struct MoEJob {
    const uint8_t* up_bank = nullptr;
    const uint8_t* down_bank = nullptr;
    const float* latent = nullptr;
    const int* expert_ids = nullptr;
    const float* expert_wts = nullptr;
    int k_exp = 0;
    int up_tasks = 0;
    int dn_tasks = 0;
    float* scratch_h = nullptr;
    float* out = nullptr;
};

constexpr int kUpRowBytes = (int)(kUpBlocksPerRow * kBlockBytes);     // 408
constexpr int kDownRowBytes = (int)(kDownBlocksPerRow * kBlockBytes); // 2176
constexpr int kUpChunksPerSlot = 64;   // 64 rows/chunk (32 pairs)
constexpr int kDownRowPairs = (int)(kHidden / 2); // 384 pairs

inline void run_up_task(int task, const MoEJob& job) {
    int s = task / kUpChunksPerSlot;
    int c = task % kUpChunksPerSlot;
    int e = job.expert_ids[s];
    const uint8_t* up = job.up_bank + (size_t)e * kUpBytesPerExp;
    float* h = job.scratch_h + (size_t)s * kInter;
    int r0 = c * 64;
    for (int r = r0; r < r0 + 64; r += 2) {
        const uint8_t* rp0 = up + (size_t)r * kUpRowBytes;
        const uint8_t* rp1 = rp0 + kUpRowBytes;
        if (r + 2 < r0 + 64) {
            _mm_prefetch((const char*)(rp0 + 2 * kUpRowBytes), _MM_HINT_T0);
            _mm_prefetch((const char*)(rp1 + 2 * kUpRowBytes), _MM_HINT_T0);
        }
        float v0, v1;
        dot_mxfp4_2rows_avx2(rp0, rp1, (int)kUpBlocksPerRow, job.latent, v0, v1);
        h[r] = act_sq_tanh_relu(v0);
        h[r + 1] = act_sq_tanh_relu(v1);
    }
}

inline void run_down_pair(int pair, const MoEJob& job) {
    int r = pair * 2;
    float acc0 = 0.f, acc1 = 0.f;
    for (int j = 0; j < job.k_exp; ++j) {
        int e = job.expert_ids[j];
        const uint8_t* down = job.down_bank + (size_t)e * kDownBytesPerExp;
        const uint8_t* rp0 = down + (size_t)r * kDownRowBytes;
        const uint8_t* rp1 = rp0 + kDownRowBytes;
        const float* h = job.scratch_h + (size_t)j * kInter;
        float v0, v1;
        dot_mxfp4_2rows_avx2(rp0, rp1, (int)kDownBlocksPerRow, h, v0, v1);
        float w = job.expert_wts[j];
        acc0 += w * v0;
        acc1 += w * v1;
    }
    job.out[r] = acc0;
    job.out[r + 1] = acc1;
}

inline bool use_cpu_pool() {
    static const bool enabled = []() {
        const char* v = std::getenv("SCORIA_NANO_CPU_POOL");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

inline int cpu_spin_us() {
    static const int spin = []() {
        const char* v = std::getenv("SCORIA_NANO_CPU_SPIN_US");
        if (!v) return 0;
        int us = std::atoi(v);
        if (us < 0) us = 0;
        if (us > 5000) us = 5000;
        return us;
    }();
    return spin;
}

class NanoCpuPool {
public:
    NanoCpuPool(int n_threads, int spin_us)
        : n_threads_(n_threads), spin_us_(spin_us) {
        if (n_threads_ > 1) {
            workers_.reserve((size_t)(n_threads_ - 1));
            try {
                for (int i = 1; i < n_threads_; ++i)
                    workers_.emplace_back([this]() { worker_loop(); });
            } catch (...) {
                // A partially constructed pool still owns joinable threads.
                shutdown();
                throw;
            }
        }
    }

    ~NanoCpuPool() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            if (sleeping_ > 0) cv_.notify_all();
        }
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int n_threads() const { return n_threads_; }

    void dispatch(const MoEJob& job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = job;
            next_up_.store(0, std::memory_order_relaxed);
            next_dn_.store(0, std::memory_order_relaxed);
            up_done_.store(0, std::memory_order_relaxed);
            done_.store(0, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
            if (sleeping_ > 0) cv_.notify_all();
        }
        execute_phases();
        while (done_.load(std::memory_order_acquire) != n_threads_) {
            _mm_pause();
        }
    }

private:
    void execute_phases() {
        const MoEJob job = job_;
        for (;;) {
            int start = next_up_.fetch_add(2, std::memory_order_relaxed);
            if (start >= job.up_tasks) break;
            int end = std::min(start + 2, job.up_tasks);
            for (int task = start; task < end; ++task) run_up_task(task, job);
        }
        up_done_.fetch_add(1, std::memory_order_acq_rel);
        while (up_done_.load(std::memory_order_acquire) != n_threads_) {
            _mm_pause();
        }
        for (;;) {
            int start = next_dn_.fetch_add(2, std::memory_order_relaxed);
            if (start >= job.dn_tasks) break;
            int end = std::min(start + 2, job.dn_tasks);
            for (int pair = start; pair < end; ++pair) run_down_pair(pair, job);
        }
        done_.fetch_add(1, std::memory_order_acq_rel);
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            if (spin_us_ > 0 && seen > 0) {
                auto deadline = std::chrono::steady_clock::now() +
                                std::chrono::microseconds(spin_us_);
                int iter = 0;
                while (epoch_.load(std::memory_order_acquire) == seen &&
                       !stop_.load(std::memory_order_acquire)) {
                    _mm_pause();
                    if ((++iter & 63) == 0 &&
                        std::chrono::steady_clock::now() >= deadline) {
                        break;
                    }
                }
            }
            if (epoch_.load(std::memory_order_acquire) == seen &&
                !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                ++sleeping_;
                cv_.wait(lk, [this, seen]() {
                    return epoch_.load(std::memory_order_acquire) != seen ||
                           stop_.load(std::memory_order_acquire);
                });
                --sleeping_;
            }
            if (stop_.load(std::memory_order_acquire)) return;
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) continue;
            seen = cur;
            execute_phases();
        }
    }

    int n_threads_ = 1;
    int spin_us_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    int sleeping_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    // Avoid invalidating the barrier cache lines on every chunk claim.
    alignas(64) std::atomic<int> next_up_{0};
    std::atomic<int> next_dn_{0};
    alignas(64) std::atomic<int> up_done_{0};
    std::atomic<int> done_{0};
    MoEJob job_{};
    std::vector<std::thread> workers_;
};

void dispatch_pool(const MoEJob& job, int n_threads) {
    static std::mutex pool_mu;
    static std::unique_ptr<NanoCpuPool> pool;
    std::lock_guard<std::mutex> lk(pool_mu);
    if (!pool || pool->n_threads() != n_threads) {
        pool.reset();
        pool = std::make_unique<NanoCpuPool>(n_threads, cpu_spin_us());
    }
    pool->dispatch(job);
}

}  // namespace

void nano_cpu_prefetch_experts(const uint8_t* up_bank,
                               const int* expert_ids,
                               int k_exp) {
    if (k_exp <= 0 || !up_bank || !expert_ids) return;
    constexpr size_t kPrefetchBytes = 4096;
    for (int j = 0; j < k_exp; ++j) {
        const uint8_t* base = up_bank + (size_t)expert_ids[j] * kUpBytesPerExp;
        for (size_t off = 0; off < kPrefetchBytes; off += 64) {
            _mm_prefetch((const char*)(base + off), _MM_HINT_T2);
        }
    }
}

void nano_cpu_moe_avx2(const uint8_t* up_bank,
                       const uint8_t* down_bank,
                       const float* latent,
                       const int* expert_ids,
                       const float* expert_wts,
                       int k_exp,
                       int n_threads,
                       float* scratch_h,
                       float* out) {
    if (k_exp <= 0) return;
    const MoEJob job{up_bank, down_bank, latent, expert_ids, expert_wts,
                     k_exp, k_exp * kUpChunksPerSlot, kDownRowPairs, scratch_h, out};

    if (use_cpu_pool()) {
        int threads = (n_threads > 0) ? n_threads : nano_cpu_default_threads();
        if (threads <= 1) {
            for (int task = 0; task < job.up_tasks; ++task) run_up_task(task, job);
            for (int pair = 0; pair < job.dn_tasks; ++pair) run_down_pair(pair, job);
        } else {
            dispatch_pool(job, threads);
        }
        return;
    }

    if (n_threads > 0) omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic, 2) nowait
        for (int task = 0; task < job.up_tasks; ++task) {
            run_up_task(task, job);
        }

        #pragma omp barrier

        #pragma omp for schedule(dynamic, 2)
        for (int pair = 0; pair < job.dn_tasks; ++pair) {
            run_down_pair(pair, job);
        }
    }
}

// Routes use token-major indices. The caller sorts only the work list,
// preserving the router's accumulation order for each token.
void nano_cpu_prefill(const uint8_t* up_bank, const uint8_t* down_bank,
                      const float* latent, const int* ids, const float* weights,
                      const int* routes, int count, int rows, int topk, int threads,
                      float* scratch, float* out) {
    const int width = rows * topk;
    float* parts = scratch + (size_t)width*kInter;
    int groups[513];
    int n = 0;
    thread_local std::vector<uint8_t> missed;
    if ((int)missed.size() < width) missed.resize(width);
    uint8_t* missed_ptr = missed.data();
    std::memset(missed_ptr, 0, (size_t)width);
    for (int j = 0; j < count; ++j) {
        if (!j || ids[routes[j]] != ids[routes[j-1]]) groups[n++] = j;
        missed_ptr[routes[j]] = 1;
    }
    groups[n] = count;
    const bool fast = use_pf_fast();
    static const bool profile = [] {
        const char* value = std::getenv("SCORIA_NANO_PF_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    double start_time = profile ? omp_get_wtime() : 0, up_end = 0, down_end = 0;
    if (fast && !profile) {
        static const int wave_cap = [] {
            const char* v = std::getenv("SCORIA_NANO_PF_WAVE");
            if (!v || !*v) return 0;
            return std::max(0, std::atoi(v));
        }();
        // Wave-tile UP+DOWN using compact L3-resident scratch (<=wave_cap routes; 0 = flat).
        int wave_start[513];
        int n_waves = 0;
        if (wave_cap <= 0) {
            wave_start[0] = 0;
            wave_start[1] = n;
            n_waves = n > 0 ? 1 : 0;
        } else {
            for (int g = 0; g < n; ) {
                int g0 = g;
                int base_r = groups[g0];
                ++g;
                while (g < n && groups[g + 1] - base_r <= wave_cap) ++g;
                wave_start[n_waves++] = g0;
            }
            wave_start[n_waves] = n;
        }
        #pragma omp parallel num_threads(threads)
        {
            for (int w = 0; w < n_waves; ++w) {
                const int g0 = wave_start[w];
                const int ng = wave_start[w + 1] - g0;
                const int r_base = groups[g0];
                #pragma omp for schedule(dynamic, 16)
                for (int task = 0; task < ng * 256; ++task) {
                    const int g = g0 + task / 256, start = (task % 256) * 16;
                    const auto* up = up_bank + (size_t)ids[routes[groups[g]]] * kUpBytesPerExp;
                    fast_expert_strip<true, true>(up, latent, scratch, routes + groups[g],
                                                  groups[g + 1] - groups[g], topk, start,
                                                  groups[g] - r_base);
                }
                #pragma omp for schedule(dynamic, 8)
                for (int task = 0; task < ng * 96; ++task) {
                    const int g = g0 + task / 96, start = (task % 96) * 8;
                    const auto* down = down_bank + (size_t)ids[routes[groups[g]]] * kDownBytesPerExp;
                    fast_expert_strip<false, true>(down, scratch, parts, routes + groups[g],
                                                   groups[g + 1] - groups[g], topk, start,
                                                   groups[g] - r_base);
                }
            }
            #pragma omp for schedule(static)
            for (int i = 0; i < rows; ++i) {
                alignas(32) float acc[kHidden] = {};
                const int j0 = i * topk, j1 = j0 + topk;
                for (int j = j0; j < j1; ++j) {
                    if (!missed_ptr[j]) continue;
                    const float wj = weights[j];
                    const float* pj = parts + (size_t)j * kHidden;
                    for (size_t r = 0; r < kHidden; ++r)
                        acc[r] += wj * pj[r];
                }
                std::memcpy(out + (size_t)i * kHidden, acc, sizeof(acc));
            }
        }
        return;
    }
    #pragma omp parallel num_threads(threads)
    {
        // Reuse the same 16-row strip of an expert for all of its tokens.
        #pragma omp for schedule(dynamic, 8)
        for (int task = 0; task < n*256; ++task) {
            const int g = task/256, start = (task%256)*16;
            const auto* up = up_bank + (size_t)ids[routes[groups[g]]]*kUpBytesPerExp;
            if (fast) fast_expert_strip<true>(up,latent,scratch,routes+groups[g],groups[g+1]-groups[g],topk,start);
            else expert_strip<true>(up,latent,scratch,routes+groups[g],groups[g+1]-groups[g],topk,start);
        }
        if (profile && omp_get_thread_num() == 0) up_end = omp_get_wtime();
        #pragma omp for schedule(dynamic, 8)
        for (int task = 0; task < n*96; ++task) {
            const int g = task/96, start = (task%96)*8;
            const auto* down = down_bank + (size_t)ids[routes[groups[g]]]*kDownBytesPerExp;
            if (fast) fast_expert_strip<false>(down,scratch,parts,routes+groups[g],groups[g+1]-groups[g],topk,start);
            else expert_strip<false>(down,scratch,parts,routes+groups[g],groups[g+1]-groups[g],topk,start);
        }
        if (profile && omp_get_thread_num() == 0) down_end = omp_get_wtime();
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; ++i) {
            alignas(32) float acc[kHidden] = {};
            const int j0 = i * topk, j1 = j0 + topk;
            for (int j = j0; j < j1; ++j) {
                if (!missed_ptr[j]) continue;
                const float wj = weights[j];
                const float* pj = parts + (size_t)j * kHidden;
                for (size_t r = 0; r < kHidden; ++r)
                    acc[r] += wj * pj[r];
            }
            std::memcpy(out + (size_t)i * kHidden, acc, sizeof(acc));
        }
    }
    if (profile) {
        int zeros = 0, singles = 0, high = 0;
        for (int g = 0; g < n; ++g) {
            int reuse = groups[g+1] - groups[g];
            singles += reuse == 1;
            if (reuse >= 8) high += reuse;
        }
        for (int j = 0; j < count; ++j) {
            auto* p = scratch + (size_t)routes[j]*kInter;
            zeros += std::count(p,p+kInter,0.f);
        }
        fprintf(stderr,"Nano PF CPU: routes=%d groups=%d singles=%d reuse8plus_routes=%d zeros=%d up_us=%.1f down_us=%.1f\n",
                count,n,singles,high,zeros,1e6*(up_end-start_time),1e6*(down_end-up_end));
    }
}

}  // namespace scoria
