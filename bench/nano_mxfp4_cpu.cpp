// Host-side MXFP4 MoE kernels v2: exact scalar FP32 reference + tuned Arrow Lake-P AVX2 vpshufb.
// Compiled separately with g++ -O3 -march=native -fopenmp so <immintrin.h> never meets clang HIP.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr size_t kHidden = 768;
constexpr size_t kInter = 4096;
constexpr size_t kBlockElems = 32;
constexpr size_t kBlockBytes = 17;
constexpr size_t kUpBlocksPerRow = kHidden / kBlockElems;    // 24
constexpr size_t kDownBlocksPerRow = kInter / kBlockElems;   // 128
constexpr size_t kUpBytesPerExp = kInter * kUpBlocksPerRow * kBlockBytes;     // 1,671,168
constexpr size_t kDownBytesPerExp = kHidden * kDownBlocksPerRow * kBlockBytes; // 1,671,168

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

inline float dot_mxfp4_row_scalar(const uint8_t* row_ptr, int n_blocks, const float* x) {
    static constexpr float kLevels[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float sum = 0.f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * kBlockBytes;
        const float sc = e8m0_to_f32(bp[0]);
        const float* xp = x + b * 32;
        float bsum = 0.f;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = bp[1 + j];
            int lo = byte & 15;
            int hi = byte >> 4;
            float vlo = (lo & 8) ? -kLevels[lo & 7] : kLevels[lo & 7];
            float vhi = (hi & 8) ? -kLevels[hi & 7] : kLevels[hi & 7];
            bsum += vlo * xp[j] + vhi * xp[j + 16];
        }
        sum += bsum * sc;
    }
    return sum;
}

// 2 * E2M1 codebook as signed int8 (multiply by 0.5f * scale in float).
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

inline float dot_mxfp4_row_avx2(const uint8_t* row_ptr, int n_blocks, const float* x) {
    const __m256i lut = mxfp4_lut_2x();
    const __m128i mask_0f = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * kBlockBytes;
        const float half_scale = 0.5f * e8m0_to_f32(bp[0]);
        const __m256 vs = _mm256_set1_ps(half_scale);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 1));
        const __m128i lo_nib = _mm_and_si128(raw, mask_0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        const __m256i q8 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi_nib, lo_nib));

        const __m128i q8_lo = _mm256_castsi256_si128(q8);
        const __m128i q8_hi = _mm256_extracti128_si256(q8, 1);

        const float* xp = x + b * 32;
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_lo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8_lo, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_hi));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8_hi, 8)));

        __m256 t0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xp));
        t0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp + 8), t0);
        __m256 t1 = _mm256_mul_ps(f2, _mm256_loadu_ps(xp + 16));
        t1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 24), t1);

        acc0 = _mm256_fmadd_ps(t0, vs, acc0);
        acc1 = _mm256_fmadd_ps(t1, vs, acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}

// 2-row unrolled AVX2 MXFP4 dot product: loads each x vector once and reuses across 2 rows.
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

}  // namespace

extern "C" {

void nano_ref_moe_fp32(const uint8_t* up_bank,
                       const uint8_t* down_bank,
                       const float* latent,
                       const int* expert_ids,
                       const float* expert_weights,
                       int k_exp,
                       float* out) {
    std::fill(out, out + kHidden, 0.f);
    std::vector<float> h(kInter);
    for (int s = 0; s < k_exp; ++s) {
        int e = expert_ids[s];
        float w = expert_weights[s];
        const uint8_t* up = up_bank + (size_t)e * kUpBytesPerExp;
        const uint8_t* down = down_bank + (size_t)e * kDownBytesPerExp;
        for (size_t r = 0; r < kInter; ++r) {
            float v = dot_mxfp4_row_scalar(up + r * kUpBlocksPerRow * kBlockBytes,
                                           (int)kUpBlocksPerRow, latent);
            h[r] = act_sq_tanh_relu(v);
        }
        for (size_t r = 0; r < kHidden; ++r) {
            float v = dot_mxfp4_row_scalar(down + r * kDownBlocksPerRow * kBlockBytes,
                                           (int)kDownBlocksPerRow, h.data());
            out[r] += w * v;
        }
    }
}

void nano_cpu_moe_avx2(const uint8_t* up_bank,
                       const uint8_t* down_bank,
                       const float* latent,      // [M * 768]
                       const int* expert_ids,    // [M * k_exp]
                       const float* expert_wts,  // [M * k_exp]
                       int M,
                       int k_exp,
                       int n_threads,
                       float* scratch_h,         // [M * k_exp * 4096]
                       float* out) {             // [M * 768]
    const int slots = M * k_exp;
    constexpr int kUpRowBytes = (int)(kUpBlocksPerRow * kBlockBytes);     // 408
    constexpr int kDownRowBytes = (int)(kDownBlocksPerRow * kBlockBytes); // 2176
    constexpr int kUpChunksPerSlot = 64;   // 64 rows/chunk (32 pairs)
    constexpr int kDownRowPairs = (int)(kHidden / 2); // 384 row pairs/token

    if (n_threads > 0) omp_set_num_threads(n_threads);

    // Single parallel region across both up and down cuts OpenMP fork/join overhead in half;
    // guided scheduling prevents Arrow Lake-P faster P-cores from waiting on E / LP-E cores.
    #pragma omp parallel
    {
        #pragma omp for schedule(guided, 4) nowait
        for (int task = 0; task < slots * kUpChunksPerSlot; ++task) {
            int s = task / kUpChunksPerSlot;
            int c = task % kUpChunksPerSlot;
            int tok = s / k_exp;
            int e = expert_ids[s];
            const float* x = latent + (size_t)tok * kHidden;
            const uint8_t* up = up_bank + (size_t)e * kUpBytesPerExp;
            float* h = scratch_h + (size_t)s * kInter;
            int r0 = c * 64;
            for (int r = r0; r < r0 + 64; r += 2) {
                const uint8_t* rp0 = up + (size_t)r * kUpRowBytes;
                const uint8_t* rp1 = rp0 + kUpRowBytes;
                if (r + 2 < r0 + 64) {
                    _mm_prefetch((const char*)(rp0 + 2 * kUpRowBytes), _MM_HINT_T0);
                    _mm_prefetch((const char*)(rp1 + 2 * kUpRowBytes), _MM_HINT_T0);
                }
                float v0, v1;
                dot_mxfp4_2rows_avx2(rp0, rp1, (int)kUpBlocksPerRow, x, v0, v1);
                h[r] = act_sq_tanh_relu(v0);
                h[r + 1] = act_sq_tanh_relu(v1);
            }
        }

        #pragma omp barrier

        #pragma omp for schedule(guided, 4)
        for (int task = 0; task < M * kDownRowPairs; ++task) {
            int tok = task / kDownRowPairs;
            int r = (task % kDownRowPairs) * 2;
            float acc0 = 0.f, acc1 = 0.f;
            for (int j = 0; j < k_exp; ++j) {
                int s = tok * k_exp + j;
                int e = expert_ids[s];
                const uint8_t* down = down_bank + (size_t)e * kDownBytesPerExp;
                const uint8_t* rp0 = down + (size_t)r * kDownRowBytes;
                const uint8_t* rp1 = rp0 + kDownRowBytes;
                const float* h = scratch_h + (size_t)s * kInter;
                float v0, v1;
                dot_mxfp4_2rows_avx2(rp0, rp1, (int)kDownBlocksPerRow, h, v0, v1);
                float w = expert_wts[s];
                acc0 += w * v0;
                acc1 += w * v1;
            }
            out[(size_t)tok * kHidden + r] = acc0;
            out[(size_t)tok * kHidden + r + 1] = acc1;
        }
    }
}

void nano_cpu_set_threads(int n_threads) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
}

int nano_cpu_max_threads() {
    return omp_get_max_threads();
}

}  // extern "C"
