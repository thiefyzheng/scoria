// Standalone CPU Vision Encoder for NemoChonk Nano (Mistral 5 Nano) Pixtral tower.
// Zero CUDA / HIP / llama.cpp dependencies. Uses zero-copy mmap for BF16 GGUF weights,
// AVX2+FMA 3x4 register-blocked BF16 GEMM, online-softmax attention, and OpenMP.
#include "nano_vision_preproc.h"
#ifdef SCORIA_VULKAN_VISION
#include "vision/vulkan.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SCORIA_NANO_VIS_AVX2 1
#endif

namespace {

using namespace scoria::nano_vis;

thread_local std::string g_error;

struct WeightMatrix {
    const uint16_t* bf16 = nullptr;
    const float* f32 = nullptr;
    std::vector<uint16_t> owned_bf16;
    int N = 0;
    int K = 0;
};

struct BlockWeights {
    std::vector<float> ln1_w;
    std::vector<float> ln2_w;
    WeightMatrix q, k, v, o;
    std::vector<float> qb, kb, vb, ob;
    WeightMatrix gate, up, down;
    std::vector<float> gate_b, up_b, down_b;
};

inline int get_num_threads() {
    if (const char* env = std::getenv("SCORIA_NANO_VISION_THREADS")) {
        int t = std::atoi(env);
        if (t > 0) return t;
    }
#ifdef _OPENMP
    return std::max(1, std::min(omp_get_max_threads(), 14));
#else
    return 1;
#endif
}

#ifdef SCORIA_NANO_VIS_AVX2
inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s2);
    s2 = _mm_add_ss(s2, sh);
    return _mm_cvtss_f32(s2);
}

inline __m256 load_bf16_8(const uint16_t* p) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i i = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
    return _mm256_castsi256_ps(i);
}

inline float dot_f32_bf16_avx2(const float* a, const uint16_t* w, int K) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 15 < K; k += 16) {
        __m256 a0 = _mm256_loadu_ps(a + k);
        __m256 w0 = load_bf16_8(w + k);
        acc0 = _mm256_fmadd_ps(a0, w0, acc0);
        __m256 a1 = _mm256_loadu_ps(a + k + 8);
        __m256 w1 = load_bf16_8(w + k + 8);
        acc1 = _mm256_fmadd_ps(a1, w1, acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; k + 7 < K; k += 8) {
        __m256 a0 = _mm256_loadu_ps(a + k);
        __m256 w0 = load_bf16_8(w + k);
        acc = _mm256_fmadd_ps(a0, w0, acc);
    }
    float s = hsum256_ps(acc);
    for (; k < K; ++k) s += a[k] * bf16_to_f32(w[k]);
    return s;
}

inline float dot_f32_f32_avx2(const float* a, const float* b, int K) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 15 < K; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; k + 7 < K; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc);
    }
    float s = hsum256_ps(acc);
    for (; k < K; ++k) s += a[k] * b[k];
    return s;
}
#endif

// Y[m, n] = sum_k A[m, k] * bf16(W[n, k]) + (bias ? bias[n] : 0) + (res ? res[m, n] : 0)
void gemm_f32_bf16(const float* A, const uint16_t* W, const float* bias, const float* res,
                   float* Y, int M, int N, int K, int n_threads) {
    constexpr int BM = 24;
    constexpr int BN = 64;
    const int mt_cnt = (M + BM - 1) / BM;
    const int nt_cnt = (N + BN - 1) / BN;

#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (int mt = 0; mt < mt_cnt; ++mt) {
        for (int nt = 0; nt < nt_cnt; ++nt) {
            const int m0 = mt * BM;
            const int m1 = std::min(m0 + BM, M);
            const int n0 = nt * BN;
            const int n1 = std::min(n0 + BN, N);

#ifdef SCORIA_NANO_VIS_AVX2
            int m = m0;
            for (; m + 2 < m1; m += 3) {
                const float* a0 = A + static_cast<size_t>(m + 0) * K;
                const float* a1 = A + static_cast<size_t>(m + 1) * K;
                const float* a2 = A + static_cast<size_t>(m + 2) * K;
                float* y0 = Y + static_cast<size_t>(m + 0) * N;
                float* y1 = Y + static_cast<size_t>(m + 1) * N;
                float* y2 = Y + static_cast<size_t>(m + 2) * N;
                const float* r0 = res ? res + static_cast<size_t>(m + 0) * N : nullptr;
                const float* r1 = res ? res + static_cast<size_t>(m + 1) * N : nullptr;
                const float* r2 = res ? res + static_cast<size_t>(m + 2) * N : nullptr;

                int n = n0;
                for (; n + 3 < n1; n += 4) {
                    const uint16_t* w0 = W + static_cast<size_t>(n + 0) * K;
                    const uint16_t* w1 = W + static_cast<size_t>(n + 1) * K;
                    const uint16_t* w2 = W + static_cast<size_t>(n + 2) * K;
                    const uint16_t* w3 = W + static_cast<size_t>(n + 3) * K;

                    // 3x4 register-blocked microkernel: 12 accumulators + 3 A + 1 W = 16 YMM regs
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();

                    int k = 0;
                    for (; k + 7 < K; k += 8) {
                        __m256 va0 = _mm256_loadu_ps(a0 + k);
                        __m256 va1 = _mm256_loadu_ps(a1 + k);
                        __m256 va2 = _mm256_loadu_ps(a2 + k);

                        __m256 vw = load_bf16_8(w0 + k);
                        c00 = _mm256_fmadd_ps(va0, vw, c00);
                        c10 = _mm256_fmadd_ps(va1, vw, c10);
                        c20 = _mm256_fmadd_ps(va2, vw, c20);

                        vw = load_bf16_8(w1 + k);
                        c01 = _mm256_fmadd_ps(va0, vw, c01);
                        c11 = _mm256_fmadd_ps(va1, vw, c11);
                        c21 = _mm256_fmadd_ps(va2, vw, c21);

                        vw = load_bf16_8(w2 + k);
                        c02 = _mm256_fmadd_ps(va0, vw, c02);
                        c12 = _mm256_fmadd_ps(va1, vw, c12);
                        c22 = _mm256_fmadd_ps(va2, vw, c22);

                        vw = load_bf16_8(w3 + k);
                        c03 = _mm256_fmadd_ps(va0, vw, c03);
                        c13 = _mm256_fmadd_ps(va1, vw, c13);
                        c23 = _mm256_fmadd_ps(va2, vw, c23);
                    }

                    float s00 = hsum256_ps(c00), s01 = hsum256_ps(c01), s02 = hsum256_ps(c02), s03 = hsum256_ps(c03);
                    float s10 = hsum256_ps(c10), s11 = hsum256_ps(c11), s12 = hsum256_ps(c12), s13 = hsum256_ps(c13);
                    float s20 = hsum256_ps(c20), s21 = hsum256_ps(c21), s22 = hsum256_ps(c22), s23 = hsum256_ps(c23);

                    for (; k < K; ++k) {
                        float fa0 = a0[k], fa1 = a1[k], fa2 = a2[k];
                        float fw0 = bf16_to_f32(w0[k]), fw1 = bf16_to_f32(w1[k]);
                        float fw2 = bf16_to_f32(w2[k]), fw3 = bf16_to_f32(w3[k]);
                        s00 += fa0 * fw0; s01 += fa0 * fw1; s02 += fa0 * fw2; s03 += fa0 * fw3;
                        s10 += fa1 * fw0; s11 += fa1 * fw1; s12 += fa1 * fw2; s13 += fa1 * fw3;
                        s20 += fa2 * fw0; s21 += fa2 * fw1; s22 += fa2 * fw2; s23 += fa2 * fw3;
                    }
                    if (bias) {
                        float b0 = bias[n + 0], b1 = bias[n + 1], b2 = bias[n + 2], b3 = bias[n + 3];
                        s00 += b0; s01 += b1; s02 += b2; s03 += b3;
                        s10 += b0; s11 += b1; s12 += b2; s13 += b3;
                        s20 += b0; s21 += b1; s22 += b2; s23 += b3;
                    }
                    if (res) {
                        s00 += r0[n + 0]; s01 += r0[n + 1]; s02 += r0[n + 2]; s03 += r0[n + 3];
                        s10 += r1[n + 0]; s11 += r1[n + 1]; s12 += r1[n + 2]; s13 += r1[n + 3];
                        s20 += r2[n + 0]; s21 += r2[n + 1]; s22 += r2[n + 2]; s23 += r2[n + 3];
                    }
                    y0[n + 0] = s00; y0[n + 1] = s01; y0[n + 2] = s02; y0[n + 3] = s03;
                    y1[n + 0] = s10; y1[n + 1] = s11; y1[n + 2] = s12; y1[n + 3] = s13;
                    y2[n + 0] = s20; y2[n + 1] = s21; y2[n + 2] = s22; y2[n + 3] = s23;
                }
                for (; n < n1; ++n) {
                    const uint16_t* wn = W + static_cast<size_t>(n) * K;
                    float bv = bias ? bias[n] : 0.0f;
                    y0[n] = dot_f32_bf16_avx2(a0, wn, K) + bv + (r0 ? r0[n] : 0.0f);
                    y1[n] = dot_f32_bf16_avx2(a1, wn, K) + bv + (r1 ? r1[n] : 0.0f);
                    y2[n] = dot_f32_bf16_avx2(a2, wn, K) + bv + (r2 ? r2[n] : 0.0f);
                }
            }
            for (; m < m1; ++m) {
                const float* am = A + static_cast<size_t>(m) * K;
                float* ym = Y + static_cast<size_t>(m) * N;
                const float* rm = res ? res + static_cast<size_t>(m) * N : nullptr;
                for (int n = n0; n < n1; ++n) {
                    const uint16_t* wn = W + static_cast<size_t>(n) * K;
                    float v = dot_f32_bf16_avx2(am, wn, K);
                    if (bias) v += bias[n];
                    if (rm) v += rm[n];
                    ym[n] = v;
                }
            }
#else
            for (int m = m0; m < m1; ++m) {
                const float* am = A + static_cast<size_t>(m) * K;
                float* ym = Y + static_cast<size_t>(m) * N;
                const float* rm = res ? res + static_cast<size_t>(m) * N : nullptr;
                for (int n = n0; n < n1; ++n) {
                    const uint16_t* wn = W + static_cast<size_t>(n) * K;
                    float v = 0.0f;
                    for (int k = 0; k < K; ++k) v += am[k] * bf16_to_f32(wn[k]);
                    if (bias) v += bias[n];
                    if (rm) v += rm[n];
                    ym[n] = v;
                }
            }
#endif
        }
    }
}

void gemm_f32_f32(const float* A, const float* W, const float* bias, const float* res,
                  float* Y, int M, int N, int K, int n_threads) {
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (int m = 0; m < M; ++m) {
        for (int nt = 0; nt < (N + 63) / 64; ++nt) {
            const float* am = A + static_cast<size_t>(m) * K;
            float* ym = Y + static_cast<size_t>(m) * N;
            const float* rm = res ? res + static_cast<size_t>(m) * N : nullptr;
            const int n0 = nt * 64;
            const int n1 = std::min(n0 + 64, N);
            for (int n = n0; n < n1; ++n) {
                const float* wn = W + static_cast<size_t>(n) * K;
#ifdef SCORIA_NANO_VIS_AVX2
                float v = dot_f32_f32_avx2(am, wn, K);
#else
                float v = 0.0f;
                for (int k = 0; k < K; ++k) v += am[k] * wn[k];
#endif
                if (bias) v += bias[n];
                if (rm) v += rm[n];
                ym[n] = v;
            }
        }
    }
}

inline void gemm_weight(const float* A, const WeightMatrix& W, const float* bias, const float* res,
                        float* Y, int M, int n_threads) {
    if (W.f32) gemm_f32_f32(A, W.f32, bias, res, Y, M, W.N, W.K, n_threads);
    else       gemm_f32_bf16(A, W.bf16, bias, res, Y, M, W.N, W.K, n_threads);
}

void rmsnorm_rows(const float* x, const float* w, float* y, int N, int D, float eps, int n_threads) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int m = 0; m < N; ++m) {
        const float* xm = x + static_cast<size_t>(m) * D;
        float* ym = y + static_cast<size_t>(m) * D;
        double sum_sq = 0.0;
        for (int i = 0; i < D; ++i) sum_sq += static_cast<double>(xm[i]) * static_cast<double>(xm[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps)));
        if (w) {
            for (int i = 0; i < D; ++i) ym[i] = xm[i] * inv * w[i];
        } else {
            for (int i = 0; i < D; ++i) ym[i] = xm[i] * inv;
        }
    }
}

// Pixtral 2D RoPE matching llama.cpp build_rope_2d(..., interleave_freq=true):
//   - First half [0 .. d_head/2): rotated by pos_h with even inv_freq = theta^(-4p / d_head)
//   - Second half [d_head/2 .. d_head): rotated by pos_w with odd inv_freq = theta^(-(4p+2) / d_head)
//   - Adjacent pairs (2p, 2p+1) (GGML_ROPE_TYPE_NORMAL)
void apply_pixtral_rope_2d(float* Q, float* K, const int32_t* pos_h, const int32_t* pos_w,
                           int N, int H, int d_head, float theta, int n_threads) {
    const int D = H * d_head;
    const int half = d_head / 2;
    const int pairs_per_half = d_head / 4;

    std::vector<float> freq_h(static_cast<size_t>(pairs_per_half));
    std::vector<float> freq_w(static_cast<size_t>(pairs_per_half));
    for (int p = 0; p < pairs_per_half; ++p) {
        freq_h[static_cast<size_t>(p)] = std::pow(theta, -4.0f * static_cast<float>(p) / static_cast<float>(d_head));
        freq_w[static_cast<size_t>(p)] = std::pow(theta, -(4.0f * static_cast<float>(p) + 2.0f) / static_cast<float>(d_head));
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int m = 0; m < N; ++m) {
        const float ph = static_cast<float>(pos_h[m]);
        const float pw = static_cast<float>(pos_w[m]);
        for (int p = 0; p < pairs_per_half; ++p) {
            const float ah = ph * freq_h[static_cast<size_t>(p)];
            const float aw = pw * freq_w[static_cast<size_t>(p)];
            const float ch = std::cos(ah), sh = std::sin(ah);
            const float cw = std::cos(aw), sw = std::sin(aw);
            const int i0 = 2 * p;
            const int j0 = half + 2 * p;
            for (int h = 0; h < H; ++h) {
                float* qh = Q + static_cast<size_t>(m) * D + h * d_head;
                float* kh = K + static_cast<size_t>(m) * D + h * d_head;

                float q0 = qh[i0], q1 = qh[i0 + 1];
                qh[i0] = q0 * ch - q1 * sh;
                qh[i0 + 1] = q0 * sh + q1 * ch;

                float k0 = kh[i0], k1 = kh[i0 + 1];
                kh[i0] = k0 * ch - k1 * sh;
                kh[i0 + 1] = k0 * sh + k1 * ch;

                q0 = qh[j0]; q1 = qh[j0 + 1];
                qh[j0] = q0 * cw - q1 * sw;
                qh[j0 + 1] = q0 * sw + q1 * cw;

                k0 = kh[j0]; k1 = kh[j0 + 1];
                kh[j0] = k0 * cw - k1 * sw;
                kh[j0 + 1] = k0 * sw + k1 * cw;
            }
        }
    }
}

void flash_attention_cpu(const float* Q, const float* K, const float* V, float* O,
                         int N, int H, int d_head, int n_threads) {
    const int D = H * d_head;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_head));

#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static) num_threads(n_threads)
#endif
    for (int h = 0; h < H; ++h) {
        for (int qi = 0; qi < N; ++qi) {
            const float* q = Q + static_cast<size_t>(qi) * D + h * d_head;
            float* o = O + static_cast<size_t>(qi) * D + h * d_head;
            std::vector<float> acc_vec;
            float acc_stack[256];
            float* acc = (d_head <= 256) ? acc_stack : (acc_vec.resize(static_cast<size_t>(d_head)), acc_vec.data());
            std::fill(acc, acc + d_head, 0.0f);

            float mx = -1e30f;
            float l = 0.0f;
            for (int kj = 0; kj < N; ++kj) {
                const float* k = K + static_cast<size_t>(kj) * D + h * d_head;
                const float* v = V + static_cast<size_t>(kj) * D + h * d_head;
#ifdef SCORIA_NANO_VIS_AVX2
                float dot = dot_f32_f32_avx2(q, k, d_head) * scale;
#else
                float dot = 0.0f;
                for (int d = 0; d < d_head; ++d) dot += q[d] * k[d];
                dot *= scale;
#endif
                if (dot > mx) {
                    const float sc = std::exp(mx - dot);
                    l = l * sc + 1.0f;
                    mx = dot;
                    int d = 0;
#ifdef SCORIA_NANO_VIS_AVX2
                    __m256 vsc = _mm256_set1_ps(sc);
                    for (; d + 7 < d_head; d += 8) {
                        __m256 va = _mm256_loadu_ps(acc + d);
                        __m256 vv = _mm256_loadu_ps(v + d);
                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(va, vsc, vv));
                    }
#endif
                    for (; d < d_head; ++d) acc[d] = acc[d] * sc + v[d];
                } else {
                    const float p = std::exp(dot - mx);
                    l += p;
                    int d = 0;
#ifdef SCORIA_NANO_VIS_AVX2
                    __m256 vp = _mm256_set1_ps(p);
                    for (; d + 7 < d_head; d += 8) {
                        __m256 va = _mm256_loadu_ps(acc + d);
                        __m256 vv = _mm256_loadu_ps(v + d);
                        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vp, vv, va));
                    }
#endif
                    for (; d < d_head; ++d) acc[d] += p * v[d];
                }
            }
            const float inv_l = 1.0f / l;
            for (int d = 0; d < d_head; ++d) o[d] = acc[d] * inv_l;
        }
    }
}

void swiglu_inplace(float* gate, const float* up, int n, float clamp, int n_threads) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        float u = up[i];
        if (clamp > 0.0f) {
            if (g > clamp) g = clamp;
            if (u > clamp) u = clamp;
            else if (u < -clamp) u = -clamp;
        }
        gate[i] = (g / (1.0f + std::exp(-g))) * u;
    }
}

void gelu_tanh_inplace(float* x, int n, int n_threads) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + kCoeff * v * v * v)));
    }
}

// Matching torch.nn.functional.unfold / ggml_im2col in llama.cpp pixtral.cpp:
//   out[(oy * p_x + ox) * (D * m2) + c * m2 + ky * n_merge + kx]
//     = in[((oy * n_merge + ky) * grid_w + (ox * n_merge + kx)) * D + c]
void unfold_2d_patch_merger(const float* in, float* out, int grid_w, int grid_h, int D, int n_merge, int n_threads) {
    const int p_x = grid_w / n_merge;
    const int p_y = grid_h / n_merge;
    const int m2 = n_merge * n_merge;
    const int out_dim = D * m2;
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static) num_threads(n_threads)
#endif
    for (int oy = 0; oy < p_y; ++oy) {
        for (int ox = 0; ox < p_x; ++ox) {
            float* dst = out + static_cast<size_t>(oy * p_x + ox) * out_dim;
            for (int c = 0; c < D; ++c) {
                float* dc = dst + static_cast<size_t>(c) * m2;
                for (int ky = 0; ky < n_merge; ++ky) {
                    for (int kx = 0; kx < n_merge; ++kx) {
                        const int iy = oy * n_merge + ky;
                        const int ix = ox * n_merge + kx;
                        dc[ky * n_merge + kx] = in[(static_cast<size_t>(iy) * grid_w + ix) * D + c];
                    }
                }
            }
        }
    }
}

void insert_img_break(const float* proj_out, const float* img_break, float* rows_out, int p_x, int p_y, int width) {
    size_t dst_row = 0;
    for (int oy = 0; oy < p_y; ++oy) {
        std::memcpy(rows_out + dst_row * width,
                    proj_out + static_cast<size_t>(oy * p_x) * width,
                    static_cast<size_t>(p_x) * width * sizeof(float));
        dst_row += static_cast<size_t>(p_x);
        if (oy + 1 < p_y) {
            std::memcpy(rows_out + dst_row * width, img_break, static_cast<size_t>(width) * sizeof(float));
            dst_row += 1;
        }
    }
}

} // namespace

struct Encoder {
#ifdef SCORIA_VULKAN_VISION
    VulkanVision gpu;
    void gemm_weight(const float* x, const WeightMatrix& w, const float* bias, const float* res,
                     float* y, int m, int threads) {
        if (w.K % 16 || w.N % 32) {
            // Patch input channels may not span a complete cooperative tile.
            ::gemm_weight(x, w, bias, res, y, m, threads);
            return;
        }
        const void* weights = w.f32 ? static_cast<const void*>(w.f32) : w.bf16;
        gpu.linear(x, weights, !w.f32, y, m, w.N, w.K, bias, res);
    }
#endif
    NanoMmprojGguf gguf;
    NanoHparams hp;
    int width = 0;
    int n_threads = 1;

    WeightMatrix patch_w;
    std::vector<float> patch_b;
    std::vector<float> pre_ln_w;
    std::vector<float> post_ln_w;
    std::vector<BlockWeights> blocks;

    std::vector<float> mm_input_norm_w;
    WeightMatrix mm_patch_merger_w;
    std::vector<float> mm_patch_merger_b;
    WeightMatrix mm1_w, mm2_w;
    std::vector<float> mm1_b, mm2_b;
    std::vector<float> img_break;

    // Reusable scratch
    std::vector<float> img_chw, patches, x, xn, q, k, v, att, y_tmp, gate, up, merged, m1, m2;
    std::vector<float> rows;

    WeightMatrix load_weight_mat(const std::string& name, int expected_N = 0, int expected_K = 0) {
        const auto& t = gguf.require(name);
        int K = 0, N = 0;
        if (t.ne.size() == 2) {
            K = static_cast<int>(t.ne[0]);
            N = static_cast<int>(t.ne[1]);
        } else if (t.ne.size() == 4) {
            K = static_cast<int>(t.ne[0] * t.ne[1] * t.ne[2]);
            N = static_cast<int>(t.ne[3]);
        } else {
            throw std::runtime_error("unexpected tensor rank for " + name);
        }
        if (expected_N > 0 && N != expected_N)
            throw std::runtime_error("unexpected N for " + name + ": got " + std::to_string(N));
        if (expected_K > 0 && K != expected_K)
            throw std::runtime_error("unexpected K for " + name + ": got " + std::to_string(K));

        WeightMatrix m;
        m.N = N;
        m.K = K;
        if (t.type == 30) {
            m.bf16 = reinterpret_cast<const uint16_t*>(gguf.raw_ptr(t)); // zero-copy BF16 mmap
        } else if (t.type == 0) {
            m.f32 = reinterpret_cast<const float*>(gguf.raw_ptr(t));     // zero-copy F32 mmap
        } else {
            m.owned_bf16 = gguf.dequant_bf16(t);
            m.bf16 = m.owned_bf16.data();
        }
        return m;
    }

    std::vector<float> load_opt_f32(const std::string& name) {
        if (!gguf.has(name)) return {};
        return gguf.dequant_f32(name);
    }

    void trim_scratch() {
        auto shrink = [](std::vector<float>& vec) { std::vector<float>().swap(vec); };
        shrink(img_chw); shrink(patches); shrink(x); shrink(xn);
        shrink(q); shrink(k); shrink(v); shrink(att); shrink(y_tmp);
        shrink(gate); shrink(up); shrink(merged); shrink(m1); shrink(m2);
    }

    void load(const std::string& path) {
        gguf.open(path);
        hp = gguf.hparams;
        if (hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_embd % hp.n_head != 0 || hp.n_layer <= 0 || hp.patch_size <= 0)
            throw std::runtime_error("invalid Nano mmproj hyperparameters");
        if ((hp.n_embd / hp.n_head) % 4 != 0)
            throw std::runtime_error("Pixtral 2D RoPE requires head_dim divisible by 4");
        if (!hp.use_silu)
            throw std::runtime_error("unsupported non-SiLU Pixtral FFN activation in Nano mmproj");

        n_threads = get_num_threads();
        const int D = hp.n_embd;
        const int k_patch = 3 * hp.patch_size * hp.patch_size;

        patch_w = load_weight_mat("v.patch_embd.weight", D, k_patch);
        patch_b = load_opt_f32("v.patch_embd.bias");
        pre_ln_w = load_opt_f32("v.pre_ln.weight");
        post_ln_w = load_opt_f32("v.post_ln.weight");

        blocks.resize(static_cast<size_t>(hp.n_layer));
        for (int l = 0; l < hp.n_layer; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto& b = blocks[static_cast<size_t>(l)];
            b.ln1_w = gguf.dequant_f32(p + "ln1.weight");
            b.ln2_w = gguf.dequant_f32(p + "ln2.weight");
            b.q = load_weight_mat(p + "attn_q.weight", D, D);
            b.k = load_weight_mat(p + "attn_k.weight", D, D);
            b.v = load_weight_mat(p + "attn_v.weight", D, D);
            b.o = load_weight_mat(p + "attn_out.weight", D, D);
            b.qb = load_opt_f32(p + "attn_q.bias");
            b.kb = load_opt_f32(p + "attn_k.bias");
            b.vb = load_opt_f32(p + "attn_v.bias");
            b.ob = load_opt_f32(p + "attn_out.bias");
            b.gate = load_weight_mat(p + "ffn_gate.weight", hp.n_ff, D);
            b.up   = load_weight_mat(p + "ffn_up.weight", hp.n_ff, D);
            b.down = load_weight_mat(p + "ffn_down.weight", D, hp.n_ff);
            b.gate_b = load_opt_f32(p + "ffn_gate.bias");
            b.up_b   = load_opt_f32(p + "ffn_up.bias");
            b.down_b = load_opt_f32(p + "ffn_down.bias");
        }

        if (gguf.has("mm.patch_merger.weight")) {
            const int n_merge = std::max(1, hp.spatial_merge_size);
            const int m_in = D * n_merge * n_merge;
            mm_input_norm_w = gguf.dequant_f32("mm.input_norm.weight");
            mm_patch_merger_w = load_weight_mat("mm.patch_merger.weight", D, m_in);
            mm_patch_merger_b = load_opt_f32("mm.patch_merger.bias");
        }

        mm1_w = load_weight_mat("mm.1.weight");
        mm1_b = load_opt_f32("mm.1.bias");
        mm2_w = load_weight_mat("mm.2.weight");
        mm2_b = load_opt_f32("mm.2.bias");
        if (mm1_w.K != D || mm2_w.K != mm1_w.N)
            throw std::runtime_error("unexpected Nano projector mm.1/mm.2 shapes");
        width = mm2_w.N;

        img_break = load_opt_f32("v.token_embd.img_break");
        if (!img_break.empty() && static_cast<int>(img_break.size()) != width)
            throw std::runtime_error("unexpected v.token_embd.img_break size");
    }

    void encode(int img_w, int img_h, const uint8_t* rgb, int* n_out_ptr) {
        if (img_w <= 0 || img_h <= 0 || !rgb || !n_out_ptr)
            throw std::runtime_error("invalid arguments to nano_vision_encode");

        const ImageSize target = pixtral_target_size(img_w, img_h, hp);
        const int grid_w = target.width / hp.patch_size;
        const int grid_h = target.height / hp.patch_size;
        const int N = grid_w * grid_h;
        const int D = hp.n_embd;
        const int d_head = D / hp.n_head;
        const int k_patch = 3 * hp.patch_size * hp.patch_size;

        img_chw.resize(static_cast<size_t>(3) * target.width * target.height);
        resize_bicubic_opencv(rgb, img_w, img_h, target.width, target.height,
                              img_chw.data(), hp.image_mean, hp.image_std);

        patches.resize(static_cast<size_t>(N) * k_patch);
        extract_patches(img_chw.data(), grid_w, grid_h, hp.patch_size, k_patch, patches.data());

        std::vector<int32_t> pos_h, pos_w;
        build_pos_hw(grid_w, grid_h, pos_h, pos_w);

        x.resize(static_cast<size_t>(N) * D);
        xn.resize(static_cast<size_t>(N) * D);
        q.resize(static_cast<size_t>(N) * D);
        k.resize(static_cast<size_t>(N) * D);
        v.resize(static_cast<size_t>(N) * D);
        att.resize(static_cast<size_t>(N) * D);
        y_tmp.resize(static_cast<size_t>(N) * D);
        gate.resize(static_cast<size_t>(N) * hp.n_ff);
        up.resize(static_cast<size_t>(N) * hp.n_ff);

        // 1. Patch embedding (+ optional pre_ln RMSNorm)
        gemm_weight(patches.data(), patch_w,
                    patch_b.empty() ? nullptr : patch_b.data(), nullptr,
                    x.data(), N, n_threads);
        if (!pre_ln_w.empty()) {
            rmsnorm_rows(x.data(), pre_ln_w.data(), x.data(), N, D, hp.layer_norm_eps, n_threads);
        }

        // 2. ViT blocks (RMSNorm + 2D RoPE + global attention + SwiGLU FFN)
        for (int l = 0; l < hp.n_layer; ++l) {
            const auto& b = blocks[static_cast<size_t>(l)];
            rmsnorm_rows(x.data(), b.ln1_w.data(), xn.data(), N, D, hp.layer_norm_eps, n_threads);

            gemm_weight(xn.data(), b.q, b.qb.empty() ? nullptr : b.qb.data(), nullptr, q.data(), N, n_threads);
            gemm_weight(xn.data(), b.k, b.kb.empty() ? nullptr : b.kb.data(), nullptr, k.data(), N, n_threads);
            gemm_weight(xn.data(), b.v, b.vb.empty() ? nullptr : b.vb.data(), nullptr, v.data(), N, n_threads);

            apply_pixtral_rope_2d(q.data(), k.data(), pos_h.data(), pos_w.data(),
                                  N, hp.n_head, d_head, hp.rope_theta, n_threads);
#ifdef SCORIA_VULKAN_VISION
            if (!gpu.attention(q.data(), k.data(), v.data(), att.data(), N, hp.n_head, d_head))
#endif
            flash_attention_cpu(q.data(), k.data(), v.data(), att.data(), N, hp.n_head, d_head, n_threads);
            gemm_weight(att.data(), b.o, b.ob.empty() ? nullptr : b.ob.data(), x.data(), x.data(), N, n_threads);

            rmsnorm_rows(x.data(), b.ln2_w.data(), xn.data(), N, D, hp.layer_norm_eps, n_threads);
            gemm_weight(xn.data(), b.gate, b.gate_b.empty() ? nullptr : b.gate_b.data(), nullptr, gate.data(), N, n_threads);
            gemm_weight(xn.data(), b.up, b.up_b.empty() ? nullptr : b.up_b.data(), nullptr, up.data(), N, n_threads);
            swiglu_inplace(gate.data(), up.data(), N * hp.n_ff, hp.swiglu_clamp, n_threads);
            gemm_weight(gate.data(), b.down, b.down_b.empty() ? nullptr : b.down_b.data(), x.data(), x.data(), N, n_threads);
        }

        if (!post_ln_w.empty()) {
            rmsnorm_rows(x.data(), post_ln_w.data(), x.data(), N, D, hp.layer_norm_eps, n_threads);
        }

        // 3. Optional spatial patch merger (Mistral Small 3.1 / NemoChonk)
        const bool has_merger = (mm_patch_merger_w.bf16 != nullptr || mm_patch_merger_w.f32 != nullptr);
        const int n_merge = has_merger ? std::max(1, hp.spatial_merge_size) : 1;
        const int p_x = grid_w / n_merge;
        const int p_y = grid_h / n_merge;
        int n_tok = N;
        const float* proj_in = x.data();

        if (has_merger) {
            const int m2 = n_merge * n_merge;
            const int m_in = D * m2;
            rmsnorm_rows(x.data(), mm_input_norm_w.data(), xn.data(), N, D, hp.layer_norm_eps, n_threads);
            n_tok = p_x * p_y;
            merged.resize(static_cast<size_t>(n_tok) * m_in);
            unfold_2d_patch_merger(xn.data(), merged.data(), grid_w, grid_h, D, n_merge, n_threads);
            y_tmp.resize(static_cast<size_t>(n_tok) * D);
            gemm_weight(merged.data(), mm_patch_merger_w,
                        mm_patch_merger_b.empty() ? nullptr : mm_patch_merger_b.data(), nullptr,
                        y_tmp.data(), n_tok, n_threads);
            proj_in = y_tmp.data();
        }

        // 4. LlavaMultiModalProjector (mm.1 -> GELU -> mm.2)
        m1.resize(static_cast<size_t>(n_tok) * mm1_w.N);
        gemm_weight(proj_in, mm1_w, mm1_b.empty() ? nullptr : mm1_b.data(), nullptr,
                    m1.data(), n_tok, n_threads);
        gelu_tanh_inplace(m1.data(), n_tok * mm1_w.N, n_threads);

        m2.resize(static_cast<size_t>(n_tok) * width);
        gemm_weight(m1.data(), mm2_w, mm2_b.empty() ? nullptr : mm2_b.data(), nullptr,
                    m2.data(), n_tok, n_threads);

        // 5. Optional [IMG_BREAK] row separator insertion
        if (!img_break.empty()) {
            const int n_out = p_x * p_y + p_y - 1;
            rows.resize(static_cast<size_t>(n_out) * width);
            insert_img_break(m2.data(), img_break.data(), rows.data(), p_x, p_y, width);
            *n_out_ptr = n_out;
        } else {
            rows.swap(m2);
            *n_out_ptr = n_tok;
        }
    }
};

extern "C" const char* nano_vision_error() { return g_error.c_str(); }
extern "C" void nano_vision_free(Encoder* e) { delete e; }
extern "C" void nano_vision_trim_scratch(Encoder* e) {
    if (e) e->trim_scratch();
}

extern "C" Encoder* nano_vision_init(const char* /*target*/, const char* projector, bool gpu, int* width_out) {
    try {
        if (gpu) {
            throw std::runtime_error("libscoria_nano_vision_cpu.so is CPU-only; use libscoria_nano_vision_5060m.so for CUDA");
        }
        if (!projector || !width_out) {
            throw std::runtime_error("missing projector path or width pointer");
        }
        auto e = std::make_unique<Encoder>();
        e->load(projector);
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
