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
    std::vector<int> groups;
    std::vector<unsigned char> missed(width);
    for (int j = 0; j < count; ++j) {
        if (!j || ids[routes[j]] != ids[routes[j-1]]) groups.push_back(j);
        missed[routes[j]] = 1;
    }
    const int n = (int)groups.size();
    groups.push_back(count);
    #pragma omp parallel num_threads(threads)
    {
        // Reuse the same 16-row strip of an expert for all of its tokens.
        #pragma omp for schedule(dynamic, 8)
        for (int task = 0; task < n*256; ++task) {
            const int g = task/256, start = (task%256)*16;
            const auto* up = up_bank + (size_t)ids[routes[groups[g]]]*kUpBytesPerExp;
            expert_strip<true>(up,latent,scratch,routes+groups[g],groups[g+1]-groups[g],topk,start);
        }
        #pragma omp for schedule(dynamic, 8)
        for (int task = 0; task < n*96; ++task) {
            const int g = task/96, start = (task%96)*8;
            const auto* down = down_bank + (size_t)ids[routes[groups[g]]]*kDownBytesPerExp;
            expert_strip<false>(down,scratch,parts,routes+groups[g],groups[g+1]-groups[g],topk,start);
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; ++i) {
            float* dst = out+i*kHidden;
            std::fill_n(dst, kHidden, 0.f);
            for (int j = i*topk; j < (i+1)*topk; ++j) {
                if (!missed[j]) continue;
                for (size_t r = 0; r < kHidden; ++r)
                    dst[r] += weights[j]*parts[j*kHidden+r];
            }
        }
    }
}

}  // namespace scoria
