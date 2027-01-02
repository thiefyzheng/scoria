// Bit-exact verification of GPU K-quant (Q4_K/Q5_K/Q6_K) and Q8_0 SoA repack kernels
// against Scoria's reference CPU implementations.
#include "kernels/kq_repack.h"
#include "nano_cpu.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define HIPCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(std::string("HIP ") + #x + ": " + hipGetErrorString(e_)); } while (0)

namespace {

// Exact copy of CPU kq_repack_row from src/gguf_loader.cpp
void cpu_repack_q4k(const uint8_t* src, size_t rows, int K, uint8_t* codes, uint8_t* hdr) {
    const int nb = K / 256;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* sr = src + r * (size_t)nb * 144;
        uint8_t* cr = codes + r * (size_t)(K / 2);
        uint8_t* hr = hdr + r * (size_t)nb * 16;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = sr + (size_t)b * 144;
            std::memcpy(hr + b * 16, bp, 16);
            const uint8_t* qs = bp + 16;
            uint8_t* c = cr + b * 128;
            for (int g = 0; g < 4; ++g) {
                const uint8_t* q = qs + g * 32;
                uint8_t* cg = c + g * 32;
                for (int j = 0; j < 16; ++j) {
                    cg[j]      = (uint8_t)((q[2 * j] & 0xF) | ((q[2 * j + 1] & 0xF) << 4));
                    cg[j + 16] = (uint8_t)((q[2 * j] >> 4)  | ((q[2 * j + 1] >> 4)  << 4));
                }
            }
        }
    }
}

void cpu_repack_q5k(const uint8_t* src, size_t rows, int K,
                    uint8_t* codes, uint8_t* hdr, uint8_t* hbits) {
    const int nb = K / 256;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* sr = src + r * (size_t)nb * 176;
        uint8_t* cr = codes + r * (size_t)(K / 2);
        uint8_t* hr = hdr + r * (size_t)nb * 16;
        uint8_t* hbr = hbits + r * (size_t)(K / 8);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = sr + (size_t)b * 176;
            std::memcpy(hr + b * 16, bp, 16);
            const uint8_t* qh = bp + 16;
            const uint8_t* qs = bp + 48;
            uint8_t* c = cr + b * 128;
            uint8_t* hb = hbr + b * 32;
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
    }
}

void cpu_repack_q6k(const uint8_t* src, size_t rows, int K,
                    uint8_t* codes, uint8_t* hdr, uint8_t* hbits, uint16_t* d_out) {
    const int nb = K / 256;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* sr = src + r * (size_t)nb * 210;
        uint8_t* cr = codes + r * (size_t)(K / 2);
        uint8_t* hr = hdr + r * (size_t)nb * 16;
        uint8_t* hbr = hbits + r * (size_t)(K / 4);
        uint16_t* dr = d_out + r * (size_t)nb;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = sr + (size_t)b * 210;
            const uint8_t* ql = bp;
            const uint8_t* qh = bp + 128;
            std::memcpy(hr + b * 16, bp + 192, 16);
            std::memcpy(dr + b, bp + 208, 2);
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
            uint8_t* c = cr + b * 128;
            for (int j = 0; j < 128; ++j)
                c[j] = (uint8_t)((u[2 * j] & 0xF) | ((u[2 * j + 1] & 0xF) << 4));
            uint8_t* hb = hbr + b * 64;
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
    }
}

void fill_random(std::vector<uint8_t>& v, std::mt19937& rng) {
    for (size_t i = 0; i < v.size(); i += 4) {
        uint32_t x = rng();
        size_t n = std::min<size_t>(4, v.size() - i);
        std::memcpy(v.data() + i, &x, n);
    }
}

void check_eq(const char* label, const char* part, const void* a, const void* b, size_t n) {
    if (std::memcmp(a, b, n) == 0) return;
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t diffs = 0, first = 0;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) {
            if (diffs == 0) first = i;
            ++diffs;
        }
    }
    fprintf(stderr, "FAIL %s.%s: %zu/%zu byte diffs (first @ %zu: gpu=0x%02x cpu=0x%02x)\n",
            label, part, diffs, n, first, pa[first], pb[first]);
    std::exit(1);
}

void test_kq_case(std::mt19937& rng, size_t rows, int K, size_t raw_align_off, hipStream_t stream) {
    const size_t nb = rows * (size_t)(K / 256);
    char label[128];

    // Q4_K
    {
        std::snprintf(label, sizeof(label), "Q4_K(rows=%zu,K=%d,off=%zu)", rows, K, raw_align_off);
        std::vector<uint8_t> raw(nb * 144);
        fill_random(raw, rng);
        std::vector<uint8_t> ref_c(nb * 128), ref_h(nb * 16);
        std::vector<uint8_t> got_c(nb * 128, 0xAA), got_h(nb * 16, 0xBB);
        cpu_repack_q4k(raw.data(), rows, K, ref_c.data(), ref_h.data());

        void *d_raw = nullptr, *d_c = nullptr, *d_h = nullptr;
        HIPCK(hipMalloc(&d_raw, raw.size() + raw_align_off));
        HIPCK(hipMalloc(&d_c, got_c.size()));
        HIPCK(hipMalloc(&d_h, got_h.size()));
        HIPCK(hipMemcpyAsync(static_cast<uint8_t*>(d_raw) + raw_align_off, raw.data(), raw.size(),
                             hipMemcpyHostToDevice, stream));
        scoria::kq_repack::launch_q4k(static_cast<uint8_t*>(d_raw) + raw_align_off, d_c, d_h, nb, stream);
        HIPCK(hipMemcpyAsync(got_c.data(), d_c, got_c.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipMemcpyAsync(got_h.data(), d_h, got_h.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipStreamSynchronize(stream));
        HIPCK(hipGetLastError());
        check_eq(label, "codes", got_c.data(), ref_c.data(), ref_c.size());
        check_eq(label, "hdr", got_h.data(), ref_h.data(), ref_h.size());
        HIPCK(hipFree(d_raw)); HIPCK(hipFree(d_c)); HIPCK(hipFree(d_h));
    }

    // Q5_K
    {
        std::snprintf(label, sizeof(label), "Q5_K(rows=%zu,K=%d,off=%zu)", rows, K, raw_align_off);
        std::vector<uint8_t> raw(nb * 176);
        fill_random(raw, rng);
        std::vector<uint8_t> ref_c(nb * 128), ref_h(nb * 16), ref_hb(nb * 32);
        std::vector<uint8_t> got_c(nb * 128, 0xAA), got_h(nb * 16, 0xBB), got_hb(nb * 32, 0xCC);
        cpu_repack_q5k(raw.data(), rows, K, ref_c.data(), ref_h.data(), ref_hb.data());

        void *d_raw = nullptr, *d_c = nullptr, *d_h = nullptr, *d_hb = nullptr;
        HIPCK(hipMalloc(&d_raw, raw.size() + raw_align_off));
        HIPCK(hipMalloc(&d_c, got_c.size()));
        HIPCK(hipMalloc(&d_h, got_h.size()));
        HIPCK(hipMalloc(&d_hb, got_hb.size()));
        HIPCK(hipMemcpyAsync(static_cast<uint8_t*>(d_raw) + raw_align_off, raw.data(), raw.size(),
                             hipMemcpyHostToDevice, stream));
        scoria::kq_repack::launch_q5k(static_cast<uint8_t*>(d_raw) + raw_align_off, d_c, d_h, d_hb, nb, stream);
        HIPCK(hipMemcpyAsync(got_c.data(), d_c, got_c.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipMemcpyAsync(got_h.data(), d_h, got_h.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipMemcpyAsync(got_hb.data(), d_hb, got_hb.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipStreamSynchronize(stream));
        HIPCK(hipGetLastError());
        check_eq(label, "codes", got_c.data(), ref_c.data(), ref_c.size());
        check_eq(label, "hdr", got_h.data(), ref_h.data(), ref_h.size());
        check_eq(label, "hbits", got_hb.data(), ref_hb.data(), ref_hb.size());
        HIPCK(hipFree(d_raw)); HIPCK(hipFree(d_c)); HIPCK(hipFree(d_h)); HIPCK(hipFree(d_hb));
    }

    // Q6_K
    {
        std::snprintf(label, sizeof(label), "Q6_K(rows=%zu,K=%d,off=%zu)", rows, K, raw_align_off);
        std::vector<uint8_t> raw(nb * 210);
        fill_random(raw, rng);
        std::vector<uint8_t> ref_c(nb * 128), ref_h(nb * 16), ref_hb(nb * 64);
        std::vector<uint16_t> ref_d(nb);
        std::vector<uint8_t> got_c(nb * 128, 0xAA), got_h(nb * 16, 0xBB), got_hb(nb * 64, 0xCC);
        std::vector<uint16_t> got_d(nb, 0xDDDD);
        cpu_repack_q6k(raw.data(), rows, K, ref_c.data(), ref_h.data(), ref_hb.data(), ref_d.data());

        void *d_raw = nullptr, *d_c = nullptr, *d_h = nullptr, *d_hb = nullptr, *d_d = nullptr;
        HIPCK(hipMalloc(&d_raw, raw.size() + raw_align_off));
        HIPCK(hipMalloc(&d_c, got_c.size()));
        HIPCK(hipMalloc(&d_h, got_h.size()));
        HIPCK(hipMalloc(&d_hb, got_hb.size()));
        HIPCK(hipMalloc(&d_d, got_d.size() * 2));
        HIPCK(hipMemcpyAsync(static_cast<uint8_t*>(d_raw) + raw_align_off, raw.data(), raw.size(),
                             hipMemcpyHostToDevice, stream));
        scoria::kq_repack::launch_q6k(static_cast<uint8_t*>(d_raw) + raw_align_off, d_c, d_h, d_hb, d_d, nb, stream);
        HIPCK(hipMemcpyAsync(got_c.data(), d_c, got_c.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipMemcpyAsync(got_h.data(), d_h, got_h.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipMemcpyAsync(got_hb.data(), d_hb, got_hb.size(), hipMemcpyDeviceToHost, stream));
        HIPCK(hipMemcpyAsync(got_d.data(), d_d, got_d.size() * 2, hipMemcpyDeviceToHost, stream));
        HIPCK(hipStreamSynchronize(stream));
        HIPCK(hipGetLastError());
        check_eq(label, "codes", got_c.data(), ref_c.data(), ref_c.size());
        check_eq(label, "hdr", got_h.data(), ref_h.data(), ref_h.size());
        check_eq(label, "hbits", got_hb.data(), ref_hb.data(), ref_hb.size());
        check_eq(label, "d", got_d.data(), ref_d.data(), ref_d.size() * 2);
        HIPCK(hipFree(d_raw)); HIPCK(hipFree(d_c)); HIPCK(hipFree(d_h)); HIPCK(hipFree(d_hb)); HIPCK(hipFree(d_d));
    }
}

void test_q8_case(std::mt19937& rng, size_t rows, size_t width, size_t raw_align_off, hipStream_t stream) {
    char label[128];
    std::snprintf(label, sizeof(label), "Q8_0_SOA(rows=%zu,K=%zu,off=%zu)", rows, width, raw_align_off);
    const size_t n_blk = rows * (width / 32);
    std::vector<uint8_t> raw(n_blk * 34);
    fill_random(raw, rng);
    std::vector<int8_t> ref_c(rows * width), got_c(rows * width, (int8_t)0xAA);
    std::vector<uint16_t> ref_s(n_blk), got_s(n_blk, 0xBBBB);
    scoria::nano_repack_q8_0_soa(raw.data(), rows, width, ref_c.data(), ref_s.data());

    void *d_raw = nullptr, *d_c = nullptr, *d_s = nullptr;
    HIPCK(hipMalloc(&d_raw, raw.size() + raw_align_off));
    HIPCK(hipMalloc(&d_c, got_c.size()));
    HIPCK(hipMalloc(&d_s, got_s.size() * 2));
    HIPCK(hipMemcpyAsync(static_cast<uint8_t*>(d_raw) + raw_align_off, raw.data(), raw.size(),
                         hipMemcpyHostToDevice, stream));
    scoria::kq_repack::launch_q8_0_soa(static_cast<uint8_t*>(d_raw) + raw_align_off, rows, width,
                                       static_cast<int8_t*>(d_c), static_cast<uint16_t*>(d_s), stream);
    HIPCK(hipMemcpyAsync(got_c.data(), d_c, got_c.size(), hipMemcpyDeviceToHost, stream));
    HIPCK(hipMemcpyAsync(got_s.data(), d_s, got_s.size() * 2, hipMemcpyDeviceToHost, stream));
    HIPCK(hipStreamSynchronize(stream));
    HIPCK(hipGetLastError());
    check_eq(label, "codes", got_c.data(), ref_c.data(), ref_c.size());
    check_eq(label, "scales", got_s.data(), ref_s.data(), ref_s.size() * 2);
    HIPCK(hipFree(d_raw)); HIPCK(hipFree(d_c)); HIPCK(hipFree(d_s));
}

void bench_kernels(hipStream_t stream) {
    constexpr size_t kRows = 16384;
    constexpr int kK = 4096;
    constexpr size_t nb = kRows * (kK / 256);
    constexpr int iters = 20;
    hipEvent_t e0, e1;
    HIPCK(hipEventCreate(&e0));
    HIPCK(hipEventCreate(&e1));

    auto run_bw = [&](const char* name, size_t bytes_one_way, auto&& launch_fn) {
        launch_fn();
        HIPCK(hipStreamSynchronize(stream));
        HIPCK(hipEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) launch_fn();
        HIPCK(hipEventRecord(e1, stream));
        HIPCK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIPCK(hipEventElapsedTime(&ms, e0, e1));
        double gbps = (2.0 * bytes_one_way * iters / 1e9) / (ms / 1e3);
        printf("  %-10s %.1f MiB: %.3f ms/iter (%.1f GB/s R+W)\n",
               name, bytes_one_way / (1024.0 * 1024.0), ms / iters, gbps);
    };

    void *d_raw = nullptr, *d_c = nullptr, *d_h = nullptr, *d_hb = nullptr, *d_d = nullptr, *d_s = nullptr;
    const size_t max_raw = std::max(nb * 210, kRows * (kK / 32) * 34);
    HIPCK(hipMalloc(&d_raw, max_raw));
    HIPCK(hipMalloc(&d_c, kRows * kK));
    HIPCK(hipMalloc(&d_h, nb * 16));
    HIPCK(hipMalloc(&d_hb, nb * 64));
    HIPCK(hipMalloc(&d_d, nb * 2));
    HIPCK(hipMalloc(&d_s, kRows * (kK / 32) * 2));

    run_bw("Q4_K", nb * 144, [&] { scoria::kq_repack::launch_q4k(d_raw, d_c, d_h, nb, stream); });
    run_bw("Q5_K", nb * 176, [&] { scoria::kq_repack::launch_q5k(d_raw, d_c, d_h, d_hb, nb, stream); });
    run_bw("Q6_K", nb * 210, [&] { scoria::kq_repack::launch_q6k(d_raw, d_c, d_h, d_hb, d_d, nb, stream); });
    run_bw("Q8_0_SOA", kRows * (kK / 32) * 34, [&] {
        scoria::kq_repack::launch_q8_0_soa(d_raw, kRows, kK,
                                           static_cast<int8_t*>(d_c), static_cast<uint16_t*>(d_s), stream);
    });

    HIPCK(hipFree(d_raw)); HIPCK(hipFree(d_c)); HIPCK(hipFree(d_h));
    HIPCK(hipFree(d_hb)); HIPCK(hipFree(d_d)); HIPCK(hipFree(d_s));
    HIPCK(hipEventDestroy(e0));
    HIPCK(hipEventDestroy(e1));
}

}  // namespace

int main() {
    std::mt19937 rng(0x5C081A17u);
    hipStream_t stream = nullptr;
    HIPCK(hipStreamCreate(&stream));

    const std::pair<size_t, int> kq_cases[] = {
        {1, 256}, {3, 256}, {15, 256}, {16, 256}, {17, 768},
        {31, 4352}, {33, 512}, {255, 512}, {257, 4096}, {1023, 256},
    };
    int checks = 0;
    for (auto [rows, K] : kq_cases) {
        test_kq_case(rng, rows, K, 0, stream);
        checks += 3;
    }
    // Verify unaligned-input byte-safe fallback path
    test_kq_case(rng, 19, 768, 1, stream);
    test_kq_case(rng, 19, 768, 3, stream);
    checks += 6;

    const std::pair<size_t, size_t> q8_cases[] = {
        {1, 32}, {3, 96}, {17, 160}, {31, 3200}, {33, 3072},
        {255, 3072}, {257, 4096}, {1023, 64},
    };
    for (auto [rows, K] : q8_cases) {
        test_q8_case(rng, rows, K, 0, stream);
        ++checks;
    }
    test_q8_case(rng, 19, 3072, 1, stream);
    ++checks;

    printf("PASS test_kq_repack: %d/%d cases bitwise identical (0-byte diff)\n", checks, checks);
    bench_kernels(stream);
    HIPCK(hipStreamDestroy(stream));
    return 0;
}
