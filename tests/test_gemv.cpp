// Dense i8g64 & q6g32 GEMV on real pack tensors (and synthetic q6g32 lm_head) vs double-precision CPU reference; reports bandwidth.
// usage: test_gemv PACK | test_gemv --q6
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/gemv.h"
#include "kernels/gemv_m.h"
#include "pack.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using namespace scoria;

static bool run_q6g32_test(const char* label, const uint8_t* c_host, const uint8_t* h_host, const uint16_t* s_host,
                           const uint8_t* C, const uint8_t* H, const __half* Sd, int N, int K, std::mt19937& rng) {
    constexpr int M = 4;
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t)M * K);
    for (auto& v : x) v = nd(rng);
    std::vector<double> ref((size_t)M * N, 0.0);
    for (int r = 0; r < N; ++r) {
        const uint8_t* cr = c_host + (size_t)r * (K / 2);
        const uint8_t* hr = h_host + (size_t)r * (K / 4);
        const uint16_t* sr = s_host + (size_t)r * (K / 32);
        for (int g = 0; g < K / 32; ++g) {
            const double sc = (double)*reinterpret_cast<const _Float16*>(&sr[g]);
            double a[M] = {};
            for (int j = 0; j < 32; ++j) {
                const int k = g * 32 + j;
                const int lo = (k & 1) ? (cr[k >> 1] >> 4) : (cr[k >> 1] & 15);
                const int hi = (hr[k >> 2] >> (2 * (k & 3))) & 3;
                const double w = (double)((lo | (hi << 4)) - 32);
                for (int m = 0; m < M; ++m) a[m] += w * (double)x[(size_t)m * K + k];
            }
            for (int m = 0; m < M; ++m) ref[(size_t)m * N + r] += a[m] * sc;
        }
    }
    float *dx, *dy;
    CK(hipMalloc(&dx, (size_t)M * K * 4));
    CK(hipMalloc(&dy, (size_t)M * N * 4));
    CK(hipMemcpy(dx, x.data(), (size_t)M * K * 4, hipMemcpyHostToDevice));
    bool ok = true;
    const double bytes = (double)N * (K / 2) + (double)N * (K / 4) + (double)N * (K / 32) * 2;
    const char* vn[] = {"q6g RPW2", "q6k RPW2", "q6k RPW4", "q6k RPW1", "q6k RPW1 WPB4", "q6k_m M4 RPW2"};
    std::vector<float> y_m1(N);
    for (int variant = 0; variant < 6; ++variant) {
        auto run = [&] {
            constexpr int RPW = 2;
            if (variant == 0) { gemv::q6g<RPW, true><<<(N + 8 * RPW - 1) / (8 * RPW), 256>>>(C, H, Sd, dx, dy, N, K); return; }
#define DISP6(KK) if (K == KK) { \
            if (variant == 1) gemv::q6k<KK, 2><<<(N + 15) / 16, 256>>>(C, H, Sd, dx, dy, N); \
            if (variant == 2) gemv::q6k<KK, 4><<<(N + 31) / 32, 256>>>(C, H, Sd, dx, dy, N); \
            if (variant == 3) gemv::q6k<KK, 1><<<(N + 7) / 8, 256>>>(C, H, Sd, dx, dy, N); \
            if (variant == 4) gemv::q6k<KK, 1, 4><<<(N + 3) / 4, 128>>>(C, H, Sd, dx, dy, N); \
            if (variant == 5) gemv::q6k_m<KK, 2, M><<<(N + 15) / 16, 256>>>(C, H, Sd, dx, K, dy, N, N); \
            return; }
            DISP6(2048) DISP6(4096)
#undef DISP6
            printf("no q6k for K=%d\n", K);
        };
        run();
        CK(hipDeviceSynchronize());
        const int ntok = (variant == 5) ? M : 1;
        std::vector<float> y((size_t)ntok * N);
        CK(hipMemcpy(y.data(), dy, (size_t)ntok * N * 4, hipMemcpyDeviceToHost));
        if (variant == 1) y_m1 = y;
        double num = 0, den = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            num += (y[i] - ref[i]) * (y[i] - ref[i]);
            den += ref[i] * ref[i];
        }
        const double rel = std::sqrt(num / den);
        bool bit_ok = true;
        if (variant == 5) {
            for (int r = 0; r < N; ++r)
                if (y[r] != y_m1[r]) { bit_ok = false; break; }
        }
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        CK(hipEventRecord(a));
        for (int i = 0; i < 50; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
        const double us = ms * 1000 / 50;
        printf("%-50s %-13s %6d x %5d rel %.1e  %7.1f us  %5.0f GB/s%s\n", label, vn[variant], N, K, rel, us,
               bytes / us / 1e3, (variant == 5 && !bit_ok) ? " [M4!=M1]" : "");
        ok &= (rel < 1e-5) && bit_ok;
    }
    CK(hipFree(dx)); CK(hipFree(dy));
    return ok;
}

static bool run_synthetic_q6g32(std::mt19937& rng) {
    const int N = 248320, K = 2048;
    std::vector<uint8_t> codes((size_t)N * (K / 2));
    std::vector<uint8_t> hbits((size_t)N * (K / 4));
    std::vector<uint16_t> scales((size_t)N * (K / 32));
    std::uniform_int_distribution<int> ud(1, 63);
    std::uniform_real_distribution<float> sd(0.005f, 0.05f);
    for (size_t i = 0; i < scales.size(); ++i) {
        _Float16 h = (_Float16)sd(rng);
        std::memcpy(&scales[i], &h, 2);
    }
    for (int r = 0; r < N; ++r) {
        uint8_t* cr = codes.data() + (size_t)r * (K / 2);
        uint8_t* hr = hbits.data() + (size_t)r * (K / 4);
        for (int k = 0; k < K; k += 4) {
            const uint8_t u0 = (uint8_t)ud(rng), u1 = (uint8_t)ud(rng), u2 = (uint8_t)ud(rng), u3 = (uint8_t)ud(rng);
            cr[k >> 1] = (uint8_t)((u0 & 15) | ((u1 & 15) << 4));
            cr[(k >> 1) + 1] = (uint8_t)((u2 & 15) | ((u3 & 15) << 4));
            hr[k >> 2] = (uint8_t)(((u0 >> 4) & 3) | (((u1 >> 4) & 3) << 2) | (((u2 >> 4) & 3) << 4) | (((u3 >> 4) & 3) << 6));
        }
    }
    uint8_t *dc, *dh;
    __half* ds;
    CK(hipMalloc(&dc, codes.size()));
    CK(hipMalloc(&dh, hbits.size()));
    CK(hipMalloc(&ds, scales.size() * 2));
    CK(hipMemcpy(dc, codes.data(), codes.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dh, hbits.data(), hbits.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(ds, scales.data(), scales.size() * 2, hipMemcpyHostToDevice));
    const bool ok = run_q6g32_test("synthetic lm_head (q6g32)", codes.data(), hbits.data(), scales.data(), dc, dh, ds, N, K, rng);
    CK(hipFree(dc)); CK(hipFree(dh)); CK(hipFree(ds));
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_gemv PACK | test_gemv --q6\n"); return 2; }
    std::mt19937 rng(7);
    if (std::string(argv[1]) == "--q6") {
        const bool ok = run_synthetic_q6g32(rng);
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    Pack pk(argv[1]);
    const std::vector<std::string> names = {"lm_head.weight", "layers.3.self_attn.q_proj.weight",
                                            "layers.0.linear_attn.in_proj_qkv.weight", "layers.0.linear_attn.out_proj.weight",
                                            "layers.0.mlp.shared_expert.down_proj.weight", "layers.0.mlp.shared_expert.gate_proj.weight", "layers.3.self_attn.o_proj.weight",
                                            "layers.0.attn_hyper_connection.input_mix_weight_up.weight"};
    pk.upload([&](const Tensor& t) { for (auto& n : names) if (t.name == n) return true; return false; });
    bool ok = true;
    bool tested_q6 = false;
    std::normal_distribution<float> nd;
    for (auto& n : names) {
        const Tensor& t = pk.t(n);
        if (t.enc == "q6g32") {
            ok &= run_q6g32_test(n.c_str(), t.part("codes").host, t.part("hbits").host,
                                 (const uint16_t*)t.part("scales").host,
                                 (const uint8_t*)t.part("codes").dev, (const uint8_t*)t.part("hbits").dev,
                                 (const __half*)t.part("scales").dev, (int)t.shape[0], (int)t.shape[1], rng);
            tested_q6 = true;
            continue;
        }
        if (t.enc != "i8g64") { printf("%s: enc %s, skipped\n", n.c_str(), t.enc.c_str()); continue; }
        const int N = t.shape[0], K = t.shape[1];
        std::vector<float> x(K);
        for (auto& v : x) v = nd(rng);
        const int8_t* c = (const int8_t*)t.part("codes").host;
        const uint16_t* s = (const uint16_t*)t.part("scales").host;
        std::vector<double> ref(N);
        for (int r = 0; r < N; ++r) {
            double a = 0;
            for (int k = 0; k < K; ++k) a += (double)c[(size_t)r * K + k] * (double)*(const _Float16*)&s[(size_t)r * (K / 64) + k / 64] * x[k];
            ref[r] = a;
        }
        float *dx, *dy;
        CK(hipMalloc(&dx, K * 4)); CK(hipMalloc(&dy, N * 4));
        CK(hipMemcpy(dx, x.data(), K * 4, hipMemcpyHostToDevice));
        const int8_t* C = (const int8_t*)t.part("codes").dev;
        const __half* Sd = (const __half*)t.part("scales").dev;
        for (int variant = 0; variant < 5; ++variant) {
        const char* vn[] = {"i8g RPW2", "i8k RPW2", "i8k RPW4", "i8k RPW1", "i8k RPW1 WPB4"};
        auto run = [&] {
            constexpr int RPW = 2;
            if (variant == 0) { gemv::i8g<64, RPW, true><<<(N + 8 * RPW - 1) / (8 * RPW), 256>>>(C, Sd, dx, dy, N, K); return; }
#define DISP(KK) if (K == KK) { \
            if (variant == 1) gemv::i8k<KK, 2><<<(N + 15) / 16, 256>>>(C, Sd, dx, dy, N); \
            if (variant == 2) gemv::i8k<KK, 4><<<(N + 31) / 32, 256>>>(C, Sd, dx, dy, N); \
            if (variant == 3) gemv::i8k<KK, 1><<<(N + 7) / 8, 256>>>(C, Sd, dx, dy, N); \
            if (variant == 4) gemv::i8k<KK, 1, 4><<<(N + 3) / 4, 128>>>(C, Sd, dx, dy, N); return; }
            DISP(256) DISP(512) DISP(2048) DISP(4096) DISP(8192)
            printf("no i8k for K=%d\n", K);
        };
        run();
        CK(hipDeviceSynchronize());
        std::vector<float> y(N);
        CK(hipMemcpy(y.data(), dy, N * 4, hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (int r = 0; r < N; ++r) { num += (y[r] - ref[r]) * (y[r] - ref[r]); den += ref[r] * ref[r]; }
        const double rel = std::sqrt(num / den);
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        CK(hipEventRecord(a));
        for (int i = 0; i < 50; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1000 / 50, bytes = (double)N * K + (double)N * (K / 64) * 2;
        printf("%-50s %-13s %6d x %5d rel %.1e  %7.1f us  %5.0f GB/s\n", n.c_str(), vn[variant], N, K, rel, us, bytes / us / 1e3);
        ok &= rel < 1e-5;
        }
        CK(hipFree(dx)); CK(hipFree(dy));
    }
    if (!tested_q6) ok &= run_synthetic_q6g32(rng);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
