// Dense i8g64 GEMV on real pack tensors vs a double-precision CPU reference on the same codes; reports bandwidth.
// usage: test_gemv PACK
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "kernels/gemv.h"
#include "pack.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using namespace scoria;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_gemv PACK\n"); return 2; }
    Pack pk(argv[1]);
    const std::vector<std::string> names = {"lm_head.weight", "layers.3.self_attn.q_proj.weight",
                                            "layers.0.linear_attn.in_proj_qkv.weight", "layers.0.linear_attn.out_proj.weight",
                                            "layers.0.mlp.shared_expert.down_proj.weight", "layers.0.mlp.shared_expert.gate_proj.weight", "layers.3.self_attn.o_proj.weight",
                                            "layers.0.attn_hyper_connection.input_mix_weight_up.weight"};
    pk.upload([&](const Tensor& t) { for (auto& n : names) if (t.name == n) return true; return false; });
    bool ok = true;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (auto& n : names) {
        const Tensor& t = pk.t(n);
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
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
