// Compare the optimized gfx1100 Q4_K paths against the generic kernels.
// No GGUF required. Exercise non-tile-aligned output sizes and strides.
#include "kernels/glimmer.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace scoria::glimmer;

#define CHECK(call) do { auto err = (call); if (err != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); return 1; } } while (0)

int main() {
    constexpr int K = 6656, N = 139, M = 257, xs = K + 16, ys = N + 5;
    std::mt19937 rng(42);
    std::vector<uint8_t> codes(N * K / 2), headers(N * K / 16);
    for (auto& b : codes) b = rng();
    for (auto& b : headers) b = rng();
    for (size_t i = 0; i < headers.size(); i += 16) {
        headers[i + 1] = 0x18;
        headers[i + 3] = 0x1c;
    }
    std::vector<float> input(M * xs), ref(M * ys), output(M * ys);
    for (float& x : input) x = std::uniform_real_distribution<float>(-1, 1)(rng);

    uint8_t *c, *h;
    float *x, *y, *sums;
    _Float16* packed;
    CHECK(hipMalloc(&c, codes.size()));
    CHECK(hipMalloc(&h, headers.size()));
    CHECK(hipMalloc(&x, input.size() * sizeof(float)));
    CHECK(hipMalloc(&y, output.size() * sizeof(float)));
    CHECK(hipMalloc(&packed, M * K * sizeof(_Float16)));
    CHECK(hipMalloc(&sums, K / 32 * sizeof(float)));
    CHECK(hipMemcpy(c, codes.data(), codes.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(h, headers.data(), headers.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
    Mat mat{c, h, nullptr, nullptr, N, K, MF_Q4K};
    auto* pairs = reinterpret_cast<h2_t*>(packed);
    for (int rows : {1, 64, 127, 128, 129, 256, M}) {
        for (int fast : {0, 1}) {
            CHECK(hipMemset(y, 0, output.size() * sizeof(float)));
            if (rows == 1) {
                prep_x_h2<<<(K / 32 + 7) / 8, 256>>>(x, pairs, sums, K);
                if (fast) launch_gemv(mat, pairs, sums, y, nullptr);
                else gemv_mat<MF_Q4K><<<(N + 15) / 16, 256>>>(mat, pairs, sums, y);
            } else {
                launch_gemm(mat, x, xs, y, ys, rows, nullptr, fast ? packed : nullptr);
            }
            CHECK(hipGetLastError());
            CHECK(hipMemcpy((fast ? output : ref).data(), y, output.size() * sizeof(float), hipMemcpyDeviceToHost));
        }
        if (ref != output || !std::isfinite(output[0]) || output[0] == 0.f) {
            std::fprintf(stderr, "Q4_K mismatch with %d rows\n", rows);
            return 1;
        }
    }
    CHECK(hipFree(sums));
    CHECK(hipFree(packed));
    CHECK(hipFree(y));
    CHECK(hipFree(x));
    CHECK(hipFree(h));
    CHECK(hipFree(c));
    std::puts("Glimmer Q4_K decode and prefill match the reference kernels");
}
