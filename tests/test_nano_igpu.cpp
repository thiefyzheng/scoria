#include "nano_cpu.h"
#include "vision/vulkan.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

// Exercise scalar decode and grouped prompt misses across a dispatch boundary.
int main() {
    VulkanVision gpu;
    std::mt19937 rng(37);
    constexpr int experts = 4, rows = 12, topk = 3, n = rows * topk;
    std::vector<uint8_t> up(experts * 1671168), down(up.size());
    for (auto *bank : {&up, &down})
        for (size_t j = 0; j < bank->size(); ++j)
            (*bank)[j] = j % 17 ? uint8_t(rng()) : 119 + rng()%3;
    std::vector<float> x(rows*768), weights(n), scratch(n*(4096+768)), ref(x.size()), out(x.size());
    for (auto &v : x) v = std::uniform_real_distribution<float>(-1,1)(rng);
    int ids[n], routes[n];
    for (int j = 0; j < n; ++j) {
        weights[j] = 0.1f * (1+j%topk);
        ids[j] = j%experts;
        routes[j] = j;
    }
    std::sort(routes, routes+n, [&](int a, int b) { return ids[a] < ids[b]; });
    for (int m : {1, rows}) {
        if (m == 1)
            scoria::nano_cpu_moe_avx2(up.data(), down.data(), x.data(), ids, weights.data(),
                                      topk, 4, scratch.data(), ref.data());
        else
            scoria::nano_cpu_prefill(up.data(), down.data(), x.data(), ids, weights.data(),
                                     routes, n, rows, topk, 4, scratch.data(), ref.data());
        gpu.nano_moe(up.data(), down.data(), x.data(), ids, weights.data(),
                     m == 1 ? nullptr : routes, m*topk, m, topk, out.data());
        double err = 0, norm = 0;
        for (int j = 0; j < m*768; ++j) {
            err += std::pow(ref[j]-out[j], 2);
            norm += ref[j]*ref[j];
        }
        printf("%d rows relative RMS error %.7g\n", m, std::sqrt(err/norm));
        if (!(err < 1e-8 * norm)) throw std::runtime_error("Nano Vulkan mismatch");
    }
}
