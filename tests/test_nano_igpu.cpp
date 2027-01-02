#include "nano_hybrid.h"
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
    // Leave rows without misses and mix CPU/iGPU routes within other rows.
    int count = 0;
    for (int j=0; j<n; ++j) if (routes[j] >= 2*topk) routes[count++] = routes[j];
    scoria::nano_cpu_prefill(up.data(),down.data(),x.data(),ids,weights.data(),routes,count,
                             rows,topk,4,scratch.data(),ref.data());
    for (int pct : {1,30,50,99}) {
        std::fill(out.begin(),out.end(),-1.f);
        int sent = scoria::nano_hybrid_prefill(gpu,pct,up.data(),down.data(),x.data(),ids,
                weights.data(),routes,count,rows,topk,4,scratch.data(),out.data());
        if ((pct == 1) != (sent == 0) || sent > count*pct/100)
            throw std::runtime_error("hybrid route budget mismatch");
        double err = 0, norm = 0;
        for (size_t j=0; j<out.size(); ++j) {
            err += std::pow(ref[j]-out[j],2);
            norm += ref[j]*ref[j];
        }
        printf("hybrid %d/%d routes on iGPU, relative RMS error %.7g\n",sent,count,std::sqrt(err/norm));
        if (!(err < 1e-8*norm) || (!sent && ref != out)) throw std::runtime_error("hybrid mismatch");
    }
    // High budgets still leave singletons on CPU and never split one expert.
    for (int j = 0; j < experts; ++j) routes[j] = j;
    for (int count : {experts, experts + 2}) {
        if (count > experts) {
            routes[4] = 7;
            routes[5] = 11;
        }
        int sent = scoria::nano_hybrid_prefill(gpu, 99, up.data(), down.data(), x.data(), ids,
                weights.data(), routes, count, rows, topk, 4, scratch.data(), out.data());
        if (sent != (count == experts ? 0 : 3)) throw std::runtime_error("hybrid group split");
    }
}
