#include "vision/vulkan.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using Vec = std::vector<float>;
static void check(const Vec &out, const Vec &ref, double tolerance) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        diff += std::pow(out[i] - ref[i], 2);
        norm += ref[i] * ref[i];
    }
    double rel = std::sqrt(diff / norm);
    printf("relative RMS error %.7g\n", rel);
    if (rel >= tolerance) {
        size_t m = 0;
        for (size_t i = 0; i < ref.size(); i++)
            if (fabs(out[i] - ref[i]) > fabs(out[m] - ref[m]))
                m = i;
        fprintf(stderr, "worst %zu %g vs %g\n", m, out[m], ref[m]);
    }
    if (!(rel < tolerance))
        throw std::runtime_error("Vulkan numerical mismatch");
}
int main() {
    VulkanVision gpu;
    std::mt19937 gen(55);
    std::normal_distribution<float> normal;
    auto random = [&](size_t n) {
        Vec v(n);
        for (float &a : v)
            a = normal(gen);
        return v;
    };
    constexpr int M = 45, N = 96, K = 128;
    auto x = random(M * K), w = random(N * K), bias = random(N);
    Vec y(M * N, 1), ref = y;
    gpu.linear(x.data(), w.data(), false, y.data(), M, N, K, bias.data(), y.data());
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            ref[r * N + c] += bias[c];
            for (int i = 0; i < K; i++)
                ref[r * N + c] += x[r * K + i] * w[c * K + i];
        }
    check(y, ref, 0.001);
    for (int dim : {96, 128})
        for (int n : {13, 400, 1444, 1536}) {
            int stride = dim * 2;
            auto q = random(n * stride), k = random(n * stride), v = random(n * stride);
            Vec out(n * stride);
            if (!gpu.attention(q.data(), k.data(), v.data(), out.data(), n, 2, dim)) {
                puts("CPU attention fallback");
                return 0;
            }
            Vec expected(n * stride), scores(n);
            for (int i = 0; i < n; i++)
                for (int h = 0; h < 2; h++) {
                    for (int j = 0; j < n; j++) {
                        float dot = 0;
                        for (int d = 0; d < dim; d++)
                            dot += q[i * stride + h * dim + d] * k[j * stride + h * dim + d];
                        scores[j] = dot / std::sqrt(float(dim));
                    }
                    float peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
                    for (float &a : scores)
                        sum += (a = std::exp(a - peak));
                    for (int j = 0; j < n; j++)
                        for (int d = 0; d < dim; d++)
                            expected[i * stride + h * dim + d] +=
                                scores[j] / sum * v[j * stride + h * dim + d];
                }
            check(out, expected, 0.003);
        }
}
