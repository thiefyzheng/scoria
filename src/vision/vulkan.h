#pragma once
#include <memory>
#include <cstdint>
struct VulkanVision {
    struct Impl;
    std::unique_ptr<Impl> impl;
    VulkanVision();
    ~VulkanVision();
    bool attention(const float *q, const float *k, const float *v, float *out, int tokens, int heads,
                   int dim);
    // Weight address identifies an immutable matrix for the encoder lifetime.
    void linear(const float *x, const void *w, bool bf16, float *out, int m, int n, int k,
                const float *bias = nullptr, const float *residual = nullptr, const void *key = nullptr);
};
