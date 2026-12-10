// Unit test + microbenchmark for prefill WMMA GEMMs (i8g64, i8g64_t, bf16) on gfx1100.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/gemm_pf.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

template <class T> static T* dcopy(const std::vector<T>& v) {
    T* p; CK(hipMalloc(&p, v.size() * sizeof(T)));
    CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

static double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double df = a[i] - b[i];
        n += df * df; d += b[i] * b[i];
    }
    return std::sqrt(n / std::max(d, 1e-30));
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::uniform_int_distribution<int> ui(-127, 127);

    // 1. Test gemm_i8g64 with non-multiple M=96, N=300, K=256
    {
        const int M = 96, N = 300, K = 256;
        std::vector<float> X(M * K);
        std::vector<int8_t> W(N * K);
        std::vector<__half> S(N * (K / 64));
        for (auto& x : X) x = uf(rng);
        for (auto& w : W) w = (int8_t)ui(rng);
        for (auto& s : S) s = __float2half(0.01f + 0.05f * std::fabs(uf(rng)));
        std::vector<double> ref(M * N, 0.0);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += (double)X[m * K + k] * (double)W[n * K + k] * (double)__half2float(S[n * (K / 64) + k / 64]);
                ref[m * N + n] = a;
            }
        float* dX = dcopy(X);
        int8_t* dW = dcopy(W);
        __half* dS = dcopy(S);
        float* dY; CK(hipMalloc(&dY, M * N * 4));
        scoria::pf::gemm_i8g64<<<dim3((N + 63) / 64, (M + 127) / 128), 256>>>(dW, dS, dX, K, dY, N, M, N, K);
        CK(hipDeviceSynchronize());
        std::vector<float> Y(M * N);
        CK(hipMemcpy(Y.data(), dY, M * N * 4, hipMemcpyDeviceToHost));
        double e = rel_err(Y, ref);
        printf("gemm_i8g64 (M=%d N=%d K=%d): rel_err=%.2e %s\n", M, N, K, e, e < 2e-3 ? "PASS" : "FAIL");
        if (e >= 2e-3) return 1;
        CK(hipFree(dX)); CK(hipFree(dW)); CK(hipFree(dS)); CK(hipFree(dY));
    }

    // 2. Test gemm_i8g64_t (M=96, N=260, Np=272, K=512)
    {
        const int M = 96, N = 260, Np = 272, K = 512;
        std::vector<float> X(M * K);
        std::vector<int8_t> Wt(K * Np);
        std::vector<__half> St((K / 64) * Np);
        for (auto& x : X) x = uf(rng);
        for (auto& w : Wt) w = (int8_t)ui(rng);
        for (auto& s : St) s = __float2half(0.01f + 0.05f * std::fabs(uf(rng)));
        std::vector<double> ref(M * N, 0.0);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += (double)X[m * K + k] * (double)Wt[k * Np + n] * (double)__half2float(St[(k / 64) * Np + n]);
                ref[m * N + n] = a * 0.25;
            }
        float* dX = dcopy(X);
        int8_t* dW = dcopy(Wt);
        __half* dS = dcopy(St);
        float* dY; CK(hipMalloc(&dY, M * N * 4));
        scoria::pf::gemm_i8g64_t<<<dim3((N + 31) / 32, (M + 63) / 64), 128>>>(dW, dS, Np, dX, K, dY, N, M, N, K, 0.25f);
        CK(hipDeviceSynchronize());
        std::vector<float> Y(M * N);
        CK(hipMemcpy(Y.data(), dY, M * N * 4, hipMemcpyDeviceToHost));
        double e = rel_err(Y, ref);
        printf("gemm_i8g64_t (M=%d N=%d K=%d): rel_err=%.2e %s\n", M, N, K, e, e < 2e-3 ? "PASS" : "FAIL");
        if (e >= 2e-3) return 1;
        CK(hipFree(dX)); CK(hipFree(dW)); CK(hipFree(dS)); CK(hipFree(dY));
    }

    // 3. Test gemm_bf16 (M=96, N=256, K=2048)
    {
        const int M = 96, N = 256, K = 2048;
        std::vector<float> X(M * K);
        std::vector<uint16_t> W(N * K);
        for (auto& x : X) x = uf(rng);
        for (auto& w : W) { float f = uf(rng); uint32_t u; memcpy(&u, &f, 4); w = (uint16_t)(u >> 16); }
        std::vector<double> ref(M * N, 0.0);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = (uint32_t)W[n * K + k] << 16; float wf; memcpy(&wf, &u, 4);
                    a += (double)X[m * K + k] * wf;
                }
                ref[m * N + n] = a;
            }
        float* dX = dcopy(X);
        uint16_t* dW = dcopy(W);
        float* dY; CK(hipMalloc(&dY, M * N * 4));
        scoria::pf::gemm_bf16<<<dim3((N + 31) / 32, (M + 31) / 32), 128>>>(dW, dX, K, dY, N, M, N, K);
        CK(hipDeviceSynchronize());
        std::vector<float> Y(M * N);
        CK(hipMemcpy(Y.data(), dY, M * N * 4, hipMemcpyDeviceToHost));
        double e = rel_err(Y, ref);
        printf("gemm_bf16 (M=%d N=%d K=%d): rel_err=%.2e %s\n", M, N, K, e, e < 2e-3 ? "PASS" : "FAIL");
        if (e >= 2e-3) return 1;
        CK(hipFree(dX)); CK(hipFree(dW)); CK(hipFree(dY));
    }

    // 4. Microbenchmark: qkvz shape (M=256, N=12288, K=2048)
    {
        const int M = 256, N = 12288, K = 2048;
        float *dX, *dY; int8_t* dW; __half* dS;
        CK(hipMalloc(&dX, (size_t)M * K * 4));
        CK(hipMalloc(&dY, (size_t)M * N * 4));
        CK(hipMalloc(&dW, (size_t)N * K));
        CK(hipMalloc(&dS, (size_t)N * (K / 64) * 2));
        CK(hipMemset(dX, 0, (size_t)M * K * 4));
        CK(hipMemset(dW, 1, (size_t)N * K));
        CK(hipMemset(dS, 0, (size_t)N * (K / 64) * 2));
        for (int i = 0; i < 5; ++i)
            scoria::pf::gemm_i8g64<<<dim3((N + 63) / 64, (M + 127) / 128), 256>>>(dW, dS, dX, K, dY, N, M, N, K);
        hipEvent_t t0, t1; CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1));
        CK(hipEventRecord(t0));
        for (int i = 0; i < 50; ++i)
            scoria::pf::gemm_i8g64<<<dim3((N + 63) / 64, (M + 127) / 128), 256>>>(dW, dS, dX, K, dY, N, M, N, K);
        CK(hipEventRecord(t1)); CK(hipEventSynchronize(t1));
        float ms; CK(hipEventElapsedTime(&ms, t0, t1));
        double us = ms * 1000.0 / 50.0;
        double tflops = (2.0 * M * N * K) / (us * 1e6);
        printf("bench i8g64 (f16 wmma) M=256 N=12288 K=2048: %.1f us (%.1f TFLOPS)\n", us, tflops);
        CK(hipFree(dX)); CK(hipFree(dY)); CK(hipFree(dW)); CK(hipFree(dS));
    }
    return 0;
}
