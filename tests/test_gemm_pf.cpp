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

    // 3b. hc_down_pf + hc_up_mix_pf correctness vs CPU f64 reference
    {
        const int M = 70, K = 8192, Np = 272, NE = 2048;
        std::vector<float> Xn((size_t)M * K);
        std::vector<int8_t> Wt((size_t)K * Np), Wu((size_t)K * 256);
        std::vector<__half> St((size_t)(K / 64) * Np), Su((size_t)K * 4);
        for (auto& v : Xn) v = uf(rng) * 0.2f;
        for (auto& v : Wt) v = (int8_t)ui(rng);
        for (auto& v : Wu) v = (int8_t)ui(rng);
        for (auto& v : St) v = __float2half(0.005f + 0.01f * fabsf(uf(rng)));
        for (auto& v : Su) v = __float2half(0.005f + 0.01f * fabsf(uf(rng)));

        std::vector<double> ref_lo((size_t)M * 256), ref_inj((size_t)M * 4), ref_mix((size_t)M * NE, 0.0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < 260; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k)
                    a += (double)Xn[(size_t)m * K + k] * (double)Wt[(size_t)k * Np + n] * __half2float(St[(size_t)(k >> 6) * Np + n]);
                double v = a * 0.25;
                if (n < 256) ref_lo[(size_t)m * 256 + n] = v / (1.0 + exp(-v));
                else ref_inj[(size_t)m * 4 + (n - 256)] = 2.0 / (1.0 + exp(-v));
            }
            for (int s = 0; s < 4; ++s)
                for (int i = 0; i < NE; ++i) {
                    int gn = s * NE + i;
                    double g = 0;
                    for (int k = 0; k < 256; ++k)
                        g += ref_lo[(size_t)m * 256 + k] * (double)Wu[(size_t)gn * 256 + k] * __half2float(Su[(size_t)gn * 4 + (k >> 6)]);
                    ref_mix[(size_t)m * NE + i] += 0.25 * (double)Xn[(size_t)m * K + gn] / (1.0 + exp(-g));
                }
        }
        std::vector<__half> Xn_h(Xn.size());
        for (size_t i = 0; i < Xn.size(); ++i) Xn_h[i] = __float2half(Xn[i]);
        __half* dXn = dcopy(Xn_h);
        int8_t *dWt = dcopy(Wt), *dWu = dcopy(Wu);
        __half *dSt = dcopy(St), *dSu = dcopy(Su);
        float *dLo, *dInj, *dMix;
        CK(hipMalloc(&dLo, (size_t)M * 256 * 4));
        CK(hipMalloc(&dInj, (size_t)M * 4 * 4));
        CK(hipMalloc(&dMix, (size_t)M * NE * 4));
        scoria::pf::hc_down_pf<<<dim3((260 + 31) / 32, (M + 31) / 32), 128>>>(dWt, dSt, dXn, dLo, dInj, M, true);
        scoria::pf::hc_up_mix_pf<<<dim3(NE / 64, (M + 127) / 128), 256>>>(dWu, dSu, dLo, dXn, dMix, M);
        CK(hipDeviceSynchronize());
        std::vector<float> hLo((size_t)M * 256), hInj((size_t)M * 4), hMix((size_t)M * NE);
        CK(hipMemcpy(hLo.data(), dLo, hLo.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hInj.data(), dInj, hInj.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hMix.data(), dMix, hMix.size() * 4, hipMemcpyDeviceToHost));
        double e_lo = rel_err(hLo, ref_lo), e_inj = rel_err(hInj, ref_inj), e_mix = rel_err(hMix, ref_mix);
        printf("hc_down_pf+up_mix (M=%d): lo=%.2e inj=%.2e mix=%.2e %s\n", M, e_lo, e_inj, e_mix,
               (e_lo < 2e-3 && e_inj < 2e-3 && e_mix < 2e-3) ? "PASS" : "FAIL");
        if (e_lo >= 2e-3 || e_inj >= 2e-3 || e_mix >= 2e-3) return 1;
        CK(hipFree(dXn)); CK(hipFree(dWt)); CK(hipFree(dWu)); CK(hipFree(dSt)); CK(hipFree(dSu));
        CK(hipFree(dLo)); CK(hipFree(dInj)); CK(hipFree(dMix));
    }

    // 4. Microbenchmark: qkvz shape (M=256 and M=1024, N=12288, K=2048)
    for (int M : {256, 1024}) {
        const int N = 12288, K = 2048;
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
        printf("bench i8g64 (f16 wmma) M=%4d N=12288 K=2048: %.1f us (%.1f TFLOPS)\n", M, us, tflops);
        CK(hipEventDestroy(t0)); CK(hipEventDestroy(t1));
        CK(hipFree(dX)); CK(hipFree(dY)); CK(hipFree(dW)); CK(hipFree(dS));
    }

    // 5. Microbenchmark: hc_down_pf and hc_up_mix_pf at M=1024 (80x per chunk!)
    {
        const int M = 1024;
        __half *dXn;
        float *dLo, *dInj, *dMix;
        int8_t *dWt, *dWu; __half *dSt, *dSu;
        CK(hipMalloc(&dXn,  (size_t)M * 8192 * 2));
        CK(hipMalloc(&dLo,  (size_t)M * 256 * 4));
        CK(hipMalloc(&dInj, (size_t)M * 4 * 4));
        CK(hipMalloc(&dMix, (size_t)M * 2048 * 4));
        CK(hipMalloc(&dWt,  (size_t)8192 * 272));
        CK(hipMalloc(&dSt,  (size_t)128 * 272 * 2));
        CK(hipMalloc(&dWu,  (size_t)8192 * 256));
        CK(hipMalloc(&dSu,  (size_t)8192 * 4 * 2));
        CK(hipMemset(dXn, 0, (size_t)M * 8192 * 2));
        CK(hipMemset(dLo, 0, (size_t)M * 256 * 4));
        CK(hipMemset(dWt, 1, (size_t)8192 * 272));
        CK(hipMemset(dSt, 0, (size_t)128 * 272 * 2));
        CK(hipMemset(dWu, 1, (size_t)8192 * 256));
        CK(hipMemset(dSu, 0, (size_t)8192 * 4 * 2));
        for (int i = 0; i < 5; ++i) {
            scoria::pf::hc_down_pf<<<dim3((260 + 31) / 32, (M + 31) / 32), 128>>>(dWt, dSt, dXn, dLo, dInj, M, true);
            scoria::pf::hc_up_mix_pf<<<dim3(2048 / 64, (M + 127) / 128), 256>>>(dWu, dSu, dLo, dXn, dMix, M);
        }
        hipEvent_t t0, t1, t2; CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1)); CK(hipEventCreate(&t2));
        CK(hipEventRecord(t0));
        for (int i = 0; i < 50; ++i)
            scoria::pf::hc_down_pf<<<dim3((260 + 31) / 32, (M + 31) / 32), 128>>>(dWt, dSt, dXn, dLo, dInj, M, true);
        CK(hipEventRecord(t1));
        for (int i = 0; i < 50; ++i)
            scoria::pf::hc_up_mix_pf<<<dim3(2048 / 64, (M + 127) / 128), 256>>>(dWu, dSu, dLo, dXn, dMix, M);
        CK(hipEventRecord(t2)); CK(hipEventSynchronize(t2));
        float ms_d = 0, ms_u = 0;
        CK(hipEventElapsedTime(&ms_d, t0, t1));
        CK(hipEventElapsedTime(&ms_u, t1, t2));
        printf("bench hc_down_pf   M=1024: %.1f us (80x = %.2f ms)\n", ms_d * 1000.0 / 50.0, ms_d * 80.0 / 50.0);
        printf("bench hc_up_mix_pf M=1024: %.1f us (80x = %.2f ms)\n", ms_u * 1000.0 / 50.0, ms_u * 80.0 / 50.0);
        CK(hipEventDestroy(t0)); CK(hipEventDestroy(t1)); CK(hipEventDestroy(t2));
        CK(hipFree(dXn)); CK(hipFree(dLo)); CK(hipFree(dInj)); CK(hipFree(dMix));
        CK(hipFree(dWt)); CK(hipFree(dSt)); CK(hipFree(dWu)); CK(hipFree(dSu));
    }
    return 0;
}
