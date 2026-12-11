// Synthetic unit test + microbenchmark for batched QSA sparse attention prefill (qsa_pf.h).
// Tests both FP16 KV (I8=false) and INT8 KV (I8=true) against exact f64 CPU reference,
// and benchmarks M=1024 queries attending to 512 selected groups (2048 tokens) per query.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/qsa_pf.h"

using namespace scoria;

#define HC(x) do { hipError_t e = (x); if (e) { fprintf(stderr, "HIP %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

template <class T> static T* dalloc(size_t n) { T* p = nullptr; HC(hipMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T* dcopy(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    HC(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

static void test_correctness() {
    using namespace qsa;
    constexpr int M = 12, T = 640;  // 160 groups
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::uniform_int_distribution<int> ui8(-127, 127);

    std::vector<float> hQ((size_t)M * NH * HD), hGate((size_t)M * NH * HD);
    for (auto& x : hQ) x = uf(rng);
    for (auto& x : hGate) x = uf(rng);

    std::vector<__half> hK((size_t)T * NKV * HD), hV((size_t)T * NKV * HD);
    std::vector<int8_t> hK8((size_t)T * NKV * HD), hV8((size_t)T * NKV * HD);
    std::vector<__half> hKs((size_t)T * NKV * KVNG), hVs((size_t)T * NKV * KVNG);
    for (auto& x : hK) x = __float2half(uf(rng));
    for (auto& x : hV) x = __float2half(uf(rng));
    for (auto& x : hK8) x = (int8_t)ui8(rng);
    for (auto& x : hV8) x = (int8_t)ui8(rng);
    for (auto& x : hKs) x = __float2half(0.01f + 0.03f * std::fabs(uf(rng)));
    for (auto& x : hVs) x = __float2half(0.01f + 0.03f * std::fabs(uf(rng)));

    std::vector<int> hPos(M), hNsel(M), hSel((size_t)M * BUDGET_G, 0);
    for (int m = 0; m < M; ++m) {
        hPos[m] = 520 + m * 7;  // mixes different tails 0..3
        int ng = (hPos[m] + 1) / GS;
        hNsel[m] = std::min(ng, 48);
        for (int g = 0; g < hNsel[m]; ++g) hSel[(size_t)m * BUDGET_G + g] = (g * 3 + m) % ng;
    }

    auto run_case = [&](bool is_i8) {
        std::vector<double> ref((size_t)M * NH * HD, 0.0);
        for (int m = 0; m < M; ++m) {
            int pos = hPos[m], ng = (pos + 1) / GS, ns = hNsel[m] * GS, nt = pos + 1 - ng * GS, tot = ns + nt;
            for (int kvh = 0; kvh < NKV; ++kvh) {
                for (int h = 0; h < NH / NKV; ++h) {
                    int gh = kvh * (NH / NKV) + h;
                    std::vector<double> scores(tot);
                    double mx = -1e300;
                    for (int j = 0; j < tot; ++j) {
                        int tok = (j < ns) ? (hSel[(size_t)m * BUDGET_G + (j >> 2)] * GS + (j & 3)) : (ng * GS + (j - ns));
                        size_t row = (size_t)tok * NKV + kvh;
                        double d = 0.0;
                        for (int i = 0; i < HD; ++i) {
                            double kv = is_i8
                                ? (double)hK8[row * HD + i] * (double)__half2float(hKs[row * KVNG + (i / KVG)])
                                : (double)__half2float(hK[row * HD + i]);
                            d += (double)hQ[((size_t)m * NH + gh) * HD + i] * kv * (1.0 / 16.0);
                        }
                        scores[j] = d;
                        if (d > mx) mx = d;
                    }
                    double l = 0.0;
                    std::vector<double> acc(HD, 0.0);
                    for (int j = 0; j < tot; ++j) {
                        int tok = (j < ns) ? (hSel[(size_t)m * BUDGET_G + (j >> 2)] * GS + (j & 3)) : (ng * GS + (j - ns));
                        size_t row = (size_t)tok * NKV + kvh;
                        double p = std::exp(scores[j] - mx);
                        l += p;
                        for (int i = 0; i < HD; ++i) {
                            double vv = is_i8
                                ? (double)hV8[row * HD + i] * (double)__half2float(hVs[row * KVNG + (i / KVG)])
                                : (double)__half2float(hV[row * HD + i]);
                            acc[i] += p * vv;
                        }
                    }
                    for (int i = 0; i < HD; ++i) {
                        double g = hGate[((size_t)m * NH + gh) * HD + i];
                        ref[((size_t)m * NH + gh) * HD + i] = (acc[i] / l) / (1.0 + std::exp(-g));
                    }
                }
            }
        }

        float *dQ = dcopy(hQ), *dGate = dcopy(hGate), *dOut = dalloc<float>((size_t)M * NH * HD);
        int *dPos = dcopy(hPos), *dNsel = dcopy(hNsel), *dSel = dcopy(hSel);
        Cache C{};
        if (is_i8) {
            C.K8 = dcopy(hK8); C.V8 = dcopy(hV8); C.Ks = dcopy(hKs); C.Vs = dcopy(hVs);
            pf::qsa_attn_pf<true><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        } else {
            C.K = dcopy(hK); C.V = dcopy(hV);
            pf::qsa_attn_pf<false><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        }
        HC(hipDeviceSynchronize());

        std::vector<float> hOut((size_t)M * NH * HD);
        HC(hipMemcpy(hOut.data(), dOut, hOut.size() * 4, hipMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < hOut.size(); ++i) {
            double df = (double)hOut[i] - ref[i];
            num += df * df; den += ref[i] * ref[i];
        }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        printf("qsa_attn_pf (%s, M=%d): rel_err=%.2e %s\n", is_i8 ? "INT8" : "FP16", M, rel, rel < 2e-3 ? "PASS" : "FAIL");
        if (rel >= 2e-3) exit(1);

        if (is_i8) { HC(hipFree(C.K8)); HC(hipFree(C.V8)); HC(hipFree(C.Ks)); HC(hipFree(C.Vs)); }
        else { HC(hipFree(C.K)); HC(hipFree(C.V)); }
        HC(hipFree(dQ)); HC(hipFree(dGate)); HC(hipFree(dOut));
        HC(hipFree(dPos)); HC(hipFree(dNsel)); HC(hipFree(dSel));
    };

    run_case(false);
    run_case(true);
}

static void bench_qsa(bool is_i8) {
    using namespace qsa;
    constexpr int M = 1024, T = 8192;
    std::vector<int> hPos(M), hNsel(M, BUDGET_G), hSel((size_t)M * BUDGET_G);
    for (int m = 0; m < M; ++m) {
        hPos[m] = 4096 + m;
        int ng = (hPos[m] + 1) / GS;
        for (int g = 0; g < BUDGET_G; ++g) hSel[(size_t)m * BUDGET_G + g] = (g * 2) % ng;
    }
    float *dQ = dalloc<float>((size_t)M * NH * HD);
    float *dGate = dalloc<float>((size_t)M * NH * HD);
    float *dOut = dalloc<float>((size_t)M * NH * HD);
    HC(hipMemset(dQ, 0, (size_t)M * NH * HD * 4));
    HC(hipMemset(dGate, 0, (size_t)M * NH * HD * 4));
    int *dPos = dcopy(hPos), *dNsel = dcopy(hNsel), *dSel = dcopy(hSel);
    Cache C{};
    if (is_i8) {
        C.K8 = dalloc<int8_t>((size_t)T * NKV * HD); C.V8 = dalloc<int8_t>((size_t)T * NKV * HD);
        C.Ks = dalloc<__half>((size_t)T * NKV * KVNG); C.Vs = dalloc<__half>((size_t)T * NKV * KVNG);
        HC(hipMemset(C.K8, 1, (size_t)T * NKV * HD)); HC(hipMemset(C.V8, 1, (size_t)T * NKV * HD));
        HC(hipMemset(C.Ks, 0, (size_t)T * NKV * KVNG * 2)); HC(hipMemset(C.Vs, 0, (size_t)T * NKV * KVNG * 2));
    } else {
        C.K = dalloc<__half>((size_t)T * NKV * HD); C.V = dalloc<__half>((size_t)T * NKV * HD);
        HC(hipMemset(C.K, 0, (size_t)T * NKV * HD * 2)); HC(hipMemset(C.V, 0, (size_t)T * NKV * HD * 2));
    }

    auto launch = [&]() {
        if (is_i8) pf::qsa_attn_pf<true><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        else       pf::qsa_attn_pf<false><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
    };
    for (int i = 0; i < 3; ++i) launch();
    HC(hipDeviceSynchronize());
    hipEvent_t t0, t1; HC(hipEventCreate(&t0)); HC(hipEventCreate(&t1));
    constexpr int ITERS = 20;
    HC(hipEventRecord(t0));
    for (int i = 0; i < ITERS; ++i) launch();
    HC(hipEventRecord(t1)); HC(hipEventSynchronize(t1));
    float ms = 0; HC(hipEventElapsedTime(&ms, t0, t1));
    double us = ms * 1000.0 / ITERS;
    printf("bench qsa_attn_pf (%s, M=%d, sel=2048): %.1f us/layer (10x = %.2f ms)\n",
           is_i8 ? "INT8" : "FP16", M, us, us * 10.0 / 1000.0);

    HC(hipEventDestroy(t0)); HC(hipEventDestroy(t1));
    if (is_i8) { HC(hipFree(C.K8)); HC(hipFree(C.V8)); HC(hipFree(C.Ks)); HC(hipFree(C.Vs)); }
    else { HC(hipFree(C.K)); HC(hipFree(C.V)); }
    HC(hipFree(dQ)); HC(hipFree(dGate)); HC(hipFree(dOut));
    HC(hipFree(dPos)); HC(hipFree(dNsel)); HC(hipFree(dSel));
}

int main() {
    test_correctness();
    bench_qsa(false);
    bench_qsa(true);
    return 0;
}
