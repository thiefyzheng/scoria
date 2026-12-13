// hc up weights as f16 (Su == nullptr) vs the int8 path on the same values: the f16 weights are the int8 codes times
// their scales (rounded to f16), so both paths compute nearly the same thing. Covers up_mix (after down_partial), the
// fused hc::mix, and prefill's hc_up_mix_pf.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "kernels/hc.h"
#include "kernels/gemm_pf.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
using namespace scoria;
using namespace scoria::hc;

template <class T> T* up(const std::vector<T>& v) {
    T* p; CK(hipMalloc(&p, v.size() * sizeof(T))); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p;
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n); CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v;
}
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += (a[i] - b[i]) * (a[i] - b[i]); d += b[i] * b[i]; }
    return sqrt(n / (d + 1e-30));
}

int main() {
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> ci(-127, 127);
    std::uniform_real_distribution<float> ur(0.5f, 1.5f);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> Wt((size_t)HD * NOP), Wu((size_t)HD * LR);
    std::vector<__half> St((size_t)(HD / G) * NOP), Su((size_t)HD * (LR / G)), Wf((size_t)HD * LR);
    for (auto& v : Wt) v = (int8_t)ci(rng);
    for (auto& v : St) v = __float2half(ur(rng) * 2e-4f);
    for (auto& v : Wu) v = (int8_t)ci(rng);
    for (auto& v : Su) v = __float2half(ur(rng) * 1e-2f);
    for (size_t r = 0; r < (size_t)HD; ++r)
        for (int k = 0; k < LR; ++k) Wf[r * LR + k] = __float2half((float)Wu[r * LR + k] * __half2float(Su[r * (LR / G) + k / G]));
    std::vector<float> res(HD), gam(HD);
    for (auto& v : res) v = nd(rng);
    for (auto& v : gam) v = ur(rng);
    int8_t *dWt = up(Wt), *dWu = up(Wu);
    __half *dSt = up(St), *dSu = up(Su), *dWf = up(Wf);
    float *dres = up(res), *dgam = up(gam), *dmixed, *dinj;
    CK(hipMalloc(&dmixed, NE * 4)); CK(hipMalloc(&dinj, 8 * 4));
    Acc* dacc; CK(hipMalloc(&dacc, sizeof(Acc)));
    constexpr int NB = 96, NBU = 64;
    auto run = [&](bool fused, const void* wu, const __half* su) {
        CK(hipMemset(dacc, 0, sizeof(Acc)));
        CK(hipMemcpy(dres, res.data(), HD * 4, hipMemcpyHostToDevice));
        if (fused) {
            mix<<<NB + NBU, 272>>>(dWt, dSt, (const int8_t*)wu, su, dres, dgam, dacc, nullptr, nullptr, dmixed, dinj, nullptr, NB);
        } else {
            down_partial<<<NB, 272>>>(dWt, dSt, dres, dgam, dacc);
            up_mix<<<NBU, 256>>>((const int8_t*)wu, su, dacc, dres, dgam, dmixed, dinj, nullptr, NB);
        }
        CK(hipDeviceSynchronize());
        return down(dmixed, NE);
    };
    bool ok = true;
    for (bool fused : {false, true}) {
        const auto a = run(fused, dWu, dSu), b = run(fused, dWf, nullptr);
        const double r = rel(b, a);
        printf("%-9s f16 vs int8 up weights: mixed rel %.2e %s\n", fused ? "hc::mix" : "up_mix", r, r < 2e-3 ? "PASS" : "FAIL");
        ok &= r < 2e-3;
    }
    {   // prefill
        const int M = 40;
        std::vector<float> lo((size_t)M * LR);
        std::vector<__half> xn((size_t)M * HD);
        for (auto& v : lo) v = nd(rng) * 0.3f;
        for (auto& v : xn) v = __float2half(nd(rng));
        float* dlo = up(lo); __half* dxn = up(xn); float* dm; CK(hipMalloc(&dm, (size_t)M * NE * 4));
        auto runp = [&](const void* wu, const __half* su) {
            pf::hc_up_mix_pf<<<dim3(NE / 64, (M + 127) / 128), 256>>>((const int8_t*)wu, su, dlo, dxn, dm, M);
            CK(hipDeviceSynchronize());
            return down(dm, (size_t)M * NE);
        };
        const auto a = runp(dWu, dSu), b = runp(dWf, nullptr);
        const double r = rel(b, a);
        printf("%-9s f16 vs int8 up weights: mixed rel %.2e %s\n", "prefill", r, r < 2e-3 ? "PASS" : "FAIL");
        ok &= r < 2e-3;
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
