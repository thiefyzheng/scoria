// hc kernels (pack int8 layouts) vs transformers' Qwen4MoeTextGatedResidual (fixture from ref/gen_fixture_hc.py).
// usage: test_hc PACK FIXTURE_DIR
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "kernels/hc.h"
#include "nlohmann/json.hpp"
#include "pack.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using namespace scoria;
using namespace scoria::hc;

static std::vector<float> load(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()), n * 4)) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
    return v;
}
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += (a[i] - b[i]) * (double)(a[i] - b[i]); d += b[i] * (double)b[i]; }
    return std::sqrt(n / d);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_hc PACK FIXTURE_DIR\n"); return 2; }
    const std::string fx = argv[2];
    auto meta = nlohmann::json::parse(std::ifstream(fx + "/meta.json"));
    const std::string pre = "layers." + std::to_string((int)meta["layer"]) + "." + std::string(meta["which"]) +
                            "_hyper_connection.";
    Pack pk(argv[1]);
    pk.upload([&](const Tensor& t) { return t.name.rfind(pre, 0) == 0; });
    const Tensor &td = pk.t(pre + "down_inject"), &tu = pk.t(pre + "input_mix_weight_up.weight");
    const Part& np = pk.t(pre + "hc_norm.weight").part("data");
    std::vector<float> gam((const float*)np.host, (const float*)(np.host + np.bytes));
    for (auto& g : gam) g += 1.f;
    auto res = load(fx + "/res.bin", HD), mixed_ref = load(fx + "/mixed.bin", NE), inj_ref = load(fx + "/inject.bin", NI);

    float *dres, *dgam, *dmixed, *dinj;
    Acc* dacc;
    CK(hipMalloc(&dres, HD * 4)); CK(hipMalloc(&dgam, HD * 4)); CK(hipMalloc(&dmixed, NE * 4)); CK(hipMalloc(&dinj, NI * 4));
    CK(hipMalloc(&dacc, sizeof(Acc)));
    CK(hipMemcpy(dres, res.data(), HD * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dgam, gam.data(), HD * 4, hipMemcpyHostToDevice));
    const int NB = 96;
    auto run = [&] {
        CK(hipMemsetAsync(dacc, 0, sizeof(Acc)));
        down_partial<<<NB, 272>>>((const int8_t*)td.part("codes").dev, (const __half*)td.part("scales").dev, dres, dgam, dacc);
        up_mix<<<NB, 256>>>((const int8_t*)tu.part("codes").dev, (const __half*)tu.part("scales").dev, dacc, dres, dgam,
                            dmixed, dinj);
    };
    run();
    CK(hipDeviceSynchronize());
    std::vector<float> mixed(NE), inj(NI);
    CK(hipMemcpy(mixed.data(), dmixed, NE * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(inj.data(), dinj, NI * 4, hipMemcpyDeviceToHost));
    // exact reference on the same int8 codes (double)
    std::vector<float> mixed_q(NE), inj_q(NI);
    {
        auto h2f = [](uint16_t v) { return (double)*reinterpret_cast<const _Float16*>(&v); };
        const int8_t* dc = (const int8_t*)td.part("codes").host;
        const uint16_t* ds = (const uint16_t*)td.part("scales").host;
        const int8_t* uc = (const int8_t*)tu.part("codes").host;
        const uint16_t* us = (const uint16_t*)tu.part("scales").host;
        std::vector<double> xn(HD), lo(LR);
        for (int s = 0; s < HC; ++s) {
            double q = 0;
            for (int i = 0; i < NE; ++i) q += (double)res[s * NE + i] * res[s * NE + i];
            const double r = 1.0 / std::sqrt(q / NE + EPS);
            for (int i = 0; i < NE; ++i) xn[s * NE + i] = res[s * NE + i] * r * gam[s * NE + i];
        }
        for (int o = 0; o < NO; ++o) {
            double v = 0;
            for (int k = 0; k < HD; ++k) v += dc[(size_t)k * NOP + o] * h2f(ds[(size_t)(k / G) * NOP + o]) * xn[k];
            v /= HC;
            if (o < LR) lo[o] = v / (1 + std::exp(-v)); else inj_q[o - LR] = 2 / (1 + std::exp(-v));
        }
        for (int i = 0; i < NE; ++i) {
            double m = 0;
            for (int s = 0; s < HC; ++s) {
                const int row = s * NE + i;
                double g = 0;
                for (int j = 0; j < LR; ++j) g += uc[(size_t)row * LR + j] * h2f(us[(size_t)row * (LR / G) + j / G]) * lo[j];
                m += xn[row] / (1 + std::exp(-g));
            }
            mixed_q[i] = m / HC;
        }
    }
    const double eqm = rel(mixed, mixed_q), eqi = rel(inj, inj_q);
    printf("kernel vs exact int8 reference: mixed rel %.2e, inject rel %.2e\n", eqm, eqi);
    const double em = rel(mixed, mixed_ref), ei = rel(inj, inj_ref);
    printf("%s vs BF16 module: mixed rel %.2e, inject rel %.2e (inject %.4f %.4f %.4f %.4f vs ref %.4f %.4f %.4f %.4f)\n", pre.c_str(),
           em, ei, inj[0], inj[1], inj[2], inj[3], inj_ref[0], inj_ref[1], inj_ref[2], inj_ref[3]);
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a));
    for (int i = 0; i < 200; ++i) run();
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    printf("%.1f us per hc mix (memset + 2 launches)\n", ms * 1000 / 200);
    // the error budget is int8 weight quantization (~0.9%% per matrix), not the kernel
    const bool ok = eqm < 1e-5 && eqi < 1e-5 && em < 3e-2 && ei < 3e-2;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
