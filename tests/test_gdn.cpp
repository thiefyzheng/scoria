// GDN decode-step kernels vs the transformers module (fixture from ref/gen_fixture_gdn.py), params from the pack.
// usage: test_gdn PACK FIXTURE_DIR
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "kernels/gdn.h"
#include "pack.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using namespace scoria;

static std::vector<float> load(const std::string& p, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()), n * 4)) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
    return v;
}
static float* dev(const std::vector<float>& v) {
    float* d; CK(hipMalloc(&d, v.size() * 4));
    CK(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice)); return d;
}
static std::vector<float> host(const float* d, size_t n) {
    std::vector<float> v(n); CK(hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost)); return v;
}
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += (a[i] - b[i]) * (double)(a[i] - b[i]); d += b[i] * (double)b[i]; }
    return std::sqrt(n / std::max(d, 1e-30));
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_gdn PACK FIXTURE_DIR [layer]\n"); return 2; }
    const std::string fx = argv[2];
    const int L = argc > 3 ? atoi(argv[3]) : 0;
    Pack pk(argv[1]);
    const std::string pre = "layers." + std::to_string(L) + ".linear_attn.";
    auto hostf = [&](const std::string& n) {
        const Tensor& t = pk.t(pre + n);
        const Part& p = t.part("data");
        return std::vector<float>((const float*)p.host, (const float*)(p.host + p.bytes));
    };
    using namespace gdn;
    auto qkv = load(fx + "/qkv.bin", CONV), z = load(fx + "/z.bin", VD);
    auto a = load(fx + "/a.bin", NV), b = load(fx + "/b.bin", NV);
    auto cb4 = load(fx + "/conv_before.bin", CONV * 4), ca4 = load(fx + "/conv_after.bin", CONV * 4);
    auto rb = load(fx + "/rec_before.bin", NV * D * D), ra = load(fx + "/rec_after.bin", NV * D * D);
    auto core = load(fx + "/core.bin", VD);
    // engine layouts: conv keeps the last 3 inputs; rec is [h][dv][dk]
    std::vector<float> cb(CONV * 3), ca(CONV * 3), rbt(NV * D * D), rat(NV * D * D);
    for (int c = 0; c < CONV; ++c)
        for (int j = 0; j < 3; ++j) { cb[c * 3 + j] = cb4[c * 4 + 1 + j]; ca[c * 3 + j] = ca4[c * 4 + 1 + j]; }
    for (int h = 0; h < NV; ++h)
        for (int k = 0; k < D; ++k)
            for (int v = 0; v < D; ++v) {
                rbt[(h * D + v) * D + k] = rb[(h * D + k) * D + v];
                rat[(h * D + v) * D + k] = ra[(h * D + k) * D + v];
            }
    auto convw = hostf("conv1d.weight"), alog = hostf("A_log"), dtb = hostf("dt_bias"), nw = hostf("norm.weight");

    float *dqkv = dev(qkv), *dz = dev(z), *da = dev(a), *db = dev(b), *dcw = dev(convw), *dcin = dev(cb);
    float *dcout = dev(std::vector<float>(CONV * 3, 0.f)), *drec = dev(rbt), *dal = dev(alog), *ddt = dev(dtb);
    float *dnw = dev(nw), *dout = dev(std::vector<float>(VD)), *dy = dev(std::vector<float>(VD));
    gdn_core<<<NV * 4, 256>>>(dqkv, da, db, dcw, dcin, dcout, drec, drec, dal, ddt, dout);
    gdn_norm_gate<<<NV, 128>>>(dout, dz, dnw, dy);
    CK(hipDeviceSynchronize());
    double e_core = rel(host(dy, VD), core), e_conv = rel(host(dcout, CONV * 3), ca), e_rec = rel(host(drec, NV * D * D), rat);
    printf("layer %d: core out rel %.2e, conv state rel %.2e, rec state rel %.2e\n", L, e_core, e_conv, e_rec);

    // timing (state keeps evolving; fine for timing)
    hipEvent_t t0, t1; CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1));
    CK(hipEventRecord(t0));
    for (int i = 0; i < 200; ++i) {
        gdn_core<<<NV * 4, 256>>>(dqkv, da, db, dcw, (i & 1) ? dcout : dcin, (i & 1) ? dcin : dcout, drec, drec, dal, ddt, dout);
        gdn_norm_gate<<<NV, 128>>>(dout, dz, dnw, dy);
    }
    CK(hipEventRecord(t1)); CK(hipEventSynchronize(t1));
    float ms; CK(hipEventElapsedTime(&ms, t0, t1));
    printf("%.1f us per step (2 launches; state 2 MiB read+write)\n", ms * 1000 / 200);
    bool ok = e_core < 1e-4 && e_conv < 1e-6 && e_rec < 1e-5;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
