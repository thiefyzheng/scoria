// Routed-expert kernels on real pack weights vs a double-precision CPU reference that dequantizes the same codes.
// usage: test_moe PACK [layer]
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "kernels/moe.h"
#include "pack.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using namespace scoria;
constexpr int H = moe::H, F = moe::F, TOPK = 8;

static float h2f(uint16_t v) { return (float)*reinterpret_cast<const _Float16*>(&v); }

// dequantized row dot x, q4g32 layout
static double qdot(const uint8_t* c, const uint16_t* s, const std::vector<double>& x, int K) {
    double a = 0;
    for (int k = 0; k < K; k += 2) {
        uint8_t b = c[k / 2];
        double sc = h2f(s[k / 32]);
        a += ((int)(b & 15) - 8) * sc * x[k] + ((int)(b >> 4) - 8) * sc * x[k + 1];
    }
    return a;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_moe PACK [layer]\n"); return 2; }
    int L = argc > 2 ? atoi(argv[2]) : 0;
    Pack pk(argv[1]);
    std::string gu = "layers." + std::to_string(L) + ".mlp.experts.gate_up_proj";
    std::string dn = "layers." + std::to_string(L) + ".mlp.experts.down_proj";
    pk.upload([&](const Tensor& t) { return t.name == gu || t.name == dn; });
    const Tensor &tg = pk.t(gu), &td = pk.t(dn);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<_Float16> xh(H);
    std::vector<double> x(H);
    for (int i = 0; i < H; ++i) { xh[i] = (_Float16)nd(rng); x[i] = (double)xh[i]; }
    std::vector<int> ids(TOPK);
    std::vector<float> w(TOPK);
    {
        std::vector<int> all(256);
        for (int i = 0; i < 256; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        float sum = 0;
        for (int i = 0; i < TOPK; ++i) { ids[i] = all[i]; w[i] = 0.05f + std::uniform_real_distribution<float>()(rng); sum += w[i]; }
        for (auto& v : w) v /= sum;
    }

    // CPU reference
    auto gc = tg.part("codes").host; auto gs = (const uint16_t*)tg.part("scales").host;
    auto dc = td.part("codes").host; auto ds = (const uint16_t*)td.part("scales").host;
    std::vector<double> ref(H, 0.0);
    std::vector<double> hmax(TOPK);
    for (int s = 0; s < TOPK; ++s) {
        int e = ids[s];
        std::vector<double> h(F);
        for (int r = 0; r < F; ++r) {
            size_t rg = (size_t)e * 2 * F + r, ru = rg + F;
            double g = qdot(gc + rg * (H / 2), gs + rg * (H / 32), x, H);
            double u = qdot(gc + ru * (H / 2), gs + ru * (H / 32), x, H);
            h[r] = g / (1 + std::exp(-g)) * u;
        }
        for (int n = 0; n < H; ++n) {
            size_t row = (size_t)e * H + n;
            ref[n] += w[s] * qdot(dc + row * (F / 2), ds + row * (F / 32), h, F);
        }
    }

    // GPU
    __half* dx; int* dids; float* dw; __half* dh; float *dy, *dout;
    CK(hipMalloc(&dx, H * 2)); CK(hipMalloc(&dids, TOPK * 4)); CK(hipMalloc(&dw, TOPK * 4));
    CK(hipMalloc(&dh, TOPK * F * 2)); CK(hipMalloc(&dy, TOPK * H * 4)); CK(hipMalloc(&dout, H * 4));
    CK(hipMemcpy(dx, xh.data(), H * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dids, ids.data(), TOPK * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, w.data(), TOPK * 4, hipMemcpyHostToDevice));
    constexpr int RG = 4, RD = 4;
    auto run = [&] {
        moe::gateup<RG><<<dim3(F / (4 * RG), TOPK), 128>>>((const uint8_t*)tg.part("codes").dev,
                                                            (const __half*)tg.part("scales").dev, dids, dx, dh);
        moe::down<RD><<<dim3(H / (8 * RD), TOPK), 128>>>((const uint8_t*)td.part("codes").dev,
                                                          (const __half*)td.part("scales").dev, dids, dh, dy);
        moe::combine<TOPK><<<H / 256, 256>>>(dy, dw, dout);
    };
    run();
    CK(hipDeviceSynchronize());
    std::vector<float> out(H);
    CK(hipMemcpy(out.data(), dout, H * 4, hipMemcpyDeviceToHost));
    double num = 0, den = 0, maxe = 0;
    for (int n = 0; n < H; ++n) {
        num += (out[n] - ref[n]) * (out[n] - ref[n]);
        den += ref[n] * ref[n];
        maxe = std::max(maxe, std::fabs(out[n] - ref[n]));
    }
    double rel = std::sqrt(num / den);
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int i = 0; i < 10; ++i) run();
    CK(hipEventRecord(a));
    for (int i = 0; i < 200; ++i) run();
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    printf("layer %d experts %d..: rel err %.2e (max abs %.2e, |ref| rms %.3e)  %.1f us/token (3 launches, stream)\n",
           L, ids[0], rel, maxe, std::sqrt(den / H), ms * 1000 / 200);
    bool ok = rel < 2e-3;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
