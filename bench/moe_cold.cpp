// Cold-cache MoE kernel timing: all 40 layers' experts resident, each iteration walks layers 0..39 with fresh random
// expert ids, so (like real decode) no expert is MALL-hot. Times gateup and down separately and the pair.
// usage: moe_cold PACK
#include <hip/hip_runtime.h>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>
#include "kernels/moe2.h"
#include "pack.h"
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
using namespace scoria;

int main(int argc, char** argv) {
    Pack pk(argv[1]);
    const int L = 40;
    pk.upload([](const Tensor& t) { return t.name.find("experts.") != std::string::npos || t.name.find("shared_expert.") != std::string::npos; });
    struct LW { const uint8_t *gc, *dc; const __half *gs, *ds; const int8_t *sgc, *sdc; const __half *sgs, *sds; };
    std::vector<LW> lw(L);
    for (int l = 0; l < L; ++l) {
        const std::string P = "layers." + std::to_string(l) + ".mlp.";
        auto& w = lw[l];
        w.gc = (const uint8_t*)pk.t(P + "experts.gate_up_proj").part("codes").dev; w.gs = (const __half*)pk.t(P + "experts.gate_up_proj").part("scales").dev;
        w.dc = (const uint8_t*)pk.t(P + "experts.down_proj").part("codes").dev; w.ds = (const __half*)pk.t(P + "experts.down_proj").part("scales").dev;
        w.sgc = (const int8_t*)pk.t(P + "shared_expert.gate_proj.weight").part("codes").dev;   // gate only (timing)
        w.sgs = (const __half*)pk.t(P + "shared_expert.gate_proj.weight").part("scales").dev;
        w.sdc = (const int8_t*)pk.t(P + "shared_expert.down_proj.weight").part("codes").dev;
        w.sds = (const __half*)pk.t(P + "shared_expert.down_proj.weight").part("scales").dev;
    }
    std::mt19937 rng(1);
    const int IT = 20;
    std::vector<int> ids_h(IT * L * 8);
    for (int i = 0; i < IT * L; ++i) {
        std::set<int> s; while (s.size() < 8) s.insert(rng() % 256);
        int j = 0; for (int e : s) ids_h[i * 8 + j++] = e;
    }
    int* ids; CK(hipMalloc(&ids, ids_h.size() * 4)); CK(hipMemcpy(ids, ids_h.data(), ids_h.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> xh(2048), wh(8, 0.125f);
    for (auto& v : xh) v = std::normal_distribution<float>()(rng);
    float *x, *wts, *sgu, *out, *sg; __half* h;
    CK(hipMalloc(&x, 2048 * 4)); CK(hipMemcpy(x, xh.data(), 2048 * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&wts, 32)); CK(hipMemcpy(wts, wh.data(), 32, hipMemcpyHostToDevice));
    CK(hipMalloc(&sgu, 1024 * 4)); CK(hipMemset(sgu, 0, 4096)); CK(hipMalloc(&out, 2048 * 4)); CK(hipMalloc(&sg, 4)); CK(hipMemset(sg, 0, 4));
    CK(hipMalloc(&h, 8 * 512 * 2)); CK(hipMemset(h, 0, 8 * 512 * 2));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    int dv = 0;
    auto run = [&](int mode) {   // 1 gateup, 2 down, 3 both
        for (int it = 0; it < IT; ++it)
            for (int l = 0; l < L; ++l) {
                const auto& w = lw[l];
                const int* id = ids + (it * L + l) * 8;
                const moe2::EW gw{w.gc, nullptr, w.gs, 1024}, uw{w.gc + 512 * 1024, nullptr, w.gs + 512 * 64, 1024}, dw{w.dc, nullptr, w.ds, 2048};
                if (mode & 1) moe2::gateup<<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128>>>(gw, uw, id, x, h, w.sgc, w.sgs, sgu);
                if (mode & 4) {
                    if (dv == 0) moe2::gateup<4><<<(512 / 16) * 8, 128>>>(gw, uw, id, x, h, w.sgc, w.sgs, sgu);
                    if (dv == 1) moe2::gateup<1><<<(512 / 4) * 8, 128>>>(gw, uw, id, x, h, w.sgc, w.sgs, sgu);
                    if (dv == 2) moe2::gateup<2><<<(512 / 8) * 8, 128>>>(gw, uw, id, x, h, w.sgc, w.sgs, sgu);
                    if (dv == 3) moe2::gateup<8><<<(512 / 32) * 8, 128>>>(gw, uw, id, x, h, w.sgc, w.sgs, sgu);
                }
                if (mode & 2) {
                    if (dv == 0) moe2::down<1, 8><<<2048 / 8, 256>>>(dw, id, wts, h, w.sdc, w.sds, sgu, sg, out);
                    if (dv == 1) moe2::down<2, 8><<<2048 / 16, 256>>>(dw, id, wts, h, w.sdc, w.sds, sgu, sg, out);
                    if (dv == 2) moe2::down<4, 8><<<2048 / 32, 256>>>(dw, id, wts, h, w.sdc, w.sds, sgu, sg, out);
                    if (dv == 3) moe2::down<2, 4><<<2048 / 8, 128>>>(dw, id, wts, h, w.sdc, w.sds, sgu, sg, out);
                    if (dv == 4) moe2::down<4, 4><<<2048 / 16, 128>>>(dw, id, wts, h, w.sdc, w.sds, sgu, sg, out);
                }
            }
    };
    const double gu_bytes = 8.0 * 1024 * 1024 * 1.0625 + 1024.0 * 2048 * 1.03, dn_bytes = 8.0 * 2048 * 256 * 1.125 + 2048.0 * 512 * 1.03;
    for (int m6 : {1, 14, 2, 3}) {
        const int mode = m6 % 10; dv = m6 / 10;
        run(mode); CK(hipDeviceSynchronize());
        CK(hipEventRecord(a)); run(mode); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1000 / (IT * L);
        const double by = (mode & 1 ? gu_bytes : 0) + (mode & 2 ? dn_bytes : 0) + (mode & 4 ? 8.0 * 1024 * 1024 * 1.0625 : 0);
        printf("%-8s v%d %6.1f us/layer  %5.0f GB/s\n", mode == 1 ? "gateup" : mode == 4 ? "routedgu" : mode == 2 ? "down" : "both", dv, us, by / us / 1e3);
    }
    return 0;
}
