// Cold-cache dense i8g64 GEMV timing: walk the 30 GDN layers' in_proj_qkv (8192 x 2048) and out_proj (2048 x 4096)
// so nothing is MALL-hot. usage: dense_cold PACK
#include <hip/hip_runtime.h>
#include <cstdio>
#include <string>
#include <vector>
#include "kernels/gemv.h"
#include "pack.h"
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
using namespace scoria;
int main(int argc, char** argv) {
    Pack pk(argv[1]);
    pk.upload([](const Tensor& t) { return t.name.find("linear_attn.in_proj_qkv") != std::string::npos ||
                                           t.name.find("linear_attn.out_proj") != std::string::npos; });
    struct M { const int8_t* c; const __half* s; int N, K; };
    std::vector<M> qkv, out;
    for (int l = 0; l < 40; ++l) {
        const std::string P = "layers." + std::to_string(l) + ".linear_attn.";
        if (!pk.has(P + "in_proj_qkv.weight")) continue;
        auto mk = [&](const std::string& n) { const Tensor& t = pk.t(n);
            return M{(const int8_t*)t.part("codes").dev, (const __half*)t.part("scales").dev, (int)t.shape[0], (int)t.shape[1]}; };
        qkv.push_back(mk(P + "in_proj_qkv.weight")); out.push_back(mk(P + "out_proj.weight"));
    }
    float *x, *y; CK(hipMalloc(&x, 8192 * 4)); CK(hipMalloc(&y, 16384 * 4)); CK(hipMemset(x, 0, 8192 * 4));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    const int IT = 10;
    for (int v : {0, 15, 4, 13, 14}) {
        auto run = [&] {
            for (int it = 0; it < IT; ++it)
                for (size_t l = 0; l < qkv.size(); ++l) {
                    const M& m = (v < 4 || (v >= 8 && v <= 10) || v == 15) ? qkv[l] : out[l];
                    switch (v) {
                    case 0: gemv::i8k<2048, 2><<<(m.N + 15) / 16, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 1: gemv::i8k<2048, 1><<<(m.N + 7) / 8, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 2: gemv::i8k<2048, 4><<<(m.N + 31) / 32, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 3: gemv::i8k<2048, 2, 8, false><<<(m.N + 15) / 16, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 4: gemv::i8k<4096, 1, 4><<<(m.N + 3) / 4, 128>>>(m.c, m.s, x, y, m.N); break;
                    case 5: gemv::i8k<4096, 1, 8><<<(m.N + 7) / 8, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 6: gemv::i8k<4096, 2, 4><<<(m.N + 7) / 8, 128>>>(m.c, m.s, x, y, m.N); break;
                    case 7: gemv::i8k<4096, 1, 2><<<(m.N + 1) / 2, 64>>>(m.c, m.s, x, y, m.N); break;
                    case 8: gemv::i8s<2048, 8><<<(m.N + 7) / 8, 128>>>(m.c, m.s, x, y, m.N); break;
                    case 9: gemv::i8s<2048, 4><<<(m.N + 3) / 4, 128>>>(m.c, m.s, x, y, m.N); break;
                    case 10: gemv::i8s<2048, 16><<<(m.N + 15) / 16, 128>>>(m.c, m.s, x, y, m.N); break;
                    case 11: gemv::i8s<4096, 8><<<(m.N + 7) / 8, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 12: gemv::i8s<4096, 4><<<(m.N + 3) / 4, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 13: gemv::i8s<4096, 2><<<(m.N + 1) / 2, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 14: gemv::i8s<4096, 1><<<m.N, 256>>>(m.c, m.s, x, y, m.N); break;
                    case 15: gemv::i8s<2048, 2><<<(m.N + 1) / 2, 128>>>(m.c, m.s, x, y, m.N); break;
                    }
                }
        };
        run(); CK(hipDeviceSynchronize());
        CK(hipEventRecord(a)); run(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        const M& m = (v < 4 || (v >= 8 && v <= 10) || v == 15) ? qkv[0] : out[0];
        const double us = ms * 1000 / (IT * qkv.size()), by = (double)m.N * m.K * (1 + 2.0 / 64);
        const char* nm[] = {"qkv RPW2", "qkv RPW1", "qkv RPW4", "qkv RPW2 noNT", "out RPW1 W4", "out RPW1 W8", "out RPW2 W4", "out RPW1 W2",
                            "qkv split R8", "qkv split R4", "qkv split R16", "out split R8", "out split R4", "out split R2", "out split R1", "qkv split R2"};
        printf("%-14s %5d x %4d  %6.1f us  %5.0f GB/s\n", nm[v], m.N, m.K, us, by / us / 1e3);
    }
    return 0;
}
