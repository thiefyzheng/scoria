// Cold-ish timing of the M-token GEMVs: lm_head-sized (248320 x 2048, 508 MB > MALL) and a 30-layer walk of
// qkvz-sized (12288 x 2048) and out-sized (2048 x 4096) matrices. usage: gemv_m_bench
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include "../src/kernels/gemv_m.h"
using namespace scoria::gemv;
#define CK(x) do { if ((x) != hipSuccess) { printf("err %s\n", #x); return 1; } } while (0)
template <int M> float run(int8_t* W, __half* S, float* x, float* y, int N, int K, int nmat, size_t mstride, size_t sstride) {
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    auto go = [&]() {
        for (int i = 0; i < nmat; ++i) {
            if (K == 2048) i8k_m<2048, 2, M><<<(N + 15) / 16, 256>>>(W + i * mstride, S + i * sstride, x, K, y, N, N);
            else i8s_m<4096, 1, M><<<N, 256>>>(W + i * mstride, S + i * sstride, x, K, y, N, N);
        }
    };
    for (int w = 0; w < 3; ++w) go();
    hipEventRecord(a);
    const int R = 10;
    for (int r = 0; r < R; ++r) go();
    hipEventRecord(b); hipEventSynchronize(b);
    float ms; hipEventElapsedTime(&ms, a, b);
    return ms / R;
}
int main() {
    const size_t BYTES = 520ull << 20;
    int8_t* W; __half* S; float *x, *y;
    CK(hipMalloc(&W, BYTES)); CK(hipMalloc(&S, BYTES / 32)); CK(hipMalloc(&x, 8 * 8192 * 4)); CK(hipMalloc(&y, 8ull * 248320 * 4));
    hipMemset(W, 1, BYTES); hipMemset(S, 0, BYTES / 32); hipMemset(x, 0, 8 * 8192 * 4);
    struct C { const char* n; int N, K, nmat; } cs[] = {{"lm_head 248320x2048", 248320, 2048, 1},
                                                        {"qkvz 12288x2048 x20", 12288, 2048, 20},
                                                        {"out 2048x4096 x60", 2048, 4096, 60}};
    for (auto& c : cs) {
        const size_t ms = (size_t)c.N * c.K, ss = ms / 64;
        const double gb = (double)ms * c.nmat * (1 + 2.0 / 64) / 1e9;
        float t[8] = {run<1>(W, S, x, y, c.N, c.K, c.nmat, ms, ss), run<2>(W, S, x, y, c.N, c.K, c.nmat, ms, ss),
                      run<3>(W, S, x, y, c.N, c.K, c.nmat, ms, ss), run<4>(W, S, x, y, c.N, c.K, c.nmat, ms, ss),
                      0, 0, 0, run<8>(W, S, x, y, c.N, c.K, c.nmat, ms, ss)};
        printf("%-22s", c.n);
        for (int m : {1, 2, 3, 4, 8}) printf("  M=%d %.3f ms (%4.0f GB/s)", m, t[m - 1], gb / t[m - 1] * 1e3);
        printf("\n");
    }
}
