// Per-node cost of a captured HIP graph on gfx1100: N dependent launches of an empty kernel / a tiny-work kernel.
#include <hip/hip_runtime.h>
#include <cstdio>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); return 1; } } while (0)
__global__ void empty() {}
__global__ void tiny(float* p) { p[blockIdx.x * blockDim.x + threadIdx.x] += 1.f; }
int main() {
    hipStream_t st; CK(hipStreamCreate(&st));
    float* p; CK(hipMalloc(&p, 96 * 256 * 4));
    for (int kind = 0; kind < 3; ++kind) {
        const int N = 1000;
        hipGraph_t g; hipGraphExec_t ge;
        CK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
        for (int i = 0; i < N; ++i) {
            if (kind == 0) empty<<<1, 64, 0, st>>>();
            else if (kind == 1) tiny<<<96, 256, 0, st>>>(p);
            else tiny<<<1, 256, 0, st>>>(p);
        }
        CK(hipStreamEndCapture(st, &g));
        CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int w = 0; w < 3; ++w) CK(hipGraphLaunch(ge, st));
        CK(hipStreamSynchronize(st));
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        CK(hipEventRecord(a, st));
        for (int r = 0; r < 10; ++r) CK(hipGraphLaunch(ge, st));
        CK(hipEventRecord(b, st)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        const char* nm[] = {"empty <<<1,64>>>", "tiny <<<96,256>>>", "tiny <<<1,256>>>"};
        printf("%-20s graph of %d: %.2f us/node\n", nm[kind], N, ms * 1000 / (10 * N));
        // plain stream launches for comparison
        CK(hipEventRecord(a, st));
        for (int i = 0; i < N; ++i) { if (kind == 0) empty<<<1, 64, 0, st>>>(); else if (kind == 1) tiny<<<96, 256, 0, st>>>(p); else tiny<<<1, 256, 0, st>>>(p); }
        CK(hipEventRecord(b, st)); CK(hipEventSynchronize(b));
        CK(hipEventElapsedTime(&ms, a, b));
        printf("%-20s stream x%d: %.2f us/launch\n", nm[kind], N, ms * 1000 / N);
    }
    return 0;
}
