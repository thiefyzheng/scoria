// Can a draft layer live in Navi 31's 96 MB Infinity Cache (MALL) across a verify step?
//  1) read bandwidth vs working-set size (L2 6 MB / MALL 96 MB / GDDR6 plateaus)
//  2) hot set H read, then a 2.8 GB "verify" stream with normal vs non-temporal loads, then H again:
//     does H survive the stream if the stream is marked non-temporal?
// Build: hipcc -O3 --offload-arch=gfx1100 -o mall_bench mall_bench.hip
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

typedef int v4i_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int4 ld_nt(const int4* p) {
    v4i_t v = __builtin_nontemporal_load(reinterpret_cast<const v4i_t*>(p));
    return make_int4(v.x, v.y, v.z, v.w);
}

template <bool NT>
__global__ void __launch_bounds__(256) rd(const int4* __restrict__ p, size_t n, int* out) {
    int4 acc = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = NT ? ld_nt(p + i) : p[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7fffffff) out[0] = 1;  // keep loads alive
}

static int* sink;
template <bool NT> static void read(const void* p, size_t bytes) {
    size_t n = bytes / 16;
    int blocks = (int)std::min<size_t>(96 * 16, (n + 255) / 256);
    rd<NT><<<blocks, 256>>>((const int4*)p, n, sink);
}

static float ms_of(hipEvent_t a, hipEvent_t b) { float m; CK(hipEventElapsedTime(&m, a, b)); return m; }

int main() {
    CK(hipMalloc(&sink, 4));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    const size_t MB = 1 << 20;

    puts("== read bandwidth vs working set (same buffer re-read)");
    char* buf; CK(hipMalloc(&buf, 1024 * MB)); CK(hipMemset(buf, 1, 1024 * MB));
    for (size_t s : {2, 4, 8, 16, 32, 48, 64, 80, 96, 128, 192, 256, 512, 1024}) {
        size_t bytes = s * MB;
        for (int i = 0; i < 3; ++i) read<false>(buf, bytes);
        int it = (int)std::max<size_t>(4, 4096 / s);
        CK(hipEventRecord(a));
        for (int i = 0; i < it; ++i) read<false>(buf, bytes);
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        printf("  %5zu MB  %7.0f GB/s\n", s, (double)bytes * it / ms_of(a, b) / 1e6);
    }

    puts("== hot set survival across a 2.8 GB stream (hot re-read time; lower = it stayed in MALL)");
    const size_t STREAM = 2800 * MB;
    char* cold; CK(hipMalloc(&cold, STREAM)); CK(hipMemset(cold, 2, STREAM));
    for (size_t h : {32, 48, 64, 80}) {
        size_t hb = h * MB;
        float t[3];
        for (int mode = 0; mode < 3; ++mode) {  // 0: hot re-read immediately, 1: after normal stream, 2: after NT stream
            float sum = 0; const int R = 5;
            for (int r = 0; r < R; ++r) {
                read<false>(buf, hb); read<false>(buf, hb);           // make it hot
                if (mode == 1) read<false>(cold, STREAM);
                if (mode == 2) read<true>(cold, STREAM);
                CK(hipEventRecord(a)); read<false>(buf, hb); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
                sum += ms_of(a, b);
            }
            t[mode] = sum / R;
        }
        printf("  hot %3zu MB: immediate %6.1f us (%5.0f GB/s) | after stream %6.1f us (%5.0f GB/s) | after NT stream %6.1f us (%5.0f GB/s)\n",
               h, t[0] * 1e3, hb / t[0] / 1e6, t[1] * 1e3, hb / t[1] / 1e6, t[2] * 1e3, hb / t[2] / 1e6);
    }
    return 0;
}
