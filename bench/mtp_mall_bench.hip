// Proof of concept: keep the MTP drafter's dense weights resident in the 96 MB Infinity Cache (MALL) while the
// main model's verify pass streams ~3 GB through with non-temporal loads.
//
// One "draft step" = the MTP layer's dense GEMVs (int8, f16 scale per 64) + a truncated draft head of HEAD rows,
// read with normal (cacheable) loads, plus 8 routed experts (~12.6 MB, a different slice each step, NT loads:
// not cacheable). Shapes follow Qwen4-35B-A3B's MTP layer.
//
// Measured, per draft step (median of R):
//   hot       draft steps back to back (best case: everything that fits is in the MALL)
//   after-NT  a 3 GB verify stream read with NT loads, then one draft step (the design's steady state)
//   after-RD  the same stream read with normal loads (evicts the MALL), then one draft step (no residency)
//   cycle     verify(NT) then 3 draft steps; mean of the 3
// Build: hipcc -O3 --offload-arch=gfx1100 -o mtp_mall_bench mtp_mall_bench.hip -lamdhip64
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

typedef int v4i_t __attribute__((ext_vector_type(4)));
template <bool NT> __device__ __forceinline__ v4i_t ld(const v4i_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

constexpr int G = 64, KMAX = 8192, RPW = 2;

// y[n] = sum_k W[n,k] * s[n, k/64] * x[k]; one wave per RPW rows, lanes take 16-byte slices along K
template <bool NT>
__global__ void __launch_bounds__(256) gemv_i8g64(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                                  const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    __shared__ float xs[KMAX];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RPW;
    if (row0 >= N) return;
    float acc[RPW] = {};
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const v4i_t* wr = reinterpret_cast<const v4i_t*>(W + (size_t)(row0 + r) * K);
        const __half* sr = S + (size_t)(row0 + r) * (K / G);
        for (int k16 = lane; k16 < K / 16; k16 += 32) {
            v4i_t v = ld<NT>(wr + k16);
            const int8_t* b = reinterpret_cast<const int8_t*>(&v);
            const float* xp = xs + k16 * 16;
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) a += (float)b[j] * xp[j];
            acc[r] += a * __half2float(sr[k16 >> 2]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = acc[r];
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) y[row0 + r] = a;
    }
}

// verify-pass stand-in: read `n16` 16-byte words, NT or normal, reduce to one value
template <bool NT>
__global__ void __launch_bounds__(256) stream_read(const v4i_t* __restrict__ p, size_t n16, int* __restrict__ out) {
    int acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        v4i_t v = ld<NT>(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffff) out[0] = acc;  // keep the loads alive
}

struct Mat { int N, K; int8_t* W; __half* S; };

int main(int argc, char** argv) {
    const int R = 40;
    const size_t VERIFY = 3ull << 30;          // bytes streamed per verify pass
    const size_t EXPERT_POOL = 450ull << 20;   // MTP routed experts (q4 ~0.45 GB)
    const size_t EXPERT_STEP = 12582912;       // 8 experts x (gate+up+down) at 4.5 bpw ~ 12.6 MB
    std::vector<int> heads = {0, 8192, 16384, 24576, 32768};
    if (argc > 1) { heads.clear(); for (int i = 1; i < argc; ++i) heads.push_back(atoi(argv[i])); }

    // MTP layer dense GEMVs (N, K)
    std::vector<std::pair<int, int>> dense = {
        {2048, 4096},             // fc_embedding | fc_hidden
        {272, 8192}, {8192, 256}, // attn hc down(+inject, padded) / up
        {8192, 2048}, {512, 2048}, {512, 2048}, {640, 2048},  // q(+gate), k, v, indexer qk
        {2048, 4096},             // o
        {272, 8192}, {8192, 256}, // mlp hc down / up
        {256, 2048},              // router
        {1024, 2048}, {2048, 512} // shared expert gate|up, down
    };
    float *x, *y; int* sink;
    CK(hipMalloc(&x, KMAX * 4)); CK(hipMalloc(&y, 64 << 20)); CK(hipMalloc(&sink, 4));
    CK(hipMemset(x, 0, KMAX * 4));
    void* vbuf; CK(hipMalloc(&vbuf, VERIFY)); CK(hipMemset(vbuf, 1, VERIFY));
    int8_t* epool; CK(hipMalloc(&epool, EXPERT_POOL)); CK(hipMemset(epool, 3, EXPERT_POOL));
    __half* escale; CK(hipMalloc(&escale, EXPERT_STEP / 32)); CK(hipMemset(escale, 0, EXPERT_STEP / 32));
    std::mt19937 rng(1);

    hipStream_t st; CK(hipStreamCreate(&st));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto launch_gemv = [&](const Mat& m, bool nt) {
        dim3 grid((m.N + 15) / 16);
        if (nt) gemv_i8g64<true><<<grid, 256, 0, st>>>(m.W, m.S, x, y, m.N, m.K);
        else gemv_i8g64<false><<<grid, 256, 0, st>>>(m.W, m.S, x, y, m.N, m.K);
    };
    auto verify = [&](bool nt) {
        if (nt) stream_read<true><<<96 * 8, 256, 0, st>>>((const v4i_t*)vbuf, VERIFY / 16, sink);
        else stream_read<false><<<96 * 8, 256, 0, st>>>((const v4i_t*)vbuf, VERIFY / 16, sink);
    };
    auto timed = [&](auto fn) {
        CK(hipEventRecord(e0, st)); fn(); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); return ms * 1000.f;
    };
    auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };

    // verify stream bandwidth, for reference
    {
        std::vector<float> a, b;
        for (int i = 0; i < 5; ++i) { a.push_back(timed([&] { verify(true); })); b.push_back(timed([&] { verify(false); })); }
        printf("verify stream 3 GiB: NT %.0f us (%.0f GB/s), normal %.0f us (%.0f GB/s)\n", median(a),
               VERIFY / median(a) / 1e3, median(b), VERIFY / median(b) / 1e3);
    }
    printf("%7s %8s | %9s %9s %9s %9s | %9s %9s | %s\n", "head", "hot MB", "hot us", "afterNT", "afterRD", "cycle",
           "NT-draft", "experts", "MALL gain (afterRD-afterNT)");
    for (int H : heads) {
        std::vector<std::pair<int, int>> shapes = dense;
        if (H) shapes.push_back({H, 2048});
        std::vector<Mat> mats;
        size_t bytes = 0;
        for (auto [N, K] : shapes) {
            Mat m{N, K};
            CK(hipMalloc(&m.W, (size_t)N * K)); CK(hipMemset(m.W, 1, (size_t)N * K));
            CK(hipMalloc(&m.S, (size_t)N * (K / G) * 2)); CK(hipMemset(m.S, 0, (size_t)N * (K / G) * 2));
            bytes += (size_t)N * K + (size_t)N * (K / G) * 2;
            mats.push_back(m);
        }
        Mat ex{(int)(EXPERT_STEP / 2048), 2048, nullptr, escale};
        auto experts = [&] {
            size_t off = (rng() % (EXPERT_POOL / EXPERT_STEP)) * EXPERT_STEP;
            ex.W = epool + off;
            launch_gemv(ex, true);
        };
        auto draft = [&](bool nt) { for (auto& m : mats) launch_gemv(m, nt); experts(); };
        auto dense_only = [&](bool nt) { for (auto& m : mats) launch_gemv(m, nt); };

        for (int i = 0; i < 5; ++i) draft(false);
        CK(hipStreamSynchronize(st));
        std::vector<float> hot, aNT, aRD, cyc, ntd, exo;
        for (int r = 0; r < R; ++r) {
            hot.push_back(timed([&] { draft(false); }));
            verify(true); aNT.push_back(timed([&] { draft(false); }));
            verify(false); aRD.push_back(timed([&] { draft(false); }));
            verify(true); cyc.push_back(timed([&] { draft(false); draft(false); draft(false); }) / 3);
            verify(false); ntd.push_back(timed([&] { draft(true); }));
            exo.push_back(timed([&] { experts(); }));
        }
        float h = median(hot), n = median(aNT), d = median(aRD), c = median(cyc);
        printf("%7d %8.1f | %9.1f %9.1f %9.1f %9.1f | %9.1f %9.1f | %.1f us/step (%.0f%%)\n", H, bytes / 1e6, h, n, d,
               c, median(ntd), median(exo), d - n, 100.f * (d - n) / d);
        // dense-only split (no experts) to see the cached part's own bandwidth
        std::vector<float> dh, dd;
        for (int r = 0; r < R; ++r) {
            verify(true); dh.push_back(timed([&] { dense_only(false); }));
            verify(false); dd.push_back(timed([&] { dense_only(false); }));
        }
        printf("        dense only: after-NT %.1f us (%.0f GB/s eff), after-RD %.1f us (%.0f GB/s)\n", median(dh),
               bytes / median(dh) / 1e3, median(dd), bytes / median(dd) / 1e3);
        for (auto& m : mats) { CK(hipFree(m.W)); CK(hipFree(m.S)); }
    }
    return 0;
}
