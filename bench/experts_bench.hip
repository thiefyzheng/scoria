// Routed-expert decode kernels, v2, on gfx1100. One token, top-8 experts, ffn 512, hidden 2048.
// Weights: signed int4 codes (low nibble first, offset 8), group 32 along K, fp16 scale per group.
//   gate/up: per expert [512 rows][2048] each; down: per expert [2048 rows][512].
// v2: x slice in registers (no LDS restage), lane-contiguous 32 B per row, several rows' loads in flight,
//     gate+up fused with SiLU(g)*u. Timed inside a HIP graph to separate launch overhead from kernel time.
// Build: hipcc -O3 --offload-arch=gfx1100 -o experts_bench experts_bench.hip -lamdhip64
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

typedef int v4i_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ v4i_t ld_nt(const void* p) { return __builtin_nontemporal_load((const v4i_t*)p); }

constexpr int H = 2048, F = 512, E = 256, TOPK = 8, G = 32;

// dot of 32 int4 codes (16 bytes as 4 ints) against 32 floats
__device__ __forceinline__ float dot32(const v4i_t c, const float* x) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t u = (uint32_t)c[w];
#pragma unroll
        for (int j = 0; j < 8; ++j) a += (float)((int)((u >> (4 * j)) & 15) - 8) * x[w * 8 + j];
    }
    return a;
}

// ---- gate+up fused. lane l owns K slice [64l, 64l+64) = groups 2l, 2l+1. Each wave: RPW rows of gate and up.
template <int RPW>
__global__ void __launch_bounds__(128) gateup_v2(const uint8_t* __restrict__ gc, const __half* __restrict__ gs,
                                                 const uint8_t* __restrict__ uc, const __half* __restrict__ us,
                                                 const int* __restrict__ ids, const __half* __restrict__ x,
                                                 __half* __restrict__ h) {
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.y, e = ids[slot];
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RPW;
    float xr[64];
    {
        const __half2* xp = reinterpret_cast<const __half2*>(x) + lane * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) { float2 f = __half22float2(xp[i]); xr[2 * i] = f.x; xr[2 * i + 1] = f.y; }
    }
    v4i_t cg[RPW][2], cu[RPW][2];
    __half2 sg[RPW], su[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        size_t row = (size_t)e * F + row0 + r;
        const uint8_t* pg = gc + row * (H / 2) + lane * 32;
        const uint8_t* pu = uc + row * (H / 2) + lane * 32;
        cg[r][0] = ld_nt(pg); cg[r][1] = ld_nt(pg + 16);
        cu[r][0] = ld_nt(pu); cu[r][1] = ld_nt(pu + 16);
        sg[r] = reinterpret_cast<const __half2*>(gs + row * (H / G))[lane];
        su[r] = reinterpret_cast<const __half2*>(us + row * (H / G))[lane];
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float2 fg = __half22float2(sg[r]), fu = __half22float2(su[r]);
        float g = dot32(cg[r][0], xr) * fg.x + dot32(cg[r][1], xr + 32) * fg.y;
        float u = dot32(cu[r][0], xr) * fu.x + dot32(cu[r][1], xr + 32) * fu.y;
#pragma unroll
        for (int o = 16; o; o >>= 1) { g += __shfl_xor(g, o, 32); u += __shfl_xor(u, o, 32); }
        if (lane == 0) h[slot * F + row0 + r] = __float2half(g / (1.f + __expf(-g)) * u);
    }
}

// ---- down. K = 512 = 16 groups: a half-wave (16 lanes) covers one row, lane owns one group (16 B codes).
// Each wave: 2 rows at a time, RPW row-pairs. Output per slot (router weighting/combine happens elsewhere).
template <int RPW>
__global__ void __launch_bounds__(128) down_v2(const uint8_t* __restrict__ dc, const __half* __restrict__ ds,
                                               const int* __restrict__ ids, const __half* __restrict__ h,
                                               float* __restrict__ y) {
    const int lane = threadIdx.x & 31, half = lane >> 4, g = lane & 15;
    const int slot = blockIdx.y, e = ids[slot];
    const int pair0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RPW;
    float xr[32];
    {
        const __half2* xp = reinterpret_cast<const __half2*>(h + slot * F) + g * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) { float2 f = __half22float2(xp[i]); xr[2 * i] = f.x; xr[2 * i + 1] = f.y; }
    }
    v4i_t c[RPW]; __half s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        size_t row = (size_t)e * H + (pair0 + r) * 2 + half;
        c[r] = ld_nt(dc + row * (F / 2) + g * 16);
        s[r] = ds[row * (F / G) + g];
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float a = dot32(c[r], xr) * __half2float(s[r]);
#pragma unroll
        for (int o = 8; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (g == 0) y[slot * H + (pair0 + r) * 2 + half] = a;
    }
}

__global__ void empty_k() {}

// ------------------------------------------------------------------ host
static void* dev_rand(size_t bytes, std::mt19937& g) {
    std::vector<uint8_t> h(bytes);
    for (auto& v : h) v = (uint8_t)g();
    void* d; CK(hipMalloc(&d, bytes)); CK(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice));
    return d;
}
static __half* dev_scales(size_t n, float v) {
    std::vector<__half> h(n, __float2half(v));
    __half* d; CK(hipMalloc(&d, n * 2)); CK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice));
    return d;
}

// time `per_iter` launches captured into one graph, replayed; returns us per iteration
template <class F>
static float graph_us(F launch, int per_iter, int reps) {
    hipStream_t s; CK(hipStreamCreate(&s));
    hipGraph_t g; hipGraphExec_t ge;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < per_iter; ++i) launch(s, i);
    CK(hipStreamEndCapture(s, &g));
    CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < 3; ++i) CK(hipGraphLaunch(ge, s));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a, s));
    for (int i = 0; i < reps; ++i) CK(hipGraphLaunch(ge, s));
    CK(hipEventRecord(b, s)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    return ms * 1e3f / (reps * per_iter);
}

int main() {
    std::mt19937 rng(7);
    const size_t gu_codes = (size_t)E * F * H / 2, gu_sc = (size_t)E * F * (H / G);
    const size_t d_codes = (size_t)E * H * F / 2, d_sc = (size_t)E * H * (F / G);
    auto* gc = (uint8_t*)dev_rand(gu_codes, rng); auto* uc = (uint8_t*)dev_rand(gu_codes, rng);
    auto* dc = (uint8_t*)dev_rand(d_codes, rng);
    __half *gs = dev_scales(gu_sc, 0.01f), *us = dev_scales(gu_sc, 0.01f), *ds = dev_scales(d_sc, 0.01f);
    std::vector<__half> hx(H); for (auto& v : hx) v = __float2half((rng() % 2000) / 1000.f - 1.f);
    __half* x; CK(hipMalloc(&x, H * 2)); CK(hipMemcpy(x, hx.data(), H * 2, hipMemcpyHostToDevice));
    __half* h; CK(hipMalloc(&h, TOPK * F * 2));
    float* y; CK(hipMalloc(&y, TOPK * H * 4));
    // 64 distinct top-8 selections (no repeats inside one) so replays do not hit the cache
    std::vector<int> hid(64 * TOPK);
    for (int t = 0; t < 64; ++t) for (int k = 0; k < TOPK; ++k) {
        int v; bool dup;
        do { v = rng() % E; dup = false; for (int j = 0; j < k; ++j) dup |= hid[t * TOPK + j] == v; } while (dup);
        hid[t * TOPK + k] = v;
    }
    int* ids; CK(hipMalloc(&ids, hid.size() * 4)); CK(hipMemcpy(ids, hid.data(), hid.size() * 4, hipMemcpyHostToDevice));

    const double gu_bytes = 2.0 * TOPK * F * (H / 2 + (H / G) * 2);
    const double d_bytes = 1.0 * TOPK * H * (F / 2 + (F / G) * 2);

    float t0 = graph_us([&](hipStream_t s, int) { empty_k<<<1, 32, 0, s>>>(); }, 64, 50);
    printf("empty kernel in graph: %.2f us/launch\n", t0);

    auto run_gu = [&](auto rpw_tag) {
        constexpr int RPW = decltype(rpw_tag)::value;
        dim3 grid(F / (4 * RPW), TOPK);
        float t = graph_us([&](hipStream_t s, int i) {
            gateup_v2<RPW><<<grid, 128, 0, s>>>(gc, gs, uc, us, ids + (i % 64) * TOPK, x, h); }, 64, 20);
        printf("gate+up v2 RPW=%d  %6.2f us  %6.0f GB/s\n", RPW, t, gu_bytes / t / 1e3);
    };
    auto run_d = [&](auto rpw_tag) {
        constexpr int RPW = decltype(rpw_tag)::value;
        dim3 grid(H / 2 / (4 * RPW), TOPK);
        float t = graph_us([&](hipStream_t s, int i) {
            down_v2<RPW><<<grid, 128, 0, s>>>(dc, ds, ids + (i % 64) * TOPK, h, y); }, 64, 20);
        printf("down    v2 RPW=%d  %6.2f us  %6.0f GB/s\n", RPW, t, d_bytes / t / 1e3);
    };
    run_gu(std::integral_constant<int, 1>{}); run_gu(std::integral_constant<int, 2>{});
    run_gu(std::integral_constant<int, 4>{}); run_gu(std::integral_constant<int, 8>{});
    run_d(std::integral_constant<int, 1>{});  run_d(std::integral_constant<int, 2>{});
    run_d(std::integral_constant<int, 4>{});  run_d(std::integral_constant<int, 8>{});
    return 0;
}
