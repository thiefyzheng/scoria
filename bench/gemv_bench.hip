// Milestone 0: achieved bandwidth of the two decode-critical kernels on gfx1100.
//   1) dense int8 GEMV, per-row fp32 scale, fp16 activations      (qwen4exp dense projections)
//   2) routed-expert int4 GEMV, group 32 along K, fp16 scale, 8 experts per launch (gate/up and down shapes)
// Build: hipcc -O3 --offload-arch=gfx1100 -o gemv_bench gemv_bench.hip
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
__device__ __forceinline__ int4 ld_nt(const int4* p) {
    v4i_t v = __builtin_nontemporal_load(reinterpret_cast<const v4i_t*>(p));
    return make_int4(v.x, v.y, v.z, v.w);
}

// ---------------------------------------------------------------- dense int8
// W: [M][K] int8 row-major, s: [M] fp32, x: [K] fp16, y: [M] fp32.
// One wave32 per ROWS rows; each lane reads 16 bytes (dwordx4) per step.
template <int K, int ROWS>
__global__ void __launch_bounds__(256) gemv_i8(const int8_t* __restrict__ W, const float* __restrict__ s,
                                               const __half* __restrict__ x, float* __restrict__ y, int M) {
    __shared__ float xs[K];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = __half2float(x[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = (blockIdx.x * (blockDim.x / 32)) + (threadIdx.x >> 5);
    const int row0 = wave * ROWS;
    if (row0 >= M) return;
    float acc[ROWS] = {};
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int4* wr = reinterpret_cast<const int4*>(W + (size_t)(row0 + r) * K);
#pragma unroll
        for (int k16 = lane; k16 < K / 16; k16 += 32) {
            int4 v = ld_nt(wr + k16);
            const int8_t* b = reinterpret_cast<const int8_t*>(&v);
            const float* xp = xs + k16 * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[r] += (float)b[j] * xp[j];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float a = acc[r];
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0) y[row0 + r] = a * s[row0 + r];
    }
}

// ---------------------------------------------------------------- experts int4 g32
// Per expert e: codes [N][K/2] bytes (two signed int4 per byte, low nibble first), scales [N][K/32] fp16.
// Selected experts ids[8]; x: [K] fp16 (same input for all, gate/up case) ; y: [8][N] fp32.
template <int K>
__global__ void __launch_bounds__(256) gemv_q4_experts(const uint8_t* __restrict__ codes, const __half* __restrict__ sc,
                                                       const int* __restrict__ ids, const __half* __restrict__ x,
                                                       float* __restrict__ y, int N) {
    __shared__ float xs[K];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = __half2float(x[i]);
    __syncthreads();
    const int e_slot = blockIdx.y;
    const int e = ids[e_slot];
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= N) return;
    const uint8_t* cr = codes + ((size_t)e * N + row) * (K / 2);
    const __half* sr = sc + ((size_t)e * N + row) * (K / 32);
    float acc = 0.f;
    // each lane takes one 32-value group per step: 16 bytes of codes = one dwordx4
    for (int g = lane; g < K / 32; g += 32) {
        int4 v = ld_nt(reinterpret_cast<const int4*>(cr) + g);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
        const float* xp = xs + g * 32;
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int lo = (int)(b[j] & 15) - 8, hi = (int)(b[j] >> 4) - 8;
            a += lo * xp[2 * j] + hi * xp[2 * j + 1];
        }
        acc += a * __half2float(sr[g]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor(acc, o, 32);
    if (lane == 0) y[(size_t)e_slot * N + row] = acc;
}

template <class F>
static float time_ms(F f, int iters) {
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int i = 0; i < 5; ++i) f();
    CK(hipEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    return ms / iters;
}

static void* dev_rand(size_t bytes, std::mt19937& g) {
    std::vector<uint8_t> h(bytes);
    for (auto& v : h) v = (uint8_t)g();
    void* d; CK(hipMalloc(&d, bytes)); CK(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice));
    return d;
}

template <int K>
static void bench_dense(int M, const char* name, std::mt19937& g) {
    // Weight set larger than the 96 MB Infinity Cache: rotate over copies so reads come from GDDR6.
    const int copies = std::max(1, (int)(256.0e6 / ((double)M * K)) + 1);
    std::vector<int8_t*> W(copies);
    for (auto& w : W) w = (int8_t*)dev_rand((size_t)M * K, g);
    float* s; CK(hipMalloc(&s, M * 4)); CK(hipMemset(s, 0, M * 4));
    __half* x = (__half*)dev_rand(K * 2, g);
    float* y; CK(hipMalloc(&y, M * 4));
    constexpr int ROWS = 2;
    const int waves = (M + ROWS - 1) / ROWS, blocks = (waves + 7) / 8;
    int it = 0;
    float ms = time_ms([&] { gemv_i8<K, ROWS><<<blocks, 256>>>(W[it++ % copies], s, x, y, M); }, 200);
    double bytes = (double)M * K + M * 4;
    printf("dense i8  %-14s M=%5d K=%4d  %7.1f us  %6.1f GB/s\n", name, M, K, ms * 1e3, bytes / ms / 1e6);
    for (auto w : W) CK(hipFree(w));
    CK(hipFree(s)); CK(hipFree(x)); CK(hipFree(y));
}

template <int K>
static void bench_experts(int N, const char* name, std::mt19937& g) {
    const int E = 256, TOPK = 8;
    size_t cbytes = (size_t)E * N * K / 2, sbytes = (size_t)E * N * (K / 32) * 2;
    uint8_t* codes = (uint8_t*)dev_rand(cbytes, g);
    __half* sc; CK(hipMalloc(&sc, sbytes)); CK(hipMemset(sc, 0, sbytes));
    __half* x = (__half*)dev_rand(K * 2, g);
    float* y; CK(hipMalloc(&y, TOPK * N * 4));
    int* ids; CK(hipMalloc(&ids, 64 * TOPK * 4));
    // 64 different expert selections so consecutive calls do not hit cache
    std::vector<int> hid(64 * TOPK);
    for (auto& v : hid) v = g() % E;
    CK(hipMemcpy(ids, hid.data(), hid.size() * 4, hipMemcpyHostToDevice));
    dim3 grid((N + 7) / 8, TOPK);
    int it = 0;
    float ms = time_ms([&] { gemv_q4_experts<K><<<grid, 256>>>(codes, sc, ids + (it++ % 64) * TOPK, x, y, N); }, 200);
    double bytes = (double)TOPK * N * (K / 2 + K / 32 * 2);
    printf("experts q4 %-13s N=%5d K=%4d  %7.1f us  %6.1f GB/s  (8 experts)\n", name, N, K, ms * 1e3, bytes / ms / 1e6);
    CK(hipFree(codes)); CK(hipFree(sc)); CK(hipFree(x)); CK(hipFree(y)); CK(hipFree(ids));
}

int main() {
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    printf("%s  %s  CUs=%d\n", p.name, p.gcnArchName, p.multiProcessorCount);
    std::mt19937 g(1);
    bench_dense<2048>(12288, "attn_qkv_gate", g);
    bench_dense<2048>(8192, "attn_q", g);
    bench_dense<4096>(2048, "ssm_out", g);
    bench_dense<2048>(248320, "output head", g);
    bench_dense<2048>(512, "shexp up", g);
    bench_experts<2048>(512, "gate|up", g);
    bench_experts<512>(2048, "down", g);
    return 0;
}
