// Persistent decode kernel vs graph of kernels, on gfx1100.
// A synthetic qwen4exp GDN layer = 9 dependent GEMV stages with the real per-layer byte volumes (int8 rows):
//   hc_down 260x8192 | hc_up 8192x256 | gdn in-proj 12288x2048 | ssm_out 2048x4096 |
//   hc_down 260x8192 | hc_up 8192x256 | router+shexp 1536x2048 | experts g/u 4608x2048 | experts down 2816x2048
// Each stage reads the previous stage's output (true dependency), so stages need a grid-wide sync.
//   A) graph: one kernel per stage, captured in a HIP graph
//   B) persistent: one cooperative kernel, grid barrier between stages
//   C) persistent + prefetch: before the barrier each wave loads its first row of the next stage into registers
// Also: cost of a bare grid barrier.
// Build: hipcc -O3 --offload-arch=gfx1100 -o persist_bench persist_bench.hip -lamdhip64
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

typedef int v4i_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ v4i_t ld_nt(const void* p) { return __builtin_nontemporal_load((const v4i_t*)p); }

constexpr int KMAX = 8192, BLOCK = 256, WAVES = BLOCK / 32, PRE = KMAX / 16 / 32;  // 16 x 16B per lane

struct Stage { const int8_t* W; const float* s; const __half* x; __half* y; int M, K; };

struct Barrier { unsigned count; unsigned pad[63]; unsigned gen; };

__device__ __forceinline__ void grid_barrier(Barrier* b, unsigned nblocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned g = __hip_atomic_load(&b->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __atomic_thread_fence(__ATOMIC_RELEASE);  // publish this block's stores
        if (__hip_atomic_fetch_add(&b->count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nblocks - 1) {
            __hip_atomic_store(&b->count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&b->gen, g + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&b->gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == g)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // drop stale L0/L1 lines for every wave
}

__device__ __forceinline__ float dot16(v4i_t w, const __half* x) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int v = w[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) a += (float)(int8_t)(v >> (8 * j)) * __half2float(x[i * 4 + j]);
    }
    return a;
}

// one row of y = W x; optional pre-loaded chunks for this row
template <bool HAS_PRE>
__device__ __forceinline__ void gemv_row(const Stage& st, int row, const __half* xs, int lane, const v4i_t* pre) {
    const int nch = st.K / 16;
    const int8_t* wr = st.W + (size_t)row * st.K;
    float a = 0.f;
    int i = 0;
    for (int c = lane; c < nch; c += 32, ++i) {
        v4i_t w = (HAS_PRE && i < PRE) ? pre[i] : ld_nt(wr + c * 16);
        a += dot16(w, xs + c * 16);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0) st.y[row] = __float2half(a * st.s[row]);
}

__device__ __forceinline__ void stage_x(const Stage& st, __half* xs) {
    for (int i = threadIdx.x; i < st.K; i += BLOCK) xs[i] = st.x[i];
    __syncthreads();
}

// ---- A) one stage per launch
__global__ void __launch_bounds__(BLOCK) stage_kernel(Stage st) {
    __shared__ __half xs[KMAX];
    stage_x(st, xs);
    const int lane = threadIdx.x & 31, gw = blockIdx.x * WAVES + (threadIdx.x >> 5), nw = gridDim.x * WAVES;
    for (int row = gw; row < st.M; row += nw) gemv_row<false>(st, row, xs, lane, nullptr);
}

// ---- B/C) persistent
template <bool PREFETCH>
__global__ void __launch_bounds__(BLOCK) persist_kernel(const Stage* __restrict__ stages, int nst, Barrier* bar) {
    __shared__ __half xs[KMAX];
    const int lane = threadIdx.x & 31, gw = blockIdx.x * WAVES + (threadIdx.x >> 5), nw = gridDim.x * WAVES;
    v4i_t pre[PRE];
    bool have_pre = false;
    for (int s = 0; s < nst; ++s) {
        const Stage st = stages[s];
        stage_x(st, xs);
        int row = gw;
        if (PREFETCH && have_pre && row < st.M) { gemv_row<true>(st, row, xs, lane, pre); row += nw; }
        for (; row < st.M; row += nw) gemv_row<false>(st, row, xs, lane, nullptr);
        have_pre = false;
        if (PREFETCH && s + 1 < nst) {  // weights do not depend on activations: load before waiting
            const Stage nx = stages[s + 1];
            if (gw < nx.M) {
                const int8_t* wr = nx.W + (size_t)gw * nx.K;
                int i = 0;
                for (int c = lane; c < nx.K / 16 && i < PRE; c += 32, ++i) pre[i] = ld_nt(wr + c * 16);
                have_pre = true;
            }
        }
        if (s + 1 < nst) grid_barrier(bar, gridDim.x);
    }
}

__global__ void __launch_bounds__(BLOCK) barrier_only(Barrier* bar, int n) {
    for (int i = 0; i < n; ++i) grid_barrier(bar, gridDim.x);
}

// ------------------------------------------------------------------ host
int main(int argc, char** argv) {
    int nblocks = argc > 1 ? atoi(argv[1]) : 0;
    const int LAYERS = 8;
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    int per_sm = 0;
    CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, persist_kernel<true>, BLOCK, 0));
    if (!nblocks) nblocks = p.multiProcessorCount * per_sm;
    printf("%s: %d multiprocessors, %d co-resident %d-thread blocks each -> using %d blocks\n",
           p.name, p.multiProcessorCount, per_sm, BLOCK, nblocks);

    const int shapes[9][2] = {{260, 8192}, {8192, 256}, {12288, 2048}, {2048, 4096}, {260, 8192},
                              {8192, 256}, {1536, 2048}, {4608, 2048}, {2816, 2048}};
    std::mt19937 rng(3);
    std::vector<Stage> st;
    __half* act; CK(hipMalloc(&act, 2 * 16384 * sizeof(__half)));
    CK(hipMemset(act, 0, 2 * 16384 * sizeof(__half)));
    double layer_bytes = 0;
    for (int l = 0; l < LAYERS; ++l)
        for (int i = 0; i < 9; ++i) {
            int M = shapes[i][0], K = shapes[i][1];
            size_t wb = (size_t)M * K;
            std::vector<int8_t> hw(wb); for (auto& v : hw) v = (int8_t)(rng() % 7 - 3);
            int8_t* W; CK(hipMalloc(&W, wb)); CK(hipMemcpy(W, hw.data(), wb, hipMemcpyHostToDevice));
            std::vector<float> hs(M, 1.0f / 64);
            float* s; CK(hipMalloc(&s, M * 4)); CK(hipMemcpy(s, hs.data(), M * 4, hipMemcpyHostToDevice));
            int k = (int)st.size();
            st.push_back({W, s, act + (k % 2) * 16384, act + ((k + 1) % 2) * 16384, M, K});  // ping-pong
            if (l == 0) layer_bytes += wb + M * 4;
        }
    Stage* dst; CK(hipMalloc(&dst, st.size() * sizeof(Stage)));
    CK(hipMemcpy(dst, st.data(), st.size() * sizeof(Stage), hipMemcpyHostToDevice));
    Barrier* bar; CK(hipMalloc(&bar, sizeof(Barrier))); CK(hipMemset(bar, 0, sizeof(Barrier)));
    const int nst = (int)st.size();

    hipStream_t s; CK(hipStreamCreate(&s));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    auto timed = [&](auto fn, int reps) {
        for (int i = 0; i < 3; ++i) fn();
        CK(hipEventRecord(a, s));
        for (int i = 0; i < reps; ++i) fn();
        CK(hipEventRecord(b, s)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b)); return ms * 1e3f / reps;
    };

    // bare barrier
    {
        int n = 1000; void* args[] = {&bar, &n};
        float us = timed([&] { CK(hipLaunchCooperativeKernel((void*)barrier_only, dim3(nblocks), dim3(BLOCK), args, 0, s)); }, 5);
        printf("grid barrier: %.2f us each (%d blocks)\n", us / n, nblocks);
    }
    // A) graph
    {
        hipGraph_t g; hipGraphExec_t ge;
        CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        for (auto& x : st) stage_kernel<<<nblocks, BLOCK, 0, s>>>(x);
        CK(hipStreamEndCapture(s, &g)); CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        float us = timed([&] { CK(hipGraphLaunch(ge, s)); }, 20);
        printf("A graph of %d kernels     : %7.1f us/layer  %6.0f GB/s\n", nst, us / LAYERS, layer_bytes * LAYERS / us / 1e3);
    }
    // B, C) persistent
    for (int pf = 0; pf < 2; ++pf) {
        int n = nst; void* args[] = {&dst, &n, &bar};
        void* fn = pf ? (void*)persist_kernel<true> : (void*)persist_kernel<false>;
        float us = timed([&] { CK(hipLaunchCooperativeKernel(fn, dim3(nblocks), dim3(BLOCK), args, 0, s)); }, 20);
        printf("%s persistent%s : %7.1f us/layer  %6.0f GB/s\n", pf ? "C" : "B", pf ? " + prefetch" : "           ",
               us / LAYERS, layer_bytes * LAYERS / us / 1e3);
    }
    // per-stage breakdown: each stage shape alone, 8 copies (one per layer) in a graph
    const char* names[9] = {"hc_down 260x8192", "hc_up 8192x256", "gdn_in 12288x2048", "ssm_out 2048x4096",
                            "hc_down 260x8192", "hc_up 8192x256", "router+shexp", "experts g/u", "experts down"};
    for (int i = 0; i < 9; ++i) {
        hipGraph_t g; hipGraphExec_t ge;
        CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        for (int l = 0; l < LAYERS; ++l) stage_kernel<<<nblocks, BLOCK, 0, s>>>(st[l * 9 + i]);
        CK(hipStreamEndCapture(s, &g)); CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        float us = timed([&] { CK(hipGraphLaunch(ge, s)); }, 50) / LAYERS;
        double bytes = (double)st[i].M * st[i].K;
        printf("  %-20s %6.1f us  %6.0f GB/s  (ideal %5.1f us)\n", names[i], us, bytes / us / 1e3, bytes / 900e3);
    }
    printf("layer = %.1f MB of weights; at 900 GB/s that is %.1f us\n", layer_bytes / 1e6, layer_bytes / 900e3);
    return 0;
}
