// Which load cache policy keeps the MTP drafter's dense weights resident in the 96 MB MALL while the main model
// streams ~3 GB per verify with slc+dlc (what __builtin_nontemporal_load emits on gfx1100)?
//
// Draft stand-in: int8 GEMV, K = 2048, f16 scale per 64, NSET MB of rows (the drafter's dense set is ~67 MB),
// split into 6 launches like the real layer. Loads are buffer_load_b128 with an explicit policy:
//   aux 0 = none (normal), 2 = slc, 4 = dlc, 6 = slc+dlc (= nontemporal)
// Per policy, median over R cycles of: stream(3 GB, slc+dlc) -> draft (timed) -> draft (timed, "again").
// Build: hipcc -O3 --offload-arch=gfx1100 -o mall_policy_bench mall_policy_bench.hip
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

typedef int v4i_t __attribute__((ext_vector_type(4)));
constexpr int K = 2048, G = 64, RPW = 2;

template <int AUX> __device__ __forceinline__ v4i_t ldp(__amdgpu_buffer_rsrc_t r, unsigned off) {
    return __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, AUX);
}
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, 0x7fffffff, 0x31014000);
}

// one wave per RPW rows; lane l takes 16-byte slices l, l+32, ... (K/16 = 128 slices -> 4 per lane)
template <int AUX>
__global__ void __launch_bounds__(256) gemv(const int8_t* __restrict__ W, const __half* __restrict__ S,
                                            const float* __restrict__ x, float* __restrict__ y, int N) {
    __shared__ float xs[K];
    for (int i = threadIdx.x; i < K; i += 256) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RPW;
    const auto r = rsrc(W);
    v4i_t w[RPW][4];
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = min(row0 + q, N - 1);
            w[q][c] = ldp<AUX>(r, (unsigned)((size_t)row * K + (c * 32 + lane) * 16));
        }
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int row = row0 + q;
        float a = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int k0 = (c * 32 + lane) * 16;
            const float s = __half2float(S[(size_t)min(row, N - 1) * (K / G) + k0 / G]);
            const int8_t* b = reinterpret_cast<const int8_t*>(&w[q][c]);
            float t = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) t += b[j] * xs[k0 + j];
            a += s * t;
        }
        for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row < N) y[row] = a;
    }
}

__global__ void stream(const v4i_t* __restrict__ p, size_t n, int* out) {
    v4i_t a{0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        a ^= __builtin_nontemporal_load(p + i);
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x7fffffff) *out = 1;
}

int main(int argc, char** argv) {
    const int NSET = argc > 1 ? atoi(argv[1]) : 64;     // MB of draft weights
    const int R = argc > 2 ? atoi(argv[2]) : 40;
    const size_t SB = 3ull << 30;
    const int NL = 6;                                   // launches per draft (layer split)
    const int Ntot = (int)(((size_t)NSET << 20) / K), Nl = Ntot / NL;
    int8_t* W; __half* S; float *x, *y; v4i_t* sbuf; int* o;
    CK(hipMalloc(&W, (size_t)Ntot * K)); CK(hipMalloc(&S, (size_t)Ntot * (K / G) * 2));
    CK(hipMalloc(&x, K * 4)); CK(hipMalloc(&y, (size_t)Ntot * 4)); CK(hipMalloc(&sbuf, SB)); CK(hipMalloc(&o, 4));
    {
        std::vector<int8_t> h((size_t)Ntot * K); for (size_t i = 0; i < h.size(); ++i) h[i] = (int8_t)((i * 2654435761u) >> 24);
        CK(hipMemcpy(W, h.data(), h.size(), hipMemcpyHostToDevice));
        std::vector<__half> hs((size_t)Ntot * (K / G)); for (size_t i = 0; i < hs.size(); ++i) hs[i] = __float2half(0.01f * (1 + i % 7));
        CK(hipMemcpy(S, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));
        std::vector<float> hx(K); for (int i = 0; i < K; ++i) hx[i] = 0.001f * (i % 13 - 6);
        CK(hipMemcpy(x, hx.data(), K * 4, hipMemcpyHostToDevice));
        CK(hipMemset(sbuf, 1, SB));
    }
    hipEvent_t e0, e1, e2;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1)); CK(hipEventCreate(&e2));
    auto draft = [&](int aux) {
        for (int l = 0; l < NL; ++l) {
            const int8_t* w = W + (size_t)l * Nl * K; const __half* s = S + (size_t)l * Nl * (K / G); float* yy = y + (size_t)l * Nl;
            const dim3 g((Nl + 15) / 16);
            switch (aux) {
            case 0: gemv<0><<<g, 256>>>(w, s, x, yy, Nl); break;
            case 2: gemv<2><<<g, 256>>>(w, s, x, yy, Nl); break;
            case 4: gemv<4><<<g, 256>>>(w, s, x, yy, Nl); break;
            case 6: gemv<6><<<g, 256>>>(w, s, x, yy, Nl); break;
            }
        }
    };
    // correctness: all policies give the same y
    std::vector<float> ref((size_t)Ntot), cur((size_t)Ntot);
    for (int aux : {0, 2, 4, 6}) {
        draft(aux); CK(hipDeviceSynchronize());
        CK(hipMemcpy(aux ? cur.data() : ref.data(), y, (size_t)Ntot * 4, hipMemcpyDeviceToHost));
        if (aux && cur != ref) { printf("policy %d: MISMATCH\n", aux); return 1; }
    }
    printf("draft set %d MB in %d launches, verify stream 3 GiB slc+dlc; outputs identical across policies\n", NSET, NL);
    printf("  policy        after-stream us   again us   eff GB/s after-stream\n");
    const char* nm[7] = {"none", "", "slc", "", "dlc", "", "slc+dlc (NT)"};
    for (int aux : {0, 2, 4, 6}) {
        std::vector<float> ta, tb;
        for (int r = 0; r < R + 3; ++r) {
            stream<<<960, 256>>>(sbuf, SB / 16, o);
            CK(hipEventRecord(e0)); draft(aux); CK(hipEventRecord(e1)); draft(aux); CK(hipEventRecord(e2));
            CK(hipEventSynchronize(e2));
            float a, b; CK(hipEventElapsedTime(&a, e0, e1)); CK(hipEventElapsedTime(&b, e1, e2));
            if (r >= 3) { ta.push_back(a * 1000); tb.push_back(b * 1000); }
        }
        std::sort(ta.begin(), ta.end()); std::sort(tb.begin(), tb.end());
        const float ma = ta[ta.size() / 2], mb = tb[tb.size() / 2];
        printf("  %-13s %14.1f %10.1f %12.0f\n", nm[aux], ma, mb, (double)Ntot * K * 1.03 / (ma * 1e3));
    }
    return 0;
}
