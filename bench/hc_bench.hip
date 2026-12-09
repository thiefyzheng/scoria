// Hyper-connection mix for qwen4exp decode (one token), restructured for the persistent kernel:
//   hc_down as split-K partials: lo = sum_s (1/rms_s) * Wd[:, s] . (g_s * res_s); per-stream sum of squares.
//   hc_up + gated mix: lo -> silu -> gate = Wu . lo -> mixed[i] = mean_s xn_s[i] * sigmoid(gate_s[i]).
// Reference semantics: llama.cpp src/models/qwen4exp.cpp build_hc_mix (hc=4, n_embd=2048, low rank 256, 4 inject).
// Weights int8 with fp32 scale per output; Wd stored transposed [8192 inputs][272 outputs (260 used)].
// Build: hipcc -O3 --offload-arch=gfx1100 -munsafe-fp-atomics -o hc_bench hc_bench.hip -lamdhip64
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

constexpr int NE = 2048, HC = 4, HD = NE * HC, LR = 256, NI = 4, NO = LR + NI, NOP = 272;
constexpr float EPS = 1e-6f;

// accumulators written by the producing stage, read after the barrier
struct HcAcc { float P[HC][NOP]; float ss[HC]; };

// ---- (1) hc_down partials. Block of 272 threads = 4 groups of 68; a thread owns 4 consecutive outputs.
// Block b owns residual rows [r0, r1) of every stream. Group sums meet in LDS (plain stores), then one global
// float atomic per output per block (build with -munsafe-fp-atomics: native global_atomic_add_f32, not CAS).
// Measured alternatives: 16 B/thread loads with LDS atomics 36 us, with a per-stream LDS reduction 9.1 us; this 6.9 us.
__global__ void __launch_bounds__(272) hc_down_partial(const int8_t* __restrict__ Wt, const float* __restrict__ res,
                                                      const float* __restrict__ gam, HcAcc* acc) {
    __shared__ float red[4][HC][NOP];
    __shared__ float ssr[4][HC];
    const int nb = gridDim.x, b = blockIdx.x;
    const int r0 = (int)((long)NE * b / nb), r1 = (int)((long)NE * (b + 1) / nb);
    const int grp = threadIdx.x / 68, t = threadIdx.x % 68;  // outputs 4t..4t+3
    float a[HC][4] = {};
    float ss[HC] = {};
    for (int i = r0 + grp; i < r1; i += 4) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const int k = s * NE + i;
            const float r = res[k];
            ss[s] += r * r;
            const float x = r * gam[k];
            const int w = *reinterpret_cast<const int*>(Wt + (size_t)k * NOP + 4 * t);
#pragma unroll
            for (int j = 0; j < 4; ++j) a[s][j] += (float)(int8_t)(w >> (8 * j)) * x;
        }
    }
#pragma unroll
    for (int s = 0; s < HC; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) red[grp][s][4 * t + j] = a[s][j];
        if (t == 0) ssr[grp][s] = ss[s];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < HC * NOP; idx += 272) {
        const int s = idx / NOP, o = idx % NOP;
        if (o < NO) atomicAdd(&acc->P[s][o], red[0][s][o] + red[1][s][o] + red[2][s][o] + red[3][s][o]);
    }
    if (threadIdx.x < HC) {
        const int s = threadIdx.x;
        atomicAdd(&acc->ss[s], ssr[0][s] + ssr[1][s] + ssr[2][s] + ssr[3][s]);
    }
}

// ---- (2) hc_up + gated mix. Prologue finishes lo from the accumulators (every block, redundantly).
// One wave per embedding index i: half-wave h computes gate rows of streams h and h+2 (16 lanes x 16 B = 256).
__global__ void __launch_bounds__(256) hc_up_mix(const int8_t* __restrict__ Wu, const float* __restrict__ su,
                                                const float* __restrict__ sd, const HcAcc* __restrict__ acc,
                                                const float* __restrict__ res, const float* __restrict__ gam,
                                                float* __restrict__ mixed, float* __restrict__ inject) {
    __shared__ float lo[LR];
    __shared__ float rinv[HC];
    if (threadIdx.x < HC) rinv[threadIdx.x] = rsqrtf(acc->ss[threadIdx.x] / NE + EPS);
    __syncthreads();
    for (int o = threadIdx.x; o < NO; o += 256) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) v += acc->P[s][o] * rinv[s];
        v *= sd[o] / HC;
        if (o < LR) lo[o] = v / (1.f + __expf(-v));                     // silu
        else if (blockIdx.x == 0) inject[o - LR] = v;                   // combine applies 2*sigmoid later
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, h = lane >> 4, g = lane & 15;
    float lr[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) lr[j] = lo[16 * g + j];
    const int nw = gridDim.x * 8;
    for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < NE; i += nw) {
        float m = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int s = h + 2 * q, row = s * NE + i;
            int4 w = *reinterpret_cast<const int4*>(Wu + (size_t)row * LR + 16 * g);
            const int wv[4] = {w.x, w.y, w.z, w.w};
            float d = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) d += (float)(int8_t)(wv[c] >> (8 * j)) * lr[4 * c + j];
#pragma unroll
            for (int o = 8; o; o >>= 1) d += __shfl_xor(d, o, 32);   // within the half-wave
            const float gate = d * su[row];
            const float xn = res[row] * gam[row] * rinv[s];
            m += xn / (1.f + __expf(-gate));
        }
        m += __shfl_xor(m, 16, 32);                                    // the other half-wave's two streams
        if (lane == 0) mixed[i] = m / HC;
    }
}

// ------------------------------------------------------------------ host
int main(int argc, char** argv) {
    const int NB = argc > 1 ? atoi(argv[1]) : 96;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> res(HD), gam(HD), su(HD), sd(NO);
    std::vector<int8_t> Wt((size_t)HD * NOP, 0), Wu((size_t)HD * LR);
    for (auto& v : res) v = nd(rng) * 0.5f;
    for (auto& v : gam) v = 1.f + 0.1f * nd(rng);
    for (int k = 0; k < HD; ++k) for (int o = 0; o < NO; ++o) Wt[(size_t)k * NOP + o] = (int8_t)(rng() % 255 - 127);
    for (auto& v : Wu) v = (int8_t)(rng() % 255 - 127);
    for (auto& v : sd) v = 0.02f / 127;
    for (auto& v : su) v = 0.5f / 127;

    // CPU reference (double)
    std::vector<double> rms(HC), xn(HD), lo(LR), inj(NI), mix(NE, 0.0);
    for (int s = 0; s < HC; ++s) {
        double q = 0; for (int i = 0; i < NE; ++i) q += (double)res[s * NE + i] * res[s * NE + i];
        rms[s] = std::sqrt(q / NE + EPS);
    }
    for (int k = 0; k < HD; ++k) xn[k] = res[k] * gam[k] / rms[k / NE];
    for (int o = 0; o < NO; ++o) {
        double v = 0; for (int k = 0; k < HD; ++k) v += Wt[(size_t)k * NOP + o] * xn[k];
        v *= sd[o] / HC;
        if (o < LR) lo[o] = v / (1 + std::exp(-v)); else inj[o - LR] = v;
    }
    for (int i = 0; i < NE; ++i) {
        for (int s = 0; s < HC; ++s) {
            int row = s * NE + i; double d = 0;
            for (int j = 0; j < LR; ++j) d += Wu[(size_t)row * LR + j] * lo[j];
            double gate = d * su[row];
            mix[i] += xn[row] / (1 + std::exp(-gate));
        }
        mix[i] /= HC;
    }

    auto up = [](const auto& v) { void* d; CK(hipMalloc(&d, v.size() * sizeof(v[0])));
        CK(hipMemcpy(d, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice)); return d; };
    auto* dWt = (int8_t*)up(Wt); auto* dWu = (int8_t*)up(Wu);
    auto* dres = (float*)up(res); auto* dgam = (float*)up(gam); auto* dsu = (float*)up(su); auto* dsd = (float*)up(sd);
    HcAcc* dacc; CK(hipMalloc(&dacc, sizeof(HcAcc)));
    float *dmix, *dinj; CK(hipMalloc(&dmix, NE * 4)); CK(hipMalloc(&dinj, NI * 4));

    auto run = [&](hipStream_t s) {
        CK(hipMemsetAsync(dacc, 0, sizeof(HcAcc), s));
        hc_down_partial<<<NB, 272, 0, s>>>(dWt, dres, dgam, dacc);
        hc_up_mix<<<NB, 256, 0, s>>>(dWu, dsu, dsd, dacc, dres, dgam, dmix, dinj);
    };
    hipStream_t s; CK(hipStreamCreate(&s));
    run(s); CK(hipStreamSynchronize(s));
    std::vector<float> gmix(NE), ginj(NI);
    CK(hipMemcpy(gmix.data(), dmix, NE * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ginj.data(), dinj, NI * 4, hipMemcpyDeviceToHost));
    double em = 0, mm = 0, ei = 0;
    for (int i = 0; i < NE; ++i) { em = std::max(em, std::fabs(gmix[i] - mix[i])); mm = std::max(mm, std::fabs(mix[i])); }
    for (int i = 0; i < NI; ++i) ei = std::max(ei, std::fabs(ginj[i] - inj[i]) / (std::fabs(inj[i]) + 1e-6));
    printf("check: mixed max abs err %.2e (max |mixed| %.3f), inject max rel err %.2e -> %s\n",
           em, mm, ei, (em < 1e-3 * mm && ei < 1e-3) ? "OK" : "MISMATCH");

    // timing: each kernel alone and the pair, inside graphs of 64 repetitions
    auto graph_us = [&](auto body) {
        hipGraph_t g; hipGraphExec_t ge;
        CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        for (int i = 0; i < 64; ++i) body(s);
        CK(hipStreamEndCapture(s, &g)); CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 3; ++i) CK(hipGraphLaunch(ge, s));
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        CK(hipEventRecord(a, s)); for (int i = 0; i < 20; ++i) CK(hipGraphLaunch(ge, s));
        CK(hipEventRecord(b, s)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b)); return ms * 1e3f / (20 * 64);
    };
    float t_down = graph_us([&](hipStream_t st) { hc_down_partial<<<NB, 272, 0, st>>>(dWt, dres, dgam, dacc); });
    float t_up = graph_us([&](hipStream_t st) { hc_up_mix<<<NB, 256, 0, st>>>(dWu, dsu, dsd, dacc, dres, dgam, dmix, dinj); });
    printf("hc_down partials %5.2f us (%.1f MB) | hc_up+mix %5.2f us (%.1f MB) | %d blocks\n",
           t_down, HD * NOP / 1e6, t_up, HD * LR / 1e6, NB);
    printf("(naive stages measured before: hc_down 9.5 us, hc_up 9.9 us; graph launch floor 3.6 us)\n");
    return 0;
}
