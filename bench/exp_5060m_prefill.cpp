// Experimental benchmark (branch exp-5060m-prefill):
// Measure RTX 5060M (Blackwell, sm_120) prefill throughput in FP16, FP8 (cuBLASLt), and NVFP4 (PTX 8.7 driver JIT
// mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64), plus host-pinned PCIe transfer cost for
// layer-pipeline split (16 MB/chunk) vs per-layer offload (1.12 GB/chunk).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 bench/exp_5060m_prefill.cu -lcublasLt -lcuda -o build-pf/exp_5060m_prefill
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define LTCK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLASLt %s:%d: status %d\n", __FILE__, __LINE__, (int)s_); exit(1); } } while (0)
#define DRCK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { \
    const char* msg = nullptr; cuGetErrorString(r_, &msg); \
    fprintf(stderr, "CU %s:%d: %s (%d)\n", __FILE__, __LINE__, msg ? msg : "?", (int)r_); exit(1); } } while (0)

static double bench_lt(cublasLtHandle_t lt, cudaDataType_t dtype, int M, int N, int K, int iters = 50) {
    // Row-major Y[M, N] = X[M, K] * W[N, K]^T  <=>  Col-major Y^T[N, M] = W^T[N, K] * X^T[K, M]
    // With opA = T on W_col[K, N] -> [N, K], opB = N on X_col[K, M] -> [K, M], C_col[N, M].
    size_t elem = (dtype == CUDA_R_16F) ? 2 : 1;
    void *dA, *dB, *dC, *dW;
    size_t ws = 32 * 1024 * 1024;
    CUCK(cudaMalloc(&dA, (size_t)N * K * elem));
    CUCK(cudaMalloc(&dB, (size_t)M * K * elem));
    CUCK(cudaMalloc(&dC, (size_t)M * N * 2));
    CUCK(cudaMalloc(&dW, ws));
    CUCK(cudaMemset(dA, 0, (size_t)N * K * elem));
    CUCK(cudaMemset(dB, 0, (size_t)M * K * elem));

    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA, lB, lC;
    LTCK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    LTCK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    LTCK(cublasLtMatrixLayoutCreate(&lA, dtype, K, N, K));
    LTCK(cublasLtMatrixLayoutCreate(&lB, dtype, K, M, K));
    LTCK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, N, M, N));

    cublasLtMatmulPreference_t pref;
    LTCK(cublasLtMatmulPreferenceCreate(&pref));
    LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res;
    int found = 0;
    LTCK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &res, &found));
    if (!found) { fprintf(stderr, "no algo found for dtype %d\n", (int)dtype); return -1; }

    float alpha = 1.f, beta = 0.f;
    for (int i = 0; i < 10; ++i)
        LTCK(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, &res.algo, dW, ws, 0));
    cudaEvent_t t0, t1; CUCK(cudaEventCreate(&t0)); CUCK(cudaEventCreate(&t1));
    CUCK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        LTCK(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, &res.algo, dW, ws, 0));
    CUCK(cudaEventRecord(t1)); CUCK(cudaEventSynchronize(t1));
    float ms; CUCK(cudaEventElapsedTime(&ms, t0, t1));

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dW);
    return ms * 1000.0 / iters;
}

// PTX 8.7 NVFP4 microbenchmark kernel: sustained mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
static const char* kNvfp4Ptx = R"PTX(
.version 8.7
.target sm_120a
.address_size 64

.visible .entry nvfp4_mma_bench(
    .param .u64 out_ptr,
    .param .u32 iters
)
{
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .b32 %b<12>;
    .reg .f32 %f<16>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [iters];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;

    mov.b32 %b0, 0x22222222;
    mov.b32 %b1, 0x22222222;
    mov.b32 %b2, 0x22222222;
    mov.b32 %b3, 0x22222222;
    mov.b32 %b4, 0x22222222;
    mov.b32 %b5, 0x22222222;
    mov.b32 %b6, 0x38383838;
    mov.b32 %b7, 0x38383838;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.u32 %r3, 0;
LOOP:
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f0, %f1, %f2, %f3}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f0, %f1, %f2, %f3}, %b6, {0, 0}, %b7, {0, 0};
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f4, %f5, %f6, %f7}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f4, %f5, %f6, %f7}, %b6, {0, 0}, %b7, {0, 0};
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p0, %r3, %r0;
    @%p0 bra LOOP;

    add.f32 %f0, %f0, %f4;
    mad.lo.u32 %r0, %r1, 256, %r2;
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f0;
    ret;
}
)PTX";

int main() {
    cudaDeviceProp prop;
    CUCK(cudaGetDeviceProperties(&prop, 0));
    size_t vfree = 0, vtot = 0;
    CUCK(cudaMemGetInfo(&vfree, &vtot));
    printf("GPU: %s (sm_%d%d, %d SMs, free %.2f / %.2f GiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, vfree / 1073741824.0, vtot / 1073741824.0);

    cublasLtHandle_t lt;
    LTCK(cublasLtCreate(&lt));

    struct Shape { const char* name; int M, N, K; };
    Shape shapes[] = {
        {"qkvz (1024)",    1024, 12288, 2048},
        {"gdn_out (1024)", 1024,  2048, 4096},
        {"moe_hot (64)",     64,  1024, 2048},
    };
    for (auto& s : shapes) {
        double us16 = bench_lt(lt, CUDA_R_16F, s.M, s.N, s.K);
        double us8  = bench_lt(lt, CUDA_R_8F_E4M3, s.M, s.N, s.K);
        double flops = 2.0 * s.M * s.N * s.K;
        printf("  %-15s  FP16: %7.1f us (%5.1f TFLOPS) | FP8 E4M3: %7.1f us (%5.1f TFLOPS)\n",
               s.name, us16, flops / (us16 * 1e6), us8, flops / (us8 * 1e6));
    }

    // NVFP4 sustained tensor-core throughput via driver JIT (PTX 8.7, sm_120a)
    {
        CUmodule mod = nullptr;
        char errlog[4096] = {};
        CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* vals[2] = {errlog, (void*)(size_t)sizeof(errlog)};
        CUresult r = cuModuleLoadDataEx(&mod, kNvfp4Ptx, 2, opts, vals);
        if (r != CUDA_SUCCESS) {
            printf("  NVFP4 PTX 8.7 JIT failed (err %d): %s\n", (int)r, errlog);
        } else {
            CUfunction fn;
            DRCK(cuModuleGetFunction(&fn, mod, "nvfp4_mma_bench"));
            const int blocks = prop.multiProcessorCount * 4;
            const int threads = 256; // 8 warps/block
            const uint32_t iters = 4096;
            float* dOut; CUCK(cudaMalloc(&dOut, (size_t)blocks * threads * 4));
            void* args[2] = {&dOut, (void*)&iters};
            DRCK(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, 0, args, nullptr));
            CUCK(cudaDeviceSynchronize());
            cudaEvent_t t0, t1; CUCK(cudaEventCreate(&t0)); CUCK(cudaEventCreate(&t1));
            CUCK(cudaEventRecord(t0));
            DRCK(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, 0, args, nullptr));
            CUCK(cudaEventRecord(t1)); CUCK(cudaEventSynchronize(t1));
            float ms; CUCK(cudaEventElapsedTime(&ms, t0, t1));
            // Each warp executes 2 * iters of m16n8k64 (2 * 16 * 8 * 64 = 16384 FLOPs per MMA)
            double total_flops = (double)blocks * (threads / 32) * 2.0 * iters * (2.0 * 16 * 8 * 64);
            printf("  NVFP4 (mxf4nvf4) sustained tensor core: %.2f ms -> %.1f TFLOPS\n", ms, total_flops / (ms * 1e9));
            cudaFree(dOut);
            cuModuleUnload(mod);
        }
    }

    // Pinned host <-> 5060M transfer benchmark for 16 MB (1024-tok fp16 residual, layer-pipeline split)
    {
        const size_t bytes = 16 * 1024 * 1024;
        void *h_pin, *d_buf;
        CUCK(cudaHostAlloc(&h_pin, bytes, cudaHostAllocDefault));
        CUCK(cudaMalloc(&d_buf, bytes));
        memset(h_pin, 1, bytes);
        cudaEvent_t t0, t1; CUCK(cudaEventCreate(&t0)); CUCK(cudaEventCreate(&t1));
        for (int i = 0; i < 5; ++i) CUCK(cudaMemcpy(d_buf, h_pin, bytes, cudaMemcpyHostToDevice));
        CUCK(cudaEventRecord(t0));
        for (int i = 0; i < 50; ++i) CUCK(cudaMemcpy(d_buf, h_pin, bytes, cudaMemcpyHostToDevice));
        CUCK(cudaEventRecord(t1)); CUCK(cudaEventSynchronize(t1));
        float ms_h2d; CUCK(cudaEventElapsedTime(&ms_h2d, t0, t1));
        CUCK(cudaEventRecord(t0));
        for (int i = 0; i < 50; ++i) CUCK(cudaMemcpy(h_pin, d_buf, bytes, cudaMemcpyDeviceToHost));
        CUCK(cudaEventRecord(t1)); CUCK(cudaEventSynchronize(t1));
        float ms_d2h; CUCK(cudaEventElapsedTime(&ms_d2h, t0, t1));
        printf("  5060M PCIe 16 MB: H2D %.2f ms (%.1f GB/s) | D2H %.2f ms (%.1f GB/s)\n",
               ms_h2d / 50.0, (bytes / 1e9) / (ms_h2d / 50000.0),
               ms_d2h / 50.0, (bytes / 1e9) / (ms_d2h / 50000.0));
        cudaFreeHost(h_pin); cudaFree(d_buf);
    }

    cublasLtDestroy(lt);
    return 0;
}
