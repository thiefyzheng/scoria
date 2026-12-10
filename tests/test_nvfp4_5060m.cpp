// Unit test for PTX 8.7 NVFP4 (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64) on RTX 5060M (sm_120).
// Verifies exact A/B/C/scale lane mapping against a double-precision CPU reference.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %d: %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define DRCK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m = nullptr; cuGetErrorString(r_, &m); fprintf(stderr, "CU %d: %s\n", __LINE__, m ? m : "?"); exit(1); } } while (0)

// E2M1 table: 0..7 = {0, 0.5, 1, 1.5, 2, 3, 4, 6}, 8..15 = negative
static const float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

static uint8_t f32_to_e2m1(float x) {
    uint8_t s = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    int best = 0; float bd = fabsf(a - kE2M1[0]);
    for (int i = 1; i < 8; ++i) { float d = fabsf(a - kE2M1[i]); if (d < bd) { bd = d; best = i; } }
    return (uint8_t)(s | best);
}

// UE4M3 (unsigned E4M3, bias=7, no sign bit? Actually E4M3FN unsigned: bit7=0, bits[6:3]=exp(bias 7), bits[2:0]=mant)
static float ue4m3_to_f32(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) return ldexpf((float)m / 8.f, -6);
    return ldexpf(1.f + (float)m / 8.f, e - 7);
}
static uint8_t f32_to_ue4m3(float x) {
    if (x <= 0.f) return 0;
    int best = 1; float bd = 1e30f;
    for (int b = 1; b < 127; ++b) { float d = fabsf(x - ue4m3_to_f32((uint8_t)b)); if (d < bd) { bd = d; best = b; } }
    return (uint8_t)best;
}

// Single-tile 16x8x64 NVFP4 MMA kernel to verify exact lane mapping!
static const char* kPtx = R"PTX(
.version 8.7
.target sm_120a
.address_size 64

.visible .entry test_mma_16x8x64(
    .param .u64 pA,   // uint8_t [16][32] packed e2m1 (2 per byte)
    .param .u64 pSa,  // uint8_t [16][4]  ue4m3 scales (4 per row)
    .param .u64 pB,   // uint8_t [8][32]  packed e2m1 (2 per byte)
    .param .u64 pSb,  // uint8_t [8][4]   ue4m3 scales (4 per col)
    .param .u64 pC    // float   [16][8]
)
{
    .reg .u64 %rd<12>;
    .reg .u32 %r<16>;
    .reg .b32 %b<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [pA];
    ld.param.u64 %rd1, [pSa];
    ld.param.u64 %rd2, [pB];
    ld.param.u64 %rd3, [pSb];
    ld.param.u64 %rd4, [pC];

    mov.u32 %r0, %tid.x;        // lane 0..31
    shr.u32 %r1, %r0, 2;        // group = lane >> 2 (0..7)
    and.b32 %r2, %r0, 3;        // t4 = lane & 3 (0..3)

    // Load A: 32 bytes/row. a0=(group, t4*4B), a1=(group+8, t4*4B), a2=(group, 16+t4*4B), a3=(group+8, 16+t4*4B)
    shl.b32 %r3, %r1, 5;        // group * 32
    shl.b32 %r4, %r2, 2;        // t4 * 4
    add.u32 %r5, %r3, %r4;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.b32 %b0, [%rd6];
    ld.global.b32 %b1, [%rd6 + 256];     // + 8 * 32
    ld.global.b32 %b2, [%rd6 + 16];      // + 16B (cols 32..63)
    ld.global.b32 %b3, [%rd6 + 272];     // + 8*32 + 16

    // Load B: 32 bytes/col. b0=(group, t4*4B), b1=(group, 16+t4*4B)
    add.u64 %rd7, %rd2, %rd5;
    ld.global.b32 %b4, [%rd7];
    ld.global.b32 %b5, [%rd7 + 16];

    // Load scale_A: 4 bytes/row. For scale_vec::4X with {0, 0}:
    // Try packing: t4==0 -> rows 0..7 (4 bytes of row group), t4==1 -> rows 8..15 (4 bytes of row group+8)
    // Wait: let's load row = group + (t4 & 1)*8! (t4=0,2 -> group; t4=1,3 -> group+8)
    and.b32 %r6, %r2, 1;
    shl.b32 %r6, %r6, 3;        // (t4 & 1) * 8
    add.u32 %r7, %r1, %r6;      // row 0..15
    shl.b32 %r7, %r7, 2;        // row * 4
    cvt.u64.u32 %rd8, %r7;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.b32 %b6, [%rd8];

    // Load scale_B: 4 bytes/col -> col = group (0..7)
    shl.b32 %r8, %r1, 2;        // group * 4
    cvt.u64.u32 %rd9, %r8;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.b32 %b7, [%rd9];

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f0, %f1, %f2, %f3}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f0, %f1, %f2, %f3}, %b6, {0, 0}, %b7, {0, 0};

    // Store C: (group, t4*2), (group, t4*2+1), (group+8, t4*2), (group+8, t4*2+1)
    shl.b32 %r9, %r1, 3;        // group * 8
    shl.b32 %r10, %r2, 1;       // t4 * 2
    add.u32 %r9, %r9, %r10;
    shl.b32 %r9, %r9, 2;        // * 4 bytes
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd10, %rd4, %rd10;
    st.global.f32 [%rd10], %f0;
    st.global.f32 [%rd10 + 4], %f1;
    st.global.f32 [%rd10 + 256], %f2;   // + 8 * 8 * 4
    st.global.f32 [%rd10 + 260], %f3;
    ret;
}
)PTX";

int main() {
    CUCK(cudaFree(0));
    CUmodule mod;
    char errlog[2048] = {};
    CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* vals[2] = {errlog, (void*)(size_t)sizeof(errlog)};
    CUresult r = cuModuleLoadDataEx(&mod, kPtx, 2, opts, vals);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "JIT err %d: %s\n", (int)r, errlog); return 1; }
    CUfunction fn;
    DRCK(cuModuleGetFunction(&fn, mod, "test_mma_16x8x64"));

    // Build deterministic A[16][64], Sa[16][4], B[8][64], Sb[8][4]
    uint8_t hA[16][32], hSa[16][4], hB[8][32], hSb[8][4];
    float fA[16][64], fB[8][64];
    uint32_t seed = 42;
    auto rnd = [&]() -> float { seed = seed * 1664525u + 1013904223u; return ((float)(seed >> 16) / 32768.f) - 1.f; };
    for (int m = 0; m < 16; ++m) {
        for (int g = 0; g < 4; ++g) {
            hSa[m][g] = f32_to_ue4m3(0.25f + 0.5f * fabsf(rnd()));
            float sc = ue4m3_to_f32(hSa[m][g]);
            for (int k = 0; k < 16; k += 2) {
                uint8_t q0 = f32_to_e2m1(rnd() * 4.f), q1 = f32_to_e2m1(rnd() * 4.f);
                hA[m][g * 8 + k / 2] = (uint8_t)(q0 | (q1 << 4));
                fA[m][g * 16 + k] = kE2M1[q0] * sc;
                fA[m][g * 16 + k + 1] = kE2M1[q1] * sc;
            }
        }
    }
    for (int n = 0; n < 8; ++n) {
        for (int g = 0; g < 4; ++g) {
            hSb[n][g] = f32_to_ue4m3(0.25f + 0.5f * fabsf(rnd()));
            float sc = ue4m3_to_f32(hSb[n][g]);
            for (int k = 0; k < 16; k += 2) {
                uint8_t q0 = f32_to_e2m1(rnd() * 4.f), q1 = f32_to_e2m1(rnd() * 4.f);
                hB[n][g * 8 + k / 2] = (uint8_t)(q0 | (q1 << 4));
                fB[n][g * 16 + k] = kE2M1[q0] * sc;
                fB[n][g * 16 + k + 1] = kE2M1[q1] * sc;
            }
        }
    }

    uint8_t *dA, *dSa, *dB, *dSb; float* dC;
    CUCK(cudaMalloc(&dA, sizeof(hA))); CUCK(cudaMalloc(&dSa, sizeof(hSa)));
    CUCK(cudaMalloc(&dB, sizeof(hB))); CUCK(cudaMalloc(&dSb, sizeof(hSb)));
    CUCK(cudaMalloc(&dC, 16 * 8 * 4));
    CUCK(cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(dSa, hSa, sizeof(hSa), cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice));
    CUCK(cudaMemcpy(dSb, hSb, sizeof(hSb), cudaMemcpyHostToDevice));

    void* args[5] = {&dA, &dSa, &dB, &dSb, &dC};
    DRCK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, args, nullptr));
    CUCK(cudaDeviceSynchronize());
    float hC[16][8];
    CUCK(cudaMemcpy(hC, dC, sizeof(hC), cudaMemcpyDeviceToHost));

    double max_err = 0, max_ref = 0;
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 8; ++n) {
            double ref = 0;
            for (int k = 0; k < 64; ++k) ref += (double)fA[m][k] * fB[n][k];
            double err = fabs(hC[m][n] - ref);
            if (err > max_err) max_err = err;
            if (fabs(ref) > max_ref) max_ref = fabs(ref);
            if (m < 2 && n < 4) printf("C[%d,%d]: gpu=%.4f ref=%.4f diff=%.4e\n", m, n, hC[m][n], ref, err);
        }
    printf("NVFP4 m16n8k64 max_err=%.3e (rel=%.3e) %s\n", max_err, max_err / max_ref, max_err < 1e-3 ? "EXACT PASS" : "MISMATCH");
    return max_err < 1e-3 ? 0 : 1;
}
