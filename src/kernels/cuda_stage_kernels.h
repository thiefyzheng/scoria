// CUDA C++ (NVRTC) and PTX 8.7 (NVFP4 mxf4nvf4) kernel sources for RTX 5060M layer-pipeline prefill offload.
// Experimental (branch exp-5060m-prefill).
#pragma once

namespace scoria::cuda_kern {

// PTX 8.7 NVFP4 grouped MoE GEMM kernels (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64).
// Exact lane mapping verified to 0.000e+00 error in tests/test_nvfp4_5060m.cpp.
static const char* kNvfp4MoePtx = R"PTX(
.version 8.7
.target sm_120a
.address_size 64

// MoETile struct: { int exp; int start; int count; } (12 bytes)
// Grid: (F / 32 = 16, max_tiles), Block: 128 (4 warps = 2 M-warps of 16 x 2 N-warps of 16).
// Each warp computes 16 rows x 16 cols (2 n8 tiles) of both gate and up, then silu(gate)*up -> eh_f32[pair, 512].
.visible .entry nvfp4_moe_gateup(
    .param .u64 pWg,       // uint8_t [256 * 512 * 1024] packed e2m1 (K=2048 -> 1024 B/row)
    .param .u64 pSg,       // uint8_t [256 * 512 * 128]  ue4m3 scales (128 B/row)
    .param .u64 pWu,       // uint8_t [256 * 512 * 1024]
    .param .u64 pSu,       // uint8_t [256 * 512 * 128]
    .param .u64 pX,        // uint8_t [M * 1024]         packed e2m1 activations
    .param .u64 pSx,       // uint8_t [M * 128]          ue4m3 activation scales
    .param .u64 pTok,      // int32_t [M * 8]            sorted_tok
    .param .u64 pTiles,    // MoETile [max_tiles]
    .param .u64 pNTiles,   // int32_t *n_tiles
    .param .u64 pEh        // float   [M * 8 * 512]      output silu(g)*u
)
{
    .reg .u64 %rd<28>;
    .reg .u32 %r<36>;
    .reg .b32 %b<20>;
    .reg .f32 %f<24>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [pNTiles];
    ld.global.u32 %r0, [%rd0];
    mov.u32 %r1, %ctaid.y;
    setp.ge.s32 %p0, %r1, %r0;
    @%p0 bra DONE;

    // Load MoETile: exp=%r2, start=%r3, count=%r4
    ld.param.u64 %rd1, [pTiles];
    mul.lo.u32 %r5, %r1, 12;
    cvt.u64.u32 %rd2, %r5;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.u32 %r2, [%rd2];
    ld.global.u32 %r3, [%rd2 + 4];
    ld.global.u32 %r4, [%rd2 + 8];

    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;       // warp 0..3
    and.b32 %r8, %r6, 31;      // lane 0..31
    shr.u32 %r9, %r7, 1;       // wm_idx 0..1
    shl.b32 %r9, %r9, 4;       // wm = 0 or 16
    setp.ge.s32 %p1, %r9, %r4; // if wm >= count, exit warp!
    @%p1 bra DONE;

    and.b32 %r10, %r7, 1;      // wn_idx 0..1
    shl.b32 %r10, %r10, 4;     // wn = 0 or 16
    mov.u32 %r11, %ctaid.x;
    shl.b32 %r11, %r11, 5;     // n0 = blockIdx.x * 32
    add.u32 %r11, %r11, %r10;  // col_base = n0 + wn

    shr.u32 %r12, %r8, 2;      // group = lane >> 2 (0..7)
    and.b32 %r13, %r8, 3;      // t4 = lane & 3 (0..3)

    // Token rows for this lane: row0 = wm + group, row1 = wm + group + 8
    add.u32 %r14, %r9, %r12;   // row0
    add.u32 %r15, %r14, 8;     // row1
    setp.lt.s32 %p2, %r14, %r4;
    setp.lt.s32 %p3, %r15, %r4;

    ld.param.u64 %rd3, [pTok];
    mov.u32 %r16, 0;           // tok0
    mov.u32 %r17, 0;           // tok1
    @%p2 add.u32 %r18, %r3, %r14;
    @%p2 cvt.u64.u32 %rd4, %r18;
    @%p2 shl.b64 %rd4, %rd4, 2;
    @%p2 add.u64 %rd4, %rd3, %rd4;
    @%p2 ld.global.u32 %r16, [%rd4];
    @%p3 add.u32 %r19, %r3, %r15;
    @%p3 cvt.u64.u32 %rd5, %r19;
    @%p3 shl.b64 %rd5, %rd5, 2;
    @%p3 add.u64 %rd5, %rd3, %rd5;
    @%p3 ld.global.u32 %r17, [%rd5];

    // Base pointers for X[tok0], X[tok1], Sx[tok_sc] (where tok_sc = (t4&1)==0 ? tok0 : tok1)
    ld.param.u64 %rd6, [pX];
    ld.param.u64 %rd7, [pSx];
    shl.b32 %r20, %r13, 2;     // t4 * 4 bytes (within 32B K-chunk)
    mul.wide.u32 %rd8, %r16, 1024;
    add.u64 %rd8, %rd6, %rd8;
    cvt.u64.u32 %rd9, %r20;
    add.u64 %rd8, %rd8, %rd9;  // pX0 = X + tok0*1024 + t4*4
    mul.wide.u32 %rd10, %r17, 1024;
    add.u64 %rd10, %rd6, %rd10;
    add.u64 %rd10, %rd10, %rd9; // pX1 = X + tok1*1024 + t4*4

    and.b32 %r21, %r13, 1;
    setp.eq.u32 %p4, %r21, 0;
    selp.u32 %r22, %r16, %r17, %p4;  // tok_sc
    @%p4 mov.pred %p5, %p2;          // valid_sc
    @!%p4 mov.pred %p5, %p3;
    mul.wide.u32 %rd11, %r22, 128;
    add.u64 %rd11, %rd7, %rd11;      // pSx_row = Sx + tok_sc*128

    // Base pointers for Wg/Wu/Sg/Su: row_w0 = exp*512 + col_base + group, row_w1 = row_w0 + 8
    shl.b32 %r23, %r2, 9;      // exp * 512
    add.u32 %r23, %r23, %r11;
    add.u32 %r23, %r23, %r12;  // row_w0
    mul.wide.u32 %rd12, %r23, 1024;
    add.u64 %rd12, %rd12, %rd9; // + t4*4
    mul.wide.u32 %rd13, %r23, 128;

    ld.param.u64 %rd14, [pWg]; add.u64 %rd14, %rd14, %rd12; // pWg0
    ld.param.u64 %rd15, [pSg]; add.u64 %rd15, %rd15, %rd13; // pSg0
    ld.param.u64 %rd16, [pWu]; add.u64 %rd16, %rd16, %rd12; // pWu0
    ld.param.u64 %rd17, [pSu]; add.u64 %rd17, %rd17, %rd13; // pSu0

    // Zero 4x4 = 16 f32 accumulators: cg0(f0..3), cg1(f4..7), cu0(f8..11), cu1(f12..15)
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    mov.u32 %r24, 0;           // k_step = 0..31 (K=2048 / 64 = 32)
KLOOP:
    // Load A & sA
    mov.b32 %b0, 0; mov.b32 %b1, 0; mov.b32 %b2, 0; mov.b32 %b3, 0; mov.b32 %b6, 0;
    @%p2 ld.global.b32 %b0, [%rd8];
    @%p2 ld.global.b32 %b2, [%rd8 + 16];
    @%p3 ld.global.b32 %b1, [%rd10];
    @%p3 ld.global.b32 %b3, [%rd10 + 16];
    @%p5 ld.global.b32 %b6, [%rd11];

    // Gate tile 0 (col_base + 0..7)
    ld.global.b32 %b4, [%rd14];
    ld.global.b32 %b5, [%rd14 + 16];
    ld.global.b32 %b7, [%rd15];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f0, %f1, %f2, %f3}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f0, %f1, %f2, %f3}, %b6, {0, 0}, %b7, {0, 0};

    // Gate tile 1 (col_base + 8..15: + 8*1024 = +8192B for W, + 8*128 = +1024B for S)
    ld.global.b32 %b4, [%rd14 + 8192];
    ld.global.b32 %b5, [%rd14 + 8208];
    ld.global.b32 %b7, [%rd15 + 1024];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f4, %f5, %f6, %f7}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f4, %f5, %f6, %f7}, %b6, {0, 0}, %b7, {0, 0};

    // Up tile 0
    ld.global.b32 %b4, [%rd16];
    ld.global.b32 %b5, [%rd16 + 16];
    ld.global.b32 %b7, [%rd17];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f8, %f9, %f10, %f11}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f8, %f9, %f10, %f11}, %b6, {0, 0}, %b7, {0, 0};

    // Up tile 1
    ld.global.b32 %b4, [%rd16 + 8192];
    ld.global.b32 %b5, [%rd16 + 8208];
    ld.global.b32 %b7, [%rd17 + 1024];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f12, %f13, %f14, %f15}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f12, %f13, %f14, %f15}, %b6, {0, 0}, %b7, {0, 0};

    add.u64 %rd8, %rd8, 32;
    add.u64 %rd10, %rd10, 32;
    add.u64 %rd11, %rd11, 4;
    add.u64 %rd14, %rd14, 32;
    add.u64 %rd15, %rd15, 4;
    add.u64 %rd16, %rd16, 32;
    add.u64 %rd17, %rd17, 4;

    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p6, %r24, 32;
    @%p6 bra KLOOP;

    // Epilogue: scale by 1/512 (undoes 64x weight * 8x act UE4M3 pre-scale), then silu(g)*u -> pEh
    mul.f32 %f0, %f0, 0f3B000000; mul.f32 %f1, %f1, 0f3B000000; mul.f32 %f2, %f2, 0f3B000000; mul.f32 %f3, %f3, 0f3B000000;
    mul.f32 %f4, %f4, 0f3B000000; mul.f32 %f5, %f5, 0f3B000000; mul.f32 %f6, %f6, 0f3B000000; mul.f32 %f7, %f7, 0f3B000000;
    mul.f32 %f8, %f8, 0f3B000000; mul.f32 %f9, %f9, 0f3B000000; mul.f32 %f10, %f10, 0f3B000000; mul.f32 %f11, %f11, 0f3B000000;
    mul.f32 %f12, %f12, 0f3B000000; mul.f32 %f13, %f13, 0f3B000000; mul.f32 %f14, %f14, 0f3B000000; mul.f32 %f15, %f15, 0f3B000000;
    ld.param.u64 %rd18, [pEh];
    shl.b32 %r25, %r13, 1;     // t4 * 2
    add.u32 %r25, %r11, %r25;  // col0 = col_base + t4*2
    mov.f32 %f20, 0fBFB8AA3B;  // -log2(e) = -1.44269504

    // Helper macro-like sequence for row0 (if p2)
    @!%p2 bra ROW1;
    add.u32 %r26, %r3, %r14;   // start + row0
    mul.wide.u32 %rd19, %r26, 2048; // * 512 * 4B
    cvt.u64.u32 %rd20, %r25;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd19, %rd18, %rd19;
    add.u64 %rd19, %rd19, %rd20;
    // (row0, col0): f0, f8
    mul.f32 %f16, %f0, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f0, %f16; mul.f32 %f16, %f16, %f8;
    st.global.f32 [%rd19], %f16;
    // (row0, col0+1): f1, f9
    mul.f32 %f16, %f1, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f1, %f16; mul.f32 %f16, %f16, %f9;
    st.global.f32 [%rd19 + 4], %f16;
    // (row0, col0+8): f4, f12
    mul.f32 %f16, %f4, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f4, %f16; mul.f32 %f16, %f16, %f12;
    st.global.f32 [%rd19 + 32], %f16;
    // (row0, col0+9): f5, f13
    mul.f32 %f16, %f5, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f5, %f16; mul.f32 %f16, %f16, %f13;
    st.global.f32 [%rd19 + 36], %f16;

ROW1:
    @!%p3 bra DONE;
    add.u32 %r26, %r3, %r15;   // start + row1
    mul.wide.u32 %rd19, %r26, 2048;
    cvt.u64.u32 %rd20, %r25;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd19, %rd18, %rd19;
    add.u64 %rd19, %rd19, %rd20;
    // (row1, col0): f2, f10
    mul.f32 %f16, %f2, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f2, %f16; mul.f32 %f16, %f16, %f10;
    st.global.f32 [%rd19], %f16;
    // (row1, col0+1): f3, f11
    mul.f32 %f16, %f3, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f3, %f16; mul.f32 %f16, %f16, %f11;
    st.global.f32 [%rd19 + 4], %f16;
    // (row1, col0+8): f6, f14
    mul.f32 %f16, %f6, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f6, %f16; mul.f32 %f16, %f16, %f14;
    st.global.f32 [%rd19 + 32], %f16;
    // (row1, col0+9): f7, f15
    mul.f32 %f16, %f7, %f20; ex2.approx.f32 %f16, %f16; add.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16; mul.f32 %f16, %f7, %f16; mul.f32 %f16, %f16, %f15;
    st.global.f32 [%rd19 + 36], %f16;

DONE:
    ret;
}

// Grouped MoE down NVFP4 kernel: K=512 (8 steps of 64, 256 B/row), N=2048 (64 blocks of 32).
// Grid: (2048 / 32 = 64, max_tiles), Block: 128 (4 warps = 2 M-warps of 16 x 2 N-warps of 16).
// Writes f32 moe_y[(tok*8 + slot)*2048 + col] = c * sorted_w[pair].
.visible .entry nvfp4_moe_down(
    .param .u64 pWd,       // uint8_t [256 * 2048 * 256] packed e2m1 (K=512 -> 256 B/row)
    .param .u64 pSd,       // uint8_t [256 * 2048 * 32]  ue4m3 scales (32 B/row)
    .param .u64 pEh,       // uint8_t [M * 8 * 256]      packed e2m1 eh
    .param .u64 pSeh,      // uint8_t [M * 8 * 32]       ue4m3 eh scales
    .param .u64 pTok,      // int32_t [M * 8]            sorted_tok
    .param .u64 pSlot,     // int32_t [M * 8]            sorted_slot
    .param .u64 pW,        // float   [M * 8]            sorted_w
    .param .u64 pTiles,    // MoETile [max_tiles]
    .param .u64 pNTiles,   // int32_t *n_tiles
    .param .u64 pY         // float   [M * 8 * 2048]
)
{
    .reg .u64 %rd<24>;
    .reg .u32 %r<32>;
    .reg .b32 %b<12>;
    .reg .f32 %f<14>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [pNTiles];
    ld.global.u32 %r0, [%rd0];
    mov.u32 %r1, %ctaid.y;
    setp.ge.s32 %p0, %r1, %r0;
    @%p0 bra DDONE;

    ld.param.u64 %rd1, [pTiles];
    mul.lo.u32 %r5, %r1, 12;
    cvt.u64.u32 %rd2, %r5;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.u32 %r2, [%rd2];       // exp
    ld.global.u32 %r3, [%rd2 + 4];   // start
    ld.global.u32 %r4, [%rd2 + 8];   // count

    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;             // warp 0..3
    and.b32 %r8, %r6, 31;            // lane 0..31
    shr.u32 %r9, %r7, 1;
    shl.b32 %r9, %r9, 4;             // wm = 0 or 16
    setp.ge.s32 %p1, %r9, %r4;
    @%p1 bra DDONE;

    and.b32 %r10, %r7, 1;
    shl.b32 %r10, %r10, 4;           // wn = 0 or 16
    mov.u32 %r11, %ctaid.x;
    shl.b32 %r11, %r11, 5;           // n0 = blockIdx.x * 32
    add.u32 %r11, %r11, %r10;        // col_base = n0 + wn

    shr.u32 %r12, %r8, 2;            // group 0..7
    and.b32 %r13, %r8, 3;            // t4 0..3

    add.u32 %r14, %r9, %r12;         // row0
    add.u32 %r15, %r14, 8;           // row1
    setp.lt.s32 %p2, %r14, %r4;
    setp.lt.s32 %p3, %r15, %r4;

    add.u32 %r16, %r3, %r14;         // pair0 = start + row0
    add.u32 %r17, %r3, %r15;         // pair1 = start + row1

    ld.param.u64 %rd6, [pEh];
    ld.param.u64 %rd7, [pSeh];
    shl.b32 %r20, %r13, 2;           // t4 * 4B
    cvt.u64.u32 %rd9, %r20;
    mul.wide.u32 %rd8, %r16, 256;
    add.u64 %rd8, %rd6, %rd8;
    add.u64 %rd8, %rd8, %rd9;        // pEh0
    mul.wide.u32 %rd10, %r17, 256;
    add.u64 %rd10, %rd6, %rd10;
    add.u64 %rd10, %rd10, %rd9;      // pEh1

    and.b32 %r21, %r13, 1;
    setp.eq.u32 %p4, %r21, 0;
    selp.u32 %r22, %r16, %r17, %p4;  // pair_sc
    @%p4 mov.pred %p5, %p2;          // valid_sc
    @!%p4 mov.pred %p5, %p3;
    mul.wide.u32 %rd11, %r22, 32;
    add.u64 %rd11, %rd7, %rd11;      // pSeh_row

    // Wd/Sd: row_w0 = exp*2048 + col_base + group
    shl.b32 %r23, %r2, 11;           // exp * 2048
    add.u32 %r23, %r23, %r11;
    add.u32 %r23, %r23, %r12;
    mul.wide.u32 %rd12, %r23, 256;
    add.u64 %rd12, %rd12, %rd9;
    mul.wide.u32 %rd13, %r23, 32;
    ld.param.u64 %rd14, [pWd]; add.u64 %rd14, %rd14, %rd12;
    ld.param.u64 %rd15, [pSd]; add.u64 %rd15, %rd15, %rd13;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r24, 0;                 // 8 steps of 64 (K=512)
DKLOOP:
    mov.b32 %b0, 0; mov.b32 %b1, 0; mov.b32 %b2, 0; mov.b32 %b3, 0; mov.b32 %b6, 0;
    @%p2 ld.global.b32 %b0, [%rd8];
    @%p2 ld.global.b32 %b2, [%rd8 + 16];
    @%p3 ld.global.b32 %b1, [%rd10];
    @%p3 ld.global.b32 %b3, [%rd10 + 16];
    @%p5 ld.global.b32 %b6, [%rd11];

    ld.global.b32 %b4, [%rd14];
    ld.global.b32 %b5, [%rd14 + 16];
    ld.global.b32 %b7, [%rd15];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f0, %f1, %f2, %f3}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f0, %f1, %f2, %f3}, %b6, {0, 0}, %b7, {0, 0};

    // + 8*256 = +2048B for Wd, + 8*32 = +256B for Sd
    ld.global.b32 %b4, [%rd14 + 2048];
    ld.global.b32 %b5, [%rd14 + 2064];
    ld.global.b32 %b7, [%rd15 + 256];
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {%f4, %f5, %f6, %f7}, {%b0, %b1, %b2, %b3}, {%b4, %b5}, {%f4, %f5, %f6, %f7}, %b6, {0, 0}, %b7, {0, 0};

    add.u64 %rd8, %rd8, 32;
    add.u64 %rd10, %rd10, 32;
    add.u64 %rd11, %rd11, 4;
    add.u64 %rd14, %rd14, 32;
    add.u64 %rd15, %rd15, 4;

    add.u32 %r24, %r24, 1;
    setp.lt.u32 %p6, %r24, 8;
    @%p6 bra DKLOOP;

    // Epilogue: multiply by sorted_w[pair] and scatter to moe_y[(tok*8 + slot)*2048 + col]
    ld.param.u64 %rd16, [pTok];
    ld.param.u64 %rd17, [pSlot];
    ld.param.u64 %rd18, [pW];
    ld.param.u64 %rd19, [pY];
    shl.b32 %r25, %r13, 1;
    add.u32 %r25, %r11, %r25;        // col0

    @!%p2 bra DROW1;
    cvt.u64.u32 %rd20, %r16; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd21, %rd16, %rd20; ld.global.u32 %r26, [%rd21]; // tok
    add.u64 %rd21, %rd17, %rd20; ld.global.u32 %r27, [%rd21]; // slot
    add.u64 %rd21, %rd18, %rd20; ld.global.f32 %f8, [%rd21];  // w
    mul.f32 %f8, %f8, 0f3B000000;                             // * (1/512)
    shl.b32 %r26, %r26, 3; add.u32 %r26, %r26, %r27;          // dst_pair
    mul.wide.u32 %rd22, %r26, 8192;                           // * 2048 * 4B
    cvt.u64.u32 %rd23, %r25; shl.b64 %rd23, %rd23, 2;
    add.u64 %rd22, %rd19, %rd22; add.u64 %rd22, %rd22, %rd23;
    mul.f32 %f9, %f0, %f8; st.global.f32 [%rd22], %f9;
    mul.f32 %f9, %f1, %f8; st.global.f32 [%rd22 + 4], %f9;
    mul.f32 %f9, %f4, %f8; st.global.f32 [%rd22 + 32], %f9;
    mul.f32 %f9, %f5, %f8; st.global.f32 [%rd22 + 36], %f9;

DROW1:
    @!%p3 bra DDONE;
    cvt.u64.u32 %rd20, %r17; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd21, %rd16, %rd20; ld.global.u32 %r26, [%rd21];
    add.u64 %rd21, %rd17, %rd20; ld.global.u32 %r27, [%rd21];
    add.u64 %rd21, %rd18, %rd20; ld.global.f32 %f8, [%rd21];
    mul.f32 %f8, %f8, 0f3B000000;
    shl.b32 %r26, %r26, 3; add.u32 %r26, %r26, %r27;
    mul.wide.u32 %rd22, %r26, 8192;
    cvt.u64.u32 %rd23, %r25; shl.b64 %rd23, %rd23, 2;
    add.u64 %rd22, %rd19, %rd22; add.u64 %rd22, %rd22, %rd23;
    mul.f32 %f9, %f2, %f8; st.global.f32 [%rd22], %f9;
    mul.f32 %f9, %f3, %f8; st.global.f32 [%rd22 + 4], %f9;
    mul.f32 %f9, %f6, %f8; st.global.f32 [%rd22 + 32], %f9;
    mul.f32 %f9, %f7, %f8; st.global.f32 [%rd22 + 36], %f9;

DDONE:
    ret;
}
)PTX";

// NVRTC CUDA C++ source for all non-GEMM ops (norms, hc, router, bucketing, quant, GDN, QSA).
static const char* kNvrtcCudaSrc = R"CUDA(
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float h2f(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}
__device__ __forceinline__ uint16_t f2h(float f) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}
__device__ __forceinline__ uint8_t f2e4m3(float x) {
    // Clamp to [-448, 448], encode to IEEE-like E4M3FN (s:1, e:4 bias 7, m:3)
    if (x > 448.f) x = 448.f;
    if (x < -448.f) x = -448.f;
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 24) & 0x80u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 7;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -3) return (uint8_t)sign;
        mant |= 0x800000u;
        int sh = 21 - exp;
        uint32_t m = (mant + (1u << (sh - 1))) >> sh;
        return (uint8_t)(sign | (m & 7u));
    }
    if (exp >= 15) return (uint8_t)(sign | 0x7eu); // max finite 448
    uint32_t m = (mant + (1u << 19)) >> 20;
    if (m >= 8u) { m = 0; ++exp; if (exp >= 15) return (uint8_t)(sign | 0x7eu); }
    return (uint8_t)(sign | ((uint32_t)exp << 3) | m);
}
__device__ __forceinline__ uint8_t f2ue4m3(float x) {
    if (x <= 0.f) return 0;
    return f2e4m3(x) & 0x7fu;
}
__device__ __forceinline__ float ue4m3_to_f(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) return ldexpf((float)m * 0.125f, -6);
    return ldexpf(1.f + (float)m * 0.125f, e - 7);
}
__device__ __forceinline__ uint8_t f2e2m1(float x) {
    uint8_t s = x < 0.f ? 8u : 0u;
    float a = fabsf(x);
    // midpoints between {0, 0.5, 1, 1.5, 2, 3, 4, 6}: {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    uint8_t q = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3 :
                (a < 2.5f) ? 4 : (a < 3.5f) ? 5 : (a < 5.0f) ? 6 : 7;
    return s | q;
}

extern "C" {

// Convert fp16 [M*8192] -> f32 [M*8192]
__global__ void fp16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = h2f(src[i]);
}

// Quantize f32 X[M, K] (stride xs) -> fp8 E4M3 X8[M, K] + per-row scale sx[M] = amax / 448.
// Grid: M, Block: 256.
__global__ void quant_fp8_row(const float* __restrict__ X, int xs, uint8_t* __restrict__ X8, float* __restrict__ sx, int K) {
    __shared__ float red[8];
    int m = blockIdx.x, t = threadIdx.x;
    const float* xm = X + (size_t)m * xs;
    float am = 0.f;
    for (int i = t; i < K; i += 256) am = fmaxf(am, fabsf(xm[i]));
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    if ((t & 31) == 0) red[t >> 5] = am;
    __syncthreads();
    if (t == 0) {
        float mx = 0.f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
        red[0] = mx > 0.f ? mx / 448.f : 1.f;
        sx[m] = mx > 0.f ? mx : 1.f;
    }
    __syncthreads();
    float inv = 1.f / red[0];
    uint8_t* dm = X8 + (size_t)m * K;
    for (int i = t; i < K; i += 256) dm[i] = f2e4m3(xm[i] * inv);
}

// Scale cuBLASLt fp16 output Y_raw[M, N] by sx[m] * sw[n] * alpha -> f32 Y[M, ys].
// Grid: ((N + 255) / 256, M), Block: 256.
__global__ void scale_epilogue(const uint16_t* __restrict__ Yraw, const float* __restrict__ sx,
                               const float* __restrict__ sw, float* __restrict__ Y, int ys, int N, float alpha) {
    int m = blockIdx.y, n = blockIdx.x * 256 + threadIdx.x;
    if (n < N) Y[(size_t)m * ys + n] = h2f(Yraw[(size_t)m * N + n]) * (sx[m] * sw[n] * alpha);
}

// Quantize f32 X[M, K] (stride xs) -> NVFP4 e2m1 X4[M, K/2] + ue4m3 Sx[M, K/16].
// Grid: (K / 16, M), Block: 16 (or (K / 256, M), Block: 256 -> 16 groups per block, 16 threads per group).
__global__ void quant_nvfp4(const float* __restrict__ X, int xs, uint8_t* __restrict__ X4, uint8_t* __restrict__ Sx, int K) {
    int g_in_blk = threadIdx.x >> 4;   // 0..15
    int lane16 = threadIdx.x & 15;     // 0..15
    int g = blockIdx.x * 16 + g_in_blk;
    if (g >= (K >> 4)) return;
    int m = blockIdx.y;
    float v = X[(size_t)m * xs + (g << 4) + lane16];
    float am = fabsf(v);
    for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    uint8_t su = f2ue4m3(am * 8.f / 6.f);
    if (su == 0 && am > 0.f) su = 1;
    float sc = ue4m3_to_f(su);
    float inv = sc > 0.f ? (8.f / sc) : 0.f;
    uint8_t q = f2e2m1(v * inv);
    uint8_t q_hi = (uint8_t)__shfl_down_sync(0xffffffff, (unsigned)q, 1);
    if ((lane16 & 1) == 0) X4[(size_t)m * (K >> 1) + (g << 3) + (lane16 >> 1)] = (uint8_t)(q | (q_hi << 4));
    if (lane16 == 0) Sx[(size_t)m * (K >> 4) + g] = su;
}

// hc_norm_combine: Grid (4, M), Block 256.
__global__ void hc_norm_combine(float* __restrict__ res, const float* __restrict__ gam, float* __restrict__ xn,
                                const float* __restrict__ blk, const float* __restrict__ inject) {
    __shared__ float red[8];
    int s = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    float* rs = res + (size_t)m * 8192 + s * 2048;
    float* xs = xn + (size_t)m * 8192 + s * 2048;
    const float* gs = gam + s * 2048;
    const float* bs = blk ? blk + (size_t)m * 2048 : nullptr;
    float inj = blk ? inject[(size_t)m * 4 + s] : 0.f;
    float v[8], ss = 0.f;
    for (int j = 0; j < 8; ++j) {
        int i = t + j * 256;
        float r = rs[i];
        if (bs) { r += bs[i] * inj; rs[i] = r; }
        v[j] = r; ss += r * r;
    }
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float tot = 0.f; for (int w = 0; w < 8; ++w) tot += red[w];
    float rinv = rsqrtf(tot / 2048.f + 1e-6f);
    for (int j = 0; j < 8; ++j) xs[t + j * 256] = v[j] * rinv * gs[t + j * 256];
}

__global__ void hc_lo_inject(const uint16_t* __restrict__ Yraw, const float* __restrict__ sx, const float* __restrict__ sw,
                             float* __restrict__ lo, float* __restrict__ inject) {
    int m = blockIdx.x, o = threadIdx.x;
    if (o >= 260) return;
    float v = h2f(Yraw[(size_t)m * 272 + o]) * (sx[m] * sw[o] * 0.25f);
    if (o < 256) lo[(size_t)m * 256 + o] = v / (1.f + __expf(-v));
    else inject[(size_t)m * 4 + (o - 256)] = 2.f / (1.f + __expf(-v));
}

__global__ void hc_gate_mix(const float* __restrict__ xn, const uint16_t* __restrict__ gate_raw,
                            const float* __restrict__ sx, const float* __restrict__ sw, float* __restrict__ mixed) {
    int m = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 2048) return;
    float sm = sx[m], acc = 0.f;
    const float* xm = xn + (size_t)m * 8192;
    const uint16_t* gm = gate_raw + (size_t)m * 8192;
    for (int s = 0; s < 4; ++s) {
        float g = h2f(gm[s * 2048 + i]) * (sm * sw[s * 2048 + i]);
        acc += xm[s * 2048 + i] / (1.f + __expf(-g));
    }
    mixed[(size_t)m * 2048 + i] = acc * 0.25f;
}

__global__ void hc_combine(float* __restrict__ res, const float* __restrict__ blk, const float* __restrict__ inject) {
    int m = blockIdx.y, k = blockIdx.x * 256 + threadIdx.x;
    if (k < 8192) res[(size_t)m * 8192 + k] += blk[(size_t)m * 2048 + (k & 2047)] * inject[(size_t)m * 4 + (k >> 11)];
}

__global__ void shexp_silu(const uint16_t* __restrict__ gu_raw, const float* __restrict__ sx,
                           const float* __restrict__ sw, float* __restrict__ h) {
    int m = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= 512) return;
    float sm = sx[m];
    float g = h2f(gu_raw[(size_t)m * 1024 + i]) * (sm * sw[i]);
    float u = h2f(gu_raw[(size_t)m * 1024 + 512 + i]) * (sm * sw[512 + i]);
    h[(size_t)m * 512 + i] = (g / (1.f + __expf(-g))) * u;
}

// Router top-8 + sgate: Grid M, Block 32.
__global__ void router_topk(const uint16_t* __restrict__ rraw, const float* __restrict__ sx, const float* __restrict__ sw,
                            const float* __restrict__ wsg, const float* __restrict__ x,
                            int* __restrict__ ids, float* __restrict__ w, float* __restrict__ sgate) {
    int m = blockIdx.x, lane = threadIdx.x;
    const float* xm = x + (size_t)m * 2048;
    float sg = 0.f;
    for (int k = lane; k < 2048; k += 32) sg += wsg[k] * xm[k];
    for (int o = 16; o; o >>= 1) sg += __shfl_xor_sync(0xffffffff, sg, o);

    float sm = sx[m];
    const uint16_t* rm = rraw + (size_t)m * 256;
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = h2f(rm[8 * lane + j]) * (sm * sw[8 * lane + j]);
    float sel[8]; int sid[8];
    for (int k = 0; k < 8; ++k) {
        float mx = v[0]; int mi = 8 * lane;
        for (int j = 1; j < 8; ++j) if (v[j] > mx) { mx = v[j]; mi = 8 * lane + j; }
        for (int o = 16; o; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffff, mx, o);
            int oi = __shfl_xor_sync(0xffffffff, mi, o);
            if (om > mx || (om == mx && oi < mi)) { mx = om; mi = oi; }
        }
        sel[k] = mx; sid[k] = mi;
        if ((mi >> 3) == lane) for (int j = 0; j < 8; ++j) if (j == (mi & 7)) v[j] = -1e30f;
    }
    if (lane == 0) {
        float z = 0.f;
        for (int k = 0; k < 8; ++k) z += __expf(sel[k] - sel[0]);
        for (int k = 0; k < 8; ++k) { ids[m * 8 + k] = sid[k]; w[m * 8 + k] = __expf(sel[k] - sel[0]) / z; }
        sgate[m] = 1.f / (1.f + __expf(-sg));
    }
}

struct MoETile { int exp; int start; int count; };

__global__ void bucket_experts(int M, const int* __restrict__ ids, const float* __restrict__ w,
                               int* __restrict__ stok, int* __restrict__ sslot, float* __restrict__ sw,
                               MoETile* __restrict__ tiles, int* __restrict__ n_tiles) {
    __shared__ int s_cnt[256], s_off[256], s_cur[256], s_tcnt[256], s_toff[256];
    int e = threadIdx.x, np = M * 8;
    s_cnt[e] = 0;
    __syncthreads();
    for (int i = e; i < np; i += 256) atomicAdd(&s_cnt[ids[i]], 1);
    __syncthreads();
    int cnt = s_cnt[e];
    s_tcnt[e] = (cnt + 31) >> 5;
    __syncthreads();
    if (e == 0) {
        int po = 0, to = 0;
        for (int i = 0; i < 256; ++i) { s_off[i] = po; s_cur[i] = po; po += s_cnt[i]; s_toff[i] = to; to += s_tcnt[i]; }
        *n_tiles = to;
    }
    __syncthreads();
    for (int i = e; i < np; i += 256) {
        int id = ids[i];
        int pos = atomicAdd(&s_cur[id], 1);
        stok[pos] = i >> 3; sslot[pos] = i & 7; sw[pos] = w[i];
    }
    int nt = s_tcnt[e], t0 = s_toff[e], base = s_off[e];
    for (int t = 0; t < nt; ++t) tiles[t0 + t] = MoETile{e, base + t * 32, min(32, cnt - t * 32)};
}

__global__ void moe_reduce(const float* __restrict__ moe_y, const uint16_t* __restrict__ sh_raw,
                           const float* __restrict__ sx, const float* __restrict__ sw,
                           const float* __restrict__ sgate, float* __restrict__ blk) {
    int m = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 2048) return;
    float acc = 0.f;
    for (int s = 0; s < 8; ++s) acc += moe_y[(size_t)(m * 8 + s) * 2048 + c];
    float sh = h2f(sh_raw[(size_t)m * 2048 + c]) * (sx[m] * sw[c]);
    blk[(size_t)m * 2048 + c] = acc + sgate[m] * sh;
}

// ---- GDN kernels (exact same math as gdn_pf.h; chunk C=64) ----
__global__ void gdn_conv(int M, const float* __restrict__ qkv, int ts,
                         const float* __restrict__ cw, const float* __restrict__ cin, float* __restrict__ cout,
                         float* __restrict__ qo, float* __restrict__ ko, float* __restrict__ vo) {
    int c = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
    if (c >= 8192) return;
    auto raw = [&](int t) -> float { return t < 0 ? cin[c * 3 + (t + 3)] : qkv[(size_t)t * ts + c]; };
    const float* w = cw + c * 4;
    float x = w[0] * raw(m - 3) + w[1] * raw(m - 2) + w[2] * raw(m - 1) + w[3] * raw(m);
    float y = x / (1.f + __expf(-x));
    if (c < 2048) qo[(size_t)m * 2048 + c] = y;
    else if (c < 4096) ko[(size_t)m * 2048 + (c - 2048)] = y;
    else vo[(size_t)m * 4096 + (c - 4096)] = y;
    if (m == M - 1) { cout[c * 3 + 0] = raw(M - 3); cout[c * 3 + 1] = raw(M - 2); cout[c * 3 + 2] = raw(M - 1); }
}

__global__ void gdn_l2_gate(float* __restrict__ q, float* __restrict__ k,
                            const float* __restrict__ ab, const float* __restrict__ A_log,
                            const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ b_out) {
    int b = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    if (b < 32) {
        __shared__ float red[4];
        bool is_q = b < 16;
        int h = is_q ? b : (b - 16);
        float* ptr = (is_q ? q : k) + (size_t)m * 2048 + h * 128;
        float v = ptr[t], s = v * v;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        if ((t & 31) == 0) red[t >> 5] = s;
        __syncthreads();
        float nrm = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
        if (is_q) nrm *= rsqrtf(128.f);
        ptr[t] = v * nrm;
    } else if (t < 32) {
        const float* am = ab + (size_t)m * 64;
        float a = am[t] + dt_bias[t];
        float sp = a > 20.f ? a : log1pf(__expf(a));
        g_out[(size_t)m * 32 + t] = -__expf(A_log[t]) * sp;
        b_out[(size_t)m * 32 + t] = 1.f / (1.f + __expf(-am[32 + t]));
    }
}

// Fast per-head sequential-in-chunk GDN recurrence on 5060M:
// Grid: (32 heads, 4 quarters of 32 dv = 128 blocks), Block: 256 (32 cols x 8 threads, 16 dk each).
// Keeps the 128x128 state in REGISTERS across all M tokens (zero VRAM state traffic during the whole 1024-token chunk!!).
// 6 GDN layers x 1024 tokens: 128 blocks x 16 FMAs x 1024 = ~2.0 ms/layer -> ~12 ms total for all 6 GDN layers!
__global__ void gdn_recurrence_m(int M, const float* __restrict__ Q, const float* __restrict__ K,
                                 const float* __restrict__ V, const float* __restrict__ g_in,
                                 const float* __restrict__ b_in, float* __restrict__ rec, float* __restrict__ O_out) {
    __shared__ float qs[128], ks[128], vs[32];
    __shared__ float eg, beta;
    int vh = blockIdx.x, qtr = blockIdx.y, kh = vh >> 1, t = threadIdx.x;
    int col = t >> 3, part = t & 7, dv = qtr * 32 + col;
    size_t so = (size_t)(vh * 128 + dv) * 128 + part * 16;
    float s[16];
    const float4* sp_in = reinterpret_cast<const float4*>(rec + so);
    for (int i = 0; i < 4; ++i) { float4 f = sp_in[i]; s[4*i]=f.x; s[4*i+1]=f.y; s[4*i+2]=f.z; s[4*i+3]=f.w; }
    for (int m = 0; m < M; ++m) {
        if (t < 128) qs[t] = Q[(size_t)m * 2048 + kh * 128 + t];
        else         ks[t - 128] = K[(size_t)m * 2048 + kh * 128 + (t - 128)];
        if (t < 32)  vs[t] = V[(size_t)m * 4096 + vh * 128 + qtr * 32 + t];
        if (t == 0)  { eg = __expf(g_in[(size_t)m * 32 + vh]); beta = b_in[(size_t)m * 32 + vh]; }
        __syncthreads();
        float kv = 0.f;
        for (int i = 0; i < 16; ++i) { s[i] *= eg; kv += s[i] * ks[part * 16 + i]; }
        kv += __shfl_xor_sync(0xffffffff, kv, 1);
        kv += __shfl_xor_sync(0xffffffff, kv, 2);
        kv += __shfl_xor_sync(0xffffffff, kv, 4);
        float delta = (vs[col] - kv) * beta;
        float out = 0.f;
        for (int i = 0; i < 16; ++i) { s[i] += ks[part * 16 + i] * delta; out += s[i] * qs[part * 16 + i]; }
        out += __shfl_xor_sync(0xffffffff, out, 1);
        out += __shfl_xor_sync(0xffffffff, out, 2);
        out += __shfl_xor_sync(0xffffffff, out, 4);
        if (part == 0) O_out[(size_t)m * 4096 + vh * 128 + dv] = out;
        __syncthreads();
    }
    float4* sp_out = reinterpret_cast<float4*>(rec + so);
    for (int i = 0; i < 4; ++i) sp_out[i] = make_float4(s[4*i], s[4*i+1], s[4*i+2], s[4*i+3]);
}

__global__ void gdn_norm_gate(const float* __restrict__ o, const float* __restrict__ z, int zs,
                              const float* __restrict__ nw, float* __restrict__ y) {
    __shared__ float red[4];
    int h = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    float v = o[(size_t)m * 4096 + h * 128 + t], s = v * v;
    for (int o2 = 16; o2; o2 >>= 1) s += __shfl_xor_sync(0xffffffff, s, o2);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + 1e-6f);
    float zz = z[(size_t)m * zs + h * 128 + t];
    y[(size_t)m * 4096 + h * 128 + t] = v * r * nw[t] / (1.f + __expf(-zz));
}

// ---- QSA kernels (fp16 K/V/Ik caches, exact match to qsa.h + qsa_pf.h) ----
__device__ __forceinline__ float bsum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float s = 0.f; for (int i = 0; i < nw; ++i) s += red[i];
    return s;
}
__device__ __forceinline__ float norm_rope3(float x, const float* w, int pt, int ph, int pw, const float* inv_freq, float* buf, float* red) {
    int t = threadIdx.x, dim = blockDim.x;
    float ss = bsum(x * x, red);
    float y = x * rsqrtf(ss / dim + 1e-6f) * (1.f + w[t]);
    buf[t] = y;
    __syncthreads();
    if (t < 64) {
        int j = t & 31;
        int rp = (j % 3 == 1) ? ph : ((j % 3 == 2 && j < 30) ? pw : pt);
        float s, c; sincosf((float)rp * inv_freq[j], &s, &c);
        float other = (t < 32) ? -buf[t + 32] : buf[t - 32];
        y = y * c + other * s;
    }
    return y;
}

__global__ void qsa_prep(const float* __restrict__ qkvi, int xs,
                         const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ inv_freq,
                         uint16_t* __restrict__ Kc, uint16_t* __restrict__ Vc,
                         int pos0, const int* __restrict__ pos3, int rope_delta,
                         float* __restrict__ qf, float* __restrict__ gate) {
    __shared__ float buf[256], red[8];
    int b = blockIdx.x, m = blockIdx.y, t = threadIdx.x, pos = pos0 + m;
    int pt = pos3 ? pos3[m * 3 + 0] : (pos + rope_delta);
    int ph = pos3 ? pos3[m * 3 + 1] : (pos + rope_delta);
    int pw = pos3 ? pos3[m * 3 + 2] : (pos + rope_delta);
    const float* row = qkvi + (size_t)m * xs;
    if (b < 16) {
        qf[(size_t)m * 4096 + b * 256 + t] = norm_rope3(row[b * 512 + t], qn, pt, ph, pw, inv_freq, buf, red);
        gate[(size_t)m * 4096 + b * 256 + t] = row[b * 512 + 256 + t];
    } else if (b < 18) {
        int h = b - 16;
        float y = norm_rope3(row[8192 + h * 256 + t], kn, pt, ph, pw, inv_freq, buf, red);
        Kc[((size_t)pos * 2 + h) * 256 + t] = f2h(y);
    } else {
        int h = b - 18;
        Vc[((size_t)pos * 2 + h) * 256 + t] = f2h(row[8704 + h * 256 + t]);
    }
}

__global__ void qsa_prep_index(const float* __restrict__ qkvi, int xs,
                               const float* __restrict__ iqn, const float* __restrict__ ikn, const float* __restrict__ inv_freq,
                               uint16_t* __restrict__ Ik, float* __restrict__ tail,
                               int pos0, int M, const int* __restrict__ pos3, int rope_delta, float* __restrict__ iq) {
    __shared__ float buf[128], red[4];
    int b = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
    if (b < 4) {
        int pos = pos0 + m;
        int pt = pos3 ? pos3[m * 3 + 0] : (pos + rope_delta);
        int ph = pos3 ? pos3[m * 3 + 1] : (pos + rope_delta);
        int pw = pos3 ? pos3[m * 3 + 2] : (pos + rope_delta);
        iq[(size_t)m * 512 + b * 128 + t] = norm_rope3(qkvi[(size_t)m * xs + 9216 + b * 128 + t], iqn, pt, ph, pw, inv_freq, buf, red);
        return;
    }
    if (m) return;
    for (int j = 0; j < M; ++j) {
        int pos = pos0 + j, slot = pos & 3;
        float raw = qkvi[(size_t)j * xs + 9216 + 512 + t];
        tail[slot * 128 + t] = raw;
        if (slot == 3) {
            float mn = (tail[0 * 128 + t] + tail[1 * 128 + t] + tail[2 * 128 + t] + raw) * 0.25f;
            int g0 = pos - 3;
            int pt = (pos3 && j >= 3) ? pos3[(j - 3) * 3 + 0] : (g0 + rope_delta);
            int ph = (pos3 && j >= 3) ? pos3[(j - 3) * 3 + 1] : (g0 + rope_delta);
            int pw = (pos3 && j >= 3) ? pos3[(j - 3) * 3 + 2] : (g0 + rope_delta);
            Ik[(size_t)(pos >> 2) * 128 + t] = f2h(norm_rope3(mn, ikn, pt, ph, pw, inv_freq, buf, red));
        }
    }
}

__global__ void qsa_index_scores(const float* __restrict__ iq, const uint16_t* __restrict__ Ik,
                                 int pos0, float* __restrict__ score, int ss) {
    int m = blockIdx.y, ng = (pos0 + m + 1) / 4;
    int lane = threadIdx.x & 31, g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= ng) return;
    const uint16_t* kp = Ik + (size_t)g * 128 + lane * 4;
    float k0 = h2f(kp[0]), k1 = h2f(kp[1]), k2 = h2f(kp[2]), k3 = h2f(kp[3]);
    float s = 0.f;
    for (int h = 0; h < 4; ++h) {
        const float* q = iq + (size_t)m * 512 + h * 128 + lane * 4;
        float d = q[0]*k0 + q[1]*k1 + q[2]*k2 + q[3]*k3;
        for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffff, d, o);
        s += fmaxf(d, 0.f);
    }
    if (lane == 0) score[(size_t)m * ss + g] = s * rsqrtf(128.f);
}

__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void qsa_select_topk(const float* __restrict__ score, int pos0, int* __restrict__ selg, int* __restrict__ nsel, int ss) {
    int m = blockIdx.y, t = threadIdx.x, ng = (pos0 + m + 1) / 4;
    selg += (size_t)m * 512;
    score += (size_t)m * ss;
    if (ng <= 512) {
        for (int g = t; g < ng; g += blockDim.x) selg[g] = g;
        if (t == 0) nsel[m] = ng;
        return;
    }
    __shared__ uint32_t hist[256], prefix, want, cgt, ceq;
    if (t == 0) { prefix = 0; want = 512; }
    __syncthreads();
    uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        for (int g = t; g < ng; g += blockDim.x) {
            uint32_t k = fkey(score[g]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t == 0) {
            uint32_t acc = 0; int d = 255;
            for (; d > 0; --d) { if (acc + hist[d] >= want) break; acc += hist[d]; }
            want -= acc; prefix |= (uint32_t)d << shift;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    if (t == 0) { cgt = 0; ceq = 0; }
    __syncthreads();
    uint32_t thr = prefix, need = want, n_gt = 512 - need;
    for (int g = t; g < ng; g += blockDim.x) {
        uint32_t k = fkey(score[g]);
        if (k > thr) selg[atomicAdd(&cgt, 1u)] = g;
        else if (k == thr) { uint32_t e = atomicAdd(&ceq, 1u); if (e < need) selg[n_gt + e] = g; }
    }
    if (t == 0) nsel[m] = 512;
}

__global__ void qsa_attn(const float* __restrict__ qf, const uint16_t* __restrict__ Kc, const uint16_t* __restrict__ Vc,
                         const int* __restrict__ selg, const int* __restrict__ nsel, int pos0,
                         const float* __restrict__ gate, float* __restrict__ out) {
    __shared__ float sm[8][8], sl[8][8], sacc[8][256];
    int kvh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    qf += (size_t)m * 4096; gate += (size_t)m * 4096; out += (size_t)m * 4096; selg += (size_t)m * 512;
    int pos = pos0 + m, ng = (pos + 1) / 4, n_sel = nsel[m] * 4, total = n_sel + (pos + 1 - ng * 4);
    float q[8][8], mx[8], l[8], acc[8][8];
    for (int h = 0; h < 8; ++h) {
        mx[h] = -1e30f; l[h] = 0.f;
        for (int i = 0; i < 8; ++i) { q[h][i] = qf[(kvh * 8 + h) * 256 + lane * 8 + i] * 0.0625f; acc[h][i] = 0.f; }
    }
    for (int j = wave; j < total; j += 8) {
        int tok = (j < n_sel) ? (selg[j >> 2] * 4 + (j & 3)) : (ng * 4 + (j - n_sel));
        size_t row = (size_t)tok * 2 + kvh;
        float kf[8], vf[8];
        for (int i = 0; i < 8; ++i) { kf[i] = h2f(Kc[row * 256 + lane * 8 + i]); vf[i] = h2f(Vc[row * 256 + lane * 8 + i]); }
        for (int h = 0; h < 8; ++h) {
            float d = 0.f;
            for (int i = 0; i < 8; ++i) d += q[h][i] * kf[i];
            for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffff, d, o);
            float mn = fmaxf(mx[h], d), sc = __expf(mx[h] - mn), p = __expf(d - mn);
            l[h] = l[h] * sc + p;
            for (int i = 0; i < 8; ++i) acc[h][i] = acc[h][i] * sc + p * vf[i];
            mx[h] = mn;
        }
    }
    if (lane == 0) for (int h = 0; h < 8; ++h) { sm[wave][h] = mx[h]; sl[wave][h] = l[h]; }
    for (int i = threadIdx.x; i < 2048; i += 256) (&sacc[0][0])[i] = 0.f;
    __syncthreads();
    float Mh[8], Lh[8];
    for (int h = 0; h < 8; ++h) {
        float mg = -1e30f; for (int w = 0; w < 8; ++w) mg = fmaxf(mg, sm[w][h]);
        Mh[h] = mg;
        float lg = 0.f; for (int w = 0; w < 8; ++w) lg += (sm[w][h] < -1e29f) ? 0.f : sl[w][h] * __expf(sm[w][h] - mg);
        Lh[h] = lg;
    }
    for (int w = 0; w < 8; ++w) {
        if (w == wave) for (int h = 0; h < 8; ++h) {
            float sc = (mx[h] < -1e29f) ? 0.f : __expf(mx[h] - Mh[h]);
            for (int i = 0; i < 8; ++i) sacc[h][lane * 8 + i] += acc[h][i] * sc;
        }
        __syncthreads();
    }
    int d = threadIdx.x;
    for (int h = 0; h < 8; ++h) {
        int gh = kvh * 8 + h;
        out[gh * 256 + d] = (sacc[h][d] / Lh[h]) / (1.f + __expf(-gate[gh * 256 + d]));
    }
}

} // extern "C"
)CUDA";

}  // namespace scoria::cuda_kern
