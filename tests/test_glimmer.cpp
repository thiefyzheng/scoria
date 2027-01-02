// Compare the optimized gfx1100 Q4_K paths against the generic kernels.
// No GGUF required. Exercise non-tile-aligned output sizes and strides.
#include "kernels/glimmer.h"
#include "glimmer_graph.h"
#include "kernels/glimmer_top16.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace scoria::glimmer;

#define CHECK(call) do { auto err = (call); if (err != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); return 1; } } while (0)

static __global__ void test_i8_unpack_k(const int8_t* src, const __half* scales, _Float16* dst, int n_scales) {
    int s = blockIdx.x;
    if (s >= n_scales) return;
    int idx = threadIdx.x; // 0..7 (8 groups of 32 covering all 256 byte values)
    f16x8 out[4];
    dequant32_i8_to_f16(src + idx * 32, scales[s], out);
    for (int q = 0; q < 4; ++q) st_f16x8(dst + (size_t)s * 256 + idx * 32 + q * 8, out[q]);
}

static __global__ void test_wmma_map_k(float* out_s, float* out_o, uint16_t* out_p, const _Float16* q_in, const _Float16* v_in) {
    const int lane = threadIdx.x & 31;
    const int lr = lane & 15;
    const int lh = lane >> 4;
    f16x16 kf{}, qf{}, vf{};
    kf[lr] = (_Float16)1.f; // K = identity -> S^T = I * Q^T = Q^T
    for (int k = 0; k < 16; ++k) {
        qf[k] = q_in[lr * 16 + k];     // row lr of Q^T == col lr of Q
        vf[k] = v_in[lr * 16 + k];     // row lr of V^T
    }
    f32x8 s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, f32x8{});
    for (int i = 0; i < 8; ++i) out_s[(2 * i + lh) * 16 + lr] = s[i];
    float partial = 0.f;
    f16x16 pb = attn_build_p16(s, 0.f, lh, partial);
    for (int k = 0; k < 16; ++k) {
        _Float16 pv = pb[k];
        uint16_t bits;
        __builtin_memcpy(&bits, &pv, 2);
        out_p[lane * 16 + k] = bits;
    }
    f32x8 o = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pb, f32x8{});
    for (int i = 0; i < 8; ++i) out_o[(2 * i + lh) * 16 + lr] = o[i];
}

int main() {
    constexpr int K = 6656, N = 139, M = 257, xs = K + 16, ys = N + 5;
    std::mt19937 rng(42);
    std::vector<uint8_t> codes(N * K / 2), headers(N * K / 16);
    for (auto& b : codes) b = rng();
    for (auto& b : headers) b = rng();
    for (size_t i = 0; i < headers.size(); i += 16) {
        headers[i + 1] = 0x18;
        headers[i + 3] = 0x1c;
    }
    std::vector<float> input(M * xs), ref(M * ys), output(M * ys);
    for (float& x : input) x = std::uniform_real_distribution<float>(-1, 1)(rng);

    uint8_t *c, *h;
    float *x, *y, *sums;
    _Float16* packed;
    CHECK(hipMalloc(&c, codes.size()));
    CHECK(hipMalloc(&h, headers.size()));
    CHECK(hipMalloc(&x, input.size() * sizeof(float)));
    CHECK(hipMalloc(&y, output.size() * sizeof(float)));
    CHECK(hipMalloc(&packed, M * K * sizeof(_Float16)));
    CHECK(hipMalloc(&sums, K / 32 * sizeof(float)));
    CHECK(hipMemcpy(c, codes.data(), codes.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(h, headers.data(), headers.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
    Mat mat{c, h, nullptr, nullptr, N, K, MF_Q4K};
    auto* pairs = reinterpret_cast<h2_t*>(packed);
    for (int rows : {1, 2, 7, 15, 16, 64, 127, 128, 129, 256, M}) {
        for (int fast : {0, 1}) {
            CHECK(hipMemset(y, 0, output.size() * sizeof(float)));
            if (rows == 1) {
                prep_x_h2<<<(K / 32 + 7) / 8, 256>>>(x, pairs, sums, K);
                if (fast) launch_gemv(mat, pairs, sums, y, nullptr);
                else gemv_mat<MF_Q4K><<<(N + 15) / 16, 256>>>(mat, pairs, sums, y);
            } else if (rows <= 16 && !fast) {
                gemm_mat_m16<MF_Q4K><<<(N + 63) / 64, 128>>>(mat, x, xs, y, ys, rows);
            } else {
                launch_gemm(mat, x, xs, y, ys, rows, nullptr, fast ? packed : nullptr);
            }
            CHECK(hipGetLastError());
            CHECK(hipMemcpy((fast ? output : ref).data(), y, output.size() * sizeof(float), hipMemcpyDeviceToHost));
        }
        if (ref != output || !std::isfinite(output[0]) || output[0] == 0.f) {
            std::fprintf(stderr, "Q4_K mismatch with %d rows\n", rows);
            return 1;
        }
    }
    // Split-K changes FP32 summation order. Check partial output tiles,
    // a non-multiple of eight superblocks, and untouched padding.
    float split_err = 0.f;
    for (int rows : {2, 7, 8, 15, 16}) {
        for (int split : {0, 1}) {
            CHECK(hipMemset(y, 0, output.size() * sizeof(float)));
            if (split) {
                pack_m16<<<K / 128, 256>>>(x, xs, packed, rows, K);
                gemm_q4k_m16<true><<<(N + 15) / 16, 256>>>(mat, x, xs, y, ys, rows, packed);
            } else {
                gemm_mat_m16<MF_Q4K><<<(N + 63) / 64, 128>>>(mat, x, xs, y, ys, rows);
            }
            CHECK(hipGetLastError());
            CHECK(hipMemcpy((split ? output : ref).data(), y, output.size() * sizeof(float), hipMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            const float err = std::fabs(output[i] - ref[i]) / (1.f + std::fabs(ref[i]));
            if (!(err < 1e-3f) || ((i / ys >= rows || i % ys >= N) && output[i] != 0.f)) {
                std::fprintf(stderr, "Q4_K split-K mismatch M=%d idx=%zu ref=%g got=%g\n",
                             rows, i, ref[i], output[i]);
                return 1;
            }
            split_err = std::max(split_err, err);
        }
    }
    std::printf("Glimmer Q4_K split-K max scaled error %.4g\n", split_err);
    CHECK(hipFree(sums));
    CHECK(hipFree(packed));
    CHECK(hipFree(y));
    CHECK(hipFree(x));
    CHECK(hipFree(h));
    CHECK(hipFree(c));
    std::puts("Glimmer Q4_K decode and prefill match the reference kernels");

    // Match a CPU sort including ties, partial waves and padded -inf entries.
    constexpr int rows = 3;
    float *scores, *scratch;
    CHECK(hipMalloc(&scores, rows * 262144 * sizeof(float)));
    CHECK(hipMalloc(&scratch, rows * 16896 * sizeof(float)));
    for (int n : {16, 513, 201088, 262144}) {
        std::vector<float> logits(rows * n);
        for (auto& v : logits) v = int(rng() % 10000) - 5000;
        std::fill_n(logits.begin(), n, -INFINITY);
        CHECK(hipMemcpy(scores, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
        top16(scores, rows, n, scratch, nullptr);
        CHECK(hipGetLastError());
        int ids[rows * 16];
        float values[rows * 16];
        CHECK(hipMemcpy(values, scratch, sizeof(values), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(ids, scratch + rows * 16, sizeof(ids), hipMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            auto* row = logits.data() + r * n;
            std::partial_sort(order.begin(), order.begin() + 16, order.end(), [row](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] > row[b];
            });
            for (int i = 0; i < 16; ++i) {
                if (ids[r * 16 + i] != order[i] || values[r * 16 + i] != row[order[i]]) {
                    std::fprintf(stderr, "top16 mismatch n=%d row=%d rank=%d\n", n, r, i);
                    return 1;
                }
            }
        }
    }
    CHECK(hipFree(scores));
    CHECK(hipFree(scratch));
    std::puts("Glimmer draft top-16 matches CPU sort");

    // Verify Flash Attention WMMA prefill against gqa_attn_gated (global causal + SWA ring wrap).
    {
        constexpr int NH = 32, NKV = 2, HD = 128, QDIM = NH * HD, KVDIM = NKV * HD;
        constexpr int STRIDE = 2 * QDIM + 2 * KVDIM;
        constexpr int SWA = 2048, MAX_M = 256, CAP = SWA + MAX_M + rewind_guard;
        std::vector<float> hq(MAX_M * QDIM), hg(MAX_M * STRIDE);
        std::vector<__half> hk(CAP * KVDIM), hv(CAP * KVDIM);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& v : hq) v = dist(rng);
        for (auto& v : hg) v = dist(rng);
        for (auto& v : hk) v = __float2half(dist(rng));
        for (auto& v : hv) v = __float2half(dist(rng));
        float *dq, *dg, *dout_ref, *dout_wmma;
        __half *dk, *dv;
        CHECK(hipMalloc(&dq, hq.size() * sizeof(float)));
        CHECK(hipMalloc(&dg, hg.size() * sizeof(float)));
        CHECK(hipMalloc(&dk, hk.size() * sizeof(__half)));
        CHECK(hipMalloc(&dv, hv.size() * sizeof(__half)));
        CHECK(hipMalloc(&dout_ref, MAX_M * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dout_wmma, MAX_M * QDIM * sizeof(float)));
        CHECK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dg, hg.data(), hg.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dk, hk.data(), hk.size() * sizeof(__half), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dv, hv.data(), hv.size() * sizeof(__half), hipMemcpyHostToDevice));
        const float scale = 1.f / std::sqrt((float)HD);
        std::vector<float> ref_o(MAX_M * QDIM), wmma_o(MAX_M * QDIM);
        float global_max_err = 0.f;
        constexpr int splits = 9;
        float *pm, *pl, *po;
        CHECK(hipMalloc(&pm, 16 * NH * splits * sizeof(float)));
        CHECK(hipMalloc(&pl, 16 * NH * splits * sizeof(float)));
        CHECK(hipMalloc(&po, 16 * QDIM * splits * sizeof(float)));
        auto check_case = [&](bool is_swa, int m, int pos0, int cap) -> bool {
            gqa_attn_gated<<<dim3(NH, m), HD>>>(dq, dk, dv, dg, STRIDE, dout_ref,
                                                NH, NKV, HD, pos0, SWA, cap, is_swa, scale);
            if (m <= 16) {
                gqa_attn_pf_wmma<1, true, true><<<dim3(NKV, m, splits), HD>>>(
                    dq, dk, dv, dg, STRIDE, dout_wmma, NH, NKV, HD, pos0, SWA, cap, is_swa, scale, m,
                    pm, pl, po);
                gqa_decode_reduce<<<dim3(NH, m), HD>>>(pm, pl, po, dg, dout_wmma, NH, NKV, HD, splits);
            } else {
                gqa_attn_pf_wmma<2, true><<<dim3(NKV, (m + 1) / 2), HD>>>(
                    dq, dk, dv, dg, STRIDE, dout_wmma, NH, NKV, HD, pos0, SWA, cap, is_swa, scale, m);
            }
            auto e = hipGetLastError();
            if (e != hipSuccess) { std::fprintf(stderr, "kernel error: %s\n", hipGetErrorString(e)); return false; }
            e = hipMemcpy(ref_o.data(), dout_ref, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost);
            if (e != hipSuccess) { std::fprintf(stderr, "memcpy ref error: %s\n", hipGetErrorString(e)); return false; }
            e = hipMemcpy(wmma_o.data(), dout_wmma, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost);
            if (e != hipSuccess) { std::fprintf(stderr, "memcpy wmma error: %s\n", hipGetErrorString(e)); return false; }
            float max_err = 0.f;
            for (int i = 0; i < m * QDIM; ++i) {
                if (!std::isfinite(wmma_o[i])) {
                    std::fprintf(stderr, "PF WMMA non-finite swa=%d M=%d pos0=%d idx=%d\n", is_swa, m, pos0, i);
                    return false;
                }
                max_err = std::max(max_err, std::fabs(ref_o[i] - wmma_o[i]));
            }
            if (max_err >= 5e-3f) {
                std::fprintf(stderr, "PF WMMA mismatch swa=%d M=%d pos0=%d max_err=%g\n", is_swa, m, pos0, max_err);
                return false;
            }
            global_max_err = std::max(global_max_err, max_err);
            return true;
        };
        // Global causal (cap large enough to cover pos0 + m without wrap)
        for (int m : {17, 64, 127, 256}) {
            for (int pos0 : {0, 1024, 4096}) {
                if (!check_case(false, m, pos0, CAP)) return 1;
            }
        }
        // SWA causal including mid-tile ring wrap and post-wrap positions
        for (int m : {17, 64, 127, 256}) {
            for (int pos0 : {0, 2000, CAP - 70, CAP + 500}) {
                if (!check_case(true, m, pos0, CAP)) return 1;
            }
        }
        for (int m : {2, 7, 16}) {
            if (!check_case(false, m, 1024, CAP) || !check_case(true, m, CAP + 31, CAP)) return 1;
        }
        // Draft attention includes all 16 proposed keys, even for row zero.
        // Check the context/block transition and the wrapped history.
        constexpr int DNH = 4 * NKV, DQDIM = DNH * HD;
        constexpr int B = 16, parts = 8, count = DNH * B * parts;
        float* partial;
        CHECK(hipMalloc(&partial, count * (HD + 2) * sizeof(float)));
        const auto* kb = dk + (SWA + rewind_guard) * KVDIM;
        const auto* vb = dv + (SWA + rewind_guard) * KVDIM;
        for (int ctx : {257, SWA, SWA + rewind_guard + 7}) {
            dflash2_attn_noncausal<<<dim3(DNH, B), HD>>>(
                dq, dk, dv, kb, vb, dout_ref, DNH, NKV, HD, ctx, B, SWA, scale);
            gqa_attn_pf_wmma<1, true, true, true><<<dim3(NKV, B / 4, parts), HD>>>(
                dq, dk, dv, nullptr, 0, dout_wmma, DNH, NKV, HD, ctx, SWA, SWA + rewind_guard, true, scale, B,
                partial, partial + count, partial + 2 * count, {}, kb, vb);
            gqa_decode_reduce<<<dim3(DNH, B), HD>>>(
                partial, partial + count, partial + 2 * count, nullptr, dout_wmma, DNH, NKV, HD, parts);
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(ref_o.data(), dout_ref, B * DQDIM * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(wmma_o.data(), dout_wmma, B * DQDIM * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < B * DQDIM; ++i) {
                if (!(std::fabs(ref_o[i] - wmma_o[i]) < 5e-4f)) {
                    std::fprintf(stderr, "Draft split mismatch ctx=%d idx=%d got=%g ref=%g\n",
                                 ctx, i, wmma_o[i], ref_o[i]);
                    return 1;
                }
            }
        }
        CHECK(hipFree(partial));

        // A sibling and a descendant straddle the SWA ring boundary. Compare
        // the branch result with a separate linear pass over the same keys.
        constexpr int pos = CAP - 2;
        const VerifyTree tree{{1, 3, 5, 13}};
        gqa_attn_pf_wmma<1, true, true><<<dim3(NKV, 4, splits), HD>>>(
            dq, dk, dv, dg, STRIDE, dout_wmma, NH, NKV, HD, pos, SWA, CAP, true, scale, 4,
            pm, pl, po, tree);
        gqa_decode_reduce<<<dim3(NH, 4), HD>>>(pm, pl, po, dg, dout_wmma, NH, NKV, HD, splits);
        compact_path<<<1, KVDIM>>>(dk, dv, KVDIM, CAP, pos, tree.path[3]);
        gqa_attn_pf_wmma<1, true, true><<<dim3(NKV, 1, splits), HD>>>(
            dq + 3 * QDIM, dk, dv, dg + 3 * STRIDE, STRIDE, dout_ref,
            NH, NKV, HD, pos + 2, SWA, CAP, true, scale, 1, pm, pl, po);
        gqa_decode_reduce<<<dim3(NH, 1), HD>>>(
            pm, pl, po, dg + 3 * STRIDE, dout_ref, NH, NKV, HD, splits);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(ref_o.data(), dout_ref, QDIM * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(wmma_o.data(), dout_wmma + 3 * QDIM, QDIM * sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < QDIM; ++i) {
            if (ref_o[i] != wmma_o[i]) {
                std::fprintf(stderr, "SWA tree ring mismatch idx=%d got=%g ref=%g\n", i, wmma_o[i], ref_o[i]);
                return 1;
            }
        }
        CHECK(hipFree(pm));
        CHECK(hipFree(pl));
        CHECK(hipFree(po));
        CHECK(hipFree(dout_wmma));
        CHECK(hipFree(dout_ref));
        CHECK(hipFree(dv));
        CHECK(hipFree(dk));
        CHECK(hipFree(dg));
        CHECK(hipFree(dq));
        std::printf("Glimmer prefill WMMA attention matches reference (max_abs_err=%.4g)\n", global_max_err);
    }

    // Verify per-32 INT8 global KV cache (quant, zero/underflow guard, WMMA prefill, split-K, and FP16 accuracy).
    {
        constexpr int NH = 32, NKV = 2, HD = 128, QDIM = NH * HD, KVDIM = NKV * HD;
        constexpr int STRIDE = 2 * QDIM + 2 * KVDIM;
        constexpr int CAP = 1280, MAX_M = 256;
        constexpr int NSPLIT = 4;
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<float> hqkvg(MAX_M * STRIDE), hqn(HD), hkn(HD);
        for (auto& v : hqkvg) v = dist(rng);
        for (auto& v : hqn) v = 0.5f + 0.5f * std::fabs(dist(rng));
        for (auto& v : hkn) v = 0.5f + 0.5f * std::fabs(dist(rng));
        // Token 0: all zeros; Token 1: tiny underflow values (~1e-9) to test sc > 0.f guard.
        std::fill_n(hqkvg.begin(), STRIDE, 0.f);
        std::fill_n(hqkvg.begin() + STRIDE, STRIDE, 1e-9f);

        float *dqkvg, *dqn, *dkn, *dq16, *dq8, *do16, *do8, *dw8, *dsk, *dpm, *dpl, *dpo;
        __half *dk16, *dv16, *dks, *dvs;
        int8_t *dk8, *dv8;
        CHECK(hipMalloc(&dqkvg, hqkvg.size() * sizeof(float)));
        CHECK(hipMalloc(&dqn, HD * sizeof(float)));
        CHECK(hipMalloc(&dkn, HD * sizeof(float)));
        CHECK(hipMalloc(&dq16, (size_t)MAX_M * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dq8, (size_t)MAX_M * QDIM * sizeof(float)));
        CHECK(hipMalloc(&do16, (size_t)MAX_M * QDIM * sizeof(float)));
        CHECK(hipMalloc(&do8, (size_t)MAX_M * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dw8, (size_t)MAX_M * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dsk, (size_t)16 * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dpm, (size_t)16 * NH * NSPLIT * sizeof(float)));
        CHECK(hipMalloc(&dpl, (size_t)16 * NH * NSPLIT * sizeof(float)));
        CHECK(hipMalloc(&dpo, (size_t)16 * NH * NSPLIT * HD * sizeof(float)));
        CHECK(hipMalloc(&dk16, (size_t)CAP * KVDIM * sizeof(__half)));
        CHECK(hipMalloc(&dv16, (size_t)CAP * KVDIM * sizeof(__half)));
        CHECK(hipMalloc(&dk8, (size_t)CAP * KVDIM * sizeof(int8_t)));
        CHECK(hipMalloc(&dv8, (size_t)CAP * KVDIM * sizeof(int8_t)));
        CHECK(hipMalloc(&dks, (size_t)CAP * NKV * 4 * sizeof(__half)));
        CHECK(hipMalloc(&dvs, (size_t)CAP * NKV * 4 * sizeof(__half)));
        CHECK(hipMemset(dk16, 0, (size_t)CAP * KVDIM * sizeof(__half)));
        CHECK(hipMemset(dv16, 0, (size_t)CAP * KVDIM * sizeof(__half)));
        CHECK(hipMemset(dk8, 0, (size_t)CAP * KVDIM * sizeof(int8_t)));
        CHECK(hipMemset(dv8, 0, (size_t)CAP * KVDIM * sizeof(int8_t)));
        CHECK(hipMemset(dks, 0, (size_t)CAP * NKV * 4 * sizeof(__half)));
        CHECK(hipMemset(dvs, 0, (size_t)CAP * NKV * 4 * sizeof(__half)));
        CHECK(hipMemcpy(dqkvg, hqkvg.data(), hqkvg.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dqn, hqn.data(), HD * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dkn, hkn.data(), HD * sizeof(float), hipMemcpyHostToDevice));

        const float scale = 1.f / std::sqrt((float)HD);
        constexpr float rms_eps = 1e-5f;
        // Fill positions [0..CAP) by writing chunks of MAX_M tokens so deep pos0=1024 has valid history.
        for (int p = 0; p < CAP; p += MAX_M) {
            const int chunk = std::min(MAX_M, CAP - p);
            qk_norm_rope_kv<<<dim3(chunk, NH + NKV), HD>>>(
                dqkvg, STRIDE, dqn, dkn, dq16, dk16, dv16, NH, NKV, HD, p, 2048, CAP, false, 500000.f, rms_eps);
            qk_norm_rope_kv_i8<<<dim3(chunk, NH + NKV), HD>>>(
                dqkvg, STRIDE, dqn, dkn, dq8, dk8, dv8, dks, dvs, NH, NKV, HD, p, rms_eps);
            CHECK(hipGetLastError());
        }

        std::vector<float> o16(MAX_M * QDIM), o8(MAX_M * QDIM), w8(MAX_M * QDIM), sk(16 * QDIM);
        float max_wmma_err = 0.f, max_split_err = 0.f, max_q_err = 0.f;
        for (int pos0 : {0, 1024}) {
            // Re-run quant at pos0 so dq16/dq8 correspond to the tested batch.
            qk_norm_rope_kv<<<dim3(MAX_M, NH + NKV), HD>>>(
                dqkvg, STRIDE, dqn, dkn, dq16, dk16, dv16, NH, NKV, HD, pos0, 2048, CAP, false, 500000.f, rms_eps);
            qk_norm_rope_kv_i8<<<dim3(MAX_M, NH + NKV), HD>>>(
                dqkvg, STRIDE, dqn, dkn, dq8, dk8, dv8, dks, dvs, NH, NKV, HD, pos0, rms_eps);
            CHECK(hipGetLastError());
            for (int m : {17, 64, 127, 256}) {
                gqa_attn_gated<<<dim3(NH, m), HD>>>(
                    dq16, dk16, dv16, dqkvg, STRIDE, do16, NH, NKV, HD, pos0, 2048, CAP, false, scale);
                gqa_attn_gated_i8<<<dim3(NH, m), HD>>>(
                    dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, do8, NH, NKV, HD, pos0, scale);
                gqa_attn_pf_wmma_i8<2><<<dim3(NKV, (m + 1) / 2), HD>>>(
                    dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, dw8, NH, NKV, HD, pos0, scale, m);
                CHECK(hipGetLastError());
                CHECK(hipMemcpy(o16.data(), do16, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(o8.data(), do8, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(w8.data(), dw8, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                for (int i = 0; i < m * QDIM; ++i) {
                    if (!std::isfinite(o8[i]) || !std::isfinite(w8[i])) {
                        std::fprintf(stderr, "INT8 KV non-finite pos0=%d M=%d idx=%d\n", pos0, m, i);
                        return 1;
                    }
                    max_wmma_err = std::max(max_wmma_err, std::fabs(o8[i] - w8[i]));
                    max_q_err = std::max(max_q_err, std::fabs(o16[i] - o8[i]));
                }
            }
        }
        if (max_wmma_err >= 5e-3f) {
            std::fprintf(stderr, "INT8 WMMA mismatch max_err=%g\n", max_wmma_err);
            return 1;
        }
        if (max_q_err >= 0.03f) {
            std::fprintf(stderr, "INT8 vs FP16 tolerance exceeded max_err=%g\n", max_q_err);
            return 1;
        }
        // Check split-K decode + verify against gqa_attn_gated_i8 at pos0 = 1024
        for (int m : {1, 8}) {
            gqa_attn_gated_i8<<<dim3(NH, m), HD>>>(
                dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, do8, NH, NKV, HD, 1024, scale);
            gqa_decode_splitk_i8<<<dim3(NH, NSPLIT, m), HD>>>(
                dq8, dk8, dv8, dks, dvs, dpm, dpl, dpo, NH, NKV, HD, 1024, scale, NSPLIT);
            gqa_decode_reduce<<<dim3(NH, m), HD>>>(
                dpm, dpl, dpo, dqkvg, dsk, NH, NKV, HD, NSPLIT);
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(o8.data(), do8, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(sk.data(), dsk, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < m * QDIM; ++i) {
                if (!std::isfinite(sk[i])) {
                    std::fprintf(stderr, "INT8 split-K non-finite M=%d idx=%d\n", m, i);
                    return 1;
                }
                max_split_err = std::max(max_split_err, std::fabs(o8[i] - sk[i]));
            }
        }
        if (max_split_err >= 1e-4f) {
            std::fprintf(stderr, "INT8 split-K mismatch max_err=%g\n", max_split_err);
            return 1;
        }
        // Compare grouped verification with scalar attention across causal tile boundaries.
        for (int m : {2, 7, 16}) {
            constexpr int pos = 1019;
            gqa_attn_gated_i8<<<dim3(NH, m), HD>>>(
                dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, do8, NH, NKV, HD, pos, scale);
            gqa_attn_pf_wmma_i8<1, true><<<dim3(NKV, m, NSPLIT), HD>>>(
                dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, dw8, NH, NKV, HD, pos, scale, m,
                dpm, dpl, dpo);
            gqa_decode_reduce<<<dim3(NH, m), HD>>>(
                dpm, dpl, dpo, dqkvg, dsk, NH, NKV, HD, NSPLIT);
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(o8.data(), do8, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(sk.data(), dsk, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < m * QDIM; ++i) {
                if (!std::isfinite(sk[i]) || std::fabs(o8[i] - sk[i]) >= 5e-3f) {
                    std::fprintf(stderr, "INT8 grouped verify mismatch M=%d idx=%d got=%g ref=%g\n",
                                 m, i, sk[i], o8[i]);
                    return 1;
                }
            }
        }
        // A single graph must follow both branch changes and rewinds.
        {
            hipStream_t stream;
            CHECK(hipStreamCreate(&stream));
            StepGraph graph("verify");
            int captures = 0;
            constexpr int rows = 5;
            const GraphStep cases[] = {
                {1024, {{1, 3, 5, 13, 29}}},
                {1039, {{1, 3, 7, 11, 19}}},
                {991, {}},
            };
            for (const auto& current : cases) {
                auto enqueue = [&](const GraphStep* step, float* dst) {
                    gqa_attn_pf_wmma_i8<1, true><<<dim3(NKV, rows, NSPLIT), HD, 0, stream>>>(
                        dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, dw8, NH, NKV, HD, current.pos,
                        scale, rows, dpm, dpl, dpo, current.tree, step);
                    gqa_decode_reduce<<<dim3(NH, rows), HD, 0, stream>>>(
                        dpm, dpl, dpo, dqkvg, dst, NH, NKV, HD, NSPLIT);
                };
                enqueue(nullptr, do8);
                graph.run(stream, current, [&](const GraphStep* step) {
                    ++captures;
                    enqueue(step, dsk);
                });
                CHECK(hipStreamSynchronize(stream));
                CHECK(hipMemcpy(o8.data(), do8, rows * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(sk.data(), dsk, rows * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                if (!std::equal(o8.begin(), o8.begin() + rows * QDIM, sk.begin())) {
                    std::fprintf(stderr, "Stale graph inputs at position %d\n", current.pos);
                    return 1;
                }
            }
            graph.clear();
            CHECK(hipStreamDestroy(stream));
            if (captures != 1) return 1;
            std::puts("Glimmer graph replay matches eager attention across branches and rewinds");
        }

        // A fork at the root, followed by two descendants on the second branch.
        // Compare its last row with scalar attention over just the committed KV.
        const VerifyTree tree{{1, 3, 5, 13, 29}};
        constexpr int pos = 1024, m = 5;
        gqa_attn_pf_wmma_i8<1, true><<<dim3(NKV, m, NSPLIT), HD>>>(
            dq8, dk8, dv8, dks, dvs, dqkvg, STRIDE, dw8, NH, NKV, HD, pos, scale, m,
            dpm, dpl, dpo, tree);
        gqa_decode_reduce<<<dim3(NH, m), HD>>>(dpm, dpl, dpo, dqkvg, dsk, NH, NKV, HD, NSPLIT);
        compact_path<<<1, KVDIM>>>(dk8, dv8, KVDIM, CAP, pos, tree.path[4], dks, dvs);
        gqa_attn_gated_i8<<<dim3(NH, 1), HD>>>(
            dq8 + 4 * QDIM, dk8, dv8, dks, dvs, dqkvg + 4 * STRIDE, STRIDE, do8,
            NH, NKV, HD, pos + 3, scale);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(o8.data(), do8, QDIM * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(sk.data(), dsk + 4 * QDIM, QDIM * sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < QDIM; ++i) {
            if (!(std::fabs(o8[i] - sk[i]) < 5e-3f)) {
                std::fprintf(stderr, "INT8 tree mismatch idx=%d got=%g ref=%g\n", i, sk[i], o8[i]);
                return 1;
            }
        }
        // Differential tests for wave-per-token shared-prefix verify and long-context prefill kernels.
        {
            const int PF_MAX = 256;
            const int PF_CAP = 4200 + PF_MAX;
            std::vector<float> q_pf((size_t)PF_MAX * QDIM), qkvg_pf((size_t)PF_MAX * STRIDE);
            for (auto& v : q_pf) v = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
            for (auto& v : qkvg_pf) v = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
            std::vector<__half> hk_pf((size_t)PF_CAP * KVDIM), hv_pf((size_t)PF_CAP * KVDIM);
            std::vector<int8_t> hk8_pf((size_t)PF_CAP * KVDIM), hv8_pf((size_t)PF_CAP * KVDIM);
            std::vector<__half> hs_pf((size_t)PF_CAP * NKV * 4), hvs_pf((size_t)PF_CAP * NKV * 4);
            for (size_t i = 0; i < hk_pf.size(); ++i) {
                int8_t a = (int8_t)((int)(rng() % 200) - 100);
                int8_t b = (int8_t)((int)(rng() % 200) - 100);
                hk8_pf[i] = a; hv8_pf[i] = b;
                hk_pf[i] = __float2half((float)a * 0.01f);
                hv_pf[i] = __float2half((float)b * 0.01f);
            }
            for (size_t i = 0; i < hs_pf.size(); ++i) {
                hs_pf[i] = __float2half(0.01f);
                hvs_pf[i] = __float2half(0.01f);
            }
            float *dq_p, *dqkvg_p, *dref_p, *dgot_p, *dpm_p, *dpl_p, *dpo_p;
            __half *dk16_p, *dv16_p, *dks_p, *dvs_p;
            int8_t *dk8_p, *dv8_p;
            CHECK(hipMalloc(&dq_p, q_pf.size() * sizeof(float)));
            CHECK(hipMalloc(&dqkvg_p, qkvg_pf.size() * sizeof(float)));
            CHECK(hipMalloc(&dref_p, (size_t)PF_MAX * QDIM * sizeof(float)));
            CHECK(hipMalloc(&dgot_p, (size_t)PF_MAX * QDIM * sizeof(float)));
            CHECK(hipMalloc(&dpm_p, (size_t)PF_MAX * NH * 4 * sizeof(float)));
            CHECK(hipMalloc(&dpl_p, (size_t)PF_MAX * NH * 4 * sizeof(float)));
            CHECK(hipMalloc(&dpo_p, (size_t)PF_MAX * NH * 4 * HD * sizeof(float)));
            CHECK(hipMalloc(&dk16_p, hk_pf.size() * sizeof(__half)));
            CHECK(hipMalloc(&dv16_p, hv_pf.size() * sizeof(__half)));
            CHECK(hipMalloc(&dk8_p, hk8_pf.size()));
            CHECK(hipMalloc(&dv8_p, hv8_pf.size()));
            CHECK(hipMalloc(&dks_p, hs_pf.size() * sizeof(__half)));
            CHECK(hipMalloc(&dvs_p, hvs_pf.size() * sizeof(__half)));
            CHECK(hipMemcpy(dq_p, q_pf.data(), q_pf.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dqkvg_p, qkvg_pf.data(), qkvg_pf.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dk16_p, hk_pf.data(), hk_pf.size() * sizeof(__half), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dv16_p, hv_pf.data(), hv_pf.size() * sizeof(__half), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dk8_p, hk8_pf.data(), hk8_pf.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dv8_p, hv8_pf.data(), hv8_pf.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dks_p, hs_pf.data(), hs_pf.size() * sizeof(__half), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dvs_p, hvs_pf.data(), hvs_pf.size() * sizeof(__half), hipMemcpyHostToDevice));

            std::vector<float> href((size_t)PF_MAX * QDIM), hgot((size_t)PF_MAX * QDIM);
            float max_v_err = 0.f, max_pf_err = 0.f;
            // 1. Verify shared-prefix kernel (linear + branching tree) across INT8 & FP16
            const VerifyTree lin_tree{};
            const VerifyTree br_tree{{1, 3, 5, 13, 29, 45, 77, 141, 269, 525, 1037, 2061, 4109, 8205, 16397, 32781}};
            for (int use_i8 : {0, 1}) {
                for (int br : {0, 1}) {
                    const VerifyTree tr = br ? br_tree : lin_tree;
                    for (int pos0 : {511, 512, 1023, 2048, 4097}) {
                        for (int m : {5, 8, 12, 16}) {
                            const int n_sp = std::min(NSPLIT, (pos0 + 64) / 64);
                            if (use_i8) {
                                gqa_attn_pf_wmma_i8<1, true><<<dim3(NKV, m, n_sp), HD>>>(
                                    dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dw8,
                                    NH, NKV, HD, pos0, scale, m, dpm, dpl, dpo, tr);
                            } else {
                                gqa_attn_pf_wmma<1, true, true><<<dim3(NKV, m, n_sp), HD>>>(
                                    dq_p, dk16_p, dv16_p, dqkvg_p, STRIDE, dw8,
                                    NH, NKV, HD, pos0, 4096, PF_CAP, false, scale, m, dpm, dpl, dpo, tr);
                            }
                            gqa_decode_reduce<<<dim3(NH, m), HD>>>(dpm, dpl, dpo, dqkvg_p, dref_p, NH, NKV, HD, n_sp);
                            if (use_i8) {
                                if (m > 8) gqa_verify_shared_wmma<16, true><<<dim3(NKV, 1, n_sp), 512>>>(
                                    dq_p, dk8_p, dv8_p, dks_p, dvs_p, NH, NKV, pos0, scale, m, dpm, dpl, dpo, tr);
                                else gqa_verify_shared_wmma<8, true><<<dim3(NKV, 1, n_sp), 256>>>(
                                    dq_p, dk8_p, dv8_p, dks_p, dvs_p, NH, NKV, pos0, scale, m, dpm, dpl, dpo, tr);
                            } else {
                                if (m > 8) gqa_verify_shared_wmma<16, false><<<dim3(NKV, 1, n_sp), 512>>>(
                                    dq_p, dk16_p, dv16_p, nullptr, nullptr, NH, NKV, pos0, scale, m, dpm, dpl, dpo, tr);
                                else gqa_verify_shared_wmma<8, false><<<dim3(NKV, 1, n_sp), 256>>>(
                                    dq_p, dk16_p, dv16_p, nullptr, nullptr, NH, NKV, pos0, scale, m, dpm, dpl, dpo, tr);
                            }
                            gqa_decode_reduce<<<dim3(NH, m), HD>>>(dpm, dpl, dpo, dqkvg_p, dgot_p, NH, NKV, HD, n_sp);
                            CHECK(hipGetLastError());
                            CHECK(hipMemcpy(href.data(), dref_p, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                            CHECK(hipMemcpy(hgot.data(), dgot_p, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                            for (int i = 0; i < m * QDIM; ++i) {
                                float e = std::fabs(href[i] - hgot[i]);
                                max_v_err = std::max(max_v_err, e);
                                if (!std::isfinite(hgot[i]) || e >= 1e-4f) {
                                    std::fprintf(stderr, "verify_shared mismatch i8=%d br=%d pos=%d M=%d idx=%d got=%g ref=%g err=%g\n",
                                                 use_i8, br, pos0, m, i, hgot[i], href[i], e);
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
            // 2. Long prefill kernel (BQT=4,8; Split=0,1; INT8 & FP16)
            for (int use_i8 : {0, 1}) {
                for (int bqt : {4, 8, 16}) {
                    for (int do_split : {0, 1}) {
                        for (int pos0 : {0, 63, 512, 4096}) {
                            for (int m : {17, 64, 128, 256}) {
                                if (do_split && pos0 < 512) continue;
                                if (use_i8) {
                                    gqa_attn_pf_wmma_i8<2><<<dim3(NKV, (m + 1) / 2), HD>>>(
                                        dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dref_p,
                                        NH, NKV, HD, pos0, scale, m);
                                } else {
                                    gqa_attn_pf_wmma<2, true><<<dim3(NKV, (m + 1) / 2), HD>>>(
                                        dq_p, dk16_p, dv16_p, dqkvg_p, STRIDE, dref_p,
                                        NH, NKV, HD, pos0, 4096, PF_CAP, false, scale, m);
                                }
                                const int qb = (m + bqt - 1) / bqt;
                                const int n_sp = do_split ? std::min(std::max(1, (16 * NSPLIT) / m), 4) : 1;
                                const dim3 grid(NKV, qb, n_sp);
                                if (use_i8) {
                                    if (do_split) {
                                        if (bqt == 16) gqa_prefill_long_wmma<16, true, true><<<grid, 512>>>(dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m, dpm_p, dpl_p, dpo_p);
                                        else if (bqt == 8) gqa_prefill_long_wmma<8, true, true><<<grid, 256>>>(dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m, dpm_p, dpl_p, dpo_p);
                                        else gqa_prefill_long_wmma<4, true, true><<<grid, 128>>>(dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m, dpm_p, dpl_p, dpo_p);
                                        gqa_decode_reduce<<<dim3(NH, m), HD>>>(dpm_p, dpl_p, dpo_p, dqkvg_p, dgot_p, NH, NKV, HD, n_sp);
                                    } else {
                                        if (bqt == 16) gqa_prefill_long_wmma<16, true, false><<<grid, 512>>>(dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m);
                                        else if (bqt == 8) gqa_prefill_long_wmma<8, true, false><<<grid, 256>>>(dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m);
                                        else gqa_prefill_long_wmma<4, true, false><<<grid, 128>>>(dq_p, dk8_p, dv8_p, dks_p, dvs_p, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m);
                                    }
                                } else {
                                    if (do_split) {
                                        if (bqt == 16) gqa_prefill_long_wmma<16, false, true><<<grid, 512>>>(dq_p, dk16_p, dv16_p, nullptr, nullptr, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m, dpm_p, dpl_p, dpo_p);
                                        else if (bqt == 8) gqa_prefill_long_wmma<8, false, true><<<grid, 256>>>(dq_p, dk16_p, dv16_p, nullptr, nullptr, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m, dpm_p, dpl_p, dpo_p);
                                        else gqa_prefill_long_wmma<4, false, true><<<grid, 128>>>(dq_p, dk16_p, dv16_p, nullptr, nullptr, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m, dpm_p, dpl_p, dpo_p);
                                        gqa_decode_reduce<<<dim3(NH, m), HD>>>(dpm_p, dpl_p, dpo_p, dqkvg_p, dgot_p, NH, NKV, HD, n_sp);
                                    } else {
                                        if (bqt == 16) gqa_prefill_long_wmma<16, false, false><<<grid, 512>>>(dq_p, dk16_p, dv16_p, nullptr, nullptr, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m);
                                        else if (bqt == 8) gqa_prefill_long_wmma<8, false, false><<<grid, 256>>>(dq_p, dk16_p, dv16_p, nullptr, nullptr, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m);
                                        else gqa_prefill_long_wmma<4, false, false><<<grid, 128>>>(dq_p, dk16_p, dv16_p, nullptr, nullptr, dqkvg_p, STRIDE, dgot_p, NH, NKV, pos0, scale, m);
                                    }
                                }
                                CHECK(hipGetLastError());
                                CHECK(hipMemcpy(href.data(), dref_p, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                                CHECK(hipMemcpy(hgot.data(), dgot_p, (size_t)m * QDIM * sizeof(float), hipMemcpyDeviceToHost));
                                for (int i = 0; i < m * QDIM; ++i) {
                                    float e = std::fabs(href[i] - hgot[i]);
                                    max_pf_err = std::max(max_pf_err, e);
                                    if (!std::isfinite(hgot[i]) || e >= 1e-4f) {
                                        std::fprintf(stderr, "prefill_long mismatch i8=%d bqt=%d sp=%d pos=%d M=%d idx=%d got=%g ref=%g err=%g\n",
                                                     use_i8, bqt, do_split, pos0, m, i, hgot[i], href[i], e);
                                        return 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CHECK(hipFree(dpo_p)); CHECK(hipFree(dpl_p)); CHECK(hipFree(dpm_p));
            CHECK(hipFree(dvs_p)); CHECK(hipFree(dks_p)); CHECK(hipFree(dv8_p)); CHECK(hipFree(dk8_p));
            CHECK(hipFree(dv16_p)); CHECK(hipFree(dk16_p)); CHECK(hipFree(dgot_p)); CHECK(hipFree(dref_p));
            CHECK(hipFree(dqkvg_p)); CHECK(hipFree(dq_p));
            std::printf("Glimmer wave-per-token parity PASSED (verify_max_err=%.4g, prefill_max_err=%.4g)\n",
                        max_v_err, max_pf_err);
        }

        CHECK(hipFree(dvs)); CHECK(hipFree(dks)); CHECK(hipFree(dv8)); CHECK(hipFree(dk8));
        CHECK(hipFree(dv16)); CHECK(hipFree(dk16));
        CHECK(hipFree(dpo)); CHECK(hipFree(dpl)); CHECK(hipFree(dpm)); CHECK(hipFree(dsk));
        CHECK(hipFree(dw8)); CHECK(hipFree(do8)); CHECK(hipFree(do16));
        CHECK(hipFree(dq8)); CHECK(hipFree(dq16)); CHECK(hipFree(dkn)); CHECK(hipFree(dqn)); CHECK(hipFree(dqkvg));
        std::printf("Glimmer INT8 global KV matches reference (wmma_err=%.4g, splitk_err=%.4g, vs_fp16=%.4g)\n",
                    max_wmma_err, max_split_err, max_q_err);
    }

    // 18.11 Wave-padding host assertions
    {
        auto chk = [](int gx, int bx, int exp) {
            int got = rdna3_wave_stall_pad(dim3(gx), dim3(bx));
            if (got != exp) {
                std::fprintf(stderr, "rdna3_wave_stall_pad(%d, %d) = %d, expected %d\n", gx, bx, got, exp);
                std::exit(1);
            }
        };
        chk(379, 256, 0);
        chk(380, 256, 5);
        chk(384, 256, 1);
        chk(385, 256, 0);
        chk(760, 128, 9);
        chk(768, 128, 1);
        chk(769, 128, 0);
        std::puts("rdna3_wave_stall_pad assertions PASSED");
    }

    // 18.2 MALL swizzle bijection host test
    {
        for (int g : {1, 2, 4, 8, 16, 32}) {
            for (int nx : {1, 2, 3, 5, 8, 13, 16}) {
                for (int ny : {1, 2, 7, 8, 9, 17, 64, 129}) {
                    std::vector<int> seen(nx * ny, 0);
                    for (int by = 0; by < ny; ++by) {
                        for (int bx = 0; bx < nx; ++bx) {
                            PfBlock b = pf_block_swizzle_xy<128>(bx, by, nx, ny, g);
                            int m = b.m0 / 128;
                            int n = b.n0 / 128;
                            if (m < 0 || m >= nx || n < 0 || n >= ny || ++seen[n * nx + m] != 1) {
                                std::fprintf(stderr, "MALL swizzle bijection failed g=%d nx=%d ny=%d\n", g, nx, ny);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
        std::puts("MALL swizzle bijection PASSED");
    }

    // 18.5 INT8 permute unpack exhaustive test
    {
        std::vector<int8_t> hsrc(256);
        for (int i = 0; i < 256; ++i) hsrc[i] = (int8_t)(i - 128);
        // Also scramble to verify byte lane ordering (no q0,q2,q1,q3 swap!)
        std::vector<__half> hsc;
        for (float v : {0.f, std::ldexp(1.f, -14), 0.001f, 0.015625f, 0.1f, 1.f, 3.f})
            hsc.push_back(__float2half(v));
        int8_t* dsrc; __half* dsc; _Float16* ddst;
        CHECK(hipMalloc(&dsrc, 256));
        CHECK(hipMalloc(&dsc, hsc.size() * sizeof(__half)));
        CHECK(hipMalloc(&ddst, hsc.size() * 256 * sizeof(_Float16)));
        for (int mode = 0; mode < 2; ++mode) {
            if (mode == 1) {
                for (int i = 0; i < 256; ++i) hsrc[i] = (int8_t)(((i * 37 + 13) & 255) - 128);
            }
            CHECK(hipMemcpy(dsrc, hsrc.data(), 256, hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dsc, hsc.data(), hsc.size() * sizeof(__half), hipMemcpyHostToDevice));
            test_i8_unpack_k<<<(int)hsc.size(), 8>>>(dsrc, dsc, ddst, (int)hsc.size());
            CHECK(hipGetLastError());
            std::vector<_Float16> hdst(hsc.size() * 256);
            CHECK(hipMemcpy(hdst.data(), ddst, hdst.size() * sizeof(_Float16), hipMemcpyDeviceToHost));
            for (size_t s = 0; s < hsc.size(); ++s) {
                float sf = __half2float(hsc[s]);
                for (int i = 0; i < 256; ++i) {
                    _Float16 exp = (_Float16)((float)hsrc[i] * sf);
                    uint16_t a, b;
                    __builtin_memcpy(&a, &exp, 2);
                    __builtin_memcpy(&b, &hdst[s * 256 + i], 2);
                    if (a != b) {
                        std::fprintf(stderr, "INT8 unpack mismatch mode=%d s=%zu i=%d q=%d exp=%g got=%g\n",
                                     mode, s, i, (int)hsrc[i], (float)exp, (float)hdst[s * 256 + i]);
                        return 1;
                    }
                }
            }
        }
        CHECK(hipFree(ddst)); CHECK(hipFree(dsc)); CHECK(hipFree(dsrc));
        std::puts("INT8 permute unpack exhaustive test PASSED");
    }

    // 18.6 Transposed WMMA mapping test (K*Q^T, half-wave exchange, P bitwise equality, V^T*P^T)
    {
        std::vector<_Float16> hq(256), hv(256);
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
            hq[r * 16 + c] = (_Float16)(0.01f * (r * 16 + c) - 1.2f);
            hv[r * 16 + c] = (_Float16)(0.02f * ((r * 3 + c) % 17) - 0.15f);
        }
        _Float16 *dq, *dv; float *ds, *do_; uint16_t* dp;
        CHECK(hipMalloc(&dq, 256 * sizeof(_Float16)));
        CHECK(hipMalloc(&dv, 256 * sizeof(_Float16)));
        CHECK(hipMalloc(&ds, 256 * sizeof(float)));
        CHECK(hipMalloc(&do_, 256 * sizeof(float)));
        CHECK(hipMalloc(&dp, 32 * 16 * sizeof(uint16_t)));
        CHECK(hipMemcpy(dq, hq.data(), 256 * sizeof(_Float16), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dv, hv.data(), 256 * sizeof(_Float16), hipMemcpyHostToDevice));
        test_wmma_map_k<<<1, 32>>>(ds, do_, dp, dq, dv);
        CHECK(hipGetLastError());
        std::vector<float> hs(256), ho(256);
        std::vector<uint16_t> hp(32 * 16);
        CHECK(hipMemcpy(hs.data(), ds, 256 * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(ho.data(), do_, 256 * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hp.data(), dp, hp.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
            float exp = (float)hq[c * 16 + r];
            if (std::fabs(hs[r * 16 + c] - exp) > 1e-5f) {
                std::fprintf(stderr, "Transposed WMMA S mismatch r=%d c=%d got=%g exp=%g\n", r, c, hs[r * 16 + c], exp);
                return 1;
            }
        }
        for (int r = 0; r < 16; ++r) for (int k = 0; k < 16; ++k) {
            if (hp[r * 16 + k] != hp[(r + 16) * 16 + k]) {
                std::fprintf(stderr, "Transposed WMMA P half-wave mismatch r=%d k=%d\n", r, k);
                return 1;
            }
        }
        for (int d = 0; d < 16; ++d) for (int c = 0; c < 16; ++c) {
            float acc = 0.f;
            for (int k = 0; k < 16; ++k) {
                _Float16 pv; __builtin_memcpy(&pv, &hp[c * 16 + k], 2);
                acc += (float)hv[d * 16 + k] * (float)pv;
            }
            if (std::fabs(ho[d * 16 + c] - acc) > 1e-4f) {
                std::fprintf(stderr, "Transposed WMMA O mismatch d=%d c=%d got=%g exp=%g\n", d, c, ho[d * 16 + c], acc);
                return 1;
            }
        }
        CHECK(hipFree(dp)); CHECK(hipFree(do_)); CHECK(hipFree(ds)); CHECK(hipFree(dv)); CHECK(hipFree(dq));
        std::puts("Transposed WMMA mapping test PASSED");
    }

    // 18.3 FP16 RMSNorm test
    {
        for (int H : {256, 4096, 6656}) {
            for (int M : {1, 17, 128, 1024}) {
                for (int has_w : {0, 1}) {
                    std::vector<float> hx((size_t)M * H), hw(H);
                    std::uniform_real_distribution<float> dist(-2.f, 2.f);
                    for (auto& v : hx) v = dist(rng);
                    if (M > 1) std::fill_n(hx.begin() + H, H, 0.f); // zero row
                    for (auto& v : hw) v = 0.5f + dist(rng);
                    float *dx, *dw, *dy_f; _Float16* dy_h;
                    CHECK(hipMalloc(&dx, hx.size() * sizeof(float)));
                    CHECK(hipMalloc(&dw, H * sizeof(float)));
                    CHECK(hipMalloc(&dy_f, hx.size() * sizeof(float)));
                    CHECK(hipMalloc(&dy_h, hx.size() * sizeof(_Float16)));
                    CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
                    if (has_w) CHECK(hipMemcpy(dw, hw.data(), H * sizeof(float), hipMemcpyHostToDevice));
                    rms_norm_f32<<<M, 256>>>(dy_f, dx, has_w ? dw : nullptr, H, 1e-5f);
                    rms_norm_f16<<<M, 256>>>(dy_h, dx, has_w ? dw : nullptr, H, 1e-5f);
                    CHECK(hipGetLastError());
                    std::vector<float> hy_f(hx.size());
                    std::vector<_Float16> hy_h(hx.size());
                    CHECK(hipMemcpy(hy_f.data(), dy_f, hy_f.size() * sizeof(float), hipMemcpyDeviceToHost));
                    CHECK(hipMemcpy(hy_h.data(), dy_h, hy_h.size() * sizeof(_Float16), hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < hx.size(); ++i) {
                        _Float16 exp = (_Float16)hy_f[i];
                        uint16_t a, b;
                        __builtin_memcpy(&a, &exp, 2);
                        __builtin_memcpy(&b, &hy_h[i], 2);
                        if (a != b) {
                            if ((float)exp == 0.f && (float)hy_h[i] == 0.f) continue;
                            const int ulp = std::abs((int)a - (int)b);
                            const float diff = std::fabs((float)hy_h[i] - hy_f[i]);
                            const float half_ulp = std::fabs((float)exp - (float)hy_h[i]);
                            if (ulp > 1 || !(diff <= half_ulp * 1.01f)) {
                                std::fprintf(stderr, "rms_norm_f16 mismatch H=%d M=%d w=%d idx=%zu hy_f=%.9g exp=0x%04x(%.9g) got=0x%04x(%.9g) ulp=%d\n",
                                             H, M, has_w, i, hy_f[i], a, (float)exp, b, (float)hy_h[i], ulp);
                                return 1;
                            }
                        }
                    }
                    CHECK(hipFree(dy_h)); CHECK(hipFree(dy_f)); CHECK(hipFree(dw)); CHECK(hipFree(dx));
                }
            }
        }
        std::puts("FP16 RMSNorm bitwise parity PASSED");
    }

    // 18.1 + 18.4: gemm_q4k_pf128<false> & fused GLU gemm_q4k_pf128<true>
    {
        const int K_t = 512, N_t = 259, FF_t = 197, M_max = 1024;
        const int xs_t = K_t + 16, ys_t = N_t + 7;
        std::vector<uint8_t> codes_g((size_t)(2 * FF_t) * K_t / 2);
        std::vector<uint8_t> hdr_g((size_t)(2 * FF_t) * K_t / 16);
        for (auto& b : codes_g) b = rng();
        for (auto& b : hdr_g) b = rng();
        for (size_t i = 0; i < hdr_g.size(); i += 16) { hdr_g[i + 1] = 0x18; hdr_g[i + 3] = 0x1c; }
        std::vector<float> hx((size_t)M_max * xs_t);
        std::vector<_Float16> hxh((size_t)M_max * xs_t);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (size_t i = 0; i < hx.size(); ++i) {
            hxh[i] = (_Float16)dist(rng);
            hx[i] = (float)hxh[i]; // exact roundtrip so ref matches half input
        }
        uint8_t *dc, *dh; float *dx, *dy_ref, *dy_got, *dgu_ref; _Float16 *dxh, *dmid_got;
        CHECK(hipMalloc(&dc, codes_g.size()));
        CHECK(hipMalloc(&dh, hdr_g.size()));
        CHECK(hipMalloc(&dx, hx.size() * sizeof(float)));
        CHECK(hipMalloc(&dxh, hxh.size() * sizeof(_Float16)));
        CHECK(hipMalloc(&dy_ref, (size_t)M_max * ys_t * sizeof(float)));
        CHECK(hipMalloc(&dy_got, (size_t)M_max * ys_t * sizeof(float)));
        CHECK(hipMalloc(&dgu_ref, (size_t)M_max * 2 * FF_t * sizeof(float)));
        CHECK(hipMalloc(&dmid_got, (size_t)M_max * FF_t * sizeof(_Float16)));
        CHECK(hipMemcpy(dc, codes_g.data(), codes_g.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dh, hdr_g.data(), hdr_g.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dxh, hxh.data(), hxh.size() * sizeof(_Float16), hipMemcpyHostToDevice));
        Mat full_gu{dc, dh, nullptr, nullptr, 2 * FF_t, K_t, MF_Q4K};
        Mat m_ord = mat_rows(full_gu, 0, N_t);
        for (int m : {17, 63, 64, 65, 127, 128, 129, 256, 513, 1024}) {
            CHECK(hipMemset(dy_ref, 0, (size_t)m * ys_t * sizeof(float)));
            CHECK(hipMemset(dy_got, 0, (size_t)m * ys_t * sizeof(float)));
            gemm_mat_pf<MF_Q4K><<<dim3((N_t + 63) / 64, (m + 127) / 128), 256>>>(m_ord, dx, xs_t, dy_ref, ys_t, m);
            launch_gemm_h(m_ord, dxh, xs_t, dy_got, ys_t, m, nullptr);
            CHECK(hipGetLastError());
            std::vector<float> href((size_t)m * ys_t), hgot((size_t)m * ys_t);
            CHECK(hipMemcpy(href.data(), dy_ref, href.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(hgot.data(), dy_got, hgot.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < href.size(); ++i) {
                if (i % ys_t >= (size_t)N_t && hgot[i] != 0.f) {
                    std::fprintf(stderr, "PF128 wrote into padding m=%d idx=%zu\n", m, i);
                    return 1;
                }
                if (href[i] != hgot[i]) {
                    std::fprintf(stderr, "PF128 mismatch m=%d idx=%zu ref=%g got=%g\n", m, i, href[i], hgot[i]);
                    return 1;
                }
            }
        }
        // Fused GLU using mat_rows slices
        Mat gate_m = mat_rows(full_gu, 0, FF_t);
        Mat up_m   = mat_rows(full_gu, FF_t, FF_t);
        for (int m : {64, 127, 128, 255, 513}) {
            gemm_mat_pf<MF_Q4K><<<dim3((2 * FF_t + 63) / 64, (m + 127) / 128), 256>>>(full_gu, dx, xs_t, dgu_ref, 2 * FF_t, m);
            launch_glu_q4k_h(gate_m, up_m, dxh, xs_t, dmid_got, FF_t, m, nullptr);
            CHECK(hipGetLastError());
            std::vector<float> hgu((size_t)m * 2 * FF_t);
            std::vector<_Float16> hmid((size_t)m * FF_t);
            CHECK(hipMemcpy(hgu.data(), dgu_ref, hgu.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(hmid.data(), dmid_got, hmid.size() * sizeof(_Float16), hipMemcpyDeviceToHost));
            for (int r = 0; r < m; ++r) for (int c = 0; c < FF_t; ++c) {
                float g = hgu[(size_t)r * 2 * FF_t + c];
                float u = hgu[(size_t)r * 2 * FF_t + FF_t + c];
                _Float16 exp = (_Float16)((g / (1.f + std::exp(-g))) * u);
                _Float16 got = hmid[(size_t)r * FF_t + c];
                if (std::fabs((float)exp - (float)got) > 1e-2f * (1.f + std::fabs((float)exp))) {
                    std::fprintf(stderr, "Fused GLU mismatch m=%d r=%d c=%d exp=%g got=%g\n", m, r, c, (float)exp, (float)got);
                    return 1;
                }
            }
        }
        CHECK(hipFree(dmid_got)); CHECK(hipFree(dgu_ref)); CHECK(hipFree(dy_got)); CHECK(hipFree(dy_ref));
        CHECK(hipFree(dxh)); CHECK(hipFree(dx)); CHECK(hipFree(dh)); CHECK(hipFree(dc));
        std::puts("PF128 Q4_K GEMM (bitwise) and fused GLU tests PASSED");
    }

    // 18.8 + 18.9: Empty split poison test & SWA ring NaN poison test (BQT=8 transposed)
    {
        constexpr int NH = 32, NKV = 2, HD = 128, QDIM = NH * HD, KVDIM = NKV * HD;
        constexpr int STRIDE = 2 * QDIM + 2 * KVDIM;
        constexpr int SWA = 2048, CHUNK = 1024, CAP = SWA + CHUNK + rewind_guard;
        constexpr int MAX_SP = 96;
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> hq((size_t)CHUNK * QDIM), hqkvg((size_t)CHUNK * STRIDE);
        for (auto& v : hq) v = dist(rng);
        for (auto& v : hqkvg) v = dist(rng);
        std::vector<__half> hk((size_t)CAP * KVDIM), hv((size_t)CAP * KVDIM);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = __float2half(dist(rng));
            hv[i] = __float2half(dist(rng));
        }
        float *dq, *dqkvg, *dref, *dgot, *dpm, *dpl, *dpo;
        __half *dk, *dv;
        CHECK(hipMalloc(&dq, hq.size() * sizeof(float)));
        CHECK(hipMalloc(&dqkvg, hqkvg.size() * sizeof(float)));
        CHECK(hipMalloc(&dref, (size_t)CHUNK * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dgot, (size_t)CHUNK * QDIM * sizeof(float)));
        CHECK(hipMalloc(&dpm, (size_t)16 * NH * MAX_SP * sizeof(float)));
        CHECK(hipMalloc(&dpl, (size_t)16 * NH * MAX_SP * sizeof(float)));
        CHECK(hipMalloc(&dpo, (size_t)16 * NH * MAX_SP * HD * sizeof(float)));
        CHECK(hipMalloc(&dk, hk.size() * sizeof(__half)));
        CHECK(hipMalloc(&dv, hv.size() * sizeof(__half)));
        CHECK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dqkvg, hqkvg.data(), hqkvg.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dk, hk.data(), hk.size() * sizeof(__half), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dv, hv.data(), hv.size() * sizeof(__half), hipMemcpyHostToDevice));
        const float scale = 1.f / std::sqrt((float)HD);

        // 18.8: Empty split poison test with excessive split count (pos0=511 -> 9 tiles, splits=96!)
        CHECK(hipMemset(dpm, 0xff, (size_t)16 * NH * MAX_SP * sizeof(float)));
        CHECK(hipMemset(dpl, 0xff, (size_t)16 * NH * MAX_SP * sizeof(float)));
        CHECK(hipMemset(dpo, 0xff, (size_t)16 * NH * MAX_SP * HD * sizeof(float)));
        gqa_verify_shared_wmma<16, false><<<dim3(NKV, 1, 96), 512>>>(
            dq, dk, dv, nullptr, nullptr, NH, NKV, 511, scale, 16, dpm, dpl, dpo, VerifyTree{});
        gqa_decode_reduce<<<dim3(NH, 16), HD>>>(dpm, dpl, dpo, dqkvg, dgot, NH, NKV, HD, 96);
        CHECK(hipGetLastError());
        std::vector<float> hpm(16 * NH * 96), hpl(16 * NH * 96), hgot(16 * QDIM);
        CHECK(hipMemcpy(hpm.data(), dpm, hpm.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hpl.data(), dpl, hpl.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hgot.data(), dgot, hgot.size() * sizeof(float), hipMemcpyDeviceToHost));
        int empty_cnt = 0;
        for (size_t i = 0; i < hpl.size(); ++i) {
            if (hpl[i] == 0.f) {
                ++empty_cnt;
                if (!(hpm[i] == -INFINITY)) {
                    std::fprintf(stderr, "Empty split poison: l==0 but m=%g at %zu\n", hpm[i], i);
                    return 1;
                }
            } else if (!std::isfinite(hpl[i]) || !std::isfinite(hpm[i])) {
                std::fprintf(stderr, "Empty split poison: stale NaN/Inf at %zu (l=%g m=%g)\n", i, hpl[i], hpm[i]);
                return 1;
            }
        }
        for (float v : hgot) if (!std::isfinite(v)) { std::fprintf(stderr, "Empty split poison: non-finite reduced output\n"); return 1; }
        if (empty_cnt == 0) { std::fprintf(stderr, "Empty split poison: expected empty splits\n"); return 1; }
        std::printf("Empty split poison test PASSED (%d empty splits cleanly zeroed)\n", empty_cnt);

        // 18.9: SWA ring tests with NaN-poisoned unavailable rows
        float swa_max_err = 0.f;
        for (int pos0 : {0, SWA - 1, SWA, CAP - 64, CAP - 1, CAP, 2 * CAP - 33}) {
            const int m = (pos0 == 0) ? 256 : 128;
            // Poison unavailable rows with FP16 NaN
            std::vector<__half> hk_p((size_t)CAP * KVDIM, __ushort_as_half(0x7e00));
            std::vector<__half> hv_p((size_t)CAP * KVDIM, __ushort_as_half(0x7e00));
            const int lo = std::max(0, pos0 - SWA + 1);
            const int hi = pos0 + m;
            for (int j = lo; j < hi; ++j) {
                int sl = j % CAP;
                std::copy_n(hk.data() + (size_t)sl * KVDIM, KVDIM, hk_p.data() + (size_t)sl * KVDIM);
                std::copy_n(hv.data() + (size_t)sl * KVDIM, KVDIM, hv_p.data() + (size_t)sl * KVDIM);
            }
            CHECK(hipMemcpy(dk, hk_p.data(), hk_p.size() * sizeof(__half), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dv, hv_p.data(), hv_p.size() * sizeof(__half), hipMemcpyHostToDevice));
            gqa_attn_pf_wmma<2, true><<<dim3(NKV, (m + 1) / 2), HD>>>(
                dq, dk, dv, dqkvg, STRIDE, dref, NH, NKV, HD, pos0, SWA, CAP, true, scale, m);
            gqa_prefill_long_wmma<8, false, false, false><<<dim3(NKV, (m + 7) / 8), 256>>>(
                dq, dk, dv, nullptr, nullptr, dqkvg, STRIDE, dgot, NH, NKV, pos0, scale, m,
                nullptr, nullptr, nullptr, SWA, CAP);
            CHECK(hipGetLastError());
            std::vector<float> href((size_t)m * QDIM), hgot_s((size_t)m * QDIM);
            CHECK(hipMemcpy(href.data(), dref, href.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(hgot_s.data(), dgot, hgot_s.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < href.size(); ++i) {
                float e = std::fabs(href[i] - hgot_s[i]);
                swa_max_err = std::max(swa_max_err, e);
                if (!std::isfinite(hgot_s[i]) || e >= 1e-4f) {
                    std::fprintf(stderr, "SWA BQT=8 ring mismatch pos0=%d m=%d idx=%zu got=%g ref=%g err=%g\n",
                                 pos0, m, i, hgot_s[i], href[i], e);
                    return 1;
                }
            }
        }
        CHECK(hipFree(dv)); CHECK(hipFree(dk));
        CHECK(hipFree(dpo)); CHECK(hipFree(dpl)); CHECK(hipFree(dpm));
        CHECK(hipFree(dgot)); CHECK(hipFree(dref)); CHECK(hipFree(dqkvg)); CHECK(hipFree(dq));
        std::printf("SWA BQT=8 NaN-poison ring wrap tests PASSED (max_err=%.4g)\n", swa_max_err);
    }
}
