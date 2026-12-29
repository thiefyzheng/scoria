// Compare the optimized gfx1100 Q4_K paths against the generic kernels.
// No GGUF required. Exercise non-tile-aligned output sizes and strides.
#include "kernels/glimmer.h"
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
        auto check_case = [&](bool is_swa, int m, int pos0, int cap) -> bool {
            gqa_attn_gated<<<dim3(NH, m), HD>>>(dq, dk, dv, dg, STRIDE, dout_ref,
                                                NH, NKV, HD, pos0, SWA, cap, is_swa, scale);
            gqa_attn_pf_wmma<2, true><<<dim3(NKV, (m + 1) / 2), HD>>>(dq, dk, dv, dg, STRIDE, dout_wmma,
                                                                      NH, NKV, HD, pos0, SWA, cap, is_swa, scale, m);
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
        CHECK(hipFree(dvs)); CHECK(hipFree(dks)); CHECK(hipFree(dv8)); CHECK(hipFree(dk8));
        CHECK(hipFree(dv16)); CHECK(hipFree(dk16));
        CHECK(hipFree(dpo)); CHECK(hipFree(dpl)); CHECK(hipFree(dpm)); CHECK(hipFree(dsk));
        CHECK(hipFree(dw8)); CHECK(hipFree(do8)); CHECK(hipFree(do16));
        CHECK(hipFree(dq8)); CHECK(hipFree(dq16)); CHECK(hipFree(dkn)); CHECK(hipFree(dqn)); CHECK(hipFree(dqkvg));
        std::printf("Glimmer INT8 global KV matches reference (wmma_err=%.4g, splitk_err=%.4g, vs_fp16=%.4g)\n",
                    max_wmma_err, max_split_err, max_q_err);
    }
}
