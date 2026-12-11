// Synthetic unit test & microbenchmark for Host-RAM QSA KV streaming (INT8 + FP16),
// write-allocate in qsa::prep, coalesced cache_fetch_pf, and >256K streaming radix select_topk2.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/qsa.h"
#include "kernels/qsa_pf.h"

using namespace scoria;

#define HC(x) do { hipError_t e = (x); if (e) { fprintf(stderr, "HIP %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

template <class T> T* dalloc(size_t n) { T* p = nullptr; HC(hipMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* halloc(size_t n) { T* p = nullptr; HC(hipHostMalloc(&p, n * sizeof(T), hipHostMallocMapped)); return p; }

template <bool I8>
static void run_stream_parity(int T, int chunk_n, int cache_g, const char* label) {
    std::mt19937 rng(42 + (I8 ? 1 : 0) + cache_g);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // Parameters
    std::vector<float> h_qn(qsa::HD), h_kn(qsa::HD), h_iqn(qsa::ID), h_ikn(qsa::ID), h_inv(32);
    for (auto& x : h_qn) x = dist(rng) * 0.1f;
    for (auto& x : h_kn) x = dist(rng) * 0.1f;
    for (auto& x : h_iqn) x = dist(rng) * 0.1f;
    for (auto& x : h_ikn) x = dist(rng) * 0.1f;
    for (int i = 0; i < 32; ++i) h_inv[i] = powf(1e7f, -(float)(2 * i) / 64.f);

    qsa::Params P;
    float *d_qn = dalloc<float>(qsa::HD), *d_kn = dalloc<float>(qsa::HD);
    float *d_iqn = dalloc<float>(qsa::ID), *d_ikn = dalloc<float>(qsa::ID), *d_inv = dalloc<float>(32);
    HC(hipMemcpy(d_qn, h_qn.data(), qsa::HD * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_kn, h_kn.data(), qsa::HD * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_iqn, h_iqn.data(), qsa::ID * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_ikn, h_ikn.data(), qsa::ID * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_inv, h_inv.data(), 32 * 4, hipMemcpyHostToDevice));
    P = {d_qn, d_kn, d_iqn, d_ikn, d_inv};

    // Allocate VRAM-only cache C_ref and Host-RAM streaming cache C_str
    qsa::Cache C_ref{}, C_str{};
    const size_t n_rows = (size_t)T * qsa::NKV;
    const size_t c_rows = (size_t)cache_g * qsa::GS * qsa::NKV;
    const size_t n_ik = (size_t)(T / qsa::GS) * qsa::ID;
    C_ref.Ik = dalloc<__half>(n_ik); C_ref.tail = dalloc<float>(qsa::GS * qsa::ID);
    C_str.Ik = dalloc<__half>(n_ik); C_str.tail = dalloc<float>(qsa::GS * qsa::ID);
    C_str.tag = dalloc<int>(cache_g);
    C_str.cache_mask = cache_g - 1;
    HC(hipMemset(C_str.tag, -1, cache_g * 4));
    if constexpr (I8) {
        C_ref.K8 = dalloc<int8_t>(n_rows * qsa::HD); C_ref.V8 = dalloc<int8_t>(n_rows * qsa::HD);
        C_ref.Ks = dalloc<__half>(n_rows * qsa::KVNG); C_ref.Vs = dalloc<__half>(n_rows * qsa::KVNG);
        C_str.K8 = dalloc<int8_t>(c_rows * qsa::HD); C_str.V8 = dalloc<int8_t>(c_rows * qsa::HD);
        C_str.Ks = dalloc<__half>(c_rows * qsa::KVNG); C_str.Vs = dalloc<__half>(c_rows * qsa::KVNG);
        C_str.H_K8 = halloc<int8_t>(n_rows * qsa::HD); C_str.H_V8 = halloc<int8_t>(n_rows * qsa::HD);
        C_str.H_Ks = halloc<__half>(n_rows * qsa::KVNG); C_str.H_Vs = halloc<__half>(n_rows * qsa::KVNG);
    } else {
        C_ref.K = dalloc<__half>(n_rows * qsa::HD); C_ref.V = dalloc<__half>(n_rows * qsa::HD);
        C_str.K = dalloc<__half>(c_rows * qsa::HD); C_str.V = dalloc<__half>(c_rows * qsa::HD);
        C_str.H_K = halloc<__half>(n_rows * qsa::HD); C_str.H_V = halloc<__half>(n_rows * qsa::HD);
    }

    constexpr int TS = 8192 + 512 + 512 + 640; // q(8192) + k(512) + v(512) + ix(640)
    float* d_in = dalloc<float>((size_t)chunk_n * TS);
    float* d_qf = dalloc<float>((size_t)chunk_n * qsa::NH * qsa::HD);
    float* d_gt = dalloc<float>((size_t)chunk_n * qsa::NH * qsa::HD);
    float* d_iq = dalloc<float>((size_t)chunk_n * qsa::IH * qsa::ID);
    int* d_pos = dalloc<int>(chunk_n);
    int* d_selg = dalloc<int>((size_t)chunk_n * qsa::BUDGET_G);
    int* d_nsel = dalloc<int>(chunk_n);
    const int max_ss = T / qsa::GS + 1;
    float* d_sc = dalloc<float>((size_t)chunk_n * max_ss);
    float* d_out_ref = dalloc<float>((size_t)chunk_n * qsa::NH * qsa::HD);
    float* d_out_str = dalloc<float>((size_t)chunk_n * qsa::NH * qsa::HD);

    std::vector<float> h_in((size_t)chunk_n * TS);
    std::vector<int> h_pos(chunk_n);
    std::vector<float> h_ref((size_t)chunk_n * qsa::NH * qsa::HD), h_str((size_t)chunk_n * qsa::NH * qsa::HD);

    float max_abs_diff = 0.f;
    // Test both aligned and unaligned chunk boundaries (e.g., first chunk starts at 0 with odd size, then full chunks)
    std::vector<std::pair<int, int>> ranges;
    if (T >= 1024 && chunk_n >= 512) {
        ranges.push_back({0, 17});          // unaligned end (17 = 4*4 + 1)
        ranges.push_back({17, chunk_n});    // unaligned start and end
        int p = 17 + chunk_n;
        while (p < T) {
            int n = std::min(chunk_n, T - p);
            ranges.push_back({p, n});
            p += n;
        }
    } else {
        for (int p = 0; p < T; p += chunk_n) ranges.push_back({p, std::min(chunk_n, T - p)});
    }

    for (auto [pos0, n] : ranges) {
        for (int i = 0; i < n * TS; ++i) h_in[i] = dist(rng);
        for (int i = 0; i < n; ++i) h_pos[i] = pos0 + i;
        HC(hipMemcpy(d_in, h_in.data(), (size_t)n * TS * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_pos, h_pos.data(), n * 4, hipMemcpyHostToDevice));

        float* q = d_in; float* k = q + 8192; float* v = k + 512; float* ix = v + 512;
        const int max_ng = (pos0 + n) / qsa::GS;
        const int ss = max_ng + 1;

        // Reference VRAM-only
        qsa::prep<<<dim3(qsa::NH + 2 * qsa::NKV, n), 256>>>(q, k, v, P, C_ref, d_pos, d_qf, d_gt, TS);
        qsa::prep_index<<<dim3(qsa::IH + 1, n), qsa::ID>>>(ix, P, C_ref, d_pos, d_iq, TS);
        if (max_ng > qsa::BUDGET_G)
            qsa::index_scores<<<dim3((max_ng + 7) / 8, n), 256>>>(d_iq, C_ref.Ik, d_pos, d_sc, ss);
        qsa::select_topk2<<<dim3(1, n), 1024>>>(d_sc, d_pos, d_selg, d_nsel, ss);
        pf::qsa_attn_pf<I8><<<dim3(qsa::NKV, n), 256>>>(d_qf, C_ref, d_selg, d_nsel, d_pos, d_gt, d_out_ref, qsa::NH * qsa::HD);

        // Streaming Host-RAM + GPU hot-group cache
        qsa::prep<<<dim3(qsa::NH + 2 * qsa::NKV, n), 256>>>(q, k, v, P, C_str, d_pos, d_qf, d_gt, TS);
        qsa::prep_index<<<dim3(qsa::IH + 1, n), qsa::ID>>>(ix, P, C_str, d_pos, d_iq, TS);
        if (max_ng > qsa::BUDGET_G)
            qsa::index_scores<<<dim3((max_ng + 7) / 8, n), 256>>>(d_iq, C_str.Ik, d_pos, d_sc, ss);
        qsa::select_topk2<<<dim3(1, n), 1024>>>(d_sc, d_pos, d_selg, d_nsel, ss);
        qsa::cache_fetch_pf<<<std::min(n, 256), 256>>>(C_str, d_selg, d_nsel, n);
        pf::qsa_attn_pf<I8><<<dim3(qsa::NKV, n), 256>>>(d_qf, C_str, d_selg, d_nsel, d_pos, d_gt, d_out_str, qsa::NH * qsa::HD);
        HC(hipDeviceSynchronize());

        HC(hipMemcpy(h_ref.data(), d_out_ref, (size_t)n * qsa::NH * qsa::HD * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(h_str.data(), d_out_str, (size_t)n * qsa::NH * qsa::HD * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < (size_t)n * qsa::NH * qsa::HD; ++i) {
            float d = fabsf(h_ref[i] - h_str[i]);
            if (d > max_abs_diff) max_abs_diff = d;
        }
    }

    // Quick microbenchmark on final chunk (n = chunk_n, pos0 = T - chunk_n)
    hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
    const int n = chunk_n, pos0 = T - chunk_n;
    const int max_ng = (pos0 + n) / qsa::GS, ss = max_ng + 1;
    float* q = d_in; float* k = q + 8192; float* v = k + 512; float* ix = v + 512;
    constexpr int ITERS = 20;

    HC(hipEventRecord(e0));
    for (int it = 0; it < ITERS; ++it) {
        qsa::prep<<<dim3(qsa::NH + 2 * qsa::NKV, n), 256>>>(q, k, v, P, C_ref, d_pos, d_qf, d_gt, TS);
        pf::qsa_attn_pf<I8><<<dim3(qsa::NKV, n), 256>>>(d_qf, C_ref, d_selg, d_nsel, d_pos, d_gt, d_out_ref, qsa::NH * qsa::HD);
    }
    HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
    float ms_ref = 0; HC(hipEventElapsedTime(&ms_ref, e0, e1));

    HC(hipEventRecord(e0));
    for (int it = 0; it < ITERS; ++it) {
        qsa::prep<<<dim3(qsa::NH + 2 * qsa::NKV, n), 256>>>(q, k, v, P, C_str, d_pos, d_qf, d_gt, TS);
        qsa::cache_fetch_pf<<<std::min(n, 256), 256>>>(C_str, d_selg, d_nsel, n);
        pf::qsa_attn_pf<I8><<<dim3(qsa::NKV, n), 256>>>(d_qf, C_str, d_selg, d_nsel, d_pos, d_gt, d_out_str, qsa::NH * qsa::HD);
    }
    HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
    float ms_str = 0; HC(hipEventElapsedTime(&ms_str, e0, e1));
    HC(hipEventDestroy(e0)); HC(hipEventDestroy(e1));

    printf("%-28s (T=%d, n=%d, cache_g=%d): max_diff=%.3e  vram=%.2f ms  stream=%.2f ms  %s\n",
           label, T, chunk_n, cache_g, max_abs_diff, ms_ref / ITERS, ms_str / ITERS,
           max_abs_diff == 0.f ? "PASS (bit-exact)" : "FAIL");
    if (max_abs_diff != 0.f) exit(1);

    HC(hipFree(d_qn)); HC(hipFree(d_kn)); HC(hipFree(d_iqn)); HC(hipFree(d_ikn)); HC(hipFree(d_inv));
    HC(hipFree(C_ref.Ik)); HC(hipFree(C_ref.tail));
    HC(hipFree(C_str.Ik)); HC(hipFree(C_str.tail)); HC(hipFree(C_str.tag));
    if constexpr (I8) {
        HC(hipFree(C_ref.K8)); HC(hipFree(C_ref.V8)); HC(hipFree(C_ref.Ks)); HC(hipFree(C_ref.Vs));
        HC(hipFree(C_str.K8)); HC(hipFree(C_str.V8)); HC(hipFree(C_str.Ks)); HC(hipFree(C_str.Vs));
        HC(hipHostFree(C_str.H_K8)); HC(hipHostFree(C_str.H_V8)); HC(hipHostFree(C_str.H_Ks)); HC(hipHostFree(C_str.H_Vs));
    } else {
        HC(hipFree(C_ref.K)); HC(hipFree(C_ref.V));
        HC(hipFree(C_str.K)); HC(hipFree(C_str.V));
        HC(hipHostFree(C_str.H_K)); HC(hipHostFree(C_str.H_V));
    }
    HC(hipFree(d_in)); HC(hipFree(d_qf)); HC(hipFree(d_gt)); HC(hipFree(d_iq));
    HC(hipFree(d_pos)); HC(hipFree(d_selg)); HC(hipFree(d_nsel)); HC(hipFree(d_sc));
    HC(hipFree(d_out_ref)); HC(hipFree(d_out_str));
}

static void test_select_topk2_large(int ng) {
    // Tests the >65536 streaming radix path inside qsa::select_topk2 against CPU reference.
    std::mt19937 rng(12345 + ng);
    std::uniform_real_distribution<float> dist(-10.f, 100.f);
    std::vector<float> scores(ng);
    for (int i = 0; i < ng; ++i) scores[i] = dist(rng);
    // Inject deliberate ties near the top-512 boundary
    for (int i = 0; i < 20; ++i) scores[i * 1000] = 99.5f;

    float* d_sc = dalloc<float>(ng);
    int* d_pos = dalloc<int>(1);
    int* d_selg = dalloc<int>(qsa::BUDGET_G);
    int* d_nsel = dalloc<int>(1);
    int pos = ng * qsa::GS - 1;
    HC(hipMemcpy(d_sc, scores.data(), (size_t)ng * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice));

    qsa::select_topk2<<<dim3(1, 1), 1024>>>(d_sc, d_pos, d_selg, d_nsel, ng);
    HC(hipDeviceSynchronize());

    int nsel = 0;
    std::vector<int> gpu_sel(qsa::BUDGET_G);
    HC(hipMemcpy(&nsel, d_nsel, 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(gpu_sel.data(), d_selg, qsa::BUDGET_G * 4, hipMemcpyDeviceToHost));

    // Reference: 512th largest score
    std::vector<float> sorted = scores;
    std::nth_element(sorted.begin(), sorted.begin() + qsa::BUDGET_G - 1, sorted.end(), std::greater<float>());
    const float thresh = sorted[qsa::BUDGET_G - 1];

    bool ok = (nsel == qsa::BUDGET_G);
    std::vector<int> uniq = gpu_sel;
    std::sort(uniq.begin(), uniq.end());
    for (int i = 0; i < qsa::BUDGET_G; ++i) {
        if (gpu_sel[i] < 0 || gpu_sel[i] >= ng) ok = false;
        if (scores[gpu_sel[i]] < thresh) ok = false;
        if (i > 0 && uniq[i] == uniq[i - 1]) ok = false;
    }
    // Verify every strictly-greater score was selected
    int gt_cnt = 0, gt_sel = 0;
    for (int i = 0; i < ng; ++i) if (scores[i] > thresh) ++gt_cnt;
    for (int g : gpu_sel) if (scores[g] > thresh) ++gt_sel;
    if (gt_sel != gt_cnt) ok = false;

    printf("select_topk2 large (ng=%d, ctx=%dK): nsel=%d gt=%d/%d thresh=%.4f %s\n",
           ng, ng * 4 / 1024, nsel, gt_sel, gt_cnt, thresh, ok ? "PASS" : "FAIL");
    if (!ok) exit(1);

    HC(hipFree(d_sc)); HC(hipFree(d_pos)); HC(hipFree(d_selg)); HC(hipFree(d_nsel));
}

int main() {
    run_stream_parity<true>(3072, 512, 2048, "INT8 stream (hot cache)");
    run_stream_parity<true>(3072, 512, 64,   "INT8 stream (forced evict)");
    run_stream_parity<false>(3072, 512, 2048, "FP16 stream (hot cache)");
    run_stream_parity<false>(3072, 512, 64,   "FP16 stream (forced evict)");
    test_select_topk2_large(80000);   // 320K ctx (>256K streaming radix path)
    test_select_topk2_large(262144);  // 1M ctx
    return 0;
}
