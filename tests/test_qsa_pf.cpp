// Synthetic unit test + microbenchmark for batched QSA sparse attention prefill (qsa_pf.h).
// Tests both FP16 KV (I8=false) and INT8 KV (I8=true) against exact f64 CPU reference,
// and benchmarks M=1024 queries attending to 512 selected groups (2048 tokens) per query.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/qsa_pf.h"

using namespace scoria;

#define HC(x) do { hipError_t e = (x); if (e) { fprintf(stderr, "HIP %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

template <class T> static T* dalloc(size_t n) { T* p = nullptr; HC(hipMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T* dcopy(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    HC(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

static void test_correctness() {
    using namespace qsa;
    constexpr int M = 12, T = 640;  // 160 groups
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::uniform_int_distribution<int> ui8(-127, 127);

    std::vector<float> hQ((size_t)M * NH * HD), hGate((size_t)M * NH * HD);
    for (auto& x : hQ) x = uf(rng);
    for (auto& x : hGate) x = uf(rng);

    std::vector<__half> hK((size_t)T * NKV * HD), hV((size_t)T * NKV * HD);
    std::vector<int8_t> hK8((size_t)T * NKV * HD), hV8((size_t)T * NKV * HD);
    std::vector<__half> hKs((size_t)T * NKV * KVNG), hVs((size_t)T * NKV * KVNG);
    for (auto& x : hK) x = __float2half(uf(rng));
    for (auto& x : hV) x = __float2half(uf(rng));
    for (auto& x : hK8) x = (int8_t)ui8(rng);
    for (auto& x : hV8) x = (int8_t)ui8(rng);
    for (auto& x : hKs) x = __float2half(0.01f + 0.03f * std::fabs(uf(rng)));
    for (auto& x : hVs) x = __float2half(0.01f + 0.03f * std::fabs(uf(rng)));

    std::vector<int> hPos(M), hNsel(M), hSel((size_t)M * BUDGET_G, 0);
    for (int m = 0; m < M; ++m) {
        hPos[m] = 520 + m * 7;  // mixes different tails 0..3
        int ng = (hPos[m] + 1) / GS;
        hNsel[m] = std::min(ng, 48);
        for (int g = 0; g < hNsel[m]; ++g) hSel[(size_t)m * BUDGET_G + g] = (g * 3 + m) % ng;
    }

    auto run_case = [&](bool is_i8) {
        std::vector<double> ref((size_t)M * NH * HD, 0.0);
        for (int m = 0; m < M; ++m) {
            int pos = hPos[m], ng = (pos + 1) / GS, ns = hNsel[m] * GS, nt = pos + 1 - ng * GS, tot = ns + nt;
            for (int kvh = 0; kvh < NKV; ++kvh) {
                for (int h = 0; h < NH / NKV; ++h) {
                    int gh = kvh * (NH / NKV) + h;
                    std::vector<double> scores(tot);
                    double mx = -1e300;
                    for (int j = 0; j < tot; ++j) {
                        int tok = (j < ns) ? (hSel[(size_t)m * BUDGET_G + (j >> 2)] * GS + (j & 3)) : (ng * GS + (j - ns));
                        size_t row = (size_t)tok * NKV + kvh;
                        double d = 0.0;
                        for (int i = 0; i < HD; ++i) {
                            double kv = is_i8
                                ? (double)hK8[row * HD + i] * (double)__half2float(hKs[row * KVNG + (i / KVG)])
                                : (double)__half2float(hK[row * HD + i]);
                            d += (double)hQ[((size_t)m * NH + gh) * HD + i] * kv * (1.0 / 16.0);
                        }
                        scores[j] = d;
                        if (d > mx) mx = d;
                    }
                    double l = 0.0;
                    std::vector<double> acc(HD, 0.0);
                    for (int j = 0; j < tot; ++j) {
                        int tok = (j < ns) ? (hSel[(size_t)m * BUDGET_G + (j >> 2)] * GS + (j & 3)) : (ng * GS + (j - ns));
                        size_t row = (size_t)tok * NKV + kvh;
                        double p = std::exp(scores[j] - mx);
                        l += p;
                        for (int i = 0; i < HD; ++i) {
                            double vv = is_i8
                                ? (double)hV8[row * HD + i] * (double)__half2float(hVs[row * KVNG + (i / KVG)])
                                : (double)__half2float(hV[row * HD + i]);
                            acc[i] += p * vv;
                        }
                    }
                    for (int i = 0; i < HD; ++i) {
                        double g = hGate[((size_t)m * NH + gh) * HD + i];
                        ref[((size_t)m * NH + gh) * HD + i] = (acc[i] / l) / (1.0 + std::exp(-g));
                    }
                }
            }
        }

        float *dQ = dcopy(hQ), *dGate = dcopy(hGate), *dOut = dalloc<float>((size_t)M * NH * HD);
        int *dPos = dcopy(hPos), *dNsel = dcopy(hNsel), *dSel = dcopy(hSel);
        Cache C{};
        if (is_i8) {
            C.K8 = dcopy(hK8); C.V8 = dcopy(hV8); C.Ks = dcopy(hKs); C.Vs = dcopy(hVs);
            pf::qsa_attn_pf<true, false><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        } else {
            C.K = dcopy(hK); C.V = dcopy(hV);
            pf::qsa_attn_pf<false, false><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        }
        HC(hipDeviceSynchronize());

        std::vector<float> hOut((size_t)M * NH * HD);
        HC(hipMemcpy(hOut.data(), dOut, hOut.size() * 4, hipMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < hOut.size(); ++i) {
            double df = (double)hOut[i] - ref[i];
            num += df * df; den += ref[i] * ref[i];
        }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        printf("qsa_attn_pf (%s, M=%d): rel_err=%.2e %s\n", is_i8 ? "INT8" : "FP16", M, rel, rel < 2e-3 ? "PASS" : "FAIL");
        if (rel >= 2e-3) exit(1);

        // Verify DirectStaged=true is bit-exact with DirectStaged=false
        HC(hipMemset(dOut, 0, hOut.size() * 4));
        if (is_i8) pf::qsa_attn_pf<true, true><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        else       pf::qsa_attn_pf<false, true><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        HC(hipDeviceSynchronize());
        std::vector<float> hOutD((size_t)M * NH * HD);
        HC(hipMemcpy(hOutD.data(), dOut, hOutD.size() * 4, hipMemcpyDeviceToHost));
        float max_d = 0.f;
        for (size_t i = 0; i < hOut.size(); ++i) max_d = std::max(max_d, fabsf(hOut[i] - hOutD[i]));
        printf("qsa_attn_pf DirectStaged (%s): max_diff=%.3e %s\n", is_i8 ? "INT8" : "FP16", max_d, max_d == 0.f ? "PASS (bit-exact)" : "FAIL");
        if (max_d != 0.f) exit(1);

        if (is_i8) { HC(hipFree(C.K8)); HC(hipFree(C.V8)); HC(hipFree(C.Ks)); HC(hipFree(C.Vs)); }
        else { HC(hipFree(C.K)); HC(hipFree(C.V)); }
        HC(hipFree(dQ)); HC(hipFree(dGate)); HC(hipFree(dOut));
        HC(hipFree(dPos)); HC(hipFree(dNsel)); HC(hipFree(dSel));
    };

    run_case(false);
    run_case(true);
}

static void bench_qsa(bool is_i8) {
    using namespace qsa;
    constexpr int M = 1024, T = 8192;
    std::vector<int> hPos(M), hNsel(M, BUDGET_G), hSel((size_t)M * BUDGET_G);
    for (int m = 0; m < M; ++m) {
        hPos[m] = 4096 + m;
        int ng = (hPos[m] + 1) / GS;
        for (int g = 0; g < BUDGET_G; ++g) hSel[(size_t)m * BUDGET_G + g] = (g * 2) % ng;
    }
    float *dQ = dalloc<float>((size_t)M * NH * HD);
    float *dGate = dalloc<float>((size_t)M * NH * HD);
    float *dOut = dalloc<float>((size_t)M * NH * HD);
    HC(hipMemset(dQ, 0, (size_t)M * NH * HD * 4));
    HC(hipMemset(dGate, 0, (size_t)M * NH * HD * 4));
    int *dPos = dcopy(hPos), *dNsel = dcopy(hNsel), *dSel = dcopy(hSel);
    Cache C{};
    if (is_i8) {
        C.K8 = dalloc<int8_t>((size_t)T * NKV * HD); C.V8 = dalloc<int8_t>((size_t)T * NKV * HD);
        C.Ks = dalloc<__half>((size_t)T * NKV * KVNG); C.Vs = dalloc<__half>((size_t)T * NKV * KVNG);
        HC(hipMemset(C.K8, 1, (size_t)T * NKV * HD)); HC(hipMemset(C.V8, 1, (size_t)T * NKV * HD));
        HC(hipMemset(C.Ks, 0, (size_t)T * NKV * KVNG * 2)); HC(hipMemset(C.Vs, 0, (size_t)T * NKV * KVNG * 2));
    } else {
        C.K = dalloc<__half>((size_t)T * NKV * HD); C.V = dalloc<__half>((size_t)T * NKV * HD);
        HC(hipMemset(C.K, 0, (size_t)T * NKV * HD * 2)); HC(hipMemset(C.V, 0, (size_t)T * NKV * HD * 2));
    }

    auto launch = [&]() {
        if (is_i8) pf::qsa_attn_pf<true><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
        else       pf::qsa_attn_pf<false><<<dim3(NKV, M), 128>>>(dQ, C, dSel, dNsel, dPos, dGate, dOut, NH * HD);
    };
    for (int i = 0; i < 3; ++i) launch();
    HC(hipDeviceSynchronize());
    hipEvent_t t0, t1; HC(hipEventCreate(&t0)); HC(hipEventCreate(&t1));
    constexpr int ITERS = 20;
    HC(hipEventRecord(t0));
    for (int i = 0; i < ITERS; ++i) launch();
    HC(hipEventRecord(t1)); HC(hipEventSynchronize(t1));
    float ms = 0; HC(hipEventElapsedTime(&ms, t0, t1));
    double us = ms * 1000.0 / ITERS;
    printf("bench qsa_attn_pf (%s, M=%d, sel=2048): %.1f us/layer (10x = %.2f ms)\n",
           is_i8 ? "INT8" : "FP16", M, us, us * 10.0 / 1000.0);

    HC(hipEventDestroy(t0)); HC(hipEventDestroy(t1));
    if (is_i8) { HC(hipFree(C.K8)); HC(hipFree(C.V8)); HC(hipFree(C.Ks)); HC(hipFree(C.Vs)); }
    else { HC(hipFree(C.K)); HC(hipFree(C.V)); }
    HC(hipFree(dQ)); HC(hipFree(dGate)); HC(hipFree(dOut));
    HC(hipFree(dPos)); HC(hipFree(dNsel)); HC(hipFree(dSel));
}

static void test_index_scores_and_prep_kv() {
    using namespace qsa;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);

    // 1. Test index_scores_multiq<4> and index_scores_persist_m<1/4> bit-exact vs index_scores
    constexpr int MAX_NG = 4096, M = 10, SS = MAX_NG + 1;
    std::vector<float> hIq((size_t)M * IH * ID);
    std::vector<__half> hIk((size_t)MAX_NG * ID);
    std::vector<int> hPos(M);
    for (auto& x : hIq) x = uf(rng);
    for (auto& x : hIk) x = __float2half(uf(rng));
    for (int m = 0; m < M; ++m) hPos[m] = (3000 + m * 123) * GS + (m & 3);
    // keep within MAX_NG
    for (int m = 0; m < M; ++m) hPos[m] = std::min(hPos[m], MAX_NG * GS - 1);

    float *dIq = dcopy(hIq);
    __half *dIk = dcopy(hIk);
    int *dPos = dcopy(hPos);
    float *dRef = dalloc<float>((size_t)M * SS), *dMq = dalloc<float>((size_t)M * SS), *dPm = dalloc<float>((size_t)M * SS);
    HC(hipMemset(dRef, 0, (size_t)M * SS * 4));
    HC(hipMemset(dMq, 0, (size_t)M * SS * 4));
    HC(hipMemset(dPm, 0, (size_t)M * SS * 4));

    const int sblk = (MAX_NG + 7) / 8;
    index_scores<<<dim3(sblk, M), 256>>>(dIq, dIk, dPos, dRef, SS);
    index_scores_multiq<4><<<dim3(sblk, (M + 3) / 4), 256>>>(dIq, dIk, dPos, dMq, M, SS);
    index_scores_persist_m<4><<<std::min(sblk, 512), 256>>>(dIq, dIk, dPos, dPm, SS);
    index_scores_persist_m<1><<<std::min(sblk, 512), 256>>>(dIq + 4 * IH * ID, dIk, dPos + 4, dPm + 4 * SS, 0);
    HC(hipDeviceSynchronize());

    std::vector<float> ref((size_t)M * SS), mq((size_t)M * SS), pm((size_t)M * SS);
    HC(hipMemcpy(ref.data(), dRef, ref.size() * 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(mq.data(), dMq, mq.size() * 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(pm.data(), dPm, pm.size() * 4, hipMemcpyDeviceToHost));
    float max_mq = 0.f, max_p4 = 0.f, max_p1 = 0.f;
    for (int m = 0; m < M; ++m) {
        const int ng = (hPos[m] + 1) / GS;
        for (int g = 0; g < ng; ++g) {
            max_mq = std::max(max_mq, fabsf(ref[(size_t)m * SS + g] - mq[(size_t)m * SS + g]));
            if (m < 4) max_p4 = std::max(max_p4, fabsf(ref[(size_t)m * SS + g] - pm[(size_t)m * SS + g]));
            if (m == 4) max_p1 = std::max(max_p1, fabsf(ref[(size_t)m * SS + g] - pm[(size_t)m * SS + g]));
        }
    }
    printf("index_scores_multiq<4>:    max_diff=%.3e %s\n", max_mq, max_mq == 0.f ? "PASS (bit-exact)" : "FAIL");
    printf("index_scores_persist_m<4>: max_diff=%.3e %s\n", max_p4, max_p4 == 0.f ? "PASS (bit-exact)" : "FAIL");
    printf("index_scores_persist_m<1>: max_diff=%.3e %s\n", max_p1, max_p1 == 0.f ? "PASS (bit-exact)" : "FAIL");
    if (max_mq != 0.f || max_p4 != 0.f || max_p1 != 0.f) exit(1);
    HC(hipFree(dIq)); HC(hipFree(dIk)); HC(hipFree(dPos)); HC(hipFree(dRef)); HC(hipFree(dMq)); HC(hipFree(dPm));

    // 2. Test prep_kv_only (with compact spill) + prep_ik<0> + prep_ik_tail<0> bit-exact vs prep_all + prep_ik + prep_ik_tail
    constexpr int T = 64, P0 = 17, N = 35, TS = 9856, KVS = 1152;
    std::vector<float> h_kn(HD), h_qn(HD), h_iqn(ID), h_ikn(ID), h_inv(32);
    for (auto& x : h_kn) x = 1.f + 0.1f * uf(rng);
    for (auto& x : h_qn) x = 1.f + 0.1f * uf(rng);
    for (auto& x : h_iqn) x = 1.f + 0.1f * uf(rng);
    for (auto& x : h_ikn) x = 1.f + 0.1f * uf(rng);
    for (int i = 0; i < 32; ++i) h_inv[i] = powf(1e7f, -(float)(2 * i) / 64.f);
    Params P{dcopy(h_qn), dcopy(h_kn), dcopy(h_iqn), dcopy(h_ikn), dcopy(h_inv)};

    std::vector<float> h_in((size_t)N * TS), h_kv((size_t)N * KVS);
    for (auto& x : h_in) x = uf(rng);
    for (int m = 0; m < N; ++m) {
        std::copy(h_in.begin() + (size_t)m * TS + 8192, h_in.begin() + (size_t)m * TS + 8192 + 1024, h_kv.begin() + (size_t)m * KVS);
        std::copy(h_in.begin() + (size_t)m * TS + 9728, h_in.begin() + (size_t)m * TS + 9856, h_kv.begin() + (size_t)m * KVS + 1024);
    }
    std::vector<int> hp(N);
    for (int m = 0; m < N; ++m) hp[m] = P0 + m;
    float *d_in = dcopy(h_in), *d_kv = dcopy(h_kv);
    int *dp = dcopy(hp);
    float *d_qf = dalloc<float>((size_t)N * NH * HD), *d_gt = dalloc<float>((size_t)N * NH * HD), *d_iq2 = dalloc<float>((size_t)N * IH * ID);

    auto mk_c = [&](bool with_spill) {
        Cache c{};
        c.K8 = dalloc<int8_t>((size_t)T * NKV * HD); c.V8 = dalloc<int8_t>((size_t)T * NKV * HD);
        c.Ks = dalloc<__half>((size_t)T * NKV * KVNG); c.Vs = dalloc<__half>((size_t)T * NKV * KVNG);
        c.Ik = dalloc<__half>((size_t)(T / GS) * ID); c.tail = dalloc<float>(GS * ID);
        HC(hipMemset(c.K8, 0, (size_t)T * NKV * HD)); HC(hipMemset(c.V8, 0, (size_t)T * NKV * HD));
        HC(hipMemset(c.Ks, 0, (size_t)T * NKV * KVNG * 2)); HC(hipMemset(c.Vs, 0, (size_t)T * NKV * KVNG * 2));
        HC(hipMemset(c.Ik, 0, (size_t)(T / GS) * ID * 2)); HC(hipMemset(c.tail, 0, GS * ID * 4));
        if (with_spill) {
            c.H_K8 = dalloc<int8_t>((size_t)N * NKV * HD); c.H_V8 = dalloc<int8_t>((size_t)N * NKV * HD);
            c.H_Ks = dalloc<__half>((size_t)N * NKV * KVNG); c.H_Vs = dalloc<__half>((size_t)N * NKV * KVNG);
            c.tag = dalloc<int>(64); c.cache_mask = 63;
            HC(hipMemset(c.tag, -1, 64 * 4));
        }
        return c;
    };
    Cache c_ref = mk_c(false), c_new = mk_c(true);
    // seed identical initial tail for P0 = 17 (slot 0)
    std::vector<float> h_tail(GS * ID);
    for (auto& x : h_tail) x = uf(rng);
    HC(hipMemcpy(c_ref.tail, h_tail.data(), h_tail.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(c_new.tail, h_tail.data(), h_tail.size() * 4, hipMemcpyHostToDevice));

    prep_all<<<dim3(NH + 2 * NKV + IH, N), 256>>>(d_in, d_in + 8192, d_in + 8704, d_in + 9216, P, c_ref, dp, d_qf, d_gt, d_iq2, TS);
    prep_ik<<<((P0 + N - 1) >> 2) - (P0 >> 2) + 1, 256>>>(d_in + 9216, P, c_ref, dp, N, TS);
    prep_ik_tail<<<1, ID>>>(d_in + 9216, c_ref, dp, N, TS);

    prep_kv_only<<<dim3(2 * NKV, N), 256>>>(d_kv, d_kv + 512, P, c_new, dp, KVS, P0);
    prep_ik<0><<<((P0 + N - 1) >> 2) - (P0 >> 2) + 1, 256>>>(d_kv + 1024, P, c_new, dp, N, KVS);
    prep_ik_tail<0><<<1, ID>>>(d_kv + 1024, c_new, dp, N, KVS);
    HC(hipDeviceSynchronize());

    std::vector<int8_t> rk((size_t)N * NKV * HD), nk((size_t)N * NKV * HD), rv((size_t)N * NKV * HD), nv((size_t)N * NKV * HD);
    std::vector<__half> rik((size_t)(T / GS) * ID), nik((size_t)(T / GS) * ID);
    std::vector<float> rtl(GS * ID), ntl(GS * ID);
    HC(hipMemcpy(rk.data(), c_ref.K8 + (size_t)P0 * NKV * HD, rk.size(), hipMemcpyDeviceToHost));
    HC(hipMemcpy(nk.data(), c_new.H_K8, nk.size(), hipMemcpyDeviceToHost));
    HC(hipMemcpy(rv.data(), c_ref.V8 + (size_t)P0 * NKV * HD, rv.size(), hipMemcpyDeviceToHost));
    HC(hipMemcpy(nv.data(), c_new.H_V8, nv.size(), hipMemcpyDeviceToHost));
    HC(hipMemcpy(rik.data(), c_ref.Ik, rik.size() * 2, hipMemcpyDeviceToHost));
    HC(hipMemcpy(nik.data(), c_new.Ik, nik.size() * 2, hipMemcpyDeviceToHost));
    HC(hipMemcpy(rtl.data(), c_ref.tail, rtl.size() * 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(ntl.data(), c_new.tail, ntl.size() * 4, hipMemcpyDeviceToHost));
    bool ok = (rk == nk) && (rv == nv) && (rtl == ntl);
    for (size_t i = 0; i < rik.size(); ++i) if (__half2float(rik[i]) != __half2float(nik[i])) ok = false;
    printf("prep_kv_only(spill) + prep_ik<0>: %s\n", ok ? "PASS (bit-exact)" : "FAIL");
    if (!ok) exit(1);
}

int main() {
    test_correctness();
    test_index_scores_and_prep_kv();
    bench_qsa(false);
    bench_qsa(true);
    return 0;
}
