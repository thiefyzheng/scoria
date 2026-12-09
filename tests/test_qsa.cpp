// QSA decode kernels vs the transformers attention module: replay a real T-token sequence one decode step at a
// time (fixture from ref/gen_fixture_qsa.py) and compare every step's output and, at sampled steps, the selection.
// usage: test_qsa PACK FIXTURE_DIR
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "kernels/qsa.h"
#include "nlohmann/json.hpp"
#include "pack.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

using namespace scoria;
using namespace scoria::qsa;

template <class T> static std::vector<T> load(const std::string& p, size_t n) {
    std::vector<T> v(n);
    std::ifstream f(p, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T))) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
    return v;
}
template <class T> static T* dev(const std::vector<T>& v) {
    T* d; CK(hipMalloc(&d, v.size() * sizeof(T)));
    CK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return d;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_qsa PACK FIXTURE_DIR\n"); return 2; }
    const std::string fx = argv[2];
    auto meta = nlohmann::json::parse(std::ifstream(fx + "/meta.json"));
    const int T = meta["tokens"], L = meta["layer"];
    Pack pk(argv[1]);
    const std::string pre = "layers." + std::to_string(L) + ".self_attn.";
    auto pf = [&](const std::string& n) {
        const Part& p = pk.t(pre + n).part("data");
        return std::vector<float>((const float*)p.host, (const float*)(p.host + p.bytes));
    };
    auto q = load<float>(fx + "/q.bin", (size_t)T * QPROJ), k = load<float>(fx + "/k.bin", (size_t)T * NKV * HD);
    auto v = load<float>(fx + "/v.bin", (size_t)T * NKV * HD), ix = load<float>(fx + "/idx.bin", (size_t)T * (IH + 1) * ID);
    auto ref = load<float>(fx + "/out.bin", (size_t)T * NH * HD);
    auto sel = load<int32_t>(fx + "/sel.bin", (size_t)T * MAXSEL);
    auto cosr = load<float>(fx + "/cos.bin", (size_t)T * ROT);

    std::vector<float> inv(32);
    for (int j = 0; j < 32; ++j) inv[j] = 1.0f / powf(1e7f, (float)(2 * j) / 64.0f);
    {   // rope table sanity vs the fixture (position T-1)
        double e = 0;
        for (int j = 0; j < ROT; ++j) e = std::max(e, (double)std::fabs(cosf((float)(T - 1) * inv[j & 31]) - cosr[(size_t)(T - 1) * ROT + j]));
        printf("rope cos max diff at pos %d: %.2e\n", T - 1, e);
    }
    Params P{dev(pf("q_norm.weight")), dev(pf("k_norm.weight")), dev(pf("indexer.q_layernorm.weight")),
             dev(pf("indexer.k_layernorm.weight")), dev(inv)};
    Cache C;
    const bool kv8 = getenv("QSA_KV8") && getenv("QSA_KV8")[0] == '1';
    if (kv8) {
        C.K = C.V = nullptr;
        CK(hipMalloc(&C.K8, (size_t)T * NKV * HD)); CK(hipMalloc(&C.V8, (size_t)T * NKV * HD));
        CK(hipMalloc(&C.Ks, (size_t)T * NKV * KVNG * 2)); CK(hipMalloc(&C.Vs, (size_t)T * NKV * KVNG * 2));
        printf("int8 K/V cache\n");
    } else {
        CK(hipMalloc(&C.K, (size_t)T * NKV * HD * 2)); CK(hipMalloc(&C.V, (size_t)T * NKV * HD * 2));
    }
    CK(hipMalloc(&C.Ik, (size_t)(T / GS + 1) * ID * 2)); CK(hipMalloc(&C.tail, GS * ID * 4));
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dix = dev(ix);
    float *qf, *gate, *iq, *score, *pm, *pl, *pacc, *out;
    int *selg, *nsel, *dpos;
    CK(hipMalloc(&dpos, 4));
    constexpr int S = 16;
    CK(hipMalloc(&qf, NH * HD * 4)); CK(hipMalloc(&gate, NH * HD * 4)); CK(hipMalloc(&iq, IH * ID * 4));
    CK(hipMalloc(&score, (T / GS + 1) * 4)); CK(hipMalloc(&selg, BUDGET_G * 4)); CK(hipMalloc(&nsel, 4));
    CK(hipMalloc(&pm, S * NH * 4)); CK(hipMalloc(&pl, S * NH * 4)); CK(hipMalloc(&pacc, (size_t)S * NH * HD * 4));
    CK(hipMalloc(&out, (size_t)T * NH * HD * 4));

    int sel_checked = 0;
    double sel_overlap = 0;
    for (int p = 0; p < T; ++p) {
        const int ng = (p + 1) / GS;
        CK(hipMemcpy(dpos, &p, 4, hipMemcpyHostToDevice));
        prep<<<NH + 2 * NKV, 256>>>(dq + (size_t)p * QPROJ, dk + (size_t)p * NKV * HD, dv + (size_t)p * NKV * HD, P, C, dpos,
                                    qf, gate);
        prep_index<<<IH + 1, ID>>>(dix + (size_t)p * (IH + 1) * ID, P, C, dpos, iq);
        if (ng > 0) index_scores<<<(ng + 7) / 8, 256>>>(iq, C.Ik, dpos, score);
        select_topk2<<<1, 1024>>>(score, dpos, selg, nsel);
        if (kv8) attn_partial<true><<<dim3(NKV, S), 256>>>(qf, C, selg, nsel, dpos, pm, pl, pacc);
        else attn_partial<<<dim3(NKV, S), 256>>>(qf, C, selg, nsel, dpos, pm, pl, pacc);
        attn_combine<<<NH, 256>>>(pm, pl, pacc, S, gate, out + (size_t)p * NH * HD);
        if (ng > BUDGET_G && p % 25 == 0) {
            std::vector<int> g(BUDGET_G);
            CK(hipMemcpy(g.data(), selg, BUDGET_G * 4, hipMemcpyDeviceToHost));
            std::set<int> mine(g.begin(), g.end()), theirs;
            for (int j = 0; j < BUDGET_G * GS; ++j) {
                int t = sel[(size_t)p * MAXSEL + j];
                if (t >= 0) theirs.insert(t / GS);
            }
            int common = 0;
            for (int x : mine) common += theirs.count(x);
            sel_overlap += (double)common / theirs.size();
            ++sel_checked;
        }
    }
    CK(hipDeviceSynchronize());
    std::vector<float> o((size_t)T * NH * HD);
    CK(hipMemcpy(o.data(), out, o.size() * 4, hipMemcpyDeviceToHost));
    double worst_lo = 0, worst_hi = 0, sum_lo = 0, sum_hi = 0;
    int n_lo = 0, n_hi = 0, worst_p = -1;
    for (int p = 0; p < T; ++p) {
        double n = 0, d = 0;
        for (int i = 0; i < NH * HD; ++i) {
            double a = o[(size_t)p * NH * HD + i], b = ref[(size_t)p * NH * HD + i];
            n += (a - b) * (a - b); d += b * b;
        }
        double r = std::sqrt(n / std::max(d, 1e-30));
        bool hi = (p + 1) / GS > BUDGET_G;
        if (hi) { sum_hi += r; ++n_hi; if (r > worst_hi) { worst_hi = r; worst_p = p; } }
        else { sum_lo += r; ++n_lo; worst_lo = std::max(worst_lo, r); }
    }
    printf("dense-selection steps (<=512 groups): %d, mean rel %.2e, worst %.2e\n", n_lo, sum_lo / n_lo, worst_lo);
    if (n_hi)
        printf("top-k steps (>512 groups):           %d, mean rel %.2e, worst %.2e (pos %d)\n", n_hi, sum_hi / n_hi,
               worst_hi, worst_p);
    if (sel_checked) printf("selection overlap with reference: %.4f (over %d sampled steps)\n", sel_overlap / sel_checked, sel_checked);

    // timing of one step at the last position
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    const int p = T - 1, ng = (p + 1) / GS;
    CK(hipEventRecord(a));
    for (int it = 0; it < 100; ++it) {
        if (ng > 0) index_scores<<<(ng + 7) / 8, 256>>>(iq, C.Ik, dpos, score);
        select_topk2<<<1, 1024>>>(score, dpos, selg, nsel);
        if (kv8) attn_partial<true><<<dim3(NKV, S), 256>>>(qf, C, selg, nsel, dpos, pm, pl, pacc);
        else attn_partial<<<dim3(NKV, S), 256>>>(qf, C, selg, nsel, dpos, pm, pl, pacc);
        attn_combine<<<NH, 256>>>(pm, pl, pacc, S, gate, out);
    }
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms; CK(hipEventElapsedTime(&ms, a, b));
    printf("scores+select+attn+combine at %d tokens: %.1f us/step (4 launches)\n", T, ms * 10);
    const double tol = kv8 ? 2e-2 : 5e-3;   // int8 K/V: ~4e-3 mean relative error is expected
    bool ok = worst_lo < tol && (n_hi == 0 || sum_hi / n_hi < tol) && (sel_checked == 0 || sel_overlap / sel_checked > 0.99);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
