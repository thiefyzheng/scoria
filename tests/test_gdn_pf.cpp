// Unit test for chunked WY/UT GDN prefill vs per-token gdn::gdn_core + gdn_norm_gate over M=200 random tokens.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/gdn.h"
#include "kernels/gdn_pf.h"

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

template <class T> static T* dcopy(const std::vector<T>& v) {
    T* p; CK(hipMalloc(&p, v.size() * sizeof(T)));
    CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
template <class T> static T* dalloc(size_t n) {
    T* p; CK(hipMalloc(&p, n * sizeof(T))); CK(hipMemset(p, 0, n * sizeof(T))); return p;
}
static double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { double df = a[i] - b[i]; n += df * df; d += (double)b[i] * b[i]; }
    return std::sqrt(n / std::max(d, 1e-30));
}

int main() {
    using namespace scoria::gdn;
    using namespace scoria::pf;
    const int M = 200;  // non-multiple of 64 (4 chunks: 64, 64, 64, 8)
    const int n_chunks = (M + GDN_C - 1) / GDN_C;
    const int TS = CONV + VD;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> uf(-0.5f, 0.5f);
    std::uniform_real_distribution<float> ua(-3.f, 1.f);

    std::vector<float> qkvz((size_t)M * TS), ab((size_t)M * 2 * NV);
    std::vector<float> conv_w(CONV * 4), conv_init(CONV * 3), rec_init((size_t)NV * D * D);
    std::vector<float> A_log(NV), dt_bias(NV), nw(D);
    for (auto& x : qkvz) x = uf(rng);
    for (auto& x : ab) x = uf(rng);
    for (auto& x : conv_w) x = uf(rng);
    for (auto& x : conv_init) x = uf(rng);
    for (auto& x : rec_init) x = uf(rng) * 0.2f;
    for (auto& x : A_log) x = ua(rng);
    for (auto& x : dt_bias) x = uf(rng);
    for (auto& x : nw) x = 1.f + uf(rng);

    float *dqkvz = dcopy(qkvz), *dab = dcopy(ab), *dcw = dcopy(conv_w);
    float *dA = dcopy(A_log), *ddt = dcopy(dt_bias), *dnw = dcopy(nw);

    // Reference: per-token gdn_core + gdn_norm_gate
    float *rc0 = dcopy(conv_init), *rc1 = dalloc<float>(CONV * 3);
    float *rrec = dcopy(rec_init), *ro = dalloc<float>((size_t)M * VD), *ry = dalloc<float>((size_t)M * VD);
    for (int m = 0; m < M; ++m) {
        const int par = m & 1;
        gdn_core<<<NV * 4, 256>>>(dqkvz + (size_t)m * TS, dab + m * 2 * NV, dab + m * 2 * NV + NV,
                                  dcw, par ? rc1 : rc0, par ? rc0 : rc1, rrec, rrec, dA, ddt, ro + (size_t)m * VD);
        gdn_norm_gate<<<NV, 128>>>(ro + (size_t)m * VD, dqkvz + (size_t)m * TS + CONV, dnw, ry + (size_t)m * VD);
    }
    CK(hipDeviceSynchronize());
    std::vector<float> ref_y((size_t)M * VD), ref_rec((size_t)NV * D * D), ref_conv(CONV * 3);
    CK(hipMemcpy(ref_y.data(), ry, ref_y.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ref_rec.data(), rrec, ref_rec.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ref_conv.data(), (M & 1) ? rc1 : rc0, ref_conv.size() * 4, hipMemcpyDeviceToHost));

    // Chunked prefill GDN
    float *pc0 = dcopy(conv_init), *pc1 = dalloc<float>(CONV * 3);
    float *prec = dcopy(rec_init);
    float *pq = dalloc<float>((size_t)M * KD), *pk = dalloc<float>((size_t)M * KD), *pv = dalloc<float>((size_t)M * VD);
    float *pg = dalloc<float>((size_t)M * NV), *pb = dalloc<float>((size_t)M * NV);
    __half *pP = dalloc<__half>((size_t)n_chunks * NV * GDN_C * GDN_C);
    __half *pW = dalloc<__half>((size_t)n_chunks * NV * GDN_C * D);
    __half *pU = dalloc<__half>((size_t)n_chunks * NV * GDN_C * D);
    __half *pKsc = dalloc<__half>((size_t)n_chunks * NV * GDN_C * D);
    float *pG = dalloc<float>((size_t)n_chunks * NV * GDN_C);
    float *po = dalloc<float>((size_t)M * VD), *py = dalloc<float>((size_t)M * VD);

    gdn_conv_pf<<<dim3(CONV / 256, M), 256>>>(M, dqkvz, TS, dcw, pc0, pc1, pq, pk, pv);
    gdn_l2_gate_pf<<<dim3(2 * NK + 1, M), 128>>>(pq, pk, dab, 2 * NV, dA, ddt, pg, pb);
    gdn_chunk_prep_pf<<<dim3(NV, n_chunks), 128>>>(M, pq, pk, pv, pg, pb, pP, pW, pU, pKsc, pG);
    gdn_chunk_state_pf<<<dim3(NV, 2), 256>>>(M, n_chunks, pq, pP, pW, pU, pKsc, pG, prec, po);
    gdn_norm_gate_pf<<<dim3(NV, M), 128>>>(po, dqkvz + CONV, TS, dnw, py, VD);
    CK(hipDeviceSynchronize());

    std::vector<float> pf_y((size_t)M * VD), pf_rec((size_t)NV * D * D), pf_conv(CONV * 3);
    CK(hipMemcpy(pf_y.data(), py, pf_y.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(pf_rec.data(), prec, pf_rec.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(pf_conv.data(), pc1, pf_conv.size() * 4, hipMemcpyDeviceToHost));

    double ey = rel_err(pf_y, ref_y), er = rel_err(pf_rec, ref_rec), ec = rel_err(pf_conv, ref_conv);
    printf("GDN chunked prefill (M=%d): y_rel=%.2e  rec_rel=%.2e  conv_rel=%.2e\n", M, ey, er, ec);

    // Timing for M=256
    hipEvent_t t0, t1; CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1));
    CK(hipEventRecord(t0));
    for (int it = 0; it < 50; ++it) {
        gdn_conv_pf<<<dim3(CONV / 256, M), 256>>>(M, dqkvz, TS, dcw, pc0, pc1, pq, pk, pv);
        gdn_l2_gate_pf<<<dim3(2 * NK + 1, M), 128>>>(pq, pk, dab, 2 * NV, dA, ddt, pg, pb);
        gdn_chunk_prep_pf<<<dim3(NV, n_chunks), 128>>>(M, pq, pk, pv, pg, pb, pP, pW, pU, pKsc, pG);
        gdn_chunk_state_pf<<<dim3(NV, 2), 256>>>(M, n_chunks, pq, pP, pW, pU, pKsc, pG, prec, po);
        gdn_norm_gate_pf<<<dim3(NV, M), 128>>>(po, dqkvz + CONV, TS, dnw, py, VD);
    }
    CK(hipEventRecord(t1)); CK(hipEventSynchronize(t1));
    float ms; CK(hipEventElapsedTime(&ms, t0, t1));
    printf("GDN chunked prefill timing (M=%d): %.1f us/layer (%.1f us/tok)\n", M, ms * 1000.0 / 50.0, ms * 1000.0 / 50.0 / M);

    // Timing for M=1024 (C=1024 chunk size, 16 chunks)
    {
        const int M2 = 1024, nc2 = M2 / GDN_C;
        float *qkvz2 = dalloc<float>((size_t)M2 * TS), *ab2 = dalloc<float>((size_t)M2 * 2 * NV);
        float *pq2 = dalloc<float>((size_t)M2 * KD), *pk2 = dalloc<float>((size_t)M2 * KD), *pv2 = dalloc<float>((size_t)M2 * VD);
        float *pg2 = dalloc<float>((size_t)M2 * NV), *pb2 = dalloc<float>((size_t)M2 * NV);
        __half *pP2 = dalloc<__half>((size_t)nc2 * NV * GDN_C * GDN_C);
        __half *pW2 = dalloc<__half>((size_t)nc2 * NV * GDN_C * D);
        __half *pU2 = dalloc<__half>((size_t)nc2 * NV * GDN_C * D);
        __half *pKsc2 = dalloc<__half>((size_t)nc2 * NV * GDN_C * D);
        float *pG2 = dalloc<float>((size_t)nc2 * NV * GDN_C);
        float *po2 = dalloc<float>((size_t)M2 * VD), *py2 = dalloc<float>((size_t)M2 * VD);
        for (int it = 0; it < 3; ++it) {
            gdn_conv_pf<<<dim3(CONV / 256, M2), 256>>>(M2, qkvz2, TS, dcw, pc0, pc1, pq2, pk2, pv2);
            gdn_l2_gate_pf<<<dim3(2 * NK + 1, M2), 128>>>(pq2, pk2, ab2, 2 * NV, dA, ddt, pg2, pb2);
            gdn_chunk_prep_pf<<<dim3(NV, nc2), 128>>>(M2, pq2, pk2, pv2, pg2, pb2, pP2, pW2, pU2, pKsc2, pG2);
            gdn_chunk_state_pf<<<dim3(NV, 2), 256>>>(M2, nc2, pq2, pP2, pW2, pU2, pKsc2, pG2, prec, po2);
            gdn_norm_gate_pf<<<dim3(NV, M2), 128>>>(po2, qkvz2 + CONV, TS, dnw, py2, VD);
        }
        CK(hipDeviceSynchronize());
        CK(hipEventRecord(t0));
        for (int it = 0; it < 30; ++it) {
            gdn_conv_pf<<<dim3(CONV / 256, M2), 256>>>(M2, qkvz2, TS, dcw, pc0, pc1, pq2, pk2, pv2);
            gdn_l2_gate_pf<<<dim3(2 * NK + 1, M2), 128>>>(pq2, pk2, ab2, 2 * NV, dA, ddt, pg2, pb2);
            gdn_chunk_prep_pf<<<dim3(NV, nc2), 128>>>(M2, pq2, pk2, pv2, pg2, pb2, pP2, pW2, pU2, pKsc2, pG2);
            gdn_chunk_state_pf<<<dim3(NV, 2), 256>>>(M2, nc2, pq2, pP2, pW2, pU2, pKsc2, pG2, prec, po2);
            gdn_norm_gate_pf<<<dim3(NV, M2), 128>>>(po2, qkvz2 + CONV, TS, dnw, py2, VD);
        }
        CK(hipEventRecord(t1)); CK(hipEventSynchronize(t1));
        float ms2; CK(hipEventElapsedTime(&ms2, t0, t1));
        double us2 = ms2 * 1000.0 / 30.0;
        printf("GDN chunked prefill timing (M=%d): %.1f us/layer (30x = %.2f ms, %.2f us/tok)\n", M2, us2, us2 * 30.0 / 1000.0, us2 / M2);
    }

    bool ok = ey < 2e-3 && er < 2e-3 && ec < 1e-6;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
