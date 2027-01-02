// Unit test + gfx1100 microbenchmark for experimental KVBits cross-layer INT4 KV codec (kvbits.h).
// 1. Verifies kvbits_encode_proj + kvbits_quant_pack against exact f64 CPU reference.
// 2. Verifies end-to-end code-space QSA sparse attention across all NL=10 layers (exercising
//    cyclic sector wrap-around, exact sink tokens, compressed INT4 tokens, and exact recent window)
//    against exact f64 CPU reference materializing K/V from codes.
// 3. Benchmarks real 256K-token (512 MiB) and 512K-token (1.00 GiB) VRAM CodeCaches on gfx1100.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/kvbits.h"

using namespace scoria::kvbits;

#define HC(x) do { hipError_t e = (x); if (e) { fprintf(stderr, "HIP %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

template <class T> static T* dalloc(size_t n) {
    T* p = nullptr;
    HC(hipMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T> static T* dcopy(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    HC(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

static inline float unpack_i4(uint32_t w, int i) {
    return (float)((int)((w >> (4 * i)) & 0xFu) - 8);
}

struct ErrorStats {
    double sq = 0.0, ref = 0.0, max_abs = 0.0;
    void add(double got, double expected, const char* where = "", int a = -1, int b = -1) {
        if (!std::isfinite(got) || !std::isfinite(expected)) {
            fprintf(stderr, "non-finite result at %s (%d,%d): got=%g expected=%g\n", where, a, b, got, expected);
            std::exit(1);
        }
        const double e = got - expected;
        sq += e * e;
        ref += expected * expected;
        max_abs = std::max(max_abs, std::abs(e));
    }
    double rel() const { return std::sqrt(sq / std::max(ref, 1e-30)); }
};

static void test_encode_pack() {
    constexpr int M = 8;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uf(-0.25f, 0.25f);
    std::uniform_real_distribution<float> uw(-0.04f, 0.04f);

    std::vector<__half> h_kv((size_t)M * NL * KV_DIM_LAYER);
    std::vector<__half> h_Wenc((size_t)NL * R_LAYER * KV_DIM_LAYER);
    std::vector<float>  h_muK((size_t)NL * NKV * HD), h_muV((size_t)NL * NKV * HD);

    for (auto& x : h_kv)   x = __float2half(uf(rng));
    for (auto& x : h_Wenc) x = __float2half(uw(rng));
    for (auto& x : h_muK)  x = uf(rng) * 0.2f;
    for (auto& x : h_muV)  x = uf(rng) * 0.2f;

    // CPU f64 reference
    std::vector<double> ref_z((size_t)M * C, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int l = 0; l < NL; ++l) {
            const __half* kl = h_kv.data() + ((size_t)m * NL + l) * KV_DIM_LAYER;
            const float* mk = h_muK.data() + (size_t)l * NKV * HD;
            const float* mv = h_muV.data() + (size_t)l * NKV * HD;
            for (int lr = 0; lr < R_LAYER; ++lr) {
                int c = (lr < G_SHARED) ? lr : (G_SHARED + ((l * SECTOR_STRIDE + (lr - G_SHARED)) % C_RING));
                const __half* wl = h_Wenc.data() + ((size_t)l * R_LAYER + lr) * KV_DIM_LAYER;
                double s = 0.0;
                for (int d = 0; d < KV_DIM_LAYER; ++d) {
                    double mu = (d < NKV * HD) ? mk[d] : mv[d - NKV * HD];
                    s += ((double)__half2float(kl[d]) - mu) * (double)__half2float(wl[d]);
                }
                ref_z[(size_t)m * C + c] += s;
            }
        }
    }

    __half* d_kv   = dcopy(h_kv);
    __half* d_Wenc = dcopy(h_Wenc);
    float*  d_muK  = dcopy(h_muK);
    float*  d_muV  = dcopy(h_muV);
    float*  d_zraw = dalloc<float>((size_t)M * C);
    uint32_t* d_codes = dalloc<uint32_t>((size_t)M * CW);
    __half*   d_alpha = dalloc<__half>(M);

    kvbits_encode_proj<<<dim3(C / 8, M), 256>>>(d_kv, d_Wenc, d_muK, d_muV, d_zraw);
    kvbits_quant_pack<<<M, 256>>>(d_zraw, d_codes, d_alpha, 0);
    HC(hipDeviceSynchronize());

    std::vector<float> h_zraw((size_t)M * C);
    std::vector<uint32_t> h_codes((size_t)M * CW);
    std::vector<__half> h_alpha(M);
    HC(hipMemcpy(h_zraw.data(), d_zraw, h_zraw.size() * sizeof(float), hipMemcpyDeviceToHost));
    HC(hipMemcpy(h_codes.data(), d_codes, h_codes.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HC(hipMemcpy(h_alpha.data(), d_alpha, h_alpha.size() * sizeof(__half), hipMemcpyDeviceToHost));

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < h_zraw.size(); ++i) {
        double df = (double)h_zraw[i] - ref_z[i];
        num += df * df;
        den += ref_z[i] * ref_z[i];
    }
    double z_rel = std::sqrt(num / std::max(den, 1e-30));

    int exact = 0, total = M * C, max_diff = 0;
    double rnum = 0.0, rden = 0.0;
    for (int m = 0; m < M; ++m) {
        double amax = 0.0;
        for (int c = 0; c < C; ++c) amax = std::max(amax, std::fabs(ref_z[(size_t)m * C + c]));
        __half ref_ah = __float2half(amax > 0.0 ? (float)(amax / 7.0) : 1.0f);
        double al = __half2float(ref_ah);
        double gpu_al = __half2float(h_alpha[m]);
        double al_err = std::fabs(gpu_al - al) / std::max(al, 1e-12);
        if (al_err > 1e-3) {
            fprintf(stderr, "alpha mismatch token %d: gpu=%.6g ref=%.6g\n", m, gpu_al, al);
            exit(1);
        }
        for (int c = 0; c < C; ++c) {
            int rq = (int)std::llrint(ref_z[(size_t)m * C + c] / al);
            rq = std::max(-7, std::min(7, rq));
            uint32_t w = h_codes[(size_t)m * CW + (c >> 3)];
            int gq = (int)((w >> (4 * (c & 7))) & 0xFu) - 8;
            int df = std::abs(gq - rq);
            if (df == 0) ++exact;
            if (df > max_diff) max_diff = df;
            double gv = gq * gpu_al;
            double rv = rq * al;
            rnum += (gv - rv) * (gv - rv);
            rden += rv * rv;
        }
    }
    double rec_rel = std::sqrt(rnum / std::max(rden, 1e-30));
    double match_pct = 100.0 * exact / total;
    printf("kvbits encode+pack (M=%d, C=%d): z_rel=%.2e nibble_exact=%.3f%% max_abs_diff=%d rec_rel=%.2e %s\n",
           M, C, z_rel, match_pct, max_diff, rec_rel,
           (z_rel < 1e-4 && max_diff <= 1 && match_pct >= 99.9 && rec_rel < 1e-3) ? "PASS" : "FAIL");
    if (!(z_rel < 1e-4 && max_diff <= 1 && match_pct >= 99.9 && rec_rel < 1e-3)) exit(1);

    HC(hipFree(d_kv)); HC(hipFree(d_Wenc)); HC(hipFree(d_muK)); HC(hipFree(d_muV));
    HC(hipFree(d_zraw)); HC(hipFree(d_codes)); HC(hipFree(d_alpha));
}

static void test_encode_layer_accum_and_batched_chunk() {
    constexpr int M = 4;
    constexpr int CHUNK_POS0 = 3980;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> uf(-0.3f, 0.3f);
    std::uniform_real_distribution<float> uw(-0.03f, 0.03f);
    std::uniform_int_distribution<int> ui4(-7, 7);

    // 1. Test kvbits_encode_layer_accum + kvbits_quant_pack_pos == kvbits_encode_proj + kvbits_quant_pack
    std::vector<__half> h_kv((size_t)M * NL * KV_DIM_LAYER);
    std::vector<__half> h_Wenc((size_t)NL * R_LAYER * KV_DIM_LAYER);
    std::vector<float>  h_muK((size_t)NL * NKV * HD), h_muV((size_t)NL * NKV * HD);
    for (auto& x : h_kv)   x = __float2half(uf(rng));
    for (auto& x : h_Wenc) x = __float2half(uw(rng));
    for (auto& x : h_muK)  x = uf(rng) * 0.2f;
    for (auto& x : h_muV)  x = uf(rng) * 0.2f;

    std::vector<int> h_pos(M);
    for (int m = 0; m < M; ++m) h_pos[m] = CHUNK_POS0 + m;

    // Split h_kv into per-layer chunk_K/V arrays and run layer-incremental accum
    __half* d_Wenc = dcopy(h_Wenc);
    float*  d_muK  = dcopy(h_muK);
    float*  d_muV  = dcopy(h_muV);
    __half* d_kv   = dcopy(h_kv);
    int*    d_pos  = dcopy(h_pos);
    float*  d_zref = dalloc<float>((size_t)M * C);
    float*  d_zacc = dalloc<float>((size_t)M * C);
    uint32_t* d_c0 = dalloc<uint32_t>((size_t)(CHUNK_POS0 + M) * CW);
    uint32_t* d_c1 = dalloc<uint32_t>((size_t)(CHUNK_POS0 + M) * CW);
    __half*   d_a0 = dalloc<__half>(CHUNK_POS0 + M);
    __half*   d_a1 = dalloc<__half>(CHUNK_POS0 + M);
    HC(hipMemset(d_zacc, 0, (size_t)M * C * sizeof(float)));

    kvbits_encode_proj<<<dim3(C / 8, M), 256>>>(d_kv, d_Wenc, d_muK, d_muV, d_zref);
    kvbits_quant_pack<<<M, 256>>>(d_zref, d_c0, d_a0, CHUNK_POS0);

    std::vector<__half> h_ck((size_t)M * NKV * HD), h_cv((size_t)M * NKV * HD);
    __half* d_ck = dalloc<__half>((size_t)M * NKV * HD);
    __half* d_cv = dalloc<__half>((size_t)M * NKV * HD);
    CodeCache CC_tmp{d_c1, d_a1, nullptr, nullptr};
    for (int l = 0; l < NL; ++l) {
        for (int m = 0; m < M; ++m) {
            const __half* src = h_kv.data() + ((size_t)m * NL + l) * KV_DIM_LAYER;
            std::copy(src, src + NKV * HD, h_ck.data() + (size_t)m * NKV * HD);
            std::copy(src + NKV * HD, src + KV_DIM_LAYER, h_cv.data() + (size_t)m * NKV * HD);
        }
        HC(hipMemcpy(d_ck, h_ck.data(), h_ck.size() * sizeof(__half), hipMemcpyHostToDevice));
        HC(hipMemcpy(d_cv, h_cv.data(), h_cv.size() * sizeof(__half), hipMemcpyHostToDevice));
        kvbits_encode_layer_accum<<<dim3(R_LAYER / 8, M), 256>>>(
            CC_tmp, l,
            d_Wenc + (size_t)l * R_LAYER * KV_DIM_LAYER,
            d_muK + (size_t)l * NKV * HD,
            d_muV + (size_t)l * NKV * HD,
            d_pos, d_zacc, 0, d_ck, d_cv, CHUNK_POS0);
    }
    kvbits_quant_pack_pos<<<M, 256>>>(d_zacc, d_c1, d_a1, d_pos);
    HC(hipDeviceSynchronize());

    std::vector<float> z0((size_t)M * C), z1((size_t)M * C);
    HC(hipMemcpy(z0.data(), d_zref, z0.size() * 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(z1.data(), d_zacc, z1.size() * 4, hipMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < z0.size(); ++i) {
        double df = (double)z0[i] - z1[i];
        num += df * df; den += (double)z0[i] * z0[i];
    }
    double rel = std::sqrt(num / std::max(den, 1e-30));
    std::vector<uint32_t> c0((size_t)M * CW), c1((size_t)M * CW);
    HC(hipMemcpy(c0.data(), d_c0 + (size_t)CHUNK_POS0 * CW, c0.size() * 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(c1.data(), d_c1 + (size_t)CHUNK_POS0 * CW, c1.size() * 4, hipMemcpyDeviceToHost));
    int diff_w = 0;
    for (size_t i = 0; i < c0.size(); ++i) if (c0[i] != c1[i]) ++diff_w;
    printf("kvbits_encode_layer_accum + quant_pack_pos (M=%d): z_rel=%.2e word_diffs=%d %s\n",
           M, rel, diff_w, (rel < 1e-5 && diff_w == 0) ? "PASS" : "FAIL");
    if (!(rel < 1e-5 && diff_w == 0)) exit(1);

    HC(hipFree(d_Wenc)); HC(hipFree(d_muK)); HC(hipFree(d_muV)); HC(hipFree(d_kv));
    HC(hipFree(d_pos)); HC(hipFree(d_zref)); HC(hipFree(d_zacc));
    HC(hipFree(d_c0)); HC(hipFree(d_c1)); HC(hipFree(d_a0)); HC(hipFree(d_a1));
    HC(hipFree(d_ck)); HC(hipFree(d_cv));

    // 2. Test batched M=4 attention with chunk_K/V exact branch + non-default output stride
    constexpr int T = 4096, S = 4, NSEL = 16, OS = NH * HD + 256;
    constexpr int LAYER = 8; // cyclic wrap-around
    std::vector<uint32_t> h_codes((size_t)T * CW);
    std::vector<__half> h_alpha(T);
    for (int tok = 0; tok < T; ++tok) {
        h_alpha[tok] = __float2half(0.05f + 0.1f * std::fabs(uf(rng)));
        for (int w = 0; w < CW; ++w) {
            uint32_t p = 0u;
            for (int i = 0; i < 8; ++i) p |= (uint32_t)(ui4(rng) + 8) << (4 * i);
            h_codes[(size_t)tok * CW + w] = p;
        }
    }
    std::vector<__half> h_exK((size_t)NL * EXACT_CAP * NKV * HD), h_exV((size_t)NL * EXACT_CAP * NKV * HD);
    for (auto& x : h_exK) x = __float2half(uf(rng));
    for (auto& x : h_exV) x = __float2half(uf(rng));
    std::vector<__half> h_chK((size_t)M * NKV * HD), h_chV((size_t)M * NKV * HD);
    for (auto& x : h_chK) x = __float2half(uf(rng));
    for (auto& x : h_chV) x = __float2half(uf(rng));
    std::vector<__half> h_WdK((size_t)NKV * HD * R_LAYER), h_WdV((size_t)NKV * HD * R_LAYER);
    std::vector<float>  h_bmK((size_t)NKV * HD), h_bmV((size_t)NKV * HD);
    for (auto& x : h_WdK) x = __float2half(uw(rng));
    for (auto& x : h_WdV) x = __float2half(uw(rng));
    for (auto& x : h_bmK) x = uf(rng) * 0.2f;
    for (auto& x : h_bmV) x = uf(rng) * 0.2f;

    std::vector<float> h_q((size_t)M * NH * HD), h_gate((size_t)M * NH * HD);
    for (auto& x : h_q) x = uf(rng);
    for (auto& x : h_gate) x = uf(rng);
    std::vector<int> h_nsel(M, NSEL), h_sel((size_t)M * BUDGET_G, 0);
    for (int m = 0; m < M; ++m) {
        h_sel[(size_t)m * BUDGET_G + 0] = 0; // sink
        h_sel[(size_t)m * BUDGET_G + 1] = 1; // compressed
        for (int g = 2; g < NSEL; ++g) h_sel[(size_t)m * BUDGET_G + g] = 10 + (g * 19 + m * 5) % 900;
    }

    uint32_t* dc = dcopy(h_codes); __half* da = dcopy(h_alpha);
    __half* dek = dcopy(h_exK); __half* dev = dcopy(h_exV);
    __half* dck = dcopy(h_chK); __half* dcv = dcopy(h_chV);
    __half* dwk = dcopy(h_WdK); __half* dwv = dcopy(h_WdV);
    float* dmk = dcopy(h_bmK); float* dmv = dcopy(h_bmV);
    float* dq = dcopy(h_q); float* dg = dcopy(h_gate);
    int* dp = dcopy(h_pos); int* dns = dcopy(h_nsel); int* ds = dcopy(h_sel);

    float* dqz = dalloc<float>((size_t)M * NH * R_LAYER);
    float* dqb = dalloc<float>((size_t)M * NH);
    float* dpm = dalloc<float>((size_t)M * S * NH);
    float* dplt = dalloc<float>((size_t)M * S * NH);
    float* dplc = dalloc<float>((size_t)M * S * NH);
    float* dpaz = dalloc<float>((size_t)M * S * NH * R_LAYER);
    float* dpav = dalloc<float>((size_t)M * S * NH * HD);
    float* dlt = dalloc<float>((size_t)M * NH);
    float* dlc = dalloc<float>((size_t)M * NH);
    float* daz = dalloc<float>((size_t)M * NH * R_LAYER);
    float* dav = dalloc<float>((size_t)M * NH * HD);
    float* dout = dalloc<float>((size_t)M * OS);
    HC(hipMemset(dout, 0, (size_t)M * OS * 4));

    CodecLayer L{dwk, dwv, dmk, dmv, LAYER};
    CodeCache CC{dc, da, dek, dev};
    kvbits_project_q<<<dim3(NH, R_LAYER / 256, M), 256>>>(dq, L, dqz, dqb);
    kvbits_qsa_attn_partial<<<dim3(NH / 4, S, M), 192>>>(
        dq, dqz, dqb, L, CC, ds, dns, dp, dpm, dplt, dplc, dpaz, dpav, dck, dcv, CHUNK_POS0);
    kvbits_combine_splits<<<dim3(NH, R_LAYER / 256, M), 256>>>(dpm, dplt, dplc, dpaz, dpav, S, dlt, dlc, daz, dav);
    kvbits_decode_v<<<dim3(NH, HD / 8, M), 256>>>(daz, dav, dlt, dlc, dg, L, dout, OS);
    HC(hipDeviceSynchronize());

    std::vector<float> hout((size_t)M * OS);
    HC(hipMemcpy(hout.data(), dout, hout.size() * 4, hipMemcpyDeviceToHost));

    double worst = 0.0;
    for (int m = 0; m < M; ++m) {
        int pos = h_pos[m], n_tok = pos + 1, ng = n_tok / GS;
        int n_sel_tok = NSEL * GS, n_tail = n_tok - ng * GS, tot = n_sel_tok + n_tail;
        int win_start = std::max(SINK, n_tok - WINDOW);
        std::vector<double> matK((size_t)tot * NKV * HD), matV((size_t)tot * NKV * HD), zl(R_LAYER);
        for (int j = 0; j < tot; ++j) {
            int tok = (j < n_sel_tok) ? (h_sel[(size_t)m * BUDGET_G + (j >> 2)] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok));
            bool uc = tok >= CHUNK_POS0;
            if (!uc && tok >= SINK && tok < win_start) {
                double al = __half2float(h_alpha[tok]);
                for (int lw = 0; lw < LW; ++lw) {
                    uint32_t w = h_codes[(size_t)tok * CW + sector_word_idx(LAYER, lw)];
                    for (int i = 0; i < 8; ++i) zl[lw * 8 + i] = al * (double)unpack_i4(w, i);
                }
                for (int kvh = 0; kvh < NKV; ++kvh) for (int d = 0; d < HD; ++d) {
                    const __half* wk = h_WdK.data() + ((size_t)kvh * HD + d) * R_LAYER;
                    const __half* wv = h_WdV.data() + ((size_t)kvh * HD + d) * R_LAYER;
                    double sk = h_bmK[(size_t)kvh * HD + d], sv = h_bmV[(size_t)kvh * HD + d];
                    for (int r = 0; r < R_LAYER; ++r) { sk += __half2float(wk[r]) * zl[r]; sv += __half2float(wv[r]) * zl[r]; }
                    matK[((size_t)j * NKV + kvh) * HD + d] = sk;
                    matV[((size_t)j * NKV + kvh) * HD + d] = sv;
                }
            } else {
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    const __half* sk = uc ? (h_chK.data() + ((size_t)(tok - CHUNK_POS0) * NKV + kvh) * HD)
                                          : (h_exK.data() + ((size_t)(LAYER * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD);
                    const __half* sv = uc ? (h_chV.data() + ((size_t)(tok - CHUNK_POS0) * NKV + kvh) * HD)
                                          : (h_exV.data() + ((size_t)(LAYER * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD);
                    for (int d = 0; d < HD; ++d) {
                        matK[((size_t)j * NKV + kvh) * HD + d] = __half2float(sk[d]);
                        matV[((size_t)j * NKV + kvh) * HD + d] = __half2float(sv[d]);
                    }
                }
            }
        }
        double n2 = 0.0, d2 = 0.0;
        for (int gh = 0; gh < NH; ++gh) {
            int kvh = gh / QH;
            std::vector<double> sc(tot); double mx = -1e300;
            for (int j = 0; j < tot; ++j) {
                double d = 0.0;
                for (int i = 0; i < HD; ++i) d += h_q[((size_t)m * NH + gh) * HD + i] * (1.0/16.0) * matK[((size_t)j * NKV + kvh) * HD + i];
                sc[j] = d; mx = std::max(mx, d);
            }
            double ls = 0.0; std::vector<double> ac(HD, 0.0);
            for (int j = 0; j < tot; ++j) { double p = std::exp(sc[j] - mx); ls += p; for (int i = 0; i < HD; ++i) ac[i] += p * matV[((size_t)j * NKV + kvh) * HD + i]; }
            for (int i = 0; i < HD; ++i) {
                double r = (ac[i] / ls) / (1.0 + std::exp(-h_gate[((size_t)m * NH + gh) * HD + i]));
                double df = hout[(size_t)m * OS + gh * HD + i] - r;
                n2 += df * df; d2 += r * r;
            }
        }
        worst = std::max(worst, std::sqrt(n2 / std::max(d2, 1e-30)));
    }
    printf("kvbits batched+chunk (M=%d, layer=%d, os=%d): worst_rel_err=%.2e %s\n",
           M, LAYER, OS, worst, worst < 1e-3 ? "PASS" : "FAIL");
    if (worst >= 1e-3) exit(1);

    HC(hipFree(dc)); HC(hipFree(da)); HC(hipFree(dek)); HC(hipFree(dev));
    HC(hipFree(dck)); HC(hipFree(dcv)); HC(hipFree(dwk)); HC(hipFree(dwv));
    HC(hipFree(dmk)); HC(hipFree(dmv)); HC(hipFree(dq)); HC(hipFree(dg));
    HC(hipFree(dp)); HC(hipFree(dns)); HC(hipFree(ds));
    HC(hipFree(dqz)); HC(hipFree(dqb)); HC(hipFree(dpm)); HC(hipFree(dplt)); HC(hipFree(dplc));
    HC(hipFree(dpaz)); HC(hipFree(dpav)); HC(hipFree(dlt)); HC(hipFree(dlc));
    HC(hipFree(daz)); HC(hipFree(dav)); HC(hipFree(dout));
}

static void test_attention_all_layers() {
    constexpr int T = 4096;
    constexpr int POS = 4093; // n_tok = 4094, ng = 1023, tail = 2, win_start = 3966
    constexpr int S = 8;
    constexpr int NSEL = 48;  // 192 sparse tokens + 2 tail = 194 tokens

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uf(-0.5f, 0.5f);
    std::uniform_real_distribution<float> uw(-0.03f, 0.03f);
    std::uniform_int_distribution<int> ui4(-7, 7);

    std::vector<uint32_t> h_codes((size_t)T * CW);
    std::vector<__half> h_alpha(T);
    for (int tok = 0; tok < T; ++tok) {
        h_alpha[tok] = __float2half(0.05f + 0.15f * std::fabs(uf(rng)));
        for (int w = 0; w < CW; ++w) {
            uint32_t packed = 0u;
            for (int i = 0; i < 8; ++i) packed |= (uint32_t)(ui4(rng) + 8) << (4 * i);
            h_codes[(size_t)tok * CW + w] = packed;
        }
    }
    std::vector<__half> h_exactK((size_t)NL * EXACT_CAP * NKV * HD);
    std::vector<__half> h_exactV((size_t)NL * EXACT_CAP * NKV * HD);
    for (auto& x : h_exactK) x = __float2half(uf(rng));
    for (auto& x : h_exactV) x = __float2half(uf(rng));

    // Selected groups explicitly include sink group 0, compressed middle groups, and recent window groups.
    std::vector<int> h_sel(BUDGET_G, 0);
    h_sel[0] = 0;    // tokens 0..3 (all exact sink)
    h_sel[1] = 1;    // tokens 4..7 (compressed)
    h_sel[2] = 991;  // tokens 3964..3967 (straddles compressed/window boundary at 3966!)
    h_sel[3] = 1020; // tokens 4080..4083 (all exact window)
    h_sel[4] = 1022; // tokens 4088..4091 (all exact window)
    for (int g = 5; g < NSEL; ++g) {
        h_sel[g] = 2 + (g * 23) % 980;
    }

    std::vector<float> h_q((size_t)NH * HD), h_gate((size_t)NH * HD);
    for (auto& x : h_q) x = uf(rng);
    for (auto& x : h_gate) x = uf(rng) * 2.f;

    uint32_t* d_codes = dcopy(h_codes);
    __half* d_alpha = dcopy(h_alpha);
    __half* d_exactK = dcopy(h_exactK);
    __half* d_exactV = dcopy(h_exactV);
    CodeCache CC{d_codes, d_alpha, d_exactK, d_exactV};

    float* d_q = dcopy(h_q);
    float* d_gate = dcopy(h_gate);
    int* d_sel = dcopy(h_sel);
    int h_nsel = NSEL, h_pos = POS;
    int* d_nsel = dalloc<int>(1);
    int* d_pos = dalloc<int>(1);
    HC(hipMemcpy(d_nsel, &h_nsel, sizeof(int), hipMemcpyHostToDevice));
    HC(hipMemcpy(d_pos, &h_pos, sizeof(int), hipMemcpyHostToDevice));

    float* d_qz      = dalloc<float>((size_t)NH * R_LAYER);
    float* d_qbias   = dalloc<float>(NH);
    float* d_pm      = dalloc<float>((size_t)S * NH);
    float* d_pltot   = dalloc<float>((size_t)S * NH);
    float* d_plcomp  = dalloc<float>((size_t)S * NH);
    float* d_paccz   = dalloc<float>((size_t)S * NH * R_LAYER);
    float* d_paccv   = dalloc<float>((size_t)S * NH * HD);
    float* d_ltot    = dalloc<float>(NH);
    float* d_lcomp   = dalloc<float>(NH);
    float* d_accz    = dalloc<float>((size_t)NH * R_LAYER);
    float* d_accv    = dalloc<float>((size_t)NH * HD);
    float* d_out     = dalloc<float>((size_t)NH * HD);

    __half* d_WdK = dalloc<__half>((size_t)NKV * HD * R_LAYER);
    __half* d_WdV = dalloc<__half>((size_t)NKV * HD * R_LAYER);
    float*  d_muK = dalloc<float>((size_t)NKV * HD);
    float*  d_muV = dalloc<float>((size_t)NKV * HD);

    double worst_rel = 0.0;
    const int n_tok = POS + 1, ng = n_tok / GS, n_sel_tok = NSEL * GS, n_tail = n_tok - ng * GS;
    const int total = n_sel_tok + n_tail;
    const int win_start = std::max(SINK, n_tok - WINDOW);

    std::vector<__half> h_WdK((size_t)NKV * HD * R_LAYER);
    std::vector<__half> h_WdV((size_t)NKV * HD * R_LAYER);
    std::vector<float>  h_muK((size_t)NKV * HD), h_muV((size_t)NKV * HD);
    std::vector<float>  h_out((size_t)NH * HD);

    for (int l = 0; l < NL; ++l) {
        for (auto& x : h_WdK) x = __float2half(uw(rng));
        for (auto& x : h_WdV) x = __float2half(uw(rng));
        for (auto& x : h_muK) x = uf(rng) * 0.3f;
        for (auto& x : h_muV) x = uf(rng) * 0.3f;

        HC(hipMemcpy(d_WdK, h_WdK.data(), h_WdK.size() * sizeof(__half), hipMemcpyHostToDevice));
        HC(hipMemcpy(d_WdV, h_WdV.data(), h_WdV.size() * sizeof(__half), hipMemcpyHostToDevice));
        HC(hipMemcpy(d_muK, h_muK.data(), h_muK.size() * sizeof(float), hipMemcpyHostToDevice));
        HC(hipMemcpy(d_muV, h_muV.data(), h_muV.size() * sizeof(float), hipMemcpyHostToDevice));

        CodecLayer L{d_WdK, d_WdV, d_muK, d_muV, l};
        kvbits_project_q<<<dim3(NH, R_LAYER / 256), 256>>>(d_q, L, d_qz, d_qbias);
        kvbits_qsa_attn_partial<<<dim3(NH / 4, S), 192>>>(
            d_q, d_qz, d_qbias, L, CC, d_sel, d_nsel, d_pos,
            d_pm, d_pltot, d_plcomp, d_paccz, d_paccv);
        kvbits_combine_splits<<<dim3(NH, R_LAYER / 256), 256>>>(
            d_pm, d_pltot, d_plcomp, d_paccz, d_paccv, S,
            d_ltot, d_lcomp, d_accz, d_accv);
        kvbits_decode_v<<<dim3(NH, HD / 8), 256>>>(
            d_accz, d_accv, d_ltot, d_lcomp, d_gate, L, d_out);
        HC(hipDeviceSynchronize());
        HC(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));

        // Exact CPU f64 reference explicitly materializing K,V = mu + W_dec @ z_l for compressed tokens
        std::vector<double> ref((size_t)NH * HD, 0.0);
        // Pre-materialize token K/V for the selected list
        std::vector<double> matK((size_t)total * NKV * HD), matV((size_t)total * NKV * HD);
        std::vector<double> zl(R_LAYER);
        for (int j = 0; j < total; ++j) {
            int tok = (j < n_sel_tok) ? (h_sel[j >> 2] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok));
            if (tok >= SINK && tok < win_start) {
                double al = __half2float(h_alpha[tok]);
                for (int lw = 0; lw < LW; ++lw) {
                    uint32_t w = h_codes[(size_t)tok * CW + sector_word_idx(l, lw)];
                    for (int i = 0; i < 8; ++i) zl[lw * 8 + i] = al * (double)unpack_i4(w, i);
                }
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    for (int d = 0; d < HD; ++d) {
                        const __half* wk = h_WdK.data() + ((size_t)kvh * HD + d) * R_LAYER;
                        const __half* wv = h_WdV.data() + ((size_t)kvh * HD + d) * R_LAYER;
                        double sk = h_muK[(size_t)kvh * HD + d];
                        double sv = h_muV[(size_t)kvh * HD + d];
                        for (int r = 0; r < R_LAYER; ++r) {
                            sk += (double)__half2float(wk[r]) * zl[r];
                            sv += (double)__half2float(wv[r]) * zl[r];
                        }
                        matK[((size_t)j * NKV + kvh) * HD + d] = sk;
                        matV[((size_t)j * NKV + kvh) * HD + d] = sv;
                    }
                }
            } else {
                int es = exact_slot(tok);
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    size_t eb = ((size_t)(l * EXACT_CAP + es) * NKV + kvh) * HD;
                    for (int d = 0; d < HD; ++d) {
                        matK[((size_t)j * NKV + kvh) * HD + d] = __half2float(h_exactK[eb + d]);
                        matV[((size_t)j * NKV + kvh) * HD + d] = __half2float(h_exactV[eb + d]);
                    }
                }
            }
        }

        constexpr double scale = 1.0 / 16.0;
        for (int gh = 0; gh < NH; ++gh) {
            int kvh = gh / QH;
            std::vector<double> scores(total);
            double mx = -1e300;
            for (int j = 0; j < total; ++j) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += (double)h_q[(size_t)gh * HD + d] * scale * matK[((size_t)j * NKV + kvh) * HD + d];
                }
                scores[j] = dot;
                if (dot > mx) mx = dot;
            }
            double lsum = 0.0;
            std::vector<double> acc(HD, 0.0);
            for (int j = 0; j < total; ++j) {
                double p = std::exp(scores[j] - mx);
                lsum += p;
                for (int d = 0; d < HD; ++d) acc[d] += p * matV[((size_t)j * NKV + kvh) * HD + d];
            }
            for (int d = 0; d < HD; ++d) {
                double g = h_gate[(size_t)gh * HD + d];
                ref[(size_t)gh * HD + d] = (acc[d] / lsum) / (1.0 + std::exp(-g));
            }
        }

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_out.size(); ++i) {
            double df = (double)h_out[i] - ref[i];
            num += df * df;
            den += ref[i] * ref[i];
        }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        worst_rel = std::max(worst_rel, rel);
        if (rel >= 1e-3) {
            fprintf(stderr, "kvbits attn layer %d FAIL: rel_err=%.3e\n", l, rel);
            exit(1);
        }
    }
    printf("kvbits_qsa_attn (all %d layers, T=%d, pos=%d, sink+comp+win): worst_rel_err=%.2e PASS\n",
           NL, T, POS, worst_rel);

    HC(hipFree(d_codes)); HC(hipFree(d_alpha)); HC(hipFree(d_exactK)); HC(hipFree(d_exactV));
    HC(hipFree(d_q)); HC(hipFree(d_gate)); HC(hipFree(d_sel)); HC(hipFree(d_nsel)); HC(hipFree(d_pos));
    HC(hipFree(d_qz)); HC(hipFree(d_qbias)); HC(hipFree(d_pm)); HC(hipFree(d_pltot)); HC(hipFree(d_plcomp));
    HC(hipFree(d_paccz)); HC(hipFree(d_paccv)); HC(hipFree(d_ltot)); HC(hipFree(d_lcomp));
    HC(hipFree(d_accz)); HC(hipFree(d_accv)); HC(hipFree(d_out));
    HC(hipFree(d_WdK)); HC(hipFree(d_WdV)); HC(hipFree(d_muK)); HC(hipFree(d_muV));
}

static void bench_ctx(int T, int S = 16, int iters = 200) {
    constexpr int NSEL = BUDGET_G; // 512 groups = 2048 sparse tokens
    const int pos = T - 2;         // includes tail=3

    std::mt19937 rng(99);
    std::uniform_int_distribution<int> ug(0, (pos + 1) / GS - 1);

    std::vector<int> h_sel(BUDGET_G);
    for (int i = 0; i < BUDGET_G; ++i) h_sel[i] = ug(rng);
    // Guarantee some sink & window hits
    h_sel[0] = 0;
    h_sel[1] = (pos + 1) / GS - 2;

    uint32_t* d_codes  = dalloc<uint32_t>((size_t)T * CW);
    __half*   d_alpha  = dalloc<__half>(T);
    __half*   d_exactK = dalloc<__half>((size_t)NL * EXACT_CAP * NKV * HD);
    __half*   d_exactV = dalloc<__half>((size_t)NL * EXACT_CAP * NKV * HD);
    HC(hipMemset(d_codes, 0x55, (size_t)T * CW * sizeof(uint32_t)));
    HC(hipMemset(d_alpha, 0x2c, (size_t)T * sizeof(__half)));
    HC(hipMemset(d_exactK, 0, (size_t)NL * EXACT_CAP * NKV * HD * sizeof(__half)));
    HC(hipMemset(d_exactV, 0, (size_t)NL * EXACT_CAP * NKV * HD * sizeof(__half)));
    CodeCache CC{d_codes, d_alpha, d_exactK, d_exactV};

    __half* d_WdK = dalloc<__half>((size_t)NKV * HD * R_LAYER);
    __half* d_WdV = dalloc<__half>((size_t)NKV * HD * R_LAYER);
    float*  d_muK = dalloc<float>((size_t)NKV * HD);
    float*  d_muV = dalloc<float>((size_t)NKV * HD);
    HC(hipMemset(d_WdK, 0, (size_t)NKV * HD * R_LAYER * sizeof(__half)));
    HC(hipMemset(d_WdV, 0, (size_t)NKV * HD * R_LAYER * sizeof(__half)));
    HC(hipMemset(d_muK, 0, (size_t)NKV * HD * sizeof(float)));
    HC(hipMemset(d_muV, 0, (size_t)NKV * HD * sizeof(float)));
    CodecLayer L{d_WdK, d_WdV, d_muK, d_muV, 3};

    float* d_q      = dalloc<float>((size_t)NH * HD);
    float* d_gate   = dalloc<float>((size_t)NH * HD);
    float* d_qz     = dalloc<float>((size_t)NH * R_LAYER);
    float* d_qbias  = dalloc<float>(NH);
    float* d_pm     = dalloc<float>((size_t)S * NH);
    float* d_pltot  = dalloc<float>((size_t)S * NH);
    float* d_plcomp = dalloc<float>((size_t)S * NH);
    float* d_paccz  = dalloc<float>((size_t)S * NH * R_LAYER);
    float* d_paccv  = dalloc<float>((size_t)S * NH * HD);
    float* d_ltot   = dalloc<float>(NH);
    float* d_lcomp  = dalloc<float>(NH);
    float* d_accz   = dalloc<float>((size_t)NH * R_LAYER);
    float* d_accv   = dalloc<float>((size_t)NH * HD);
    float* d_out    = dalloc<float>((size_t)NH * HD);
    HC(hipMemset(d_q, 0, (size_t)NH * HD * sizeof(float)));
    HC(hipMemset(d_gate, 0, (size_t)NH * HD * sizeof(float)));

    int* d_sel = dcopy(h_sel);
    int h_nsel = NSEL, h_pos = pos;
    int* d_nsel = dalloc<int>(1);
    int* d_pos = dalloc<int>(1);
    HC(hipMemcpy(d_nsel, &h_nsel, sizeof(int), hipMemcpyHostToDevice));
    HC(hipMemcpy(d_pos, &h_pos, sizeof(int), hipMemcpyHostToDevice));

    // Warmup
    for (int i = 0; i < 10; ++i) {
        kvbits_project_q<<<dim3(NH, R_LAYER / 256), 256>>>(d_q, L, d_qz, d_qbias);
        kvbits_qsa_attn_partial<<<dim3(NH / 4, S), 192>>>(
            d_q, d_qz, d_qbias, L, CC, d_sel, d_nsel, d_pos,
            d_pm, d_pltot, d_plcomp, d_paccz, d_paccv);
        kvbits_combine_splits<<<dim3(NH, R_LAYER / 256), 256>>>(
            d_pm, d_pltot, d_plcomp, d_paccz, d_paccv, S,
            d_ltot, d_lcomp, d_accz, d_accv);
        kvbits_decode_v<<<dim3(NH, HD / 8), 256>>>(
            d_accz, d_accv, d_ltot, d_lcomp, d_gate, L, d_out);
    }
    HC(hipDeviceSynchronize());

    hipEvent_t ev[5];
    for (int i = 0; i < 5; ++i) HC(hipEventCreate(&ev[i]));
    float t_pq = 0.f, t_at = 0.f, t_cb = 0.f, t_dv = 0.f;
    for (int i = 0; i < iters; ++i) {
        HC(hipEventRecord(ev[0]));
        kvbits_project_q<<<dim3(NH, R_LAYER / 256), 256>>>(d_q, L, d_qz, d_qbias);
        HC(hipEventRecord(ev[1]));
        kvbits_qsa_attn_partial<<<dim3(NH / 4, S), 192>>>(
            d_q, d_qz, d_qbias, L, CC, d_sel, d_nsel, d_pos,
            d_pm, d_pltot, d_plcomp, d_paccz, d_paccv);
        HC(hipEventRecord(ev[2]));
        kvbits_combine_splits<<<dim3(NH, R_LAYER / 256), 256>>>(
            d_pm, d_pltot, d_plcomp, d_paccz, d_paccv, S,
            d_ltot, d_lcomp, d_accz, d_accv);
        HC(hipEventRecord(ev[3]));
        kvbits_decode_v<<<dim3(NH, HD / 8), 256>>>(
            d_accz, d_accv, d_ltot, d_lcomp, d_gate, L, d_out);
        HC(hipEventRecord(ev[4]));
        HC(hipEventSynchronize(ev[4]));
        float dt;
        HC(hipEventElapsedTime(&dt, ev[0], ev[1])); t_pq += dt;
        HC(hipEventElapsedTime(&dt, ev[1], ev[2])); t_at += dt;
        HC(hipEventElapsedTime(&dt, ev[2], ev[3])); t_cb += dt;
        HC(hipEventElapsedTime(&dt, ev[3], ev[4])); t_dv += dt;
    }
    for (int i = 0; i < 5; ++i) HC(hipEventDestroy(ev[i]));

    float us_pq = 1000.f * t_pq / iters;
    float us_at = 1000.f * t_at / iters;
    float us_cb = 1000.f * t_cb / iters;
    float us_dv = 1000.f * t_dv / iters;
    float us_tot = us_pq + us_at + us_cb + us_dv;

    double bytes_codes  = (double)T * CW * sizeof(uint32_t);
    double bytes_alpha  = (double)T * sizeof(__half);
    double bytes_exact  = (double)NL * EXACT_CAP * NKV * HD * 2 * sizeof(__half);
    double bytes_codec  = (double)NL * (2.0 * NKV * HD * R_LAYER * sizeof(__half) + 2.0 * NKV * HD * sizeof(float));
    double bytes_kvbits = bytes_codes + bytes_alpha + bytes_exact + bytes_codec;
    double bytes_fp16   = (double)T * NL * NKV * 2 * HD * sizeof(__half);
    double bytes_int8   = (double)T * NL * NKV * 2 * (HD + HD / 32 * sizeof(__half));
    printf("BENCH T=%6d (S=%2d): project_q=%.1f us | attn=%.1f us | combine=%.1f us | decode_v=%.1f us | total=%.1f us/layer (%.2f ms/tok)\n",
           T, S, us_pq, us_at, us_cb, us_dv, us_tot, us_tot * NL / 1000.f);
    printf("  MEM T=%6d: FP16=%.2f GiB | INT8=%.2f GiB | KVBits=%.2f GiB (codes=%.0f MiB + alpha=%.1f MiB + exact=%.1f MiB + codec=%.1f MiB) [%.2fx vs FP16, %.2fx vs INT8]\n",
           T, bytes_fp16 / (1024.0*1024*1024), bytes_int8 / (1024.0*1024*1024),
           bytes_kvbits / (1024.0*1024*1024),
           bytes_codes / (1024.0*1024), bytes_alpha / (1024.0*1024),
           bytes_exact / (1024.0*1024), bytes_codec / (1024.0*1024),
           bytes_fp16 / bytes_kvbits, bytes_int8 / bytes_kvbits);

    HC(hipFree(d_codes)); HC(hipFree(d_alpha)); HC(hipFree(d_exactK)); HC(hipFree(d_exactV));
    HC(hipFree(d_WdK)); HC(hipFree(d_WdV)); HC(hipFree(d_muK)); HC(hipFree(d_muV));
    HC(hipFree(d_q)); HC(hipFree(d_gate)); HC(hipFree(d_qz)); HC(hipFree(d_qbias));
    HC(hipFree(d_pm)); HC(hipFree(d_pltot)); HC(hipFree(d_plcomp)); HC(hipFree(d_paccz)); HC(hipFree(d_paccv));
    HC(hipFree(d_ltot)); HC(hipFree(d_lcomp)); HC(hipFree(d_accz)); HC(hipFree(d_accv)); HC(hipFree(d_out));
    HC(hipFree(d_sel)); HC(hipFree(d_nsel)); HC(hipFree(d_pos));
}

static void test_wmma_encode_and_quant() {
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> uf(-0.3f, 0.3f);
    std::uniform_real_distribution<float> uw(-0.03f, 0.03f);

    std::vector<__half> h_Wenc((size_t)NL * R_LAYER * KV_DIM_LAYER);
    std::vector<float>  h_muK((size_t)NL * NKV * HD), h_muV((size_t)NL * NKV * HD);
    for (auto& x : h_Wenc) x = __float2half(uw(rng));
    for (auto& x : h_muK)  x = uf(rng) * 0.2f;
    for (auto& x : h_muV)  x = uf(rng) * 0.2f;

    __half* d_Wenc = dcopy(h_Wenc);
    float*  d_muK  = dcopy(h_muK);
    float*  d_muV  = dcopy(h_muV);

    constexpr int MAX_TOT = 2048 + 257;
    std::vector<__half> h_ck((size_t)MAX_TOT * NKV * HD), h_cv((size_t)MAX_TOT * NKV * HD);
    for (auto& x : h_ck) x = __float2half(uf(rng));
    for (auto& x : h_cv) x = __float2half(uf(rng));
    __half* d_ck = dcopy(h_ck);
    __half* d_cv = dcopy(h_cv);

    // Check scalar vs WMMA across tile boundaries and nonzero row0 + guard rows.
    const std::pair<int, int> cases[] = {
        {0, 1}, {0, 2}, {0, 7}, {0, 15}, {0, 16}, {0, 17},
        {0, 31}, {0, 32}, {0, 33}, {0, 63}, {0, 64}, {0, 65},
        {0, 127}, {0, 128}, {0, 129}, {0, 255}, {0, 256}, {0, 257},
        {7, 65}, {255, 17}, {256, 256}, {2048, 257}
    };
    double worst_rel = 0.0, worst_chg = 0.0;
    int worst_nd = 0;

    float* d_zref = dalloc<float>((size_t)MAX_TOT * C);
    float* d_zpf  = dalloc<float>((size_t)MAX_TOT * C);
    int*   d_pos  = dalloc<int>(MAX_TOT);
    uint32_t* d_c0 = dalloc<uint32_t>((size_t)MAX_TOT * CW);
    uint32_t* d_c1 = dalloc<uint32_t>((size_t)MAX_TOT * CW);
    __half*   d_a0 = dalloc<__half>(MAX_TOT);
    __half*   d_a1 = dalloc<__half>(MAX_TOT);
    std::vector<int> h_pos(MAX_TOT);
    for (int i = 0; i < MAX_TOT; ++i) h_pos[i] = i;
    HC(hipMemcpy(d_pos, h_pos.data(), MAX_TOT * sizeof(int), hipMemcpyHostToDevice));
    CodeCache CC_tmp{d_c0, d_a0, nullptr, nullptr};

    for (auto [row0, M] : cases) {
        constexpr float GUARD = 123.5f;
        std::vector<float> init_z((size_t)MAX_TOT * C, GUARD);
        HC(hipMemcpy(d_zref, init_z.data(), (size_t)MAX_TOT * C * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_zpf,  init_z.data(), (size_t)MAX_TOT * C * 4, hipMemcpyHostToDevice));
        HC(hipMemset(d_zref + (size_t)row0 * C, 0, (size_t)M * C * 4));
        HC(hipMemset(d_zpf  + (size_t)row0 * C, 0, (size_t)M * C * 4));

        for (int l = 0; l < NL; ++l) {
            kvbits_encode_layer_accum<<<dim3(R_LAYER / 8, M), 256>>>(
                CC_tmp, l,
                d_Wenc + (size_t)l * R_LAYER * KV_DIM_LAYER,
                d_muK + (size_t)l * NKV * HD,
                d_muV + (size_t)l * NKV * HD,
                d_pos + row0, d_zref, row0, d_ck, d_cv, 0);
            PFEncode ep{
                d_Wenc + (size_t)l * R_LAYER * KV_DIM_LAYER,
                d_muK + (size_t)l * NKV * HD,
                d_muV + (size_t)l * NKV * HD,
                d_ck, d_cv, d_zpf, l, row0, M
            };
            kvbits_encode_layer_accum_pf<<<dim3(R_LAYER / 64, (M + 63) / 64), 256>>>(ep);
        }
        kvbits_quant_pack_pos<<<M, 256>>>(d_zref + (size_t)row0 * C, d_c0, d_a0, d_pos + row0);
        kvbits_quant_pack_pos<<<M, 256>>>(d_zpf  + (size_t)row0 * C, d_c1, d_a1, d_pos + row0);
        HC(hipGetLastError());
        HC(hipDeviceSynchronize());

        // Check active rows
        std::vector<float> z0((size_t)M * C), z1((size_t)M * C);
        HC(hipMemcpy(z0.data(), d_zref + (size_t)row0 * C, z0.size() * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(z1.data(), d_zpf  + (size_t)row0 * C, z1.size() * 4, hipMemcpyDeviceToHost));
        ErrorStats es;
        for (size_t i = 0; i < z0.size(); ++i) es.add(z1[i], z0[i]);
        worst_rel = std::max(worst_rel, es.rel());
        if (!(es.rel() < 1e-3)) {
            fprintf(stderr, "WMMA encode FAIL row0=%d M=%d rel=%.3e max=%.3e\n", row0, M, es.rel(), es.max_abs);
            exit(1);
        }

        // Check guard rows immediately before and after active region
        if (row0 > 0) {
            std::vector<float> gr(C);
            HC(hipMemcpy(gr.data(), d_zpf + (size_t)(row0 - 1) * C, C * 4, hipMemcpyDeviceToHost));
            for (float v : gr) if (v != GUARD) { fprintf(stderr, "WMMA encode overwrote row0-1!\n"); exit(1); }
        }
        if (row0 + M < MAX_TOT) {
            std::vector<float> gr(C);
            HC(hipMemcpy(gr.data(), d_zpf + (size_t)(row0 + M) * C, C * 4, hipMemcpyDeviceToHost));
            for (float v : gr) if (v != GUARD) { fprintf(stderr, "WMMA encode overwrote row0+M!\n"); exit(1); }
        }

        // Check quantization nibble deltas
        std::vector<uint32_t> c0((size_t)M * CW), c1((size_t)M * CW);
        HC(hipMemcpy(c0.data(), d_c0 + (size_t)row0 * CW, c0.size() * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(c1.data(), d_c1 + (size_t)row0 * CW, c1.size() * 4, hipMemcpyDeviceToHost));
        size_t chg = 0;
        int md = 0;
        for (size_t w = 0; w < c0.size(); ++w) {
            for (int i = 0; i < 8; ++i) {
                const int a = (int)((c0[w] >> (4 * i)) & 15u);
                const int b = (int)((c1[w] >> (4 * i)) & 15u);
                chg += (a != b);
                md = std::max(md, std::abs(a - b));
            }
        }
        const double pct = 100.0 * chg / (8.0 * c0.size());
        worst_chg = std::max(worst_chg, pct);
        worst_nd = std::max(worst_nd, md);
        if (md > 1) {
            fprintf(stderr, "WMMA encode quant FAIL row0=%d M=%d changed=%.4f%% max_delta=%d\n", row0, M, pct, md);
            exit(1);
        }
    }
    printf("kvbits WMMA encode+quant (22 shapes incl. nonzero row0 & guards): worst_rel=%.2e worst_chg=%.4f%% max_nibble_delta=%d PASS\n",
           worst_rel, worst_chg, worst_nd);

    HC(hipFree(d_Wenc)); HC(hipFree(d_muK)); HC(hipFree(d_muV));
    HC(hipFree(d_ck)); HC(hipFree(d_cv)); HC(hipFree(d_zref)); HC(hipFree(d_zpf));
    HC(hipFree(d_pos)); HC(hipFree(d_c0)); HC(hipFree(d_c1)); HC(hipFree(d_a0)); HC(hipFree(d_a1));
}

static void test_wmma_attn_pipeline_and_boundaries() {
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> uf(-0.4f, 0.4f);
    std::uniform_real_distribution<float> uw(-0.03f, 0.03f);
    std::uniform_int_distribution<int> ui4(-7, 7);

    constexpr int T = 4096;
    constexpr int MAX_M = 257;
    constexpr int OS = NH * HD + 256;

    std::vector<uint32_t> h_codes((size_t)T * CW);
    std::vector<__half> h_alpha(T);
    for (int tok = 0; tok < T; ++tok) {
        h_alpha[tok] = (tok == 17) ? __float2half(0.f) : __float2half(0.05f + 0.1f * std::fabs(uf(rng)));
        for (int w = 0; w < CW; ++w) {
            uint32_t p = 0u;
            for (int i = 0; i < 8; ++i) p |= (uint32_t)(ui4(rng) + 8) << (4 * i);
            h_codes[(size_t)tok * CW + w] = p;
        }
    }
    std::vector<__half> h_exK((size_t)NL * EXACT_CAP * NKV * HD), h_exV((size_t)NL * EXACT_CAP * NKV * HD);
    std::vector<__half> h_chK((size_t)MAX_M * NKV * HD), h_chV((size_t)MAX_M * NKV * HD);
    for (auto& x : h_exK) x = __float2half(uf(rng));
    for (auto& x : h_exV) x = __float2half(uf(rng));
    for (auto& x : h_chK) x = __float2half(uf(rng));
    for (auto& x : h_chV) x = __float2half(uf(rng));

    std::vector<__half> h_WdK((size_t)NKV * HD * R_LAYER), h_WdV((size_t)NKV * HD * R_LAYER);
    std::vector<float>  h_muK((size_t)NKV * HD), h_muV((size_t)NKV * HD);
    for (auto& x : h_WdK) x = __float2half(uw(rng));
    for (auto& x : h_WdV) x = __float2half(uw(rng));
    for (auto& x : h_muK) x = uf(rng) * 0.2f;
    for (auto& x : h_muV) x = uf(rng) * 0.2f;

    uint32_t* dc = dcopy(h_codes); __half* da = dcopy(h_alpha);
    __half* dek = dcopy(h_exK); __half* dev = dcopy(h_exV);
    __half* dck = dcopy(h_chK); __half* dcv = dcopy(h_chV);
    __half* dwk = dcopy(h_WdK); __half* dwv = dcopy(h_WdV);
    float* dmk = dcopy(h_muK); float* dmv = dcopy(h_muV);
    CodeCache CC{dc, da, dek, dev};

    // 1. Boundary cases vs exact FP64 CPU reference (layers 0, 6, 7, 8, 9; pos boundaries; nsel=0..512; gates -20,0,+20)
    struct BCase { int layer, pos, nsel, chunk_pos0; bool exact_only; };
    const BCase bcases[] = {
        {0, 0,    0, 9999, true},
        {8, 3,    1, 9999, true},
        {8, 4,    1, 9999, false},
        {9, 127,  16, 9999, true},
        {9, 128,  16, 9999, false},
        {7, 131,  16, 9999, false},
        {7, 132,  16, 9999, false},
        {6, 159,  20, 9999, false},
        {6, 160,  20, 9999, false},
        {8, 163,  20, 9999, false},
        {8, 164,  20, 9999, false},
        {8, 4093, 1,  9999, false},
        {8, 4093, 3,  9999, false},
        {8, 4093, 4,  9999, false},
        {8, 4093, 5,  9999, false},
        {9, 4093, 511, 9999, false},
        {9, 4093, 512, 9999, false},
        {8, 250,  32, 0,    true},
        {8, 4093, 24, 3980, false},
    };
    double worst_proj = 0.0, worst_bias = 0.0, worst_mixed = 0.0, worst_exact = 0.0;
    for (const auto& bc : bcases) {
        constexpr int M = 1;
        std::vector<float> h_q((size_t)NH * HD), h_g((size_t)NH * HD);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = uf(rng);
        for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = (i % 3 == 0) ? -20.f : (i % 3 == 1 ? 0.f : 20.f);
        std::vector<int> h_sel(BUDGET_G, 0), h_nsel(1, bc.nsel), h_pos(1, bc.pos);
        const int ng = (bc.pos + 1) / GS;
        for (int g = 0; g < bc.nsel; ++g) {
            if (g == 0 && ng > 0) h_sel[g] = 0;
            else if (g == 1 && ng > 4) h_sel[g] = 4; // token 17 has alpha=0
            else if (g == 2 && ng > 1) h_sel[g] = ng - 1;
            else h_sel[g] = std::min(ng - 1, (g * 7 + 1) % std::max(1, ng));
        }
        float* dq = dcopy(h_q); float* dg = dcopy(h_g);
        int* ds = dcopy(h_sel); int* dns = dcopy(h_nsel); int* dp = dcopy(h_pos);

        float* ref_qz = dalloc<float>((size_t)NH * R_LAYER);
        float* ref_qb = dalloc<float>(NH);
        __half* pz = dalloc<__half>((size_t)NH * R_LAYER);
        float* pb = dalloc<float>(NH);
        float* plt = dalloc<float>(NH);
        float* plc = dalloc<float>(NH);
        float* pav = dalloc<float>((size_t)NH * HD);
        float* pout = dalloc<float>(OS);
        HC(hipMemset(pout, 0, OS * 4));

        CodecLayer L{dwk, dwv, dmk, dmv, bc.layer};
        kvbits_project_q<<<dim3(NH, R_LAYER / 256, M), 256>>>(dq, L, ref_qz, ref_qb);
        kvbits_project_q_pf<<<dim3(R_LAYER / 64, (M * QH + 63) / 64, NKV), 256>>>(PFProject{dq, L, pz, pb, M});

        std::vector<float> h_rqz((size_t)NH * R_LAYER), h_rqb(NH), h_pb(NH);
        std::vector<__half> h_pz((size_t)NH * R_LAYER);
        HC(hipMemcpy(h_rqz.data(), ref_qz, h_rqz.size() * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(h_rqb.data(), ref_qb, h_rqb.size() * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(h_pz.data(), pz, h_pz.size() * 2, hipMemcpyDeviceToHost));
        HC(hipMemcpy(h_pb.data(), pb, h_pb.size() * 4, hipMemcpyDeviceToHost));
        ErrorStats pe, be;
        for (size_t i = 0; i < h_rqz.size(); ++i) pe.add(__half2float(h_pz[i]), h_rqz[i], "bcase_proj", bc.pos, (int)i);
        for (size_t i = 0; i < h_rqb.size(); ++i) be.add(h_pb[i], h_rqb[i], "bcase_bias", bc.pos, (int)i);
        worst_proj = std::max(worst_proj, pe.rel());
        worst_bias = std::max(worst_bias, be.max_abs);

        kvbits_qsa_attn_pf<<<dim3(NKV, M), 256>>>(PFAttn{
            dq, pz, pb, L, CC, ds, dns, dp,
            bc.chunk_pos0 <= bc.pos ? dck : nullptr,
            bc.chunk_pos0 <= bc.pos ? dcv : nullptr,
            bc.chunk_pos0, plt, plc, pav
        });
        kvbits_decode_v_pf<<<dim3(HD / 64, (M * QH + 63) / 64, NKV), 256>>>(PFDecode{
            pz, pav, plt, plc, dg, L, pout, M, OS
        });
        HC(hipGetLastError());
        HC(hipDeviceSynchronize());

        std::vector<float> h_out(OS);
        HC(hipMemcpy(h_out.data(), pout, OS * 4, hipMemcpyDeviceToHost));

        // FP64 reference (materialized K/V)
        const int n_tok = bc.pos + 1, n_sel_tok = bc.nsel * GS, tot = n_sel_tok + (n_tok - ng * GS);
        const int win_start = std::max(SINK, n_tok - WINDOW);
        std::vector<double> matK((size_t)tot * NKV * HD), matV((size_t)tot * NKV * HD), zl(R_LAYER);
        for (int j = 0; j < tot; ++j) {
            int tok = (j < n_sel_tok) ? (h_sel[j >> 2] * GS + (j & 3)) : (ng * GS + (j - n_sel_tok));
            bool uc = (bc.chunk_pos0 <= bc.pos) && tok >= bc.chunk_pos0;
            if (!uc && tok >= SINK && tok < win_start) {
                double al = __half2float(h_alpha[tok]);
                for (int lw = 0; lw < LW; ++lw) {
                    uint32_t w = h_codes[(size_t)tok * CW + sector_word_idx(bc.layer, lw)];
                    for (int i = 0; i < 8; ++i) zl[lw * 8 + i] = al * (double)unpack_i4(w, i);
                }
                for (int kvh = 0; kvh < NKV; ++kvh) for (int d = 0; d < HD; ++d) {
                    const __half* wk = h_WdK.data() + ((size_t)kvh * HD + d) * R_LAYER;
                    const __half* wv = h_WdV.data() + ((size_t)kvh * HD + d) * R_LAYER;
                    double sk = h_muK[(size_t)kvh * HD + d], sv = h_muV[(size_t)kvh * HD + d];
                    for (int r = 0; r < R_LAYER; ++r) { sk += __half2float(wk[r]) * zl[r]; sv += __half2float(wv[r]) * zl[r]; }
                    matK[((size_t)j * NKV + kvh) * HD + d] = sk;
                    matV[((size_t)j * NKV + kvh) * HD + d] = sv;
                }
            } else {
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    const __half* sk = uc ? (h_chK.data() + ((size_t)(tok - bc.chunk_pos0) * NKV + kvh) * HD)
                                          : (h_exK.data() + ((size_t)(bc.layer * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD);
                    const __half* sv = uc ? (h_chV.data() + ((size_t)(tok - bc.chunk_pos0) * NKV + kvh) * HD)
                                          : (h_exV.data() + ((size_t)(bc.layer * EXACT_CAP + exact_slot(tok)) * NKV + kvh) * HD);
                    for (int d = 0; d < HD; ++d) {
                        matK[((size_t)j * NKV + kvh) * HD + d] = __half2float(sk[d]);
                        matV[((size_t)j * NKV + kvh) * HD + d] = __half2float(sv[d]);
                    }
                }
            }
        }
        ErrorStats oe;
        for (int gh = 0; gh < NH; ++gh) {
            int kvh = gh / QH;
            std::vector<double> sc(tot); double mx = -1e300;
            for (int j = 0; j < tot; ++j) {
                double d = 0.0;
                for (int i = 0; i < HD; ++i) d += h_q[(size_t)gh * HD + i] * (1.0 / 16.0) * matK[((size_t)j * NKV + kvh) * HD + i];
                sc[j] = d; mx = std::max(mx, d);
            }
            double ls = 0.0; std::vector<double> ac(HD, 0.0);
            for (int j = 0; j < tot; ++j) { double p = std::exp(sc[j] - mx); ls += p; for (int i = 0; i < HD; ++i) ac[i] += p * matV[((size_t)j * NKV + kvh) * HD + i]; }
            for (int i = 0; i < HD; ++i) {
                double r = (ac[i] / ls) / (1.0 + std::exp(-h_g[(size_t)gh * HD + i]));
                oe.add(h_out[(size_t)gh * HD + i], r, "bcase_out", bc.pos, gh * HD + i);
            }
        }
        if (bc.exact_only) worst_exact = std::max(worst_exact, oe.rel());
        else worst_mixed = std::max(worst_mixed, oe.rel());
        const double tol = bc.exact_only ? 1e-4 : 3e-3;
        if (!(oe.rel() < tol) || !(pe.rel() < 1.5e-3) || !(be.max_abs < 1e-5)) {
            fprintf(stderr, "WMMA attn FAIL layer=%d pos=%d nsel=%d ch0=%d proj=%.2e bias=%.2e out=%.2e\n",
                    bc.layer, bc.pos, bc.nsel, bc.chunk_pos0, pe.rel(), be.max_abs, oe.rel());
            exit(1);
        }
        HC(hipFree(dq)); HC(hipFree(dg)); HC(hipFree(ds)); HC(hipFree(dns)); HC(hipFree(dp));
        HC(hipFree(ref_qz)); HC(hipFree(ref_qb)); HC(hipFree(pz)); HC(hipFree(pb));
        HC(hipFree(plt)); HC(hipFree(plc)); HC(hipFree(pav)); HC(hipFree(pout));
    }

    // 2. Multi-M shape sweep comparing new WMMA/tiled pipeline against old FP32 split pipeline
    const int shapes[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 256};
    double worst_mrel = 0.0;
    for (int M : shapes) {
        constexpr int S = 4, CH0 = 3840, LAYER = 8, NSEL = 20;
        std::vector<float> h_q((size_t)M * NH * HD), h_g((size_t)M * NH * HD);
        std::vector<int> h_pos(M), h_nsel(M, NSEL), h_sel((size_t)M * BUDGET_G, 0);
        for (auto& x : h_q) x = uf(rng);
        for (auto& x : h_g) x = uf(rng) * 2.f;
        for (int m = 0; m < M; ++m) {
            h_pos[m] = CH0 + m;
            const int ng = (h_pos[m] + 1) / GS;
            h_sel[(size_t)m * BUDGET_G + 0] = 0;
            h_sel[(size_t)m * BUDGET_G + 1] = (CH0 - 8) / GS;
            h_sel[(size_t)m * BUDGET_G + 2] = ng - 1;
            for (int g = 3; g < NSEL; ++g) h_sel[(size_t)m * BUDGET_G + g] = 10 + (g * 19 + m * 5) % 900;
        }
        float* dq = dcopy(h_q); float* dg = dcopy(h_g);
        int* dp = dcopy(h_pos); int* dns = dcopy(h_nsel); int* ds = dcopy(h_sel);
        float* dqz = dalloc<float>((size_t)M * NH * R_LAYER);
        float* dqb = dalloc<float>((size_t)M * NH);
        float* dpm = dalloc<float>((size_t)M * S * NH);
        float* dplt = dalloc<float>((size_t)M * S * NH);
        float* dplc = dalloc<float>((size_t)M * S * NH);
        float* dpaz = dalloc<float>((size_t)M * S * NH * R_LAYER);
        float* dpav = dalloc<float>((size_t)M * S * NH * HD);
        float* dlt = dalloc<float>((size_t)M * NH);
        float* dlc = dalloc<float>((size_t)M * NH);
        float* daz = dalloc<float>((size_t)M * NH * R_LAYER);
        float* dav = dalloc<float>((size_t)M * NH * HD);
        float* dout = dalloc<float>((size_t)M * OS);
        __half* pz = dalloc<__half>((size_t)M * NH * R_LAYER);
        float* pb = dalloc<float>((size_t)M * NH);
        float* plt = dalloc<float>((size_t)M * NH);
        float* plc = dalloc<float>((size_t)M * NH);
        float* pav = dalloc<float>((size_t)M * NH * HD);
        float* pout = dalloc<float>((size_t)M * OS);
        HC(hipMemset(dout, 0, (size_t)M * OS * 4));
        HC(hipMemset(pout, 0, (size_t)M * OS * 4));

        CodecLayer L{dwk, dwv, dmk, dmv, LAYER};
        kvbits_project_q<<<dim3(NH, R_LAYER / 256, M), 256>>>(dq, L, dqz, dqb);
        kvbits_qsa_attn_partial<<<dim3(NH / 4, S, M), 192>>>(
            dq, dqz, dqb, L, CC, ds, dns, dp, dpm, dplt, dplc, dpaz, dpav, dck, dcv, CH0);
        kvbits_combine_splits<<<dim3(NH, R_LAYER / 256, M), 256>>>(dpm, dplt, dplc, dpaz, dpav, S, dlt, dlc, daz, dav);
        kvbits_decode_v<<<dim3(NH, HD / 8, M), 256>>>(daz, dav, dlt, dlc, dg, L, dout, OS);

        kvbits_project_q_pf<<<dim3(R_LAYER / 64, (M * QH + 63) / 64, NKV), 256>>>(PFProject{dq, L, pz, pb, M});
        kvbits_qsa_attn_pf<<<dim3(NKV, M), 256>>>(PFAttn{dq, pz, pb, L, CC, ds, dns, dp, dck, dcv, CH0, plt, plc, pav});
        kvbits_decode_v_pf<<<dim3(HD / 64, (M * QH + 63) / 64, NKV), 256>>>(PFDecode{pz, pav, plt, plc, dg, L, pout, M, OS});
        HC(hipGetLastError());
        HC(hipDeviceSynchronize());

        std::vector<float> h0((size_t)M * OS), h1((size_t)M * OS);
        HC(hipMemcpy(h0.data(), dout, h0.size() * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(h1.data(), pout, h1.size() * 4, hipMemcpyDeviceToHost));
        ErrorStats me;
        for (int m = 0; m < M; ++m)
            for (int i = 0; i < NH * HD; ++i)
                me.add(h1[(size_t)m * OS + i], h0[(size_t)m * OS + i], "multiM", M, m);
        worst_mrel = std::max(worst_mrel, me.rel());
        if (!(me.rel() < 3e-3)) {
            fprintf(stderr, "WMMA multi-M FAIL M=%d rel=%.3e\n", M, me.rel());
            exit(1);
        }
        HC(hipFree(dq)); HC(hipFree(dg)); HC(hipFree(dp)); HC(hipFree(dns)); HC(hipFree(ds));
        HC(hipFree(dqz)); HC(hipFree(dqb)); HC(hipFree(dpm)); HC(hipFree(dplt)); HC(hipFree(dplc));
        HC(hipFree(dpaz)); HC(hipFree(dpav)); HC(hipFree(dlt)); HC(hipFree(dlc));
        HC(hipFree(daz)); HC(hipFree(dav)); HC(hipFree(dout));
        HC(hipFree(pz)); HC(hipFree(pb)); HC(hipFree(plt)); HC(hipFree(plc)); HC(hipFree(pav)); HC(hipFree(pout));
    }

    printf("kvbits WMMA proj+tiled_attn+decode (19 boundary + 18 M-shapes): proj=%.2e bias=%.2e exact=%.2e mixed=%.2e multiM=%.2e PASS\n",
           worst_proj, worst_bias, worst_exact, worst_mixed, worst_mrel);

    HC(hipFree(dc)); HC(hipFree(da)); HC(hipFree(dek)); HC(hipFree(dev));
    HC(hipFree(dck)); HC(hipFree(dcv)); HC(hipFree(dwk)); HC(hipFree(dwv));
    HC(hipFree(dmk)); HC(hipFree(dmv));
}

static void test_commit_exact_ring() {
    const std::pair<int, int> cases[] = {{0, 4096}, {3, 4093}, {4000, 2048}, {8191, 257}};
    for (auto [pos0, n] : cases) {
        constexpr int LAYER = 5;
        const size_t ring_n = (size_t)NL * EXACT_CAP * NKV * HD;
        std::vector<__half> h_exK(ring_n), h_exV(ring_n);
        for (size_t i = 0; i < ring_n; ++i) {
            h_exK[i] = __float2half(-77.f);
            h_exV[i] = __float2half(-88.f);
        }
        std::vector<__half> h_chK((size_t)n * NKV * HD), h_chV((size_t)n * NKV * HD);
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < NKV * HD; ++d) {
                h_chK[(size_t)i * NKV * HD + d] = __float2half((float)((i * 7 + d) % 97) * 0.1f + 1.f);
                h_chV[(size_t)i * NKV * HD + d] = __float2half((float)((i * 5 + d) % 89) * 0.1f + 2.f);
            }
        }
        __half* dek = dcopy(h_exK); __half* dev = dcopy(h_exV);
        __half* dck = dcopy(h_chK); __half* dcv = dcopy(h_chV);
        CodeCache CC{nullptr, nullptr, dek, dev};
        kvbits_commit_exact<<<n, 256>>>(CC, LAYER, dck, dcv, pos0, n);
        HC(hipDeviceSynchronize());

        std::vector<__half> expK = h_exK, expV = h_exV;
        for (int i = 0; i < n; ++i) {
            const int tok = pos0 + i;
            if (tok >= SINK && tok < pos0 + n - WINDOW_RING) continue;
            const int es = exact_slot(tok);
            const size_t dst = (size_t)(LAYER * EXACT_CAP + es) * NKV * HD;
            std::copy_n(h_chK.data() + (size_t)i * NKV * HD, NKV * HD, expK.data() + dst);
            std::copy_n(h_chV.data() + (size_t)i * NKV * HD, NKV * HD, expV.data() + dst);
        }
        std::vector<__half> gotK(ring_n), gotV(ring_n);
        HC(hipMemcpy(gotK.data(), dek, ring_n * 2, hipMemcpyDeviceToHost));
        HC(hipMemcpy(gotV.data(), dev, ring_n * 2, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < ring_n; ++i) {
            if (__half2float(gotK[i]) != __half2float(expK[i]) ||
                __half2float(gotV[i]) != __half2float(expV[i])) {
                fprintf(stderr, "commit_exact FAIL pos0=%d n=%d idx=%zu\n", pos0, n, i);
                exit(1);
            }
        }
        HC(hipFree(dek)); HC(hipFree(dev)); HC(hipFree(dck)); HC(hipFree(dcv));
    }
    printf("kvbits_commit_exact ring lifetime (4 boundary cases): PASS\n");
}

static void bench_pf_vs_old(int T = 32768, int M = 256, int iters = 30) {
    constexpr int NSEL = BUDGET_G;
    constexpr int S_OLD = 4, MB = 32;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> ug(0, (T - M) / GS - 1);
    std::vector<int> h_pos(M), h_nsel(M, NSEL), h_sel((size_t)M * BUDGET_G);
    for (int m = 0; m < M; ++m) {
        h_pos[m] = T - M + m;
        for (int g = 0; g < BUDGET_G; ++g) h_sel[(size_t)m * BUDGET_G + g] = ug(rng);
    }

    uint32_t* d_codes = dalloc<uint32_t>((size_t)T * CW);
    __half* d_alpha = dalloc<__half>(T);
    __half* d_exK = dalloc<__half>((size_t)NL * EXACT_CAP * NKV * HD);
    __half* d_exV = dalloc<__half>((size_t)NL * EXACT_CAP * NKV * HD);
    __half* d_chK = dalloc<__half>((size_t)M * NKV * HD);
    __half* d_chV = dalloc<__half>((size_t)M * NKV * HD);
    __half* d_Wenc = dalloc<__half>((size_t)R_LAYER * KV_DIM_LAYER);
    __half* d_WdK = dalloc<__half>((size_t)NKV * HD * R_LAYER);
    __half* d_WdV = dalloc<__half>((size_t)NKV * HD * R_LAYER);
    float* d_muK = dalloc<float>((size_t)NKV * HD);
    float* d_muV = dalloc<float>((size_t)NKV * HD);
    float* d_zraw = dalloc<float>((size_t)M * C);
    float* d_q = dalloc<float>((size_t)M * NH * HD);
    float* d_gate = dalloc<float>((size_t)M * NH * HD);
    float* d_out = dalloc<float>((size_t)M * NH * HD);
    HC(hipMemset(d_codes, 0x55, (size_t)T * CW * 4));
    HC(hipMemset(d_alpha, 0x2c, (size_t)T * 2));
    HC(hipMemset(d_exK, 0, (size_t)NL * EXACT_CAP * NKV * HD * 2));
    HC(hipMemset(d_exV, 0, (size_t)NL * EXACT_CAP * NKV * HD * 2));
    HC(hipMemset(d_chK, 0, (size_t)M * NKV * HD * 2));
    HC(hipMemset(d_chV, 0, (size_t)M * NKV * HD * 2));
    HC(hipMemset(d_Wenc, 0, (size_t)R_LAYER * KV_DIM_LAYER * 2));
    HC(hipMemset(d_WdK, 0, (size_t)NKV * HD * R_LAYER * 2));
    HC(hipMemset(d_WdV, 0, (size_t)NKV * HD * R_LAYER * 2));
    HC(hipMemset(d_muK, 0, (size_t)NKV * HD * 4));
    HC(hipMemset(d_muV, 0, (size_t)NKV * HD * 4));
    HC(hipMemset(d_zraw, 0, (size_t)M * C * 4));
    HC(hipMemset(d_q, 0, (size_t)M * NH * HD * 4));
    HC(hipMemset(d_gate, 0, (size_t)M * NH * HD * 4));

    int* d_pos = dcopy(h_pos); int* d_nsel = dcopy(h_nsel); int* d_sel = dcopy(h_sel);
    float* d_qz = dalloc<float>((size_t)MB * NH * R_LAYER);
    float* d_qb = dalloc<float>((size_t)MB * NH);
    float* d_pm = dalloc<float>((size_t)MB * S_OLD * NH);
    float* d_plt = dalloc<float>((size_t)MB * S_OLD * NH);
    float* d_plc = dalloc<float>((size_t)MB * S_OLD * NH);
    float* d_paz = dalloc<float>((size_t)MB * S_OLD * NH * R_LAYER);
    float* d_pav = dalloc<float>((size_t)MB * S_OLD * NH * HD);
    float* d_lt = dalloc<float>((size_t)M * NH);
    float* d_lc = dalloc<float>((size_t)M * NH);
    float* d_az = dalloc<float>((size_t)MB * NH * R_LAYER);
    float* d_av = dalloc<float>((size_t)M * NH * HD);
    __half* d_pz = dalloc<__half>((size_t)M * NH * R_LAYER);
    float* d_pb = dalloc<float>((size_t)M * NH);

    CodeCache CC{d_codes, d_alpha, d_exK, d_exV};
    CodecLayer L{d_WdK, d_WdV, d_muK, d_muV, 3};
    const int ch0 = T - M;

    auto run_old = [&]() {
        kvbits_encode_layer_accum<<<dim3(R_LAYER / 8, M), 256>>>(
            CC, 3, d_Wenc, d_muK, d_muV, d_pos, d_zraw, 0, d_chK, d_chV, ch0);
        for (int qb = 0; qb < M; qb += MB) {
            const int mb = std::min(MB, M - qb);
            kvbits_project_q<<<dim3(NH, R_LAYER / 256, mb), 256>>>(d_q + (size_t)qb * NH * HD, L, d_qz, d_qb);
            kvbits_qsa_attn_partial<<<dim3(NH / 4, S_OLD, mb), 192>>>(
                d_q + (size_t)qb * NH * HD, d_qz, d_qb, L, CC,
                d_sel + (size_t)qb * BUDGET_G, d_nsel + qb, d_pos + qb,
                d_pm, d_plt, d_plc, d_paz, d_pav, d_chK, d_chV, ch0);
            kvbits_combine_splits<<<dim3(NH, R_LAYER / 256, mb), 256>>>(
                d_pm, d_plt, d_plc, d_paz, d_pav, S_OLD, d_lt, d_lc, d_az, d_av);
            kvbits_decode_v<<<dim3(NH, HD / 8, mb), 256>>>(
                d_az, d_av, d_lt, d_lc, d_gate + (size_t)qb * NH * HD, L, d_out + (size_t)qb * NH * HD);
        }
    };
    auto run_new = [&]() {
        kvbits_encode_layer_accum_pf<<<dim3(R_LAYER / 64, (M + 63) / 64), 256>>>(
            PFEncode{d_Wenc, d_muK, d_muV, d_chK, d_chV, d_zraw, 3, 0, M});
        kvbits_project_q_pf<<<dim3(R_LAYER / 64, (M * QH + 63) / 64, NKV), 256>>>(
            PFProject{d_q, L, d_pz, d_pb, M});
        kvbits_qsa_attn_pf<<<dim3(NKV, M), 256>>>(
            PFAttn{d_q, d_pz, d_pb, L, CC, d_sel, d_nsel, d_pos, d_chK, d_chV, ch0, d_lt, d_lc, d_av});
        kvbits_decode_v_pf<<<dim3(HD / 64, (M * QH + 63) / 64, NKV), 256>>>(
            PFDecode{d_pz, d_av, d_lt, d_lc, d_gate, L, d_out, M, NH * HD});
    };

    for (int i = 0; i < 3; ++i) { run_old(); run_new(); }
    HC(hipDeviceSynchronize());
    hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
    auto timeit = [&](auto f) {
        HC(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) f();
        HC(hipEventRecord(e1));
        HC(hipEventSynchronize(e1));
        float ms = 0; HC(hipEventElapsedTime(&ms, e0, e1));
        return ms * 1000.0 / iters;
    };
    const double us_old = timeit(run_old);
    const double us_new = timeit(run_new);
    printf("BENCH PF (T=%d M=%d): old(MB=32,S=4)=%.1f us/layer (%.1f ms/10L) | new(WMMA+tiled16,S=1)=%.1f us/layer (%.1f ms/10L) | %.2fx\n",
           T, M, us_old, us_old * 10 / 1000.0, us_new, us_new * 10 / 1000.0, us_old / us_new);
    HC(hipEventDestroy(e0)); HC(hipEventDestroy(e1));

    HC(hipFree(d_codes)); HC(hipFree(d_alpha)); HC(hipFree(d_exK)); HC(hipFree(d_exV));
    HC(hipFree(d_chK)); HC(hipFree(d_chV)); HC(hipFree(d_Wenc)); HC(hipFree(d_WdK)); HC(hipFree(d_WdV));
    HC(hipFree(d_muK)); HC(hipFree(d_muV)); HC(hipFree(d_zraw)); HC(hipFree(d_q)); HC(hipFree(d_gate)); HC(hipFree(d_out));
    HC(hipFree(d_pos)); HC(hipFree(d_nsel)); HC(hipFree(d_sel));
    HC(hipFree(d_qz)); HC(hipFree(d_qb)); HC(hipFree(d_pm)); HC(hipFree(d_plt)); HC(hipFree(d_plc));
    HC(hipFree(d_paz)); HC(hipFree(d_pav)); HC(hipFree(d_lt)); HC(hipFree(d_lc)); HC(hipFree(d_az)); HC(hipFree(d_av));
    HC(hipFree(d_pz)); HC(hipFree(d_pb));
}

int main() {
    test_encode_pack();
    test_encode_layer_accum_and_batched_chunk();
    test_attention_all_layers();
    test_wmma_encode_and_quant();
    test_wmma_attn_pipeline_and_boundaries();
    test_commit_exact_ring();
    bench_pf_vs_old(4096, 256, 30);
    bench_pf_vs_old(32768, 256, 30);
    bench_ctx(262144, 16, 200);
    return 0;
}
