// Synthetic unit test & microbenchmark for grouped MoE WMMA prefill kernels (moe_pf.h):
//   - Tests correctness of bucket_experts_pf + moe_gateup_pf + moe_down_pf + moe_reduce_pf
//     across FQ4/FQ5 (g4u5d5), FQ5/FQ5 (g5u5d5), FK4 (Q4_K), FK5 (Q5_K), and FK6 (Q6_K) vs f64 CPU reference.
//   - Microbenchmarks realistic 32-tok/expert tiles (same tile shape as C=1024 prefill).
//   - Checks the BM=128 kernels (moe_gateup_pf128 / moe_down_pf128) bit for bit against the BM=64 ones.
//   - test_moe_pf E M [M ...]: benchmark only (BM128=1: BM=64 vs BM=128 at E experts, M tokens).
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "kernels/moe_pf.h"

using namespace scoria;

#define HC(x) do { hipError_t e = (x); if (e) { fprintf(stderr, "HIP %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

template <class T> T* dalloc(size_t n) { T* p = nullptr; HC(hipMalloc(&p, n * sizeof(T))); return p; }

struct HostEW {
    int fmt, E, N, K;
    std::vector<uint8_t> c, hb, hd;
    std::vector<__half> s, d;
    std::vector<float> rd;
    std::vector<float> ref;  // [E * N * K] exact dequantized f32 weights
};

static HostEW make_ew(int fmt, int E, int N, int K, uint32_t seed) {
    HostEW w; w.fmt = fmt; w.E = E; w.N = N; w.K = K;
    std::mt19937 rng(seed);
    const size_t rows = (size_t)E * N;
    w.c.resize(rows * (K / 2));
    w.ref.resize(rows * K);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (auto& b : w.c) b = (uint8_t)byte_dist(rng);

    std::uniform_real_distribution<float> sc_dist(0.01f, 0.08f);
    if (fmt == moe2::FQ4) {
        w.s.resize(rows * (K / 32));
        for (auto& x : w.s) x = __float2half(sc_dist(rng));
        for (size_t r = 0; r < rows; ++r)
            for (int g = 0; g < K / 32; ++g) {
                float sc = __half2float(w.s[r * (K / 32) + g]);
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = w.c[r * (K / 2) + g * 16 + i];
                    w.ref[r * K + g * 32 + 2 * i]     = ((int)(b & 0xf) - 8) * sc;
                    w.ref[r * K + g * 32 + 2 * i + 1] = ((int)(b >> 4) - 8) * sc;
                }
            }
    } else if (fmt == moe2::FQ5) {
        w.s.resize(rows * (K / 64));
        w.hb.resize(rows * (K / 8));
        for (auto& x : w.s) x = __float2half(sc_dist(rng));
        for (auto& b : w.hb) b = (uint8_t)byte_dist(rng);
        for (size_t r = 0; r < rows; ++r)
            for (int g = 0; g < K / 32; ++g) {
                float sc = __half2float(w.s[r * (K / 64) + (g >> 1)]);
                uint32_t hb = 0;
                std::memcpy(&hb, &w.hb[r * (K / 8) + g * 4], 4);
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = w.c[r * (K / 2) + g * 16 + i];
                    int lo = (b & 0xf) | (((hb >> (2 * i)) & 1) << 4);
                    int hi = (b >> 4)  | (((hb >> (2 * i + 1)) & 1) << 4);
                    w.ref[r * K + g * 32 + 2 * i]     = (lo - 16) * sc;
                    w.ref[r * K + g * 32 + 2 * i + 1] = (hi - 16) * sc;
                }
            }
    } else if (fmt == moe2::FK4 || fmt == moe2::FK5) {
        w.hd.resize(rows * (K / 256) * 16);
        if (fmt == moe2::FK5) {
            w.hb.resize(rows * (K / 8));
            for (auto& b : w.hb) b = (uint8_t)byte_dist(rng);
        }
        std::uniform_int_distribution<int> sc6(1, 30);
        for (size_t r = 0; r < rows; ++r)
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* h = &w.hd[(r * (K / 256) + sb) * 16];
                __half dh = __float2half(sc_dist(rng) * 0.02f);
                __half dm = __float2half(sc_dist(rng) * 0.02f);
                std::memcpy(h, &dh, 2); std::memcpy(h + 2, &dm, 2);
                for (int j = 4; j < 16; ++j) h[j] = (uint8_t)(sc6(rng) & 0x3f);
                uint4 hd; std::memcpy(&hd, h, 16);
                for (int jg = 0; jg < 8; ++jg) {
                    int g = sb * 8 + jg;
                    int sh = 8 * (jg & 3);
                    uint32_t b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
                    uint32_t sc = (jg < 4) ? (b0 & 63u) : ((b2 & 15u) | ((b0 >> 6) << 4));
                    uint32_t mn = (jg < 4) ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
                    float af = __half2float(dh) * (float)sc;
                    float mf = __half2float(dm) * (float)mn;
                    uint32_t hb = 0;
                    if (fmt == moe2::FK5) std::memcpy(&hb, &w.hb[r * (K / 8) + g * 4], 4);
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b = w.c[r * (K / 2) + g * 16 + i];
                        int lo = (b & 0xf) | (fmt == moe2::FK5 ? (((hb >> (2 * i)) & 1) << 4) : 0);
                        int hi = (b >> 4)  | (fmt == moe2::FK5 ? (((hb >> (2 * i + 1)) & 1) << 4) : 0);
                        w.ref[r * K + g * 32 + 2 * i]     = lo * af - mf;
                        w.ref[r * K + g * 32 + 2 * i + 1] = hi * af - mf;
                    }
                }
            }
    } else if (fmt == moe2::FI5S || fmt == moe2::FI5K) {
        static const int g5[32] = {-126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
                                   -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121};
        w.hb.resize(rows * (K / 8));
        for (auto& b : w.hb) b = (uint8_t)byte_dist(rng);
        if (fmt == moe2::FI5S) {
            w.hd.resize(rows * (K / 32));
            w.rd.resize(rows);
            for (auto& b : w.hd) b = (uint8_t)byte_dist(rng);
            for (auto& x : w.rd) x = sc_dist(rng) * 4e-4f;
        } else {
            w.hd.resize(rows * (K / 256) * 16);
            for (auto& b : w.hd) b = (uint8_t)byte_dist(rng);
            for (size_t i = 0; i < rows * (K / 256); ++i) {
                const __half d = __float2half(sc_dist(rng) * 2e-3f);
                std::memcpy(&w.hd[i * 16], &d, 2);
            }
        }
        for (size_t r = 0; r < rows; ++r)
            for (int i = 0; i < K; ++i) {
                const int u = ((w.c[r * (K / 2) + i / 2] >> (4 * (i & 1))) & 15) | ((w.hb[r * (K / 8) + i / 8] >> (i & 7)) & 1) << 4;
                float a; int e;
                if (fmt == moe2::FI5S) {
                    const int b = w.hd[r * (K / 32) + i / 32];
                    a = w.rd[r] * (float)((b & 254) - 127); e = b & 1;
                } else {
                    const uint8_t* h = &w.hd[(r * (K / 256) + i / 256) * 16];
                    const int sb = (i % 256) / 16;
                    __half dh; std::memcpy(&dh, h, 2);
                    const int extra = h[2] | h[3] << 8;
                    const int sc = ((h[8 + sb / 2] >> (4 * (sb & 1))) & 15) | ((h[4 + sb / 4] >> (2 * (sb & 3))) & 3) << 4;
                    a = __half2float(dh) * (float)(sc - 32); e = (extra >> sb) & 1;
                }
                w.ref[r * K + i] = a * (float)(g5[u] + 2 * e);
            }
    } else { // FK6
        w.hb.resize(rows * (K / 4));
        w.hd.resize(rows * (K / 256) * 16);
        w.d.resize(rows * (K / 256));
        for (auto& b : w.hb) b = (uint8_t)byte_dist(rng);
        std::uniform_int_distribution<int> sc8(-30, 30);
        for (auto& b : w.hd) b = (uint8_t)(int8_t)sc8(rng);
        for (auto& x : w.d) x = __float2half(sc_dist(rng) * 0.01f);
        for (size_t r = 0; r < rows; ++r)
            for (int sb = 0; sb < K / 256; ++sb) {
                float d = __half2float(w.d[r * (K / 256) + sb]);
                const int8_t* scs = reinterpret_cast<const int8_t*>(&w.hd[(r * (K / 256) + sb) * 16]);
                for (int jg = 0; jg < 8; ++jg) {
                    int g = sb * 8 + jg;
                    uint32_t h0 = 0, h1 = 0;
                    std::memcpy(&h0, &w.hb[r * (K / 4) + (2 * g) * 4], 4);
                    std::memcpy(&h1, &w.hb[r * (K / 4) + (2 * g + 1) * 4], 4);
                    float a0 = d * (float)scs[2 * jg], a1 = d * (float)scs[2 * jg + 1];
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b = w.c[r * (K / 2) + g * 16 + i];
                        int i0 = 2 * i, i1 = 2 * i + 1;
                        int lo = (b & 0xf) | (((h0 >> i0) & 1) << 4) | (((h1 >> i0) & 1) << 5);
                        int hi = (b >> 4)  | (((h0 >> i1) & 1) << 4) | (((h1 >> i1) & 1) << 5);
                        float a = (i < 8) ? a0 : a1;
                        w.ref[r * K + g * 32 + i0] = (lo - 32) * a;
                        w.ref[r * K + g * 32 + i1] = (hi - 32) * a;
                    }
                }
            }
    }
    return w;
}

static moe2::EW upload_ew(const HostEW& h) {
    moe2::EW w{}; w.stride = h.N;
    if (!h.c.empty())  { w.c  = dalloc<uint8_t>(h.c.size());  HC(hipMemcpy((void*)w.c,  h.c.data(),  h.c.size(), hipMemcpyHostToDevice)); }
    if (!h.s.empty())  { w.s  = dalloc<__half>(h.s.size());   HC(hipMemcpy((void*)w.s,  h.s.data(),  h.s.size() * 2, hipMemcpyHostToDevice)); }
    if (!h.hb.empty()) { w.hb = dalloc<uint8_t>(h.hb.size()); HC(hipMemcpy((void*)w.hb, h.hb.data(), h.hb.size(), hipMemcpyHostToDevice)); }
    if (!h.hd.empty()) { w.hd = dalloc<uint8_t>(h.hd.size()); HC(hipMemcpy((void*)w.hd, h.hd.data(), h.hd.size(), hipMemcpyHostToDevice)); }
    if (!h.d.empty())  { w.d  = dalloc<__half>(h.d.size());   HC(hipMemcpy((void*)w.d,  h.d.data(),  h.d.size() * 2, hipMemcpyHostToDevice)); }
    if (!h.rd.empty()) { w.rd = dalloc<float>(h.rd.size());   HC(hipMemcpy((void*)w.rd, h.rd.data(), h.rd.size() * 4, hipMemcpyHostToDevice)); }
    return w;
}
static void free_ew(const moe2::EW& w) {
    if (w.c) HC(hipFree((void*)w.c)); if (w.s) HC(hipFree((void*)w.s));
    if (w.hb) HC(hipFree((void*)w.hb)); if (w.hd) HC(hipFree((void*)w.hd));
    if (w.d) HC(hipFree((void*)w.d)); if (w.rd) HC(hipFree((void*)w.rd));
}

// Decode kernels (moe2::gateup + moe2::down, and the M-token gateup_m + down_m) on the same synthetic weights,
// shared expert zeroed, vs the f64 reference.
template <int FG, int FU, int FD, int M = 2>
static void test_decode(const char* name) {
    constexpr int E = 8;
    HostEW hg = make_ew(FG, E, moe::F, moe::H, 1001 + FG);
    HostEW hu = make_ew(FU, E, moe::F, moe::H, 2002 + FU);
    HostEW hd = make_ew(FD, E, moe::H, moe::F, 3003 + FD);
    moe2::EW dg = upload_ew(hg), du = upload_ew(hu), dd = upload_ew(hd);
    std::mt19937 rng(7 + FG);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<float> hX((size_t)M * moe::H), hW(M * 8);
    std::vector<int> hIds(M * 8);
    for (auto& v : hX) v = (float)(_Float16)xdist(rng);
    for (int m = 0; m < M; ++m)
        for (int s = 0; s < 8; ++s) { hIds[m * 8 + s] = (s + 3 * m) % E; hW[m * 8 + s] = 0.05f + 0.03f * s; }
    std::vector<double> ref((size_t)M * moe::H, 0.0);
    for (int m = 0; m < M; ++m)
        for (int s = 0; s < 8; ++s) {
            const int e = hIds[m * 8 + s];
            std::vector<double> eh(moe::F);
            for (int f = 0; f < moe::F; ++f) {
                double g = 0, u = 0;
                for (int k = 0; k < moe::H; ++k) {
                    g += (double)hg.ref[((size_t)e * moe::F + f) * moe::H + k] * hX[(size_t)m * moe::H + k];
                    u += (double)hu.ref[((size_t)e * moe::F + f) * moe::H + k] * hX[(size_t)m * moe::H + k];
                }
                eh[f] = (g / (1.0 + exp(-g))) * u;
            }
            for (int c = 0; c < moe::H; ++c) {
                double a = 0;
                for (int f = 0; f < moe::F; ++f) a += (double)hd.ref[((size_t)e * moe::H + c) * moe::F + f] * eh[f];
                ref[(size_t)m * moe::H + c] += a * hW[m * 8 + s];
            }
        }
    float *dX = dalloc<float>((size_t)M * moe::H), *dW = dalloc<float>(M * 8), *dOut = dalloc<float>((size_t)M * moe::H);
    float *dSgu = dalloc<float>((size_t)M * 2 * moe::F), *dSg = dalloc<float>(M);
    int* dIds = dalloc<int>(M * 8);
    int8_t* dShc = dalloc<int8_t>((size_t)moe::H * moe::F);
    __half *dShs = dalloc<__half>((size_t)moe::H * (moe::F / 64)), *dEh = dalloc<__half>((size_t)M * 8 * moe::F);
    HC(hipMemset(dShc, 0, (size_t)moe::H * moe::F)); HC(hipMemset(dShs, 0, (size_t)moe::H * (moe::F / 64) * 2));
    HC(hipMemset(dSgu, 0, (size_t)M * 2 * moe::F * 4)); HC(hipMemset(dSg, 0, M * 4));
    HC(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dW, hW.data(), hW.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dIds, hIds.data(), hIds.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> hOut((size_t)M * moe::H);
    auto check = [&](const char* what, int nt) {
        HC(hipDeviceSynchronize());
        HC(hipMemcpy(hOut.data(), dOut, hOut.size() * 4, hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (size_t i = 0; i < (size_t)nt * moe::H; ++i) { const double d = hOut[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
        const double rel = sqrt(num / (den + 1e-18));
        printf("moe2 %-8s %-18s: rel_err=%.2e %s\n", what, name, rel, rel < 5e-3 ? "PASS" : "FAIL");
        if (rel >= 5e-3) exit(1);
    };
    // one token
    moe2::gateup<moe2::GU_RPW, FU, FG><<<moe2::GU_BLOCKS, 128>>>(dg, du, dIds, dX, dEh, dShc, dShs, dSgu);
    moe2::down<1, 8, FD><<<moe::H / 8, 256>>>(dd, dIds, dW, dEh, dShc, dShs, dSgu, dSg, dOut);
    check("1-token", 1);
    // M tokens
    HC(hipMemset(dOut, 0, hOut.size() * 4));
    moe2::gateup_m<M, FU, 1, true, 4, FG><<<8 * M * (moe::F / 4), 128>>>(dg, du, dIds, dX, moe::H, dEh, dShc, dShs, dSgu, 2 * moe::F);
    moe2::down_m<M, FD><<<moe::H / 8, 256>>>(dd, dIds, dW, dEh, dShc, dShs, dSgu, 2 * moe::F, dSg, dOut, moe::H);
    check(M == 2 ? "M-token" : M == 3 ? "M=3" : "M=8", M);
    {   // gateup_m with the shared expert inside (no split): 2 waves per block must match 4 bit for bit (eh and sgu)
        std::vector<int8_t> sc((size_t)2 * moe::F * moe::H);
        std::vector<__half> ss((size_t)2 * moe::F * (moe::H / 64));
        std::mt19937 r2(7);
        for (auto& v : sc) v = (int8_t)((int)(r2() % 255) - 127);
        for (auto& v : ss) v = __float2half(1e-3f * (1 + r2() % 8));
        int8_t* gShc = dalloc<int8_t>(sc.size());
        __half* gShs = dalloc<__half>(ss.size());
        HC(hipMemcpy(gShc, sc.data(), sc.size(), hipMemcpyHostToDevice));
        HC(hipMemcpy(gShs, ss.data(), ss.size() * 2, hipMemcpyHostToDevice));
        auto run = [&](auto WC, auto RC) {
            constexpr int W = decltype(WC)::value, R = decltype(RC)::value;
            HC(hipMemset(dSgu, 0, (size_t)M * 2 * moe::F * 4));
            HC(hipMemset(dEh, 0, (size_t)M * 8 * moe::F * 2));
            moe2::gateup_m<M, FU, R, false, W, FG><<<8 * M * (moe::F / (W * R)) + moe2::GUM_SH_BLOCKS<W>, 32 * W>>>(
                dg, du, dIds, dX, moe::H, dEh, gShc, gShs, dSgu, 2 * moe::F);
            HC(hipDeviceSynchronize());
            std::vector<uint16_t> eh((size_t)M * 8 * moe::F);
            std::vector<float> sg((size_t)M * 2 * moe::F);
            HC(hipMemcpy(eh.data(), dEh, eh.size() * 2, hipMemcpyDeviceToHost));
            HC(hipMemcpy(sg.data(), dSgu, sg.size() * 4, hipMemcpyDeviceToHost));
            return std::make_pair(eh, sg);
        };
        using I1 = std::integral_constant<int, 1>;
        using I2 = std::integral_constant<int, 2>;
        using I4 = std::integral_constant<int, 4>;
        const auto a4 = run(I4{}, I1{});
        double nz = 0;
        for (float v : a4.second) nz += v != 0.f;
        // 2 waves = 64 threads: at M = 8 exactly 8M (expert_union's limit before its strided loop); R = 2 rows per wave
        const std::pair<const char*, decltype(a4)> vs[] = {{"2 waves", run(I2{}, I1{})}, {"4 waves R=2", run(I4{}, I2{})}};
        for (const auto& [what, b] : vs) {
            const bool same = a4.first == b.first && a4.second == b.second && nz > a4.second.size() / 2;
            size_t deh = 0, dsg = 0;
            for (size_t i = 0; i < a4.first.size(); ++i) deh += a4.first[i] != b.first[i];
            for (size_t i = 0; i < a4.second.size(); ++i) dsg += a4.second[i] != b.second[i];
            printf("moe2 M=%d    %-18s: %s vs 4 waves (shared expert in): %s (eh diff %zu, sgu diff %zu, sgu nonzero %.0f/%zu)\n",
                   M, name, what, same ? "PASS" : "FAIL", deh, dsg, nz, a4.second.size());
            if (!same) exit(1);
        }
        HC(hipFree(gShc)); HC(hipFree(gShs));
    }
    free_ew(dg); free_ew(du); free_ew(dd);
    HC(hipFree(dX)); HC(hipFree(dW)); HC(hipFree(dOut)); HC(hipFree(dSgu)); HC(hipFree(dSg)); HC(hipFree(dIds));
    HC(hipFree(dShc)); HC(hipFree(dShs)); HC(hipFree(dEh));
}

template <int FG, int FU, int FD>
static void test_format(const char* name) {
    const int E = 8, M = 40;
    std::mt19937 rng(100 + FG * 10 + FU * 3 + FD);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> edist(0, E - 1);

    HostEW hg = make_ew(FG, E, moe::F, moe::H, 1001 + FG);
    HostEW hu = make_ew(FU, E, moe::F, moe::H, 2002 + FU);
    HostEW hd = make_ew(FD, E, moe::H, moe::F, 3003 + FD);
    moe2::EW dg = upload_ew(hg), du = upload_ew(hu), dd = upload_ew(hd);

    std::vector<float> hX((size_t)M * moe::H), hSh((size_t)M * moe::H), hW(M * 8), hSg(M);
    std::vector<int> hIds(M * 8);
    for (auto& v : hX) v = xdist(rng);
    for (auto& v : hSh) v = xdist(rng);
    for (auto& v : hSg) v = xdist(rng);
    for (int m = 0; m < M; ++m)
        for (int s = 0; s < 8; ++s) { hIds[m * 8 + s] = edist(rng); hW[m * 8 + s] = 0.05f + 0.05f * s; }

    // CPU reference
    std::vector<double> ref((size_t)M * moe::H, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < moe::H; ++c) ref[(size_t)m * moe::H + c] = (double)hSg[m] * hSh[(size_t)m * moe::H + c];
        for (int s = 0; s < 8; ++s) {
            int e = hIds[m * 8 + s];
            double wt = hW[m * 8 + s];
            std::vector<double> eh(moe::F);
            for (int f = 0; f < moe::F; ++f) {
                double g = 0, u = 0;
                const float* gr = &hg.ref[((size_t)e * moe::F + f) * moe::H];
                const float* ur = &hu.ref[((size_t)e * moe::F + f) * moe::H];
                const float* xr = &hX[(size_t)m * moe::H];
                for (int k = 0; k < moe::H; ++k) { g += gr[k] * xr[k]; u += ur[k] * xr[k]; }
                eh[f] = (g / (1.0 + exp(-g))) * u;
            }
            for (int c = 0; c < moe::H; ++c) {
                double a = 0;
                const float* dr = &hd.ref[((size_t)e * moe::H + c) * moe::F];
                for (int f = 0; f < moe::F; ++f) a += dr[f] * eh[f];
                ref[(size_t)m * moe::H + c] += a * wt;
            }
        }
    }

    float *dX = dalloc<float>((size_t)M * moe::H), *dSh = dalloc<float>((size_t)M * moe::H);
    float *dW = dalloc<float>(M * 8), *dSg = dalloc<float>(M), *dBlk = dalloc<float>((size_t)M * moe::H);
    int *dIds = dalloc<int>(M * 8), *dTok = dalloc<int>(M * 8), *dSlot = dalloc<int>(M * 8), *dNT = dalloc<int>(1);
    float *dSW = dalloc<float>(M * 8);
    const int max_tiles = (M * 8 + 63) / 64 + 256;
    pf::MoETile* dTiles = dalloc<pf::MoETile>(max_tiles);
    __half *dEh = dalloc<__half>((size_t)M * 8 * moe::F), *dMy = dalloc<__half>((size_t)M * 8 * moe::H);

    HC(hipMemcpy(dX, hX.data(), (size_t)M * moe::H * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dSh, hSh.data(), (size_t)M * moe::H * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dW, hW.data(), M * 8 * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dSg, hSg.data(), M * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dIds, hIds.data(), M * 8 * 4, hipMemcpyHostToDevice));

    pf::bucket_experts_pf<><<<1, 256>>>(M, dIds, dW, dTok, dSlot, dSW, dTiles, dNT);
    pf::moe_gateup_pf<FG, FU><<<dim3(moe::F / 32, max_tiles), 256>>>(dg, du, dX, moe::H, dTok, dTiles, dNT, dEh);
    pf::moe_down_pf<FD><<<dim3(moe::H / 128, max_tiles), 256>>>(dd, dEh, dTok, dSlot, dSW, dTiles, dNT, dMy);
    pf::moe_reduce_pf<<<dim3(moe::H / 256, M), 256>>>(dMy, dSh, moe::H, dSg, dBlk);
    HC(hipDeviceSynchronize());

    std::vector<float> hOut((size_t)M * moe::H);
    HC(hipMemcpy(hOut.data(), dBlk, (size_t)M * moe::H * 4, hipMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (size_t i = 0; i < hOut.size(); ++i) {
        double d = (double)hOut[i] - ref[i];
        num += d * d; den += ref[i] * ref[i];
    }
    double rel = sqrt(num / (den + 1e-18));
    printf("moe_pf %-18s (M=%d): rel_err=%.2e %s\n", name, M, rel, rel < 5e-3 ? "PASS" : "FAIL");
    if (rel >= 5e-3) exit(1);

    free_ew(dg); free_ew(du); free_ew(dd);
    HC(hipFree(dX)); HC(hipFree(dSh)); HC(hipFree(dW)); HC(hipFree(dSg)); HC(hipFree(dBlk));
    HC(hipFree(dIds)); HC(hipFree(dTok)); HC(hipFree(dSlot)); HC(hipFree(dNT));
    HC(hipFree(dSW)); HC(hipFree(dTiles)); HC(hipFree(dEh)); HC(hipFree(dMy));
}

template <int FG, int FU, int FD>
static void bench_moe(const char* name, int E, int M) {
    // Realistic MoE tile density benchmark
    std::mt19937 rng(777 + M);
    std::uniform_int_distribution<int> edist(0, E - 1);
    HostEW hg = make_ew(FG, E, moe::F, moe::H, 11);
    HostEW hu = make_ew(FU, E, moe::F, moe::H, 22);
    HostEW hd = make_ew(FD, E, moe::H, moe::F, 33);
    moe2::EW dg = upload_ew(hg), du = upload_ew(hu), dd = upload_ew(hd);

    std::vector<int> hIds(M * 8);
    std::vector<float> hW(M * 8, 0.125f);
    for (auto& id : hIds) id = edist(rng);

    float *dX = dalloc<float>((size_t)M * moe::H), *dW = dalloc<float>(M * 8), *dSW = dalloc<float>(M * 8);
    int *dIds = dalloc<int>(M * 8), *dTok = dalloc<int>(M * 8), *dSlot = dalloc<int>(M * 8), *dNT = dalloc<int>(1);
    const int max_tiles = (M * 8 + 63) / 64 + 256;
    pf::MoETile* dTiles = dalloc<pf::MoETile>(max_tiles);
    __half *dEh = dalloc<__half>((size_t)M * 8 * moe::F), *dMy = dalloc<__half>((size_t)M * 8 * moe::H);
    HC(hipMemset(dX, 0, (size_t)M * moe::H * 4));
    HC(hipMemcpy(dIds, hIds.data(), M * 8 * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dW, hW.data(), M * 8 * 4, hipMemcpyHostToDevice));
    pf::bucket_experts_pf<><<<1, 256>>>(M, dIds, dW, dTok, dSlot, dSW, dTiles, dNT);
    HC(hipDeviceSynchronize());

    hipEvent_t t0, t1, t2; HC(hipEventCreate(&t0)); HC(hipEventCreate(&t1)); HC(hipEventCreate(&t2));
    for (int i = 0; i < 5; ++i) {
        pf::moe_gateup_pf<FG, FU><<<dim3(moe::F / 32, max_tiles), 256>>>(dg, du, dX, moe::H, dTok, dTiles, dNT, dEh);
        pf::moe_down_pf<FD><<<dim3(moe::H / 128, max_tiles), 256>>>(dd, dEh, dTok, dSlot, dSW, dTiles, dNT, dMy);
    }
    HC(hipDeviceSynchronize());
    constexpr int ITERS = 50;
    HC(hipEventRecord(t0));
    for (int i = 0; i < ITERS; ++i)
        pf::moe_gateup_pf<FG, FU><<<dim3(moe::F / 32, max_tiles), 256>>>(dg, du, dX, moe::H, dTok, dTiles, dNT, dEh);
    HC(hipEventRecord(t1));
    for (int i = 0; i < ITERS; ++i)
        pf::moe_down_pf<FD><<<dim3(moe::H / 128, max_tiles), 256>>>(dd, dEh, dTok, dSlot, dSW, dTiles, dNT, dMy);
    HC(hipEventRecord(t2)); HC(hipEventSynchronize(t2));
    float ms_gu = 0, ms_dn = 0;
    HC(hipEventElapsedTime(&ms_gu, t0, t1));
    HC(hipEventElapsedTime(&ms_dn, t1, t2));
    double gu_us = ms_gu * 1000.0 / ITERS, dn_us = ms_dn * 1000.0 / ITERS;
    double gu_tf = (2.0 * 2.0 * (double)M * 8 * moe::F * moe::H) / (gu_us * 1e6);
    double dn_tf = (2.0 * (double)M * 8 * moe::H * moe::F) / (dn_us * 1e6);
    printf("bench moe_pf %-6s (E=%d M=%d): gateup=%.1f us (%.1f TF)  down=%.1f us (%.1f TF)  total=%.1f us\n",
           name, E, M, gu_us, gu_tf, dn_us, dn_tf, gu_us + dn_us);

    HC(hipEventDestroy(t0)); HC(hipEventDestroy(t1)); HC(hipEventDestroy(t2));
    free_ew(dg); free_ew(du); free_ew(dd);
    HC(hipFree(dX)); HC(hipFree(dW)); HC(hipFree(dSW));
    HC(hipFree(dIds)); HC(hipFree(dTok)); HC(hipFree(dSlot)); HC(hipFree(dNT));
    HC(hipFree(dTiles)); HC(hipFree(dEh)); HC(hipFree(dMy));
}


// BM=128 kernels (fp16 X, 128-token tiles) vs the BM=64 ones (f32 X): eh and moe_y must be bit-identical; then time both.
template <int FG, int FU, int FD>
static void bench_moe128(const char* name, int E, int M) {
    std::mt19937 rng(999 + M);
    std::uniform_int_distribution<int> edist(0, E - 1);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    HostEW hg = make_ew(FG, E, moe::F, moe::H, 11);
    HostEW hu = make_ew(FU, E, moe::F, moe::H, 22);
    HostEW hd = make_ew(FD, E, moe::H, moe::F, 33);
    moe2::EW dg = upload_ew(hg), du = upload_ew(hu), dd = upload_ew(hd);
    std::vector<int> hIds(M * 8);
    std::vector<float> hW(M * 8), hX((size_t)M * moe::H);
    for (auto& id : hIds) id = edist(rng);
    for (auto& w : hW) w = 0.05f + 0.1f * (rng() % 8);
    for (auto& x : hX) x = xdist(rng);
    std::vector<__half> hXh(hX.size());
    for (size_t i = 0; i < hX.size(); ++i) hXh[i] = __float2half(hX[i]);
    float *dX = dalloc<float>(hX.size()), *dW = dalloc<float>(M * 8), *dSW = dalloc<float>(M * 8);
    _Float16* dXh = dalloc<_Float16>(hX.size());
    int *dIds = dalloc<int>(M * 8), *dTok = dalloc<int>(M * 8), *dSlot = dalloc<int>(M * 8), *dNT = dalloc<int>(1);
    int *dTok2 = dalloc<int>(M * 8), *dSlot2 = dalloc<int>(M * 8), *dNT2 = dalloc<int>(1);
    float* dSW2 = dalloc<float>(M * 8);
    const int max_tiles = (M * 8 + 63) / 64 + 256;
    pf::MoETile *dTiles = dalloc<pf::MoETile>(max_tiles), *dTiles2 = dalloc<pf::MoETile>(max_tiles);
    __half *dEh = dalloc<__half>((size_t)M * 8 * moe::F), *dMy = dalloc<__half>((size_t)M * 8 * moe::H);
    __half *dEh2 = dalloc<__half>((size_t)M * 8 * moe::F), *dMy2 = dalloc<__half>((size_t)M * 8 * moe::H);
    HC(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dXh, hXh.data(), hX.size() * 2, hipMemcpyHostToDevice));
    HC(hipMemcpy(dIds, hIds.data(), M * 8 * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dW, hW.data(), M * 8 * 4, hipMemcpyHostToDevice));
    pf::bucket_experts_pf<64><<<1, 256>>>(M, dIds, dW, dTok, dSlot, dSW, dTiles, dNT);
    pf::bucket_experts_pf<128><<<1, 256>>>(M, dIds, dW, dTok2, dSlot2, dSW2, dTiles2, dNT2);
    auto run64 = [&]() {
        pf::moe_gateup_pf<FG, FU><<<dim3(moe::F / 32, max_tiles), 256>>>(dg, du, dX, moe::H, dTok, dTiles, dNT, dEh);
        pf::moe_down_pf<FD><<<dim3(moe::H / 128, max_tiles), 256>>>(dd, dEh, dTok, dSlot, dSW, dTiles, dNT, dMy);
    };
    auto gu128 = [&]() {
        pf::moe_gateup_pf128<FG, FU><<<dim3(moe::F / 64, max_tiles), 256>>>(dg, du, dXh, moe::H, dTok2, dTiles2, dNT2, dEh2);
    };
    auto dn128 = [&]() {
        pf::moe_down_pf128<FD><<<dim3(moe::H / 128, max_tiles), 256>>>(dd, dEh2, dTok2, dSlot2, dSW2, dTiles2, dNT2, dMy2);
    };
    run64(); gu128(); dn128();
    HC(hipDeviceSynchronize());
    // eh rows are in sorted order (which differs between the two bucketings): compare moe_y (indexed by token, slot)
    std::vector<uint16_t> y1((size_t)M * 8 * moe::H), y2(y1.size());
    HC(hipMemcpy(y1.data(), dMy, y1.size() * 2, hipMemcpyDeviceToHost));
    HC(hipMemcpy(y2.data(), dMy2, y2.size() * 2, hipMemcpyDeviceToHost));
    size_t nd = 0;
    for (size_t i = 0; i < y1.size(); ++i) nd += y1[i] != y2[i];
    printf("moe_pf128 %-8s (E=%d M=%d): moe_y vs BM=64: %s (%zu of %zu differ)\n", name, E, M, nd ? "FAIL" : "PASS", nd, y1.size());
    hipEvent_t t0, t1; HC(hipEventCreate(&t0)); HC(hipEventCreate(&t1));
    auto timeit = [&](auto f) {
        for (int i = 0; i < 3; ++i) f();
        HC(hipEventRecord(t0));
        for (int i = 0; i < 20; ++i) f();
        HC(hipEventRecord(t1)); HC(hipEventSynchronize(t1));
        float ms; HC(hipEventElapsedTime(&ms, t0, t1));
        return ms * 1000.0 / 20;
    };
    const double g64 = timeit([&]() { pf::moe_gateup_pf<FG, FU><<<dim3(moe::F / 32, max_tiles), 256>>>(dg, du, dX, moe::H, dTok, dTiles, dNT, dEh); });
    const double d64 = timeit([&]() { pf::moe_down_pf<FD><<<dim3(moe::H / 128, max_tiles), 256>>>(dd, dEh, dTok, dSlot, dSW, dTiles, dNT, dMy); });
    const double g128 = timeit(gu128), d128 = timeit(dn128);
    const double gf = 2.0 * 2.0 * (double)M * 8 * moe::F * moe::H, df = 2.0 * (double)M * 8 * moe::H * moe::F;
    printf("  gateup BM64 %.1f us (%.1f TF) BM128 %.1f us (%.1f TF) | down BM64 %.1f us (%.1f TF) BM128 %.1f us (%.1f TF)\n",
           g64, gf / g64 / 1e6, g128, gf / g128 / 1e6, d64, df / d64 / 1e6, d128, df / d128 / 1e6);
    if (nd) exit(1);
}

template <int G>
__global__ void __launch_bounds__(32) test_iq5k_unpack_kernel(moe2::EW w, int K, _Float16* out) {
    if constexpr (pf::pf_needs_iq5_table<moe2::FI5K>) { moe2::iq5_fill(); __syncthreads(); }
    if (threadIdx.x != 0) return;
    pf::IQ5KPlaneCache<G> cache{};
    for (int g = 0; g < K / 32; ++g) {
        const auto pw = pf::prefetch_pf_cached<moe2::FI5K, 512, G>(w, 0, g, cache);
        pf::dequant32_pref_to_f16<moe2::FI5K, 512>(pw, g, out + g * 32);
    }
}

static void test_iq5k_direct_unpack() {
    static const int grid[32] = {
        -126, -114, -103, -92, -83, -74, -65, -57,
         -50,  -43,  -36, -30, -24, -18, -12,  -6,
          -1,    5,   11,  17,  23,  29,  36,  43,
          51,   59,   68,  77,  87,  97, 109, 121
    };
    const uint32_t hbs[] = {0x00000000u, 0xffffffffu, 0xaaaaaaaau, 0x55555555u, 0x01234567u, 0x89abcdefu};
    constexpr int K = 512; // 2 superblocks x 8 groups = 16 groups
    std::mt19937 rng(2028);
    for (uint32_t hb_pat : hbs) {
        HostEW hw;
        hw.fmt = moe2::FI5K; hw.E = 1; hw.N = 1; hw.K = K;
        hw.c.resize(K / 2);
        hw.hb.resize(K / 8);
        hw.hd.resize((K / 256) * 16);
        hw.ref.resize(K);
        // Pack sequential indices 0..15 into nibbles and asymmetric hb patterns
        for (int i = 0; i < K / 2; ++i)
            hw.c[i] = (uint8_t)(((2 * i) & 15) | (((2 * i + 1) & 15) << 4));
        for (int g = 0; g < K / 32; ++g)
            std::memcpy(&hw.hb[g * 4], &hb_pat, 4);
        for (int sb = 0; sb < K / 256; ++sb) {
            uint8_t* h = &hw.hd[sb * 16];
            const __half dh = __float2half(sb == 0 ? 0.002f : 0.0035f);
            std::memcpy(h, &dh, 2);
            const uint16_t extra = sb == 0 ? 0x5a3cu : 0xa5c3u;
            std::memcpy(h + 2, &extra, 2);
            for (int j = 0; j < 16; ++j) {
                const int sc = (sb * 16 + j * 4) & 63; // spans signed scales [-32, +31]
                const int low4 = sc & 15, hi2 = (sc >> 4) & 3;
                if (j % 2 == 0) h[8 + j / 2] = (uint8_t)low4;
                else h[8 + j / 2] |= (uint8_t)(low4 << 4);
                h[4 + j / 4] = (uint8_t)((h[4 + j / 4] & ~(3u << (2 * (j & 3)))) | (hi2 << (2 * (j & 3))));
            }
        }
        for (int i = 0; i < K; ++i) {
            const int u = ((hw.c[i / 2] >> (4 * (i & 1))) & 15) | (((hw.hb[i / 8] >> (i & 7)) & 1) << 4);
            const uint8_t* h = &hw.hd[(i / 256) * 16];
            const int sb = (i % 256) / 16;
            __half dh; std::memcpy(&dh, h, 2);
            const int extra = h[2] | (h[3] << 8);
            const int sc = ((h[8 + sb / 2] >> (4 * (sb & 1))) & 15) | (((h[4 + sb / 4] >> (2 * (sb & 3))) & 3) << 4);
            hw.ref[i] = (float)(grid[u] + 2 * ((extra >> sb) & 1)) * __half2float(dh) * (float)(sc - 32);
        }
        moe2::EW dw = upload_ew(hw);
        _Float16* d_out = dalloc<_Float16>(K);
        std::vector<__half> h_out(K);
        for (int gmode = 0; gmode < 2; ++gmode) {
            if (gmode == 0) test_iq5k_unpack_kernel<2><<<1, 32>>>(dw, K, d_out);
            else            test_iq5k_unpack_kernel<4><<<1, 32>>>(dw, K, d_out);
            HC(hipDeviceSynchronize());
            HC(hipMemcpy(h_out.data(), d_out, K * 2, hipMemcpyDeviceToHost));
            for (int i = 0; i < K; ++i) {
                const float got = __half2float(h_out[i]);
                const float exp_f16 = __half2float(__float2half(hw.ref[i]));
                if (std::fabs(got - exp_f16) > 1e-3f * std::max(1.f, std::fabs(exp_f16))) {
                    fprintf(stderr, "IQ5_K direct unpack FAIL (G=%d hb=%08x i=%d): got=%g exp=%g\n",
                            gmode ? 4 : 2, hb_pat, i, got, exp_f16);
                    exit(1);
                }
            }
        }
        HC(hipFree(d_out));
        free_ew(dw);
    }
    printf("IQ5_K direct unpack (v_perm_b32+hdr_cache, 6 hb patterns, G=2&4, 2 superblocks): PASS\n");
}

int main(int argc, char** argv) {
    if (argc > 1) {   // test_moe_pf E M [M ...]: benchmark only (pack G formats and g5u5d5), e.g. 256 1024 8192 32768
        const int E = atoi(argv[1]);
        for (int i = 2; i < argc; ++i) {
            if (getenv("BM128")) {
                bench_moe128<moe2::FI5S, moe2::FI5S, moe2::FI5K>("IQ5KS/K", E, atoi(argv[i]));
                bench_moe128<moe2::FQ5, moe2::FQ5, moe2::FQ5>("g5u5d5", E, atoi(argv[i]));
                bench_moe128<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5", E, atoi(argv[i]));
                bench_moe128<moe2::FK5, moe2::FK5, moe2::FK5>("Q5_K", E, atoi(argv[i]));
                continue;
            }
            bench_moe<moe2::FI5S, moe2::FI5S, moe2::FI5K>("IQ5KS/K", E, atoi(argv[i]));
            bench_moe<moe2::FQ5, moe2::FQ5, moe2::FQ5>("g5u5d5", E, atoi(argv[i]));
        }
        return 0;
    }
    test_iq5k_direct_unpack();
    test_format<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5 (q4g32/q5g64)");
    test_format<moe2::FQ5, moe2::FQ5, moe2::FQ5>("g5u5d5 (q5g64)");
    test_format<moe2::FK4, moe2::FK4, moe2::FK4>("Q4_K");
    test_format<moe2::FK5, moe2::FK5, moe2::FK5>("Q5_K");
    test_format<moe2::FK6, moe2::FK6, moe2::FK6>("Q6_K");
    test_format<moe2::FI5S, moe2::FI5S, moe2::FI5S>("IQ5_KS");
    test_format<moe2::FI5K, moe2::FI5K, moe2::FI5K>("IQ5_K");
    test_format<moe2::FI5S, moe2::FI5S, moe2::FI5K>("IQ5_KS/IQ5_K dn");
    test_decode<moe2::FK5, moe2::FK5, moe2::FK5>("Q5_K");
    test_decode<moe2::FQ5, moe2::FQ5, moe2::FQ5>("q5g64");
    test_decode<moe2::FI5S, moe2::FI5S, moe2::FI5S>("IQ5_KS");
    test_decode<moe2::FI5K, moe2::FI5K, moe2::FI5K>("IQ5_K");
    test_decode<moe2::FI5S, moe2::FI5S, moe2::FI5K>("IQ5_KS/IQ5_K dn");
    test_decode<moe2::FI5K, moe2::FI5S, moe2::FI5K>("IQ5_K g/IQ5_KS u");
    test_decode<moe2::FI5S, moe2::FI5S, moe2::FI5K, 3>("IQ5_KS/IQ5_K dn");
    test_decode<moe2::FI5S, moe2::FI5S, moe2::FI5K, 8>("IQ5_KS/IQ5_K dn");
    test_decode<moe2::FK5, moe2::FK5, moe2::FK5, 8>("Q5_K");
    bench_moe<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5", 32, 128);
    bench_moe<moe2::FQ5, moe2::FQ5, moe2::FQ5>("g5u5d5", 32, 128);
    bench_moe<moe2::FK5, moe2::FK5, moe2::FK5>("Q5_K",   32, 128);
    bench_moe<moe2::FI5S, moe2::FI5S, moe2::FI5S>("IQ5_KS", 32, 128);
    bench_moe<moe2::FI5K, moe2::FI5K, moe2::FI5K>("IQ5_K", 32, 128);
    bench_moe<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5", 32, 512);
    // BM=128 kernels (fp16 X): bit-identical to the BM=64 path (which the f64 reference checks above)
    bench_moe128<moe2::FI5S, moe2::FI5S, moe2::FI5K>("IQ5KS/K", 16, 2048);
    bench_moe128<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5", 16, 2048);
    bench_moe128<moe2::FK6, moe2::FK6, moe2::FK6>("Q6_K", 16, 2048);
    return 0;
}
