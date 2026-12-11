// Synthetic unit test & microbenchmark for grouped MoE WMMA prefill kernels (moe_pf.h):
//   - Tests correctness of bucket_experts_pf + moe_gateup_pf + moe_down_pf + moe_reduce_pf
//     across FQ4/FQ5 (g4u5d5), FQ5/FQ5 (g5u5d5), FK4 (Q4_K), FK5 (Q5_K), and FK6 (Q6_K) vs f64 CPU reference.
//   - Microbenchmarks realistic 32-tok/expert tiles (same tile shape as C=1024 prefill).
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
    return w;
}
static void free_ew(const moe2::EW& w) {
    if (w.c) HC(hipFree((void*)w.c)); if (w.s) HC(hipFree((void*)w.s));
    if (w.hb) HC(hipFree((void*)w.hb)); if (w.hd) HC(hipFree((void*)w.hd));
    if (w.d) HC(hipFree((void*)w.d));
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

    pf::bucket_experts_pf<<<1, 256>>>(M, dIds, dW, dTok, dSlot, dSW, dTiles, dNT);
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
    pf::bucket_experts_pf<<<1, 256>>>(M, dIds, dW, dTok, dSlot, dSW, dTiles, dNT);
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

int main() {
    test_format<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5 (q4g32/q5g64)");
    test_format<moe2::FQ5, moe2::FQ5, moe2::FQ5>("g5u5d5 (q5g64)");
    test_format<moe2::FK4, moe2::FK4, moe2::FK4>("Q4_K");
    test_format<moe2::FK5, moe2::FK5, moe2::FK5>("Q5_K");
    test_format<moe2::FK6, moe2::FK6, moe2::FK6>("Q6_K");
    bench_moe<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5", 32, 128);
    bench_moe<moe2::FQ5, moe2::FQ5, moe2::FQ5>("g5u5d5", 32, 128);
    bench_moe<moe2::FK5, moe2::FK5, moe2::FK5>("Q5_K",   32, 128);
    bench_moe<moe2::FQ4, moe2::FQ5, moe2::FQ5>("g4u5d5", 32, 512);
    return 0;
}
