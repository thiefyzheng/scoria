// Cold-cache timing of the decode MoE kernels (moe2::gateup routed blocks, moe2::down) for whatever expert formats a
// pack uses: all 40 layers' experts resident, every iteration walks layers 0..39 with fresh random top-8 ids, so no
// expert is MALL-hot (as in real decode). The shared expert is zeros (down still reads it, as in the engine).
// usage: moe2_cold PACK [reps] [layers]   (fewer layers: still cold, for when the GPU is shared)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <random>
#include <set>
#include <cstring>
#include <type_traits>
#include <string>
#include <vector>
#include "kernels/moe2.h"
#include "pack.h"
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
using namespace scoria;

static int fmt_of(const Tensor& t) {
    if (t.enc == "q4g32") return moe2::FQ4;
    if (t.enc == "q5g64") return moe2::FQ5;
    if (t.enc == "q4k") return moe2::FK4;
    if (t.enc == "q5k") return moe2::FK5;
    if (t.enc == "q6k") return moe2::FK6;
    if (t.enc == "iq5k") return moe2::FI5K;
    if (t.enc == "iq5ks") return moe2::FI5S;
    fprintf(stderr, "%s: unsupported %s\n", t.name.c_str(), t.enc.c_str()); exit(1);
}

// as Model's ew(): view of tensor t (separate gate / up / down tensors only)
static moe2::EW ew_of(const Tensor& t, int stride) {
    const int f = fmt_of(t), K = (int)t.shape.back();
    moe2::EW v{(const uint8_t*)t.part("codes").dev, nullptr, nullptr, stride};
    if (f == moe2::FQ5 || f == moe2::FK5 || f == moe2::FI5K || f == moe2::FI5S) v.hb = (const uint8_t*)t.part("hbits").dev;
    if (f == moe2::FK6) v.hb = (const uint8_t*)t.part("hbits").dev;
    if (f == moe2::FQ4 || f == moe2::FQ5) v.s = (const __half*)t.part("scales").dev;
    else v.hd = (const uint8_t*)t.part("hdr").dev;
    if (f == moe2::FI5S) v.rd = (const float*)t.part("rd").dev;
    if (f == moe2::FK6) v.d = (const __half*)t.part("d").dev;
    (void)K;
    return v;
}

static double bytes_per_expert(const Tensor& t) {
    double b = 0;
    for (const auto& kv : t.parts) b += (double)kv.second.bytes;
    return b / t.shape[0];
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: moe2_cold PACK [reps] [layers]\n"); return 2; }
    const int reps = argc > 2 ? atoi(argv[2]) : 3;
    const int L = argc > 3 ? atoi(argv[3]) : 40;
    Pack pk(argv[1]);
    pk.upload([L](const Tensor& t) {
        if (t.name.find("experts.") == std::string::npos || t.name.rfind("layers.", 0) != 0) return false;
        return atoi(t.name.c_str() + 7) < L;
    });
    struct LW { moe2::EW g, u, d; int gf, uf, df; };
    std::vector<LW> lw(L);
    double gu_b = 0, dn_b = 0;
    for (int l = 0; l < L; ++l) {
        const std::string P = "layers." + std::to_string(l) + ".mlp.experts.";
        const Tensor &g = pk.t(P + "gate_proj"), &u = pk.t(P + "up_proj"), &d = pk.t(P + "down_proj");
        lw[l] = {ew_of(g, moe::F), ew_of(u, moe::F), ew_of(d, moe::H), fmt_of(g), fmt_of(u), fmt_of(d)};
        gu_b += 8 * (bytes_per_expert(g) + bytes_per_expert(u)) / L;
        dn_b += 8 * bytes_per_expert(d) / L;
    }
    printf("IQ5_T16 %d; formats gate/up/down %d/%d/%d; per layer: gate+up %.2f MB, down %.2f MB (8 experts)\n",
           (int)SCORIA_IQ5_T16, lw[0].gf, lw[0].uf, lw[0].df, gu_b / 1e6, dn_b / 1e6);
    std::mt19937 rng(1);
    const int IT = 20;
    std::vector<int> ids_h(IT * L * 8);
    for (int i = 0; i < IT * L; ++i) {
        std::set<int> s; while (s.size() < 8) s.insert(rng() % 256);
        int j = 0; for (int e : s) ids_h[i * 8 + j++] = e;
    }
    int* ids; CK(hipMalloc(&ids, ids_h.size() * 4)); CK(hipMemcpy(ids, ids_h.data(), ids_h.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> xh(2048), wh(8, 0.125f);
    for (auto& v : xh) v = std::normal_distribution<float>()(rng);
    float *x, *wts, *sgu, *out, *sg; __half *h, *shs; int8_t* shc;
    CK(hipMalloc(&x, 2048 * 4)); CK(hipMemcpy(x, xh.data(), 2048 * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&wts, 32)); CK(hipMemcpy(wts, wh.data(), 32, hipMemcpyHostToDevice));
    CK(hipMalloc(&sgu, 1024 * 4)); CK(hipMemset(sgu, 0, 4096)); CK(hipMalloc(&out, 2048 * 4)); CK(hipMalloc(&sg, 4)); CK(hipMemset(sg, 0, 4));
    CK(hipMalloc(&h, 8 * 512 * 2)); CK(hipMemset(h, 0, 8 * 512 * 2));
    CK(hipMalloc(&shc, 2048 * 1024)); CK(hipMemset(shc, 0, 2048 * 1024));   // shared gate|up is 1024 x 2048
    CK(hipMalloc(&shs, 2048 * 32 * 2)); CK(hipMemset(shs, 0, 2048 * 32 * 2));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    auto run = [&](int mode) {   // 1 gateup, 2 down, 3 both
        for (int it = 0; it < IT; ++it)
            for (int l = 0; l < L; ++l) {
                const auto& w = lw[l];
                const int* id = ids + (it * L + l) * 8;
                if (mode & 1) moe2::gu_fmt(w.gf, w.uf, [&](auto G, auto U) {
                    moe2::gateup<moe2::GU_RPW, decltype(U)::value, decltype(G)::value><<<moe2::GU_BLOCKS, 128>>>(
                        w.g, w.u, id, x, h, shc, shs, sgu);
                });
                if (mode & 2) moe2::dn_fmt(w.df, [&](auto D) {
                    moe2::down<1, 8, decltype(D)::value><<<moe::H / 8, 256>>>(w.d, id, wts, h, shc, shs, sgu, sg, out);
                });
                if (mode & 4) moe2::dn_fmt(w.df, [&](auto D) {   // 2 rows per wave
                    moe2::down<2, 8, decltype(D)::value><<<moe::H / 16, 256>>>(w.d, id, wts, h, shc, shs, sgu, sg, out);
                });
            }
    };
    // M-token verify kernels (as Model's SC_MOE): gateup_m<M, U, GUR, no split, 4 waves, G> and down_m<M, D>
    const int TS = 12288;
    float *xm, *tmpm, *wm, *sgm, *outm; __half* ehm; int* idm;
    CK(hipMalloc(&xm, 8 * 2048 * 4)); CK(hipMemset(xm, 0, 8 * 2048 * 4));
    for (int t = 0; t < 8; ++t) {
        std::vector<float> xt(2048); for (auto& v : xt) v = std::normal_distribution<float>()(rng);
        CK(hipMemcpy(xm + t * 2048, xt.data(), 2048 * 4, hipMemcpyHostToDevice));
    }
    CK(hipMalloc(&tmpm, (size_t)8 * TS * 4)); CK(hipMemset(tmpm, 0, (size_t)8 * TS * 4));
    CK(hipMalloc(&wm, 64 * 4)); CK(hipMalloc(&sgm, 32)); CK(hipMemset(sgm, 0, 32)); CK(hipMalloc(&outm, 8 * 2048 * 4));
    { std::vector<float> w64(64, 0.125f); CK(hipMemcpy(wm, w64.data(), 256, hipMemcpyHostToDevice)); }
    CK(hipMalloc(&ehm, 8 * 8 * 512 * 2)); CK(hipMemset(ehm, 0, 8 * 8 * 512 * 2));
    CK(hipMalloc(&idm, IT * L * 8 * 8 * 4));
    {   // M tokens: each token its own random top-8
        std::vector<int> v(IT * L * 8 * 8);
        for (int i = 0; i < IT * L * 8; ++i) { std::set<int> s; while (s.size() < 8) s.insert(rng() % 256);
            int j = 0; for (int e : s) v[i * 8 + j++] = e; }
        if (const char* f = getenv("MOE_IDS")) {   // real routing: scoria-run SCORIA_IDS_DUMP batches [64 layers][64]
            std::vector<int> r; FILE* fp = fopen(f, "rb"); int x;
            while (fread(&x, 4, 1, fp) == 1) r.push_back(x);
            fclose(fp);
            const int nb = (int)(r.size() / 4096);
            for (int it = 0; it < IT; ++it) for (int l = 0; l < L; ++l)
                for (int j = 0; j < 64; ++j) v[(it * L + l) * 64 + j] = r[(size_t)(it % nb) * 4096 + l * 64 + j];
            printf("real routing from %s (%d batches)\n", f, nb);
        }
        CK(hipMemcpy(idm, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    }
    auto run_m = [&](auto MC, auto RC, bool gu, auto WC) {
        constexpr int M = decltype(MC)::value, R = decltype(RC)::value, W = decltype(WC)::value;
        for (int it = 0; it < IT; ++it)
            for (int l = 0; l < L; ++l) {
                const auto& w = lw[l];
                const int* id = idm + (it * L + l) * 64;
                if (gu) moe2::gu_fmt(w.gf, w.uf, [&](auto G, auto U) {
                    moe2::gateup_m<M, decltype(U)::value, R, false, W, decltype(G)::value>
                        <<<8 * M * (moe::F / (W * R)) + moe2::GUM_SH_BLOCKS<W>, 32 * W>>>(w.g, w.u, id, xm, 2048, ehm, shc, shs, tmpm, TS);
                });
                else moe2::dn_fmt(w.df, [&](auto D) {
                    moe2::down_m<M, decltype(D)::value><<<moe::H / 8, 256>>>(w.d, id, wm, ehm, shc, shs, tmpm, TS, sgm, outm, 2048);
                });
            }
    };
    auto time_m = [&](const char* name, auto MC, auto RC, bool gu, auto WC) {
        run_m(MC, RC, gu, WC); CK(hipDeviceSynchronize());
        CK(hipEventRecord(a)); run_m(MC, RC, gu, WC); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        printf("%-12s %6.2f us/layer\n", name, ms * 1000 / (IT * L));
    };
    using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>;
    using I3 = std::integral_constant<int, 3>; using I4 = std::integral_constant<int, 4>; using I8 = std::integral_constant<int, 8>;
    // bytes the M-token kernels must read: the union of the M tokens' experts (per layer), from the same ids
    auto union_mb = [&](int M, bool gu) {
        std::vector<int> v(IT * L * 64); CK(hipMemcpy(v.data(), idm, v.size() * 4, hipMemcpyDeviceToHost));
        double n = 0;
        for (int i = 0; i < IT * L; ++i) { std::set<int> s; for (int j = 0; j < 8 * M; ++j) s.insert(v[i * 64 + j]); n += s.size(); }
        return n / (IT * L) / 8 * (gu ? gu_b + 2048.0 * 1024 : dn_b + 2048.0 * 512);   // + the shared expert (int8)
    };
    auto time_bw = [&](const char* name, int M, auto MC, auto RC, bool gu, auto WC) {
        run_m(MC, RC, gu, WC); CK(hipDeviceSynchronize());
        CK(hipEventRecord(a)); run_m(MC, RC, gu, WC); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1000 / (IT * L), mb = union_mb(M, gu);
        printf("%-12s %6.2f us/layer  %5.2f MB  %5.0f GB/s\n", name, us, mb / 1e6, mb / us / 1e3);
    };
    // gateup_v<M, RPW, WPB>: timing + bitwise compare of h against gateup_m (last layer's iteration is what stays in ehm)
    auto run_v = [&](auto MC, auto PC, auto WC) {
        constexpr int M = decltype(MC)::value, RPW = decltype(PC)::value, W = decltype(WC)::value;
        for (int it = 0; it < IT; ++it)
            for (int l = 0; l < L; ++l) {
                const auto& w = lw[l];
                const int* id = idm + (it * L + l) * 64;
                moe2::gu_fmt(w.gf, w.uf, [&](auto G, auto U) {
                    moe2::gateup_v<M, decltype(U)::value, decltype(G)::value, RPW, W>
                        <<<8 * M * (moe::F / (W * RPW)) + moe2::GUM_SH_BLOCKS<W>, 32 * W>>>(w.g, w.u, id, xm, 2048, ehm, shc, shs, tmpm, TS);
                });
            }
    };
    auto time_v = [&](const char* name, int M, auto MC, auto PC, auto WC) {
        std::vector<__half> ref(8 * 8 * 512), got(8 * 8 * 512);
        CK(hipMemset(ehm, 0, 8 * 8 * 512 * 2));
        run_m(MC, std::integral_constant<int, 1>{}, true, std::integral_constant<int, 4>{}); CK(hipDeviceSynchronize());
        CK(hipMemcpy(ref.data(), ehm, ref.size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemset(ehm, 0, 8 * 8 * 512 * 2));
        run_v(MC, PC, WC); CK(hipDeviceSynchronize());
        CK(hipMemcpy(got.data(), ehm, got.size() * 2, hipMemcpyDeviceToHost));
        const bool same = !memcmp(ref.data(), got.data(), (size_t)M * 8 * 512 * 2);
        CK(hipEventRecord(a)); run_v(MC, PC, WC); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1000 / (IT * L), mb = union_mb(M, true);
        printf("%-12s %6.2f us/layer  %5.2f MB  %5.0f GB/s  %s\n", name, us, mb / 1e6, mb / us / 1e3, same ? "bit-identical" : "MISMATCH");
    };
    if (getenv("MOE_V")) {
        using I16 = std::integral_constant<int, 16>;
        for (int r = 0; r < reps; ++r) {
            time_bw("gu_m8 w2", 8, I8{}, I1{}, true, I2{});
            time_v("v8 p4 w8", 8, I8{}, I4{}, I8{});
            time_v("v8 p2 w8", 8, I8{}, I2{}, I8{});
            time_v("v8 p1 w8", 8, I8{}, I1{}, I8{});
            time_v("v8 p2 w4", 8, I8{}, I2{}, I4{});
            time_bw("gu_m4 w2", 4, I4{}, I1{}, true, I2{});
            time_v("v4 p4 w8", 4, I4{}, I4{}, I8{});
            time_v("v4 p2 w8", 4, I4{}, I2{}, I8{});
            time_v("v4 p1 w8", 4, I4{}, I1{}, I8{});
            time_v("v4 p2 w4", 4, I4{}, I2{}, I4{});
            time_bw("gu_m2", 2, I2{}, I1{}, true, I4{});
            time_v("v2 p2 w8", 2, I2{}, I2{}, I8{});
            time_v("v2 p1 w8", 2, I2{}, I1{}, I8{});
            time_v("v2 p2 w4", 2, I2{}, I2{}, I4{});
        }
        return 0;
    }
    if (getenv("MOE_M8")) {
        using I5 = std::integral_constant<int, 5>; using I6 = std::integral_constant<int, 6>; using I7 = std::integral_constant<int, 7>;
        for (int r = 0; r < reps; ++r) {
            time_bw("gu_m1", 1, I1{}, I1{}, true, I4{});
            time_bw("gu_m2", 2, I2{}, I1{}, true, I4{});
            time_bw("gu_m4", 4, I4{}, I1{}, true, I4{});
            time_bw("gu_m8", 8, I8{}, I1{}, true, I4{});
            time_bw("gu_m8 w8", 8, I8{}, I1{}, true, I8{});
            time_bw("gu_m8 w2", 8, I8{}, I1{}, true, I2{});
            time_bw("gu_m4 w2", 4, I4{}, I1{}, true, I2{});
            time_bw("gu_m8 r2", 8, I8{}, I2{}, true, I4{});
            time_bw("dn_m1", 1, I1{}, I1{}, false, I4{});
            time_bw("dn_m2", 2, I2{}, I1{}, false, I4{});
            time_bw("dn_m4", 4, I4{}, I1{}, false, I4{});
            time_bw("dn_m8", 8, I8{}, I1{}, false, I4{});
        }
        return 0;
    }
    for (int r = 0; r < reps; ++r) {
        time_m("gu_m2 r1", I2{}, I1{}, true, I4{});
        time_m("gu_m3 r2", I3{}, I2{}, true, I4{});
        time_m("gu_m3 r1", I3{}, I1{}, true, I4{});
        time_m("gu_m4 r2", I4{}, I2{}, true, I4{});
        time_m("gu_m4 r1", I4{}, I1{}, true, I4{});
        time_m("gu_m3 r1 w2", I3{}, I1{}, true, I2{});
        time_m("gu_m3 r1 w8", I3{}, I1{}, true, I8{});
        time_m("gu_m4 r1 w2", I4{}, I1{}, true, I2{});
        time_m("gu_m4 r1 w8", I4{}, I1{}, true, I8{});
        time_m("dn_m2", I2{}, I1{}, false, I4{});
        time_m("dn_m3", I3{}, I1{}, false, I4{});
        time_m("dn_m4", I4{}, I1{}, false, I4{});
    }
    for (int r = 0; r < reps; ++r)
        for (int mode : {1, 2, 4, 3}) {
            run(mode); CK(hipDeviceSynchronize());
            CK(hipEventRecord(a)); run(mode); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
            float ms; CK(hipEventElapsedTime(&ms, a, b));
            const double us = ms * 1000 / (IT * L);
            const double by = (mode & 1 ? gu_b : 0) + (mode & 6 ? dn_b + 2048.0 * 512 : 0);
            printf("%-7s %6.2f us/layer  %5.0f GB/s\n", mode == 1 ? "gateup" : mode == 2 ? "down" : mode == 4 ? "down2" : "both",
                   us, by / us / 1e3);
        }
    return 0;
}
