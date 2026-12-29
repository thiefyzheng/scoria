// hipcc -O3 --offload-arch=gfx1100 -Isrc bench/glimmer_attention.hip -lamdhip64 -o /tmp/glimmer-attn
#include "kernels/glimmer.h"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace scoria::glimmer;
#define CHECK(expr) do { auto err = (expr); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(err)); exit(1); } } while (0)

template<class T> T* buffer(size_t n, bool init = false) {
    T* p;
    CHECK(hipMalloc(&p, n * sizeof(T)));
    if (init) {
        static std::mt19937 rng(42);
        std::vector<T> host(n);
        for (auto& x : host) x = std::uniform_real_distribution<float>(-1, 1)(rng);
        CHECK(hipMemcpy(p, host.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    return p;
}

int main() {
    constexpr int H=32, K=2, D=128, Q=H*D, S=2*(H+K)*D, cap=32768;
    auto q=buffer<float>(16*Q,true), gate=buffer<float>(16*S,true);
    auto k=buffer<__half>(cap*K*D,true), v=buffer<__half>(cap*K*D,true);
    auto m=buffer<float>(32*H), l=buffer<float>(32*H), o=buffer<float>(32*Q);
    auto y=buffer<float>(16*Q);
    hipEvent_t start, stop;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    for (int len : {2048,8192,32768}) for (int rows : {1,4,8,16}) {
        int splits=std::min(32/rows,len/256), pos=len-rows;
        float scale=1.f/sqrtf(D);
        auto run = [&](bool split) {
            if (split) {
                gqa_decode_splitk<<<dim3(H,splits,rows),D>>>(q,k,v,m,l,o,H,K,D,pos,2048,cap,false,scale,splits);
                gqa_decode_reduce<<<dim3(H,rows),D>>>(m,l,o,gate,y,H,K,D,splits);
            } else {
                gqa_attn_gated<<<dim3(H,rows),D>>>(q,k,v,gate,S,y,H,K,D,pos,2048,cap,false,scale);
            }
        };
        std::vector<float> ref(rows*Q), out(rows*Q);
        float us[2];
        for (int i : {0,1}) {
            run(i);
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(i ? out.data() : ref.data(),y,rows*Q*sizeof(float),hipMemcpyDeviceToHost));
            CHECK(hipEventRecord(start));
            for (int j=0;j<20;++j) run(i);
            CHECK(hipEventRecord(stop));
            CHECK(hipEventSynchronize(stop));
            CHECK(hipEventElapsedTime(&us[i],start,stop));
            us[i]*=50;
        }
        float error=0;
        for (int j=0;j<rows*Q;++j) {
            float diff=fabsf(ref[j]-out[j]);
            if (!(diff<1e-5f)) { fprintf(stderr,"mismatch at %d: %g\n",j,diff); return 1; }
            error=std::max(error,diff);
        }
        printf("len=%d rows=%d baseline=%.2fus split=%.2fus max_abs=%g\n",len,rows,us[0],us[1],error);
    }

    // Prefill WMMA microbenchmark (baseline vs BQT=1/2 x 2-pass/1-pass)
    constexpr int maxM = 512, swa = 2048, pf_cap = 9216;
    auto qp = buffer<float>(maxM * Q, true);
    auto gp = buffer<float>(maxM * S, true);
    auto kp = buffer<__half>(pf_cap * K * D, true);
    auto vp = buffer<__half>(pf_cap * K * D, true);
    auto yp = buffer<float>(maxM * Q);
    printf("\n--- Prefill attention (SWA=2048 and Global) ---\n");
    for (bool is_swa : {true, false}) {
        for (int M : {128, 256, 512}) {
            for (int pos0 : {0, 2048, 4096, 7936}) {
                if (pos0 + M > pf_cap) continue;
                const float scale = 1.f / sqrtf(D);
                std::vector<float> ref(M * Q), out(M * Q);
                auto bench = [&](int mode, float& us, float& max_err) {
                    auto call = [&]() {
                        if (mode == 0) gqa_attn_gated<<<dim3(H, M), D>>>(qp, kp, vp, gp, S, yp, H, K, D, pos0, swa, pf_cap, is_swa, scale);
                        else if (mode == 1) gqa_attn_pf_wmma<1, false><<<dim3(K, M), D>>>(qp, kp, vp, gp, S, yp, H, K, D, pos0, swa, pf_cap, is_swa, scale, M);
                        else if (mode == 2) gqa_attn_pf_wmma<1, true><<<dim3(K, M), D>>>(qp, kp, vp, gp, S, yp, H, K, D, pos0, swa, pf_cap, is_swa, scale, M);
                        else if (mode == 3) gqa_attn_pf_wmma<2, false><<<dim3(K, (M + 1) / 2), D>>>(qp, kp, vp, gp, S, yp, H, K, D, pos0, swa, pf_cap, is_swa, scale, M);
                        else gqa_attn_pf_wmma<2, true><<<dim3(K, (M + 1) / 2), D>>>(qp, kp, vp, gp, S, yp, H, K, D, pos0, swa, pf_cap, is_swa, scale, M);
                    };
                    call();
                    CHECK(hipGetLastError());
                    CHECK(hipMemcpy((mode == 0 ? ref : out).data(), yp, M * Q * sizeof(float), hipMemcpyDeviceToHost));
                    max_err = 0.f;
                    if (mode > 0) {
                        for (int j = 0; j < M * Q; ++j) {
                            float d = fabsf(ref[j] - out[j]);
                            if (!std::isfinite(out[j]) || d > 1e-2f) {
                                fprintf(stderr, "PF mismatch mode=%d swa=%d M=%d pos0=%d j=%d: ref=%g out=%g\n",
                                        mode, is_swa, M, pos0, j, ref[j], out[j]);
                                exit(1);
                            }
                            if (d > max_err) max_err = d;
                        }
                    }
                    CHECK(hipEventRecord(start));
                    for (int j = 0; j < 10; ++j) call();
                    CHECK(hipEventRecord(stop));
                    CHECK(hipEventSynchronize(stop));
                    float ms = 0.f;
                    CHECK(hipEventElapsedTime(&ms, start, stop));
                    us = ms * 100.f;
                };
                float t[5], e[5];
                for (int mode = 0; mode < 5; ++mode) bench(mode, t[mode], e[mode]);
                printf("swa=%d M=%3d pos0=%4d | base=%7.1fus | b1_2p=%6.1fus b1_1p=%6.1fus b2_2p=%6.1fus b2_1p=%6.1fus | err=%.4g\n",
                       is_swa, M, pos0, t[0], t[1], t[2], t[3], t[4], std::max({e[1], e[2], e[3], e[4]}));
            }
        }
    }
}
