// hipcc -O3 --offload-arch=gfx1100 -Isrc bench/glimmer_attention.hip -lamdhip64 -o /tmp/glimmer-attn
#include "kernels/glimmer.h"
#include <vector>
#include <random>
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
}
