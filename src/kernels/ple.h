// PLE (hashed n-gram embedding) mix for one token, applied to the hc residual before layer 1's attention block.
// Host side gathers the 16 n-gram rows (q8_0, host RAM) -> emb[2048]; key = Wk . emb [8192], value = Wv . emb [2048].
// Per stream s (4 x 2048):
//   kn = rmsnorm(key_s)(1+wk), qn = rmsnorm(res_s)(1+wq), g = kn.qn / sqrt(2048), g = sign(g) sqrt(max(|g|, 1e-6))
//   gv_s = sigmoid(g) * value; gvn_s = rmsnorm(gv_s)(1+wc)
//   y = silu(sum_j cw[c][j] * gvn[t - (3-j)*3])   (causal depthwise conv, kernel 4, dilation 3; state = last 9)
//   res_s += gv_s + y
// grid 4 (streams), block 1024 (2 channels per thread).
#pragma once
#include <hip/hip_runtime.h>

namespace scoria::ple {

constexpr int NE = 2048, HC = 4, HD = NE * HC, KS = 4, DIL = 3, ST = (KS - 1) * DIL;  // state 9

__device__ __forceinline__ float bsum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o, 32);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
    return s;
}

// conv state layout: [HD][ST], oldest first (t-9 ... t-1)
__global__ void __launch_bounds__(1024) mix(const float* __restrict__ key, const float* __restrict__ value,
                                            float* __restrict__ res, const float* __restrict__ wk,
                                            const float* __restrict__ wq, const float* __restrict__ wc,
                                            const float* __restrict__ cw, float* __restrict__ state) {
    __shared__ float red[32];
    const int s = blockIdx.x, t = threadIdx.x;
    const int i0 = t * 2;
    const int c0 = s * NE + i0;
    float k[2], r[2], v[2];
    for (int j = 0; j < 2; ++j) { k[j] = key[c0 + j]; r[j] = res[c0 + j]; v[j] = value[i0 + j]; }
    const float kk = bsum(k[0] * k[0] + k[1] * k[1], red);
    const float rr = bsum(r[0] * r[0] + r[1] * r[1], red);
    const float vv = bsum(v[0] * v[0] + v[1] * v[1], red);
    const float kr = rsqrtf(kk / NE + 1e-6f), rq = rsqrtf(rr / NE + 1e-6f);
    float dot = 0.f;
    for (int j = 0; j < 2; ++j) dot += k[j] * kr * (1.f + wk[c0 + j]) * r[j] * rq * (1.f + wq[c0 + j]);
    float g = bsum(dot, red) * rsqrtf((float)NE);
    g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sg = 1.f / (1.f + __expf(-g));
    const float gr = rsqrtf(sg * sg * vv / NE + 1e-6f);  // rms of gv_s = |sg| * rms(value)
    for (int j = 0; j < 2; ++j) {
        const int c = c0 + j;
        const float gv = sg * v[j];
        const float gvn = gv * gr * (1.f + wc[c]);
        float* st = state + (size_t)c * ST;
        // taps: cw[c][0] -> t-9, cw[c][1] -> t-6, cw[c][2] -> t-3, cw[c][3] -> t
        const float a = cw[c * KS + 0] * st[0] + cw[c * KS + 1] * st[3] + cw[c * KS + 2] * st[6] + cw[c * KS + 3] * gvn;
        const float y = a / (1.f + __expf(-a));
#pragma unroll
        for (int q = 0; q < ST - 1; ++q) st[q] = st[q + 1];
        st[ST - 1] = gvn;
        res[c] = r[j] + gv + y;
    }
}

}  // namespace scoria::ple
