#pragma once
#include "nano.h"

namespace scoria::nano {

// A single query normally has just 16 workgroups. Split QK over positions
// and AV over channels to occupy more CUs without splitting the FP32 sums.
constexpr int score_stride = 2048;
constexpr size_t attention_scratch_bytes = 16 * (score_stride + 1) * sizeof(float);

__global__ void attention_scores(const float* q, const float* k, int n,
                                 float* scores, const int* ids) {
    int j = blockIdx.x * 8 + threadIdx.x / 32;
    if (j >= n) return;
    int lane = threadIdx.x % 32, head = blockIdx.y;
    q += head * 256;
    k += (ids ? ids[j] : j) * 256;
    float sum = 0;
    #pragma unroll
    for (int d = lane; d < 256; d += 32) sum += q[d] * k[d];
    sum = wave_sum(sum) / 16.f;
    if (!lane) scores[head*score_stride+j] = sum;
}

__global__ void attention_softmax(float* scores, int n, float* denoms) {
    scores += blockIdx.x*score_stride;
    __shared__ float tmp[8];
    int t = threadIdx.x, wave = t/32, lane = t%32;
    float peak = -INFINITY;
    for (int j=t; j<n; j+=256) peak = fmaxf(peak,scores[j]);
    for (int d=16; d; d>>=1) peak = fmaxf(peak,__shfl_xor(peak,d,32));
    if (!lane) tmp[wave] = peak;
    __syncthreads();
    for (int i=0; i<8; ++i) peak = fmaxf(peak,tmp[i]);
    __syncthreads();
    float denom = 0;
    for (int j=t; j<n; j+=256) {
        float s = expf(scores[j]-peak);
        scores[j] = s;
        denom += s;
    }
    denom = wave_sum(denom);
    if (!lane) tmp[wave] = denom;
    __syncthreads();
    if (!t) {
        denom = 0;
        for (int i=0; i<8; ++i) denom += tmp[i];
        denoms[blockIdx.x] = denom;
    }
}

template<bool Gather>
__global__ void attention_values(const float* __restrict__ scores,
                                 const float* __restrict__ v, int n, float* y,
                                 const int* ids, const float* denoms) {
    int d = blockIdx.x*32 + threadIdx.x;
    scores += blockIdx.y*score_stride;
    float value = 0;
    int j = 0;
    // Unroll to overlap independent V loads but accumulate in key order.
    for (; j+15<n; j+=16) {
        #pragma unroll
        for (int i=0; i<16; ++i)
            value += scores[j+i] * v[(Gather ? ids[j+i] : j+i)*256+d];
    }
    for (; j<n; ++j) value += scores[j] * v[(Gather ? ids[j] : j)*256+d];
    y[blockIdx.y*256+d] = value / denoms[blockIdx.y];
}

// scratch must hold attention_scratch_bytes and n must be in [1,2048].
inline void split_attention(const float* q, const float* k, const float* v, int n,
                            float* y, const int* ids, float* scratch, hipStream_t st) {
    float* denoms = scratch + 16*score_stride;
    attention_scores<<<dim3((n+7)/8,16),256,0,st>>>(q,k,n,scratch,ids);
    attention_softmax<<<16,256,0,st>>>(scratch,n,denoms);
    if (ids) attention_values<true><<<dim3(8,16),32,0,st>>>(scratch,v,n,y,ids,denoms);
    else attention_values<false><<<dim3(8,16),32,0,st>>>(scratch,v,n,y,nullptr,denoms);
}

} // namespace scoria::nano
