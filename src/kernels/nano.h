#pragma once
#include <hip/hip_runtime.h>

namespace scoria::nano {

__device__ inline float wave_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor(x, d, 32);
    return x;
}

__device__ inline float logistic(float x) { return 1.f / (1.f + expf(-x)); }

// History is time-major so adjacent channels load adjacent floats.
__global__ void conv(float* qkv, float* hist, const float* filter) {
    constexpr int n = 16896;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = qkv[i];
    float y = hist[i]*filter[4*i] + hist[i+n]*filter[4*i+1]
            + hist[i+2*n]*filter[4*i+2] + x*filter[4*i+3];
    hist[i] = hist[i+n];
    hist[i+n] = hist[i+2*n];
    hist[i+2*n] = x;
    qkv[i] = y * logistic(y);
}

// A wave owns a full state row and keeps it in registers for all three updates.
__global__ void delta(const float* qkv, float* state, float* gate, const float* alpha,
                      const float* beta, const float* dt, const float* a) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32, h = row / 64;
    float u = alpha[h] + dt[h];
    float decay = expf(a[h] * (fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)))));
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state[row*128 + lane + 32*i] * decay;
    // The last pass reads the query instead of updating the state.
    #pragma unroll
    for (int r = 0; r <= 3; ++r) {
        int j = r*24 + h;
        const float* p = qkv + (r == 3 ? h : 24+j)*128;
        float k[4], ss = 0, dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            k[i] = p[lane + 32*i];
            ss += k[i]*k[i];
            dot += s[i]*k[i];
        }
        float scale = 1.f / fmaxf(sqrtf(wave_sum(ss)), 1e-6f);
        dot = wave_sum(dot) * scale;
        if (r == 3) {
            if (!lane) gate[row] *= logistic(gate[row]) * dot / sqrtf(128.f);
        } else {
            float d = logistic(beta[j]) * (qkv[12288+j*64+row%64]-dot) * scale;
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += k[i]*d;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) state[row*128 + lane + 32*i] = s[i];
}

__global__ void gate_norm(float* gate, const float* norm) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float a = gate[i], b = gate[i+32];
    float scale = rsqrtf(wave_sum(a*a + b*b)/64.f + 1e-5f);
    gate[i] = a*scale*norm[i];
    gate[i+32] = b*scale*norm[i+32];
}

// One block per query head, sharing the causal prefix across all 16 heads.
// At the 2048-token limit the entire prefix fits in the indexer's top-k.
__global__ void attention(const float* q, const float* k, const float* v, int n, float* y) {
    __shared__ float scores[2048], tmp[8];
    int tid = threadIdx.x, wave = tid/32, lane = tid%32;
    int base = blockIdx.x*256;
    float peak = -INFINITY;
    for (int j = wave; j < n; j += 8) {
        float sum = 0;
        #pragma unroll
        for (int d = lane; d < 256; d += 32) sum += q[base+d] * k[j*256+d];
        sum = wave_sum(sum)/16.f;
        if (!lane) scores[j] = sum;
        peak = fmaxf(peak, sum);
    }
    if (!lane) tmp[wave] = peak;
    __syncthreads();
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, tmp[i]);
    __syncthreads();
    float denom = 0;
    for (int j = tid; j < n; j += 256) {
        float s = expf(scores[j]-peak);
        scores[j] = s;
        denom += s;
    }
    denom = wave_sum(denom);
    if (!lane) tmp[wave] = denom;
    __syncthreads();
    denom = 0;
    for (int i = 0; i < 8; ++i) denom += tmp[i];
    float value = 0;
    for (int j = 0; j < n; ++j) value += scores[j] * v[j*256+tid];
    y[base+tid] = value / denom;
}

__global__ void activate(float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 16.f * tanhf(fmaxf(0.f, x[i]) / 16.f);
    x[i] = a*a;
}

} // namespace scoria::nano
