// Gated delta-net (linear attention) decode step for one token, Qwen4-35B-A3B shapes:
//   16 q/k heads x 128, 32 v heads x 128 (v head h uses q/k head h/2), conv kernel 4 (state keeps 3 inputs).
// Engine state layouts:
//   conv  f32 [8192][3]          oldest first; ping-pong buffers (blocks read q/k channels shared by 8 blocks)
//   rec   f32 [32][128 dv][128 dk]   (transposed vs torch's [h][dk][dv]: a dv column is contiguous)
//
// gdn_core: grid 128 = 32 v heads x 4 quarters (32 dv columns each), block 256.
//   conv + SiLU on its q, k head and its 32 v channels -> l2norm(q), l2norm(k), q /= sqrt(128)
//   g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
//   S = S * exp(g); kv = S^T k; S += k (x) (v - kv) * beta; o = S^T q
// gdn_norm_gate: grid 32 heads, block 128: y = rmsnorm(o_head) * w * sigmoid(z)
#pragma once
#include <hip/hip_runtime.h>

namespace scoria::gdn {

constexpr int NK = 16, NV = 32, D = 128, KD = NK * D, VD = NV * D, CONV = 2 * KD + VD;

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

__device__ __forceinline__ float conv_step(const float* __restrict__ st, const float* __restrict__ w, float x) {
    // w[0..3] apply to (s0, s1, s2, x)
    return silu(w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * x);
}

// Fused tail (when y != nullptr): each quarter stores its partial sum of squares in ssq[vh][qtr]; the last of the
// head's 4 blocks to finish (cnt[vh], left at zero again) applies gdn_norm_gate to the whole head in fixed order.
__global__ void __launch_bounds__(256) gdn_core(const float* __restrict__ qkv, const float* __restrict__ a_in,
                                                const float* __restrict__ b_in, const float* __restrict__ conv_w,
                                                const float* __restrict__ conv_in, float* __restrict__ conv_out,
                                                const float* rec_in, float* rec_out, const float* __restrict__ A_log,
                                                const float* __restrict__ dt_bias, float* __restrict__ o,
                                                const float* __restrict__ z = nullptr, const float* __restrict__ nw = nullptr,
                                                float* __restrict__ y = nullptr, float* __restrict__ ssq = nullptr,
                                                int* __restrict__ cnt = nullptr) {
    __shared__ float qs[D], ks[D], vs[32], red[8];
    __shared__ float gb[2];
    const int vh = blockIdx.x >> 2, qtr = blockIdx.x & 3, kh = vh >> 1, t = threadIdx.x;
    const bool own_qk = (vh & 1) == 0 && qtr == 0;  // writes the shared q/k conv state
    {
        const int c = (t < D) ? kh * D + t : KD + kh * D + (t - D);
        const float x = qkv[c];
        const float y = conv_step(conv_in + c * 3, conv_w + c * 4, x);
        (t < D ? qs : ks)[t & (D - 1)] = y;
        if (own_qk) {
            conv_out[c * 3 + 0] = conv_in[c * 3 + 1];
            conv_out[c * 3 + 1] = conv_in[c * 3 + 2];
            conv_out[c * 3 + 2] = x;
        }
    }
    if (t < 32) {
        const int c = 2 * KD + vh * D + qtr * 32 + t;
        const float x = qkv[c];
        vs[t] = conv_step(conv_in + c * 3, conv_w + c * 4, x);
        conv_out[c * 3 + 0] = conv_in[c * 3 + 1];
        conv_out[c * 3 + 1] = conv_in[c * 3 + 2];
        conv_out[c * 3 + 2] = x;
    }
    if (t == 255) {
        const float a = a_in[vh] + dt_bias[vh];
        const float sp = a > 20.f ? a : log1pf(__expf(a));
        gb[0] = __expf(-__expf(A_log[vh]) * sp);    // exp(g)
        gb[1] = 1.f / (1.f + __expf(-b_in[vh]));    // beta
    }
    __syncthreads();
    // l2 norms: waves 0-3 hold q (t < 128) / k (t >= 128) values, 4 waves x 32 lanes
    {
        const float v = (t < D) ? qs[t] : ks[t - D];
        float s = v * v;
        for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
        if ((t & 31) == 0) red[t >> 5] = s;
    }
    __syncthreads();
    const float qn = rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f) * rsqrtf((float)D);
    const float kn = rsqrtf(red[4] + red[5] + red[6] + red[7] + 1e-6f);
    // state: 32 columns x 8 threads, 16 dk each
    const int col = t >> 3, part = t & 7, dv = qtr * 32 + col;
    const size_t so = (size_t)(vh * D + dv) * D + part * 16;   // state in/out may alias (in place) or not (slots)
    const float4* sp_in = reinterpret_cast<const float4*>(rec_in + so);
    float4* sp = reinterpret_cast<float4*>(rec_out + so);
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) { float4 f = sp_in[i]; s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w; }
    const float eg = gb[0], beta = gb[1];
    float kv = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { s[i] *= eg; kv += s[i] * ks[part * 16 + i] * kn; }
    kv += __shfl_xor(kv, 1, 32); kv += __shfl_xor(kv, 2, 32); kv += __shfl_xor(kv, 4, 32);
    const float delta = (vs[col] - kv) * beta;
    float out = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s[i] += ks[part * 16 + i] * kn * delta;
        out += s[i] * qs[part * 16 + i] * qn;
    }
    out += __shfl_xor(out, 1, 32); out += __shfl_xor(out, 2, 32); out += __shfl_xor(out, 4, 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) sp[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
    if (part == 0) o[vh * D + dv] = out;
    if (!y) return;
    __syncthreads();   // red[] is reused below; every wave has read the l2-norm sums by now
    // partial sum of squares of this quarter's 32 outputs (lane part==0 of each 8-thread column group)
    {
        float q = part == 0 ? out * out : 0.f;
        for (int off = 16; off; off >>= 1) q += __shfl_xor(q, off, 32);
        if ((t & 31) == 0) red[t >> 5] = q;
    }
    __syncthreads();
    __shared__ int last;
    if (t == 0) {
        float q = 0.f;
        for (int i = 0; i < 8; ++i) q += red[i];
        ssq[vh * 4 + qtr] = q;
        __threadfence();
        last = atomicAdd(&cnt[vh], 1) == 3;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t < D) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss += __hip_atomic_load(&ssq[vh * 4 + i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float r = rsqrtf(ss / D + 1e-6f);
        const float v = __hip_atomic_load(&o[vh * D + t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        y[vh * D + t] = v * r * nw[t] / (1.f + __expf(-z[vh * D + t]));
    }
    if (t == 0) cnt[vh] = 0;
}

__global__ void __launch_bounds__(128) gdn_norm_gate(const float* __restrict__ o, const float* __restrict__ z,
                                                     const float* __restrict__ w, float* __restrict__ y) {
    __shared__ float red[4];
    const int h = blockIdx.x, t = threadIdx.x;
    const float v = o[h * D + t];
    float s = v * v;
    for (int off = 16; off; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / D + 1e-6f);
    const float zz = z[h * D + t];
    y[h * D + t] = v * r * w[t] / (1.f + __expf(-zz));
}

}  // namespace scoria::gdn
