#pragma once
#include <hip/hip_runtime.h>

namespace scoria::nano {

__device__ inline float wave_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor(x, d, 32);
    return x;
}

__device__ inline float logistic(float x) { return 1.f / (1.f + expf(-x)); }

// History is time-major so adjacent channels load adjacent floats.
__global__ void conv(float* qkv, float* hist, const float* filter, float* output = nullptr, int rows = 1,
                     float* prefixes = nullptr, int stride = 0) {
    if (!output) output = hist;
    constexpr int n = 16896;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = hist[i], b = hist[i+n], c = hist[i+2*n];
    for (int t = 0; t < rows; ++t) {
        float x = qkv[i+t*n];
        float y = a*filter[4*i] + b*filter[4*i+1] + c*filter[4*i+2] + x*filter[4*i+3];
        qkv[i+t*n] = y * logistic(y);
        a = b;
        b = c;
        c = x;
        if (prefixes && t+1 < rows) {
            float* dst = prefixes + t*stride + i;
            dst[0] = a;
            dst[n] = b;
            dst[2*n] = c;
        }
    }
    output[i] = a;
    output[i+n] = b;
    output[i+2*n] = c;
}

// A wave owns a full state row and keeps it in registers for all three updates.
__global__ void delta(const float* qkv, float* state, float* gate, const float* alpha,
                      const float* beta, const float* dt, const float* a, float* output = nullptr, int rows = 1,
                     float* prefixes = nullptr, int stride = 0) {
    if (!output) output = state;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32, h = row / 64;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state[row*128 + lane + 32*i];
    // Carry recurrent state in registers between consecutive prompt rows.
    for (int t = 0; t < rows; ++t) {
        float u = alpha[h] + dt[h];
        float decay = expf(a[h] * (fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)))));
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= decay;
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
        if (prefixes && t+1 < rows) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                prefixes[t*stride + row*128 + lane + 32*i] = s[i];
        }
        qkv += 16896;
        alpha += 24;
        beta += 72;
        gate += 1536;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) output[row*128 + lane + 32*i] = s[i];
}

__global__ void gate_norm(float* gate, const float* norm) {
    gate += blockIdx.y*1536;
    int i = blockIdx.x * 64 + threadIdx.x;
    float a = gate[i], b = gate[i+32];
    float scale = rsqrtf(wave_sum(a*a + b*b)/64.f + 1e-5f);
    gate[i] = a*scale*norm[i];
    gate[i+32] = b*scale*norm[i+32];
}

// One block per query head, sharing the causal prefix across all 16 heads.
// The indexer uses affine layer normalization (including mean and bias).
template<int D>
__global__ void index_norm(const float* x, const float* scale, const float* bias, float* out) {
    x += blockIdx.y*D;
    out += blockIdx.y*D;
    __shared__ float sums[8], squares[8];
    int t = threadIdx.x;
    float a = 0, b = 0;
    for (int i=t; i<D; i+=256) { a += x[i]; b += x[i]*x[i]; }
    a = wave_sum(a); b = wave_sum(b);
    if (!(t%32)) { sums[t/32] = a; squares[t/32] = b; }
    __syncthreads();
    float mean=0, second=0;
    for (int i=0; i<8; ++i) { mean+=sums[i]; second+=squares[i]; }
    mean /= D;
    float inv = rsqrtf(fmaxf(0.f,second/D-mean*mean)+1e-6f);
    for (int i=t; i<D; i+=256) out[i]=(x[i]-mean)*inv*scale[i]+bias[i];
}

// Monotonic unsigned keys let the radix passes compare signed float scores.
__global__ void index_score(const float* q, const float* k, const float* w, int n, unsigned* keys) {
    int j=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (j>=n) return;
    float dots[4]={};
    for (int d=lane; d<128; d+=32) {
        float key=k[j*128+d];
        #pragma unroll
        for (int h=0; h<4; ++h) dots[h]+=key*q[h*128+d];
    }
    float score=0;
    for (int h=0; h<4; ++h) score+=w[h]*fmaxf(wave_sum(dots[h]),0.f);
    unsigned bits=__float_as_uint(score==0.f ? 0.f : score);
    if (!lane) keys[j]=bits ^ ((bits>>31) ? ~0u : 0x80000000u);
}

// Find the 2048th highest key with four most-significant-byte passes.
// State holds the selected prefix and one-based rank within that prefix.
__global__ void index_hist(const unsigned* keys, int n, int shift, unsigned* state, unsigned* hist) {
    __shared__ unsigned bins[256];
    int t=threadIdx.x;
    bins[t]=0;
    __syncthreads();
    unsigned mask=~(0xffffffffu >> (24-shift));
    unsigned prefix=shift==24 ? 0 : state[0];
    for (int i=blockIdx.x*256+t; i<n; i+=gridDim.x*256)
        if ((keys[i]&mask)==prefix) atomicAdd(bins+((keys[i]>>shift)&255),1u);
    __syncthreads();
    hist[blockIdx.x*256+t]=bins[t];
}

__global__ void index_rank(unsigned* state, const unsigned* hist, int blocks, int shift) {
    __shared__ unsigned totals[256];
    int t=threadIdx.x;
    unsigned sum=0;
    for (int i=0; i<blocks; ++i) sum+=hist[i*256+t];
    totals[t]=sum;
    __syncthreads();
    if (!t) {
        unsigned rank=shift==24 ? 2048 : state[1];
        for (int i=255; i>=0; --i) {
            if (rank>totals[i]) { rank-=totals[i]; continue; }
            state[0]=(shift==24 ? 0u : state[0]) | (unsigned(i)<<shift);
            state[1]=rank;
            break;
        }
    }
}

// One wave per tile. Resolve ties by lower position and emit in time order.
__global__ void index_select(const unsigned* keys, int n, const unsigned* state, int* ids) {
    __shared__ unsigned higher[32], equal[32], base[32], quota[32];
    int t=threadIdx.x, wave=t/32, lane=t%32;
    unsigned threshold=state[0], left=state[1], offset=0;
    for (int start=0; start<n; start+=1024) {
        int i=start+t;
        unsigned key=i<n ? keys[i] : 0;
        unsigned gt=__ballot(i<n && key>threshold), eq=__ballot(i<n && key==threshold);
        if (!lane) { higher[wave]=__popc(gt); equal[wave]=__popc(eq); }
        __syncthreads();
        if (!t) {
            for (int w=0; w<32; ++w) {
                unsigned take=min(left,equal[w]);
                quota[w]=take; base[w]=offset;
                offset+=higher[w]+take; left-=take;
            }
        }
        __syncthreads();
        unsigned before=(1u<<lane)-1;
        unsigned ties=__popc(eq&before);
        if (i<n && (key>threshold || (key==threshold && ties<quota[wave])))
            ids[base[wave]+__popc(gt&before)+min(ties,quota[wave])]=i;
        __syncthreads();
    }
}

inline void select_positions(unsigned* keys, int n, unsigned* scratch, int* ids, hipStream_t stream) {
    int blocks=(n+255)/256;
    if (blocks>128) blocks=128;
    for (int shift=24; shift>=0; shift-=8) {
        index_hist<<<blocks,256,0,stream>>>(keys,n,shift,scratch,scratch+2);
        index_rank<<<1,256,0,stream>>>(scratch,scratch+2,blocks,shift);
    }
    index_select<<<1,1024,0,stream>>>(keys,n,scratch,ids);
}

// Batched sparse-indexer variants (gridDim.y = batch rows r, row length n = pos0 + r + 1).
__global__ void index_score_batch(const float* q_base, const float* k, const float* w_base,
                                  int pos0, int max_n, unsigned* keys_base) {
    int r = blockIdx.y;
    int n = pos0 + r + 1;
    int j = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j >= n) return;
    const float* q = q_base + (size_t)r * 512;
    const float* w = w_base + (size_t)r * 4;
    float dots[4] = {};
    for (int d = lane; d < 128; d += 32) {
        float key = k[(size_t)j * 128 + d];
        #pragma unroll
        for (int h = 0; h < 4; ++h) dots[h] += key * q[h * 128 + d];
    }
    float score = 0;
    for (int h = 0; h < 4; ++h) score += w[h] * fmaxf(wave_sum(dots[h]), 0.f);
    unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
    if (!lane) keys_base[(size_t)r * max_n + j] = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

__global__ void index_hist_batch(const unsigned* keys_base, int pos0, int max_n,
                                 int shift, unsigned* state_base, size_t state_stride) {
    __shared__ unsigned bins[256];
    int r = blockIdx.y, t = threadIdx.x;
    int n = pos0 + r + 1;
    const unsigned* keys = keys_base + (size_t)r * max_n;
    unsigned* state = state_base + (size_t)r * state_stride;
    unsigned* hist = state + 2;
    bins[t] = 0;
    __syncthreads();
    unsigned mask = ~(0xffffffffu >> (24 - shift));
    unsigned prefix = shift == 24 ? 0 : state[0];
    for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256)
        if ((keys[i] & mask) == prefix) atomicAdd(bins + ((keys[i] >> shift) & 255), 1u);
    __syncthreads();
    hist[blockIdx.x * 256 + t] = bins[t];
}

__global__ void index_rank_batch(unsigned* state_base, size_t state_stride, int blocks, int shift) {
    __shared__ unsigned totals[256];
    int r = blockIdx.y, t = threadIdx.x;
    unsigned* state = state_base + (size_t)r * state_stride;
    const unsigned* hist = state + 2;
    unsigned sum = 0;
    for (int i = 0; i < blocks; ++i) sum += hist[i * 256 + t];
    totals[t] = sum;
    __syncthreads();
    if (!t) {
        unsigned rank = shift == 24 ? 2048 : state[1];
        for (int i = 255; i >= 0; --i) {
            if (rank > totals[i]) { rank -= totals[i]; continue; }
            state[0] = (shift == 24 ? 0u : state[0]) | (unsigned(i) << shift);
            state[1] = rank;
            break;
        }
    }
}

__global__ void index_select_batch(const unsigned* keys_base, int pos0, int max_n,
                                   const unsigned* state_base, size_t state_stride, int* ids_base) {
    __shared__ unsigned higher[32], equal[32], base[32], quota[32];
    int r = blockIdx.y, t = threadIdx.x, wave = t / 32, lane = t % 32;
    int n = pos0 + r + 1;
    const unsigned* keys = keys_base + (size_t)r * max_n;
    const unsigned* state = state_base + (size_t)r * state_stride;
    int* ids = ids_base + (size_t)r * 2048;
    unsigned threshold = state[0], left = state[1], offset = 0;
    for (int start = 0; start < n; start += 1024) {
        int i = start + t;
        unsigned key = i < n ? keys[i] : 0;
        unsigned gt = __ballot(i < n && key > threshold), eq = __ballot(i < n && key == threshold);
        if (!lane) { higher[wave] = __popc(gt); equal[wave] = __popc(eq); }
        __syncthreads();
        if (!t) {
            for (int w = 0; w < 32; ++w) {
                unsigned take = min(left, equal[w]);
                quota[w] = take; base[w] = offset;
                offset += higher[w] + take; left -= take;
            }
        }
        __syncthreads();
        unsigned before = (1u << lane) - 1;
        unsigned ties = __popc(eq & before);
        if (i < n && (key > threshold || (key == threshold && ties < quota[wave])))
            ids[base[wave] + __popc(gt & before) + min(ties, quota[wave])] = i;
        __syncthreads();
    }
}

inline void select_positions_batch(unsigned* keys_base, int pos0, int max_n, int batch,
                                   unsigned* scratch_base, int* ids_base, hipStream_t stream) {
    int blocks = (max_n + 255) / 256;
    if (blocks > 128) blocks = 128;
    const size_t state_stride = (size_t)blocks * 256 + 2;
    for (int shift = 24; shift >= 0; shift -= 8) {
        index_hist_batch<<<dim3(blocks, batch), 256, 0, stream>>>(
            keys_base, pos0, max_n, shift, scratch_base, state_stride);
        index_rank_batch<<<dim3(1, batch), 256, 0, stream>>>(
            scratch_base, state_stride, blocks, shift);
    }
    index_select_batch<<<dim3(1, batch), 1024, 0, stream>>>(
        keys_base, pos0, max_n, scratch_base, state_stride, ids_base);
}

__global__ void attention_gather_batch(const float* q, const float* k, const float* v,
                                       const int* ids_base, float* y) {
    q += (size_t)blockIdx.y * 4096;
    y += (size_t)blockIdx.y * 4096;
    const int* ids = ids_base + (size_t)blockIdx.y * 2048;
    constexpr int n = 2048;
    __shared__ float scores[2048], tmp[8];
    int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    int base = blockIdx.x * 256;
    float peak = -INFINITY;
    for (int j = wave; j < n; j += 8) {
        float sum = 0;
        #pragma unroll
        for (int d = lane; d < 256; d += 32) sum += q[base + d] * k[(size_t)ids[j] * 256 + d];
        sum = wave_sum(sum) / 16.f;
        if (!lane) scores[j] = sum;
        peak = fmaxf(peak, sum);
    }
    if (!lane) tmp[wave] = peak;
    __syncthreads();
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, tmp[i]);
    __syncthreads();
    float denom = 0;
    for (int j = tid; j < n; j += 256) {
        float s = expf(scores[j] - peak);
        scores[j] = s;
        denom += s;
    }
    denom = wave_sum(denom);
    if (!lane) tmp[wave] = denom;
    __syncthreads();
    denom = 0;
    for (int i = 0; i < 8; ++i) denom += tmp[i];
    float value = 0;
    for (int j = 0; j < n; ++j) value += scores[j] * v[(size_t)ids[j] * 256 + tid];
    y[base + tid] = value / denom;
}


__global__ void attention(const float* q, const float* k, const float* v, int n, float* y, const int* ids=nullptr) {
    q += blockIdx.y*4096;
    y += blockIdx.y*4096;
    n += blockIdx.y; // Each prompt row sees exactly one more causal key.
    __shared__ float scores[2048], tmp[8];
    int tid = threadIdx.x, wave = tid/32, lane = tid%32;
    int base = blockIdx.x*256;
    float peak = -INFINITY;
    for (int j = wave; j < n; j += 8) {
        float sum = 0;
        #pragma unroll
        for (int d = lane; d < 256; d += 32) sum += q[base+d] * k[(ids ? ids[j] : j)*256+d];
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
    for (int j = 0; j < n; ++j) value += scores[j] * v[(ids ? ids[j] : j)*256+tid];
    y[base+tid] = value / denom;
}

__global__ void activate(float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 16.f * tanhf(fmaxf(0.f, x[i]) / 16.f);
    x[i] = a*a;
}

// Host-RAM KV streaming with a direct-mapped power-of-2 VRAM hot cache.
// kv_gather_read is read-only on kc/vc/tags so colliding positions in the same
// 2048-pos gather never race; kv_cache_fill uses claim[s] to fill VRAM-to-VRAM.
__global__ void kv_store_cached(const float* __restrict__ tmp_k,
                                const float* __restrict__ tmp_v,
                                float* __restrict__ kc,
                                float* __restrict__ vc,
                                int* __restrict__ tags,
                                float* __restrict__ hk,
                                float* __restrict__ hv,
                                int base_pos, int mask) {
    const int r = blockIdx.x, d = threadIdx.x;
    const int p = base_pos + r;
    const int slot = p & mask;
    const float kv = tmp_k[(size_t)r * 256 + d];
    const float vv = tmp_v[(size_t)r * 256 + d];
    kc[(size_t)slot * 256 + d] = kv;
    vc[(size_t)slot * 256 + d] = vv;
    hk[(size_t)p * 256 + d] = kv;
    hv[(size_t)p * 256 + d] = vv;
    if (d == 0) tags[slot] = p;
}

__global__ void kv_gather_read(const float* __restrict__ kc,
                               const float* __restrict__ vc,
                               const int* __restrict__ tags,
                               const float* __restrict__ hk,
                               const float* __restrict__ hv,
                               const int* __restrict__ ids,
                               float* __restrict__ gk,
                               float* __restrict__ gv,
                               int* __restrict__ claim,
                               int mask) {
    const int j = blockIdx.x, d = threadIdx.x;
    const int p = ids[j];
    const int s = p & mask;
    const bool hit = (tags[s] == p);
    gk[(size_t)j * 256 + d] = hit ? kc[(size_t)s * 256 + d] : hk[(size_t)p * 256 + d];
    gv[(size_t)j * 256 + d] = hit ? vc[(size_t)s * 256 + d] : hv[(size_t)p * 256 + d];
    if (!hit && d == 0) claim[s] = j;
}

__global__ void kv_cache_fill(float* __restrict__ kc,
                              float* __restrict__ vc,
                              int* __restrict__ tags,
                              const float* __restrict__ gk,
                              const float* __restrict__ gv,
                              const int* __restrict__ ids,
                              const int* __restrict__ claim,
                              int mask) {
    const int j = blockIdx.x, d = threadIdx.x;
    const int p = ids[j];
    const int s = p & mask;
    if (tags[s] == p || claim[s] != j) return;
    kc[(size_t)s * 256 + d] = gk[(size_t)j * 256 + d];
    vc[(size_t)s * 256 + d] = gv[(size_t)j * 256 + d];
    __syncthreads();
    if (d == 0) tags[s] = p;
}

} // namespace scoria::nano
