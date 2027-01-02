#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace scoria::nano {

__device__ inline float wave_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor(x, d, 32);
    return x;
}

__device__ inline unsigned wave_sum_u(unsigned x) {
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
template<typename T>
__device__ __forceinline__ void store_index_val(T* dst, float v);
template<>
__device__ __forceinline__ void store_index_val<float>(float* dst, float v) { *dst = v; }
template<>
__device__ __forceinline__ void store_index_val<__half>(__half* dst, float v) { *dst = __float2half_rn(v); }

__device__ __forceinline__ float load_index_val(const float* src) { return *src; }
__device__ __forceinline__ float load_index_val(const __half* src) { return __half2float(*src); }

template<int D, typename OutT = float>
__global__ void index_norm(const float* x, const float* scale, const float* bias, OutT* out) {
    x += blockIdx.y*D;
    out += (size_t)blockIdx.y*D;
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
    for (int i=t; i<D; i+=256) store_index_val(out + i, (x[i]-mean)*inv*scale[i]+bias[i]);
}

// Monotonic unsigned keys let the radix passes compare signed float scores.
template<typename KeyT = float>
__global__ void index_score_t(const float* q, const KeyT* k, const float* w, int n, unsigned* keys) {
    int j=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (j>=n) return;
    float dots[4]={};
    for (int d=lane; d<128; d+=32) {
        float key=load_index_val(k + (size_t)j*128+d);
        #pragma unroll
        for (int h=0; h<4; ++h) dots[h]+=key*q[h*128+d];
    }
    float score=0;
    for (int h=0; h<4; ++h) score+=w[h]*fmaxf(wave_sum(dots[h]),0.f);
    unsigned bits=__float_as_uint(score==0.f ? 0.f : score);
    if (!lane) keys[j]=bits ^ ((bits>>31) ? ~0u : 0x80000000u);
}

__global__ void index_score(const float* q, const float* k, const float* w, int n, unsigned* keys) {
    int j=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (j>=n) return;
    float dots[4]={};
    for (int d=lane; d<128; d+=32) {
        float key=k[(size_t)j*128+d];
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

// Register-tiled Wave32 index scorer: loads each key ONCE across up to QR query rows.
template<int QR, typename KeyT>
__global__ void index_score_batch_wave(const float* q_base, const KeyT* k, const float* w_base,
                                       int pos0, int max_n, int batch, unsigned* keys_base) {
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * QR;
    const int nr = min(QR, batch - r0);
    if (j >= max_n || nr <= 0) return;

    float dots[QR][4] = {};
    for (int d = lane; d < 128; d += 32) {
        const float key = load_index_val(k + (size_t)j * 128 + d);
#pragma unroll
        for (int rr = 0; rr < QR; ++rr) {
            if (rr < nr) {
                const float* q = q_base + (size_t)(r0 + rr) * 512 + d;
#pragma unroll
                for (int h = 0; h < 4; ++h) dots[rr][h] += key * q[h * 128];
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < QR; ++rr) {
        if (rr >= nr) continue;
        const int r = r0 + rr;
        const int n = pos0 + r + 1;
        if (j >= n) continue;
        const float* w = w_base + (size_t)r * 4;
        float score = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) score += w[h] * fmaxf(wave_sum(dots[rr][h]), 0.f);
        const unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
        if (!lane) keys_base[(size_t)r * max_n + j] = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    }
}

struct TileCount {
    unsigned gt;
    unsigned eq;
};

__global__ void index_select_count(const unsigned* keys_base, int pos0, int max_n,
                                   const unsigned* state_base, size_t state_stride,
                                   TileCount* tiles_base, int tile_stride) {
    __shared__ unsigned sh_gt[8], sh_eq[8];
    const int r = blockIdx.y;
    const int n = pos0 + r + 1;
    const int tile = blockIdx.x;
    const int t = threadIdx.x;
    const int wave = t >> 5, lane = t & 31;
    const unsigned* keys = keys_base + (size_t)r * max_n;
    const unsigned threshold = state_base[(size_t)r * state_stride];
    unsigned g = 0, e = 0;
    const int base_i = tile * 1024;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = base_i + s * 256 + t;
        const bool ok = (i < n);
        const unsigned key = ok ? keys[i] : 0u;
        g += (ok && key > threshold) ? 1u : 0u;
        e += (ok && key == threshold) ? 1u : 0u;
    }
    g = wave_sum_u(g);
    e = wave_sum_u(e);
    if (!lane) { sh_gt[wave] = g; sh_eq[wave] = e; }
    __syncthreads();
    if (t == 0) {
        unsigned tg = 0, te = 0;
        for (int w = 0; w < 8; ++w) { tg += sh_gt[w]; te += sh_eq[w]; }
        tiles_base[(size_t)r * tile_stride + tile] = TileCount{tg, te};
    }
}

__global__ void index_select_prefix(const unsigned* state_base, size_t state_stride,
                                    TileCount* tiles_base, int tile_stride, int pos0) {
    const int r = blockIdx.y;
    const int n = pos0 + r + 1;
    const int n_tiles = (n + 1023) / 1024;
    TileCount* tiles = tiles_base + (size_t)r * tile_stride;
    const unsigned quota = state_base[(size_t)r * state_stride + 1];
    if (threadIdx.x == 0) {
        unsigned pg = 0, pe = 0;
        for (int ti = 0; ti < n_tiles; ++ti) {
            const TileCount tc = tiles[ti];
            const unsigned base = pg + min(pe, quota);
            const unsigned left = quota > pe ? (quota - pe) : 0u;
            const unsigned take = min(tc.eq, left);
            tiles[ti] = TileCount{base, take};
            pg += tc.gt;
            pe += tc.eq;
        }
    }
}

__global__ void index_select_scatter(const unsigned* keys_base, int pos0, int max_n,
                                     const unsigned* state_base, size_t state_stride,
                                     const TileCount* tiles_base, int tile_stride,
                                     int* ids_base) {
    __shared__ unsigned higher[8], equal[8], wbase[8], wquota[8];
    const int r = blockIdx.y;
    const int n = pos0 + r + 1;
    const int tile = blockIdx.x;
    const int t = threadIdx.x;
    const int wave = t >> 5, lane = t & 31;
    const unsigned* keys = keys_base + (size_t)r * max_n;
    const unsigned threshold = state_base[(size_t)r * state_stride];
    const TileCount ts = tiles_base[(size_t)r * tile_stride + tile];
    int* ids = ids_base + (size_t)r * 2048;
    unsigned offset = ts.gt;   // overwritten with base by index_select_prefix
    unsigned left = ts.eq;     // overwritten with take_eq by index_select_prefix
    const int base_i = tile * 1024;
    const unsigned before = (1u << lane) - 1u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = base_i + s * 256 + t;
        const bool ok = (i < n);
        const unsigned key = ok ? keys[i] : 0u;
        const unsigned gt = __ballot(ok && key > threshold);
        const unsigned eq = __ballot(ok && key == threshold);
        if (!lane) { higher[wave] = __popc(gt); equal[wave] = __popc(eq); }
        __syncthreads();
        if (!t) {
            for (int w = 0; w < 8; ++w) {
                const unsigned take = min(left, equal[w]);
                wquota[w] = take;
                wbase[w] = offset;
                offset += higher[w] + take;
                left -= take;
            }
        }
        __syncthreads();
        const unsigned ties = __popc(eq & before);
        if (ok && (key > threshold || (key == threshold && ties < wquota[wave])))
            ids[wbase[wave] + __popc(gt & before) + min(ties, wquota[wave])] = i;
        __syncthreads();
    }
}

inline void select_positions_batch(unsigned* keys_base, int pos0, int max_n, int batch,
                                   unsigned* scratch_base, int* ids_base, hipStream_t stream,
                                   TileCount* tile_buf = nullptr, int tile_stride = 0) {
    int blocks = (max_n + 255) / 256;
    if (blocks > 128) blocks = 128;
    const size_t state_stride = (size_t)blocks * 256 + 2;
    for (int shift = 24; shift >= 0; shift -= 8) {
        index_hist_batch<<<dim3(blocks, batch), 256, 0, stream>>>(
            keys_base, pos0, max_n, shift, scratch_base, state_stride);
        index_rank_batch<<<dim3(1, batch), 256, 0, stream>>>(
            scratch_base, state_stride, blocks, shift);
    }
    if (tile_buf && max_n > 4096) {
        const int n_tiles = (max_n + 1023) / 1024;
        index_select_count<<<dim3(n_tiles, batch), 256, 0, stream>>>(
            keys_base, pos0, max_n, scratch_base, state_stride, tile_buf, tile_stride);
        index_select_prefix<<<dim3(1, batch), 32, 0, stream>>>(
            scratch_base, state_stride, tile_buf, tile_stride, pos0);
        index_select_scatter<<<dim3(n_tiles, batch), 256, 0, stream>>>(
            keys_base, pos0, max_n, scratch_base, state_stride, tile_buf, tile_stride, ids_base);
    } else {
        index_select_batch<<<dim3(1, batch), 1024, 0, stream>>>(
            keys_base, pos0, max_n, scratch_base, state_stride, ids_base);
    }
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


__global__ void attention_gather_batch_half(const float* q, const __half* k, const __half* v,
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
        const size_t row_off = (size_t)ids[j] * 256;
        #pragma unroll
        for (int d = lane; d < 256; d += 32) sum += q[base + d] * __half2float(k[row_off + d]);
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
    for (int j = 0; j < n; ++j) value += scores[j] * __half2float(v[(size_t)ids[j] * 256 + tid]);
    y[base + tid] = value / denom;
}

__global__ void attention_half(const float* q, const __half* k, const __half* v, int n, float* y, const int* ids=nullptr) {
    q += blockIdx.y*4096;
    y += blockIdx.y*4096;
    n += blockIdx.y;
    __shared__ float scores[2048], tmp[8];
    int tid = threadIdx.x, wave = tid/32, lane = tid%32;
    int base = blockIdx.x*256;
    float peak = -INFINITY;
    for (int j = wave; j < n; j += 8) {
        float sum = 0;
        const size_t row_off = (size_t)(ids ? ids[j] : j)*256;
        #pragma unroll
        for (int d = lane; d < 256; d += 32) sum += q[base+d] * __half2float(k[row_off+d]);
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
    for (int j = 0; j < n; ++j) value += scores[j] * __half2float(v[(size_t)(ids ? ids[j] : j)*256+tid]);
    y[base+tid] = value / denom;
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

// Host-RAM FP16 KV streaming with a direct-mapped power-of-2 VRAM hot cache
// and device-side deduplicated compact unique-ID gather pool.
__global__ void kv_store_cached(const float* __restrict__ tmp_k,
                                const float* __restrict__ tmp_v,
                                float* __restrict__ kc,
                                float* __restrict__ vc,
                                int* __restrict__ tags,
                                __half* __restrict__ hk,
                                __half* __restrict__ hv,
                                int base_pos, int mask) {
    const int r = blockIdx.x, d = threadIdx.x;
    const int p = base_pos + r;
    const int slot = p & mask;
    const __half kh = __float2half_rn(tmp_k[(size_t)r * 256 + d]);
    const __half vh = __float2half_rn(tmp_v[(size_t)r * 256 + d]);
    hk[(size_t)p * 256 + d] = kh;
    hv[(size_t)p * 256 + d] = vh;
    kc[(size_t)slot * 256 + d] = __half2float(kh);
    vc[(size_t)slot * 256 + d] = __half2float(vh);
    if (d == 0) tags[slot] = p;
}

__global__ void kv_gather_read(const float* __restrict__ kc,
                               const float* __restrict__ vc,
                               const int* __restrict__ tags,
                               const __half* __restrict__ hk,
                               const __half* __restrict__ hv,
                               const int* __restrict__ ids,
                               float* __restrict__ gk,
                               float* __restrict__ gv,
                               int* __restrict__ claim,
                               int mask) {
    const int j = blockIdx.x, d = threadIdx.x;
    const int p = ids[j];
    const int s = p & mask;
    const bool hit = (tags[s] == p);
    gk[(size_t)j * 256 + d] = hit ? kc[(size_t)s * 256 + d] : __half2float(hk[(size_t)p * 256 + d]);
    gv[(size_t)j * 256 + d] = hit ? vc[(size_t)s * 256 + d] : __half2float(hv[(size_t)p * 256 + d]);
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

__global__ void kv_mark_positions(const int* __restrict__ ids_base, int total_refs, unsigned* __restrict__ bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_refs) return;
    const int p = ids_base[i];
    atomicOr(bits + (p >> 5), 1u << (p & 31));
}

__global__ void kv_word_count(const unsigned* __restrict__ bits, int n_words,
                              unsigned* __restrict__ word_pref, unsigned* __restrict__ block_tot) {
    __shared__ unsigned wsum[8];
    const int t = threadIdx.x;
    const int wave = t >> 5, lane = t & 31;
    const int w = blockIdx.x * 256 + t;
    const unsigned c = (w < n_words) ? (unsigned)__popc(bits[w]) : 0u;
    unsigned inc = c;
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned prev = __shfl_up(inc, off, 32);
        if (lane >= off) inc += prev;
    }
    if (lane == 31) wsum[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        unsigned v = (lane < 8) ? wsum[lane] : 0u;
        for (int off = 1; off < 8; off <<= 1) {
            const unsigned prev = __shfl_up(v, off, 32);
            if (lane >= off) v += prev;
        }
        if (lane < 8) wsum[lane] = v;
    }
    __syncthreads();
    const unsigned prev_waves = (wave > 0) ? wsum[wave - 1] : 0u;
    if (w < n_words) word_pref[w] = prev_waves + inc - c;
    if (t == 255) block_tot[blockIdx.x] = wsum[7];
}

__global__ void kv_scan_blocks(const unsigned* __restrict__ block_tot, int n_blocks,
                               unsigned* __restrict__ block_pref, unsigned* __restrict__ uniq_cnt) {
    if (threadIdx.x != 0) return;
    unsigned sum = 0u;
    for (int b = 0; b < n_blocks; ++b) {
        block_pref[b] = sum;
        sum += block_tot[b];
    }
    *uniq_cnt = sum;
}

__global__ void kv_emit_unique(const unsigned* __restrict__ bits,
                               const unsigned* __restrict__ word_pref,
                               const unsigned* __restrict__ block_pref,
                               int n_words,
                               int* __restrict__ uniq_ids,
                               int* __restrict__ pos2uniq) {
    const int w = blockIdx.x * 256 + threadIdx.x;
    if (w >= n_words) return;
    unsigned m = bits[w];
    if (!m) return;
    unsigned u = block_pref[blockIdx.x] + word_pref[w];
    const int p0 = w << 5;
    while (m) {
        const int bit = __ffs(m) - 1;
        const int p = p0 + bit;
        uniq_ids[u] = p;
        pos2uniq[p] = (int)u;
        ++u;
        m &= m - 1u;
    }
}

__global__ void kv_remap_ids(const int* __restrict__ ids_base, int total_refs,
                             const int* __restrict__ pos2uniq, int* __restrict__ remap_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_refs) return;
    remap_ids[i] = pos2uniq[ids_base[i]];
}

__global__ void kv_gather_unique_half(const float* __restrict__ kc,
                                      const float* __restrict__ vc,
                                      const int* __restrict__ tags,
                                      const __half* __restrict__ hk,
                                      const __half* __restrict__ hv,
                                      const int* __restrict__ uniq_ids,
                                      const unsigned* __restrict__ uniq_cnt,
                                      __half* __restrict__ pool_k,
                                      __half* __restrict__ pool_v,
                                      int mask) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_waves = gridDim.x * 4;
    const int n_u = (int)(*uniq_cnt);
    for (int u = blockIdx.x * 4 + wave; u < n_u; u += total_waves) {
        const int p = uniq_ids[u];
        const int s = p & mask;
        const bool hit = (tags[s] == p);
        const int d0 = lane * 8;
        const size_t dst = (size_t)u * 256 + d0;
        if (hit) {
            const size_t src = (size_t)s * 256 + d0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                pool_k[dst + j] = __float2half_rn(kc[src + j]);
                pool_v[dst + j] = __float2half_rn(vc[src + j]);
            }
        } else {
            const size_t src = (size_t)p * 256 + d0;
            *reinterpret_cast<uint4*>(pool_k + dst) = *reinterpret_cast<const uint4*>(hk + src);
            *reinterpret_cast<uint4*>(pool_v + dst) = *reinterpret_cast<const uint4*>(hv + src);
        }
    }
}

__global__ void kv_claim_unique(const int* __restrict__ uniq_ids,
                                const unsigned* __restrict__ uniq_cnt,
                                const int* __restrict__ tags,
                                int* __restrict__ claim,
                                int mask) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= (int)(*uniq_cnt)) return;
    const int p = uniq_ids[u];
    const int s = p & mask;
    if (tags[s] != p) atomicMax(claim + s, p);
}

__global__ void kv_fill_unique_half(float* __restrict__ kc,
                                    float* __restrict__ vc,
                                    int* __restrict__ tags,
                                    const __half* __restrict__ pool_k,
                                    const __half* __restrict__ pool_v,
                                    const int* __restrict__ uniq_ids,
                                    const unsigned* __restrict__ uniq_cnt,
                                    const int* __restrict__ claim,
                                    int mask) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_waves = gridDim.x * 4;
    const int n_u = (int)(*uniq_cnt);
    for (int u = blockIdx.x * 4 + wave; u < n_u; u += total_waves) {
        const int p = uniq_ids[u];
        const int s = p & mask;
        if (tags[s] == p || claim[s] != p) continue;
        const int d0 = lane * 8;
        const size_t src = (size_t)u * 256 + d0;
        const size_t dst = (size_t)s * 256 + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kc[dst + j] = __half2float(pool_k[src + j]);
            vc[dst + j] = __half2float(pool_v[src + j]);
        }
        if (lane == 0) tags[s] = p;
    }
}

} // namespace scoria::nano
