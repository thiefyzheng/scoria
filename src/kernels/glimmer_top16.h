#pragma once
#include <hip/hip_runtime.h>

namespace scoria::glimmer {
// One wave selects 16 of 512, then the same kernel merges 32 sorted
// lists per wave. Ties always favor the lower vocabulary ID.
template<bool First>
static __global__ void select16(const float* x, const int* ids, int width,
                                float* values, int* indices) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group * 512 >= width) return;
    const int base = group * 512 + lane;
    const int row = blockIdx.y * width;
    float v[16];
    int id[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = base + j * 32;
        v[j] = col < width ? x[row + col] : -INFINITY;
        id[j] = col >= width ? INT_MAX : (First ? col : ids[row + col]);
    }
    const int out = (blockIdx.y * ((width + 511) / 512) + group) * 16;
#pragma unroll 1
    for (int rank = 0; rank < 16; ++rank) {
        float best = -INFINITY;
        int idx = INT_MAX;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (v[j] > best || (v[j] == best && id[j] < idx)) {
                best = v[j];
                idx = id[j];
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor(best, d, 32);
            int k = __shfl_xor(idx, d, 32);
            if (other > best || (other == best && k < idx)) {
                best = other;
                idx = k;
            }
        }
        if (lane == rank) {
            values[out + rank] = best;
            indices[out + rank] = idx;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (id[j] == idx) { id[j] = INT_MAX; v[j] = -INFINITY; }
        }
    }
}

// Scratch holds two disjoint sets of partial values and IDs (<= 16896
// floats per row for vocab <= 262144). The final pass reuses the first.
inline void top16(float* logits, int rows, int vocab, float* scratch, hipStream_t st) {
    const int a = ((vocab + 511) / 512) * 16, b = ((a + 511) / 512) * 16;
    int* ai = reinterpret_cast<int*>(scratch + rows * a);
    float* second = scratch + 2 * rows * a;
    int* bi = reinterpret_cast<int*>(second + rows * b);
    select16<true><<<dim3((vocab + 4095) / 4096, rows), 256, 0, st>>>(logits, nullptr, vocab, scratch, ai);
    select16<false><<<dim3((a + 4095) / 4096, rows), 256, 0, st>>>(scratch, ai, a, second, bi);
    select16<false><<<dim3(1, rows), 32, 0, st>>>(second, bi, b, scratch, reinterpret_cast<int*>(scratch + rows * 16));
}
}
