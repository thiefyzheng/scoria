#pragma once
#include "nano_q8_wmma.h"

namespace scoria::nano {

// Register-blocked single-vector Q8_0 projection, inspired by Pyroclast's
// wave partitioning. Each lane keeps one 32-element input block in registers
// across four rows. Only the final cross-wave sum uses LDS. Like WMMA this
// preserves FP16 inputs and FP32 accumulation, not the original sum order.
template<int Lanes, int Waves, bool Act, bool Add, bool Copy>
__device__ __forceinline__ void wave_q8_rows(int first, const int4* codes,
        const _Float16* scales, const float* x, int n, const float* res,
        float* y, float* copy) {
    constexpr int per = 32/Lanes, blocks = Waves*Lanes;
    const int tid = threadIdx.x, wave = tid/32, lane = tid%32;
    const int block = wave*Lanes + lane%Lanes;
    q8_f16x2 input[16];
    const auto* xp = reinterpret_cast<const float4*>(x + block*32);
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const float4 v = xp[i];
        input[2*i] = q8_f16x2{(_Float16)v.x, (_Float16)v.y};
        input[2*i+1] = q8_f16x2{(_Float16)v.z, (_Float16)v.w};
    }
    __shared__ float partial[Waves][4*per];
    #pragma unroll 1
    for (int r=0; r<4; ++r) {
        const int offset = r*per + lane/Lanes, row = first + offset;
        float dot = 0;
        if (row < n) {
            using Words = uint32_t __attribute__((ext_vector_type(4)));
            const size_t idx = (size_t)row*blocks + block;
            const auto* wp = reinterpret_cast<const Words*>(codes + 2*idx);
            const Words data[2] = {__builtin_nontemporal_load(wp), __builtin_nontemporal_load(wp+1)};
            const float scale = scales[idx];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const auto q = q8_dequant_exact_8(data[j/2][(j%2)*2], data[j/2][(j%2)*2+1]);
                #pragma unroll
                for (int k=0; k<4; ++k)
                    dot = __builtin_amdgcn_fdot2(q8_f16x2{q[2*k],q[2*k+1]}, input[4*j+k], dot, false);
            }
            dot *= scale;
        }
        #pragma unroll
        for (int s=Lanes/2; s; s/=2) dot += __shfl_xor(dot, s, 32);
        if (lane%Lanes == 0) partial[wave][offset] = dot;
    }
    __syncthreads();
    const int row = first + tid;
    if (tid < 4*per && row < n) {
        float sum = 0;
        #pragma unroll
        for (int w=0; w<Waves; ++w) sum += partial[w][tid];
        if constexpr (Act) sum = d_act(sum);
        if constexpr (Add) sum += res[row];
        y[row] = sum;
        if constexpr (Copy) copy[row] = sum;
    }
}

template<int Lanes, int Waves, bool Act, bool Add, bool Copy>
__global__ void __launch_bounds__(Waves*32) wave_q8(const int4* codes,
        const _Float16* scales, const float* x, int n, const float* res,
        float* y, float* copy) {
    wave_q8_rows<Lanes,Waves,Act,Add,Copy>(blockIdx.x*(128/Lanes), codes, scales, x, n, res, y, copy);
}

template<bool Act, bool Add, bool Copy>
inline bool launch_wave_q8(const int4* codes, const _Float16* scales, const float* x,
        int n, int k, const float* res, float* y, float* copy, hipStream_t st) {
    if ((uintptr_t(codes) | uintptr_t(x)) & 15u) return false;
    auto launch = [&]<int Lanes, int Waves>() {
        constexpr int rows = 128/Lanes;
        wave_q8<Lanes,Waves,Act,Add,Copy><<<(n+rows-1)/rows,Waves*32,0,st>>>(codes,scales,x,n,res,y,copy);
        return true;
    };
    switch (k) {
        case 768:   return launch.template operator()<8,3>();
        case 1536:  return launch.template operator()<16,3>();
        case 3072:  return launch.template operator()<32,3>();
        case 4096:  return launch.template operator()<32,4>();
        case 6144:  return launch.template operator()<32,6>();
        case 12288: return launch.template operator()<32,12>();
        default:    return false;
    }
}

// All decoder input matrices have width 3072 and row counts divisible by 4.
template<int Count>
__global__ void __launch_bounds__(96) wave_inputs(const float* x, ProjectionGroup<Count> group) {
    int row = blockIdx.x*4;
    #pragma unroll
    for (int i=0; i<Count; ++i) {
        const auto m = group.matrices[i];
        if (row < m.rows) {
            wave_q8_rows<32,3,false,false,false>(row,m.codes,m.scales,x,m.rows,nullptr,m.dest,nullptr);
            return;
        }
        row -= m.rows;
    }
}

} // namespace scoria::nano
