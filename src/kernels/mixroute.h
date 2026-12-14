// The MLP-side hyper-connection mix and the MoE router in one launch (single token):
//   blocks [0, nd)                 hc down phase; each counts itself into acc->done
//   blocks [nd, nd + nu)           hc up phase (waits for done == nd); writes mixed, counts into acc->done_up
//   blocks [nd + nu, + ROUTE_BLOCKS) router (loads its rows, waits for done_up == nu), last block: top-8
// Every block waits only on blocks with lower ids, which the hardware dispatches first, so no wait can keep the
// blocks it waits for from running. Same arithmetic as hc::down_partial + hc::up_mix + moe2::route: bit-identical.
#pragma once
#include "hc.h"
#include "moe2.h"

namespace scoria::mixroute {

__device__ __forceinline__ void wait_count(unsigned int* c, unsigned int n) {
    if (threadIdx.x == 0)
        while (__hip_atomic_load(c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < n) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");   // drop stale cached lines in this CU
}

__device__ __forceinline__ void signal(unsigned int* c) {
    __threadfence();   // every thread's writes visible device-wide before the count
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

template <bool DF, bool UF>
__global__ void __launch_bounds__(272) mix_route_k(const int8_t* __restrict__ Wt, const __half* __restrict__ St,
                                                 const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                                 float* __restrict__ res, const float* __restrict__ gam, hc::Acc* acc,
                                                 const float* __restrict__ blk, const float* __restrict__ inject_in,
                                                 float* __restrict__ mixed, float* __restrict__ inject_out,
                                                 hc::Acc* zero_next, int nd, int nu,
                                                 const __hip_bfloat16* __restrict__ Wr,
                                                 const __hip_bfloat16* __restrict__ Wsg, float* __restrict__ logits,
                                                 int* __restrict__ cnt, int* __restrict__ ids, float* __restrict__ w,
                                                 float* __restrict__ sgate) {
    const int b = blockIdx.x;
    if (b < nd) {
        hc::down_body<DF>(b, nd, Wt, St, res, gam, acc, blk, inject_in);
        signal(&acc->done);
        return;
    }
    if (b < nd + nu) {
        unsigned int* done = &acc->done;
        hc::up_body<true, UF>(b - nd, nu, Wu, Su, acc, res, gam, mixed, inject_out, zero_next, nd,
                          [done, nd]() { wait_count(done, nd); });
        signal(&acc->done_up);
        return;
    }
    unsigned int* done_up = &acc->done_up;
    moe2::route_body<true>(b - nd - nu, moe2::ROUTE_BLOCKS, Wr, Wsg, mixed, logits, cnt, ids, w, sgate,
                           [done_up, nu]() { wait_count(done_up, nu); });
}

// Host launcher: the instance for the hc weights' layout (St / Su == nullptr: f16; see hc.h)
template <class... A>
inline void mix_route(dim3 g, dim3 b, hipStream_t s, const int8_t* Wt, const __half* St, const int8_t* Wu,
                      const __half* Su, A... a) {
    if (St) {
        if (Su) mix_route_k<false, false><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
        else mix_route_k<false, true><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
    } else {
        if (Su) mix_route_k<true, false><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
        else mix_route_k<true, true><<<g, b, 0, s>>>(Wt, St, Wu, Su, a...);
    }
}

}  // namespace scoria::mixroute
