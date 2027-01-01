#pragma once
#include <cstddef>
#include <cstdint>

namespace scoria {

int nano_cpu_default_threads();

void nano_repack_mxfp4_soa_expert(const uint8_t* src, uint8_t* dst_codes, uint8_t* dst_scales);
void nano_repack_q8_0_soa(const uint8_t* src, size_t n_rows, size_t width,
                          int8_t* dst_codes, uint16_t* dst_scales_f16);

void nano_cpu_prefetch_experts(const uint8_t* up_bank,
                               const int* expert_ids,
                               int k_exp);

void nano_cpu_moe_avx2(const uint8_t* up_bank,
                       const uint8_t* down_bank,
                       const float* latent,
                       const int* expert_ids,
                       const float* expert_wts,
                       int k_exp,
                       int n_threads,
                       float* scratch_h,
                       float* out);

// Routes use token-major indices. The caller sorts only the work list,
// preserving the router's accumulation order for each token.
void nano_cpu_prefill(const uint8_t* up_bank, const uint8_t* down_bank,
                      const float* latent, const int* ids, const float* weights,
                      const int* routes, int count, int rows, int topk, int threads,
                      float* scratch, float* out);

}  // namespace scoria
