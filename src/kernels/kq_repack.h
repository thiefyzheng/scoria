// Lossless GPU-side K-quant and Q8_0 SoA repack kernels for Scoria.
// Output layouts are bitwise identical to CPU kq_repack_row() in gguf_loader.cpp
// and nano_repack_q8_0_soa() in nano_cpu.cpp.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace scoria::kq_repack {

namespace detail {

__device__ __forceinline__ uint32_t pack_bytes_02(uint32_t a, uint32_t b) {
    return (a & 0x000000FFu)
         | ((a >> 8) & 0x0000FF00u)
         | ((b & 0x000000FFu) << 16)
         | ((b & 0x00FF0000u) << 8);
}

// Pack low nibbles of bytes q[0..7] (passed as a=q[0..3], b=q[4..7]) into 4 bytes:
// out[j] = (q[2*j] & 0xF) | ((q[2*j+1] & 0xF) << 4).
__device__ __forceinline__ uint32_t pack_lo_4(uint32_t a, uint32_t b) {
    const uint32_t la = (a & 0x000F000Fu) | ((a & 0x0F000F00u) >> 4);
    const uint32_t lb = (b & 0x000F000Fu) | ((b & 0x0F000F00u) >> 4);
    return pack_bytes_02(la, lb);
}

// Pack high nibbles of bytes q[0..7] (passed as a=q[0..3], b=q[4..7]) into 4 bytes:
// out[j] = (q[2*j] >> 4) | ((q[2*j+1] >> 4) << 4).
__device__ __forceinline__ uint32_t pack_hi_4(uint32_t a, uint32_t b) {
    const uint32_t ha = ((a >> 4) & 0x000F000Fu) | ((a & 0xF000F000u) >> 8);
    const uint32_t hb = ((b >> 4) & 0x000F000Fu) | ((b & 0xF000F000u) >> 8);
    return pack_bytes_02(ha, hb);
}

__device__ __forceinline__ uint16_t ld_u16_any(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t ld_u32_any(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)q[0] | ((uint32_t)q[1] << 16);
}

// 16 threads per Q4_K block (144 B -> codes 128 B, hdr 16 B).
// Stride 144 is 16-byte aligned; bp+16 is 16-byte aligned when raw is 16-byte aligned.
template <bool ALIGN16>
__global__ void k_repack_q4k(const uint8_t* __restrict__ raw,
                             uint8_t* __restrict__ codes,
                             uint8_t* __restrict__ hdr,
                             size_t n_blocks) {
    const size_t blk = ((size_t)blockIdx.x << 4) + (threadIdx.x >> 4);
    if (blk >= n_blocks) return;
    const uint32_t sub = threadIdx.x & 15u;
    const uint8_t* bp = raw + blk * 144u;

    if (sub < 4u) {
        const uint32_t w = ALIGN16
            ? reinterpret_cast<const uint32_t*>(bp)[sub]
            : ld_u32_any(bp + sub * 4u);
        reinterpret_cast<uint32_t*>(hdr + blk * 16u)[sub] = w;
    }

    const uint32_t g = sub >> 2;
    const uint32_t k = sub & 3u;
    const uint8_t* q = bp + 16u + g * 32u + k * 8u;
    uint32_t a, b;
    if constexpr (ALIGN16) {
        const uint2 v = *reinterpret_cast<const uint2*>(q);
        a = v.x;
        b = v.y;
    } else {
        a = ld_u32_any(q);
        b = ld_u32_any(q + 4u);
    }

    uint8_t* cg = codes + blk * 128u + g * 32u;
    reinterpret_cast<uint32_t*>(cg)[k] = pack_lo_4(a, b);
    reinterpret_cast<uint32_t*>(cg + 16u)[k] = pack_hi_4(a, b);
}

// 16 threads per Q5_K block (176 B -> codes 128 B, hdr 16 B, hbits 32 B).
// Stride 176 is 16-byte aligned; bp+16 and bp+48 are 16-byte aligned when raw is 16-byte aligned.
template <bool ALIGN16>
__global__ void k_repack_q5k(const uint8_t* __restrict__ raw,
                             uint8_t* __restrict__ codes,
                             uint8_t* __restrict__ hdr,
                             uint8_t* __restrict__ hbits,
                             size_t n_blocks) {
    const size_t blk = ((size_t)blockIdx.x << 4) + (threadIdx.x >> 4);
    if (blk >= n_blocks) return;
    const uint32_t sub = threadIdx.x & 15u;
    const uint8_t* bp = raw + blk * 176u;

    if (sub < 4u) {
        const uint32_t w = ALIGN16
            ? reinterpret_cast<const uint32_t*>(bp)[sub]
            : ld_u32_any(bp + sub * 4u);
        reinterpret_cast<uint32_t*>(hdr + blk * 16u)[sub] = w;
    }

    const uint32_t g = sub >> 2;
    const uint32_t k = sub & 3u;
    const uint8_t* q = bp + 48u + g * 32u + k * 8u;
    const uint8_t* qh = bp + 16u + k * 8u;
    uint32_t a, b, qh0, qh1;
    if constexpr (ALIGN16) {
        const uint2 v = *reinterpret_cast<const uint2*>(q);
        a = v.x;
        b = v.y;
        const uint2 h = *reinterpret_cast<const uint2*>(qh);
        qh0 = h.x;
        qh1 = h.y;
    } else {
        a = ld_u32_any(q);
        b = ld_u32_any(q + 4u);
        qh0 = ld_u32_any(qh);
        qh1 = ld_u32_any(qh + 4u);
    }

    uint8_t* cg = codes + blk * 128u + g * 32u;
    reinterpret_cast<uint32_t*>(cg)[k] = pack_lo_4(a, b);
    reinterpret_cast<uint32_t*>(cg + 16u)[k] = pack_hi_4(a, b);

    const uint32_t bit0 = 2u * g;
    const uint32_t bit1 = bit0 + 1u;
    uint32_t v0 = 0, v1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (qh0 >> (i * 8)) & 0xFFu;
        const uint32_t b1 = (qh1 >> (i * 8)) & 0xFFu;
        v0 |= ((b0 >> bit0) & 1u) << i;
        v1 |= ((b0 >> bit1) & 1u) << i;
        v0 |= ((b1 >> bit0) & 1u) << (i + 4);
        v1 |= ((b1 >> bit1) & 1u) << (i + 4);
    }
    uint8_t* hb = hbits + blk * 32u;
    hb[(2u * g) * 4u + k] = (uint8_t)v0;
    hb[(2u * g + 1u) * 4u + k] = (uint8_t)v1;
}

// 8 threads per Q6_K block (210 B -> codes 128 B, hdr 16 B, hbits 64 B, d 2 B).
// Stride 210 is only 2-byte aligned, so raw loads use 2-byte (or byte) helpers.
template <bool ALIGN2>
__global__ void k_repack_q6k(const uint8_t* __restrict__ raw,
                             uint8_t* __restrict__ codes,
                             uint8_t* __restrict__ hdr,
                             uint8_t* __restrict__ hbits,
                             uint16_t* __restrict__ d_out,
                             size_t n_blocks) {
    const size_t blk = ((size_t)blockIdx.x << 5) + (threadIdx.x >> 3);
    if (blk >= n_blocks) return;
    const uint32_t ch = threadIdx.x & 7u;
    const uint8_t* bp = raw + blk * 210u;

    if (ch < 4u) {
        const uint8_t* hp = bp + 192u + ch * 4u;
        const uint32_t w = ALIGN2 ? ld_u32_a2(hp) : ld_u32_any(hp);
        reinterpret_cast<uint32_t*>(hdr + blk * 16u)[ch] = w;
    }
    if (ch == 0u) {
        const uint8_t* dp = bp + 208u;
        d_out[blk] = ALIGN2 ? *reinterpret_cast<const uint16_t*>(dp) : ld_u16_any(dp);
    }

    const uint32_t n = ch >> 2;        // 0 or 1
    const uint32_t q = ch & 3u;        // 0..3
    const uint8_t* ql_src = bp + n * 64u + ((q & 1u) ? 32u : 0u);
    const uint8_t* qh_src = bp + 128u + n * 32u;
    const bool use_hi = (q >= 2u);
    const uint32_t qh_shift = 2u * q;

    uint32_t* cg = reinterpret_cast<uint32_t*>(codes + blk * 128u + ch * 16u);
    #pragma unroll
    for (uint32_t j4 = 0; j4 < 4u; ++j4) {
        const uint8_t* qp = ql_src + j4 * 8u;
        const uint32_t a = ALIGN2 ? ld_u32_a2(qp) : ld_u32_any(qp);
        const uint32_t b = ALIGN2 ? ld_u32_a2(qp + 4u) : ld_u32_any(qp + 4u);
        cg[j4] = use_hi ? pack_hi_4(a, b) : pack_lo_4(a, b);
    }

    uint32_t w4 = 0, w5 = 0;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        const uint32_t hh = (qh_src[l] >> qh_shift) & 3u;
        if (hh & 1u) w4 |= (1u << l);
        if (hh & 2u) w5 |= (1u << l);
    }
    uint32_t* hb = reinterpret_cast<uint32_t*>(hbits + blk * 64u + ch * 8u);
    hb[0] = w4;
    hb[1] = w5;
}

// 8 threads per Q8_0 block (34 B -> codes 32 B int8, scales 2 B f16).
// Stride 34 is only 2-byte aligned, so raw loads use 2-byte (or byte) helpers.
template <bool ALIGN2>
__global__ void k_repack_q8_0_soa(const uint8_t* __restrict__ raw,
                                  int8_t* __restrict__ codes,
                                  uint16_t* __restrict__ scales,
                                  size_t n_blocks) {
    const size_t blk = ((size_t)blockIdx.x << 5) + (threadIdx.x >> 3);
    if (blk >= n_blocks) return;
    const uint32_t t = threadIdx.x & 7u;
    const uint8_t* bp = raw + blk * 34u;

    if (t == 0u) {
        scales[blk] = ALIGN2 ? *reinterpret_cast<const uint16_t*>(bp) : ld_u16_any(bp);
    }
    const uint8_t* q = bp + 2u + t * 4u;
    const uint32_t w = ALIGN2 ? ld_u32_a2(q) : ld_u32_any(q);
    reinterpret_cast<uint32_t*>(codes + blk * 32u)[t] = w;
}

}  // namespace detail

inline void launch_q4k(const void* raw, void* codes, void* hdr,
                       size_t n_blocks, hipStream_t stream) {
    if (!n_blocks) return;
    const uint32_t grid = (uint32_t)((n_blocks + 15u) / 16u);
    const auto* rp = static_cast<const uint8_t*>(raw);
    if ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(codes) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(hdr) & 3u) == 0u) {
        detail::k_repack_q4k<true><<<grid, 256, 0, stream>>>(
            rp, static_cast<uint8_t*>(codes), static_cast<uint8_t*>(hdr), n_blocks);
    } else {
        detail::k_repack_q4k<false><<<grid, 256, 0, stream>>>(
            rp, static_cast<uint8_t*>(codes), static_cast<uint8_t*>(hdr), n_blocks);
    }
}

inline void launch_q5k(const void* raw, void* codes, void* hdr, void* hbits,
                       size_t n_blocks, hipStream_t stream) {
    if (!n_blocks) return;
    const uint32_t grid = (uint32_t)((n_blocks + 15u) / 16u);
    const auto* rp = static_cast<const uint8_t*>(raw);
    if ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(codes) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(hdr) & 3u) == 0u) {
        detail::k_repack_q5k<true><<<grid, 256, 0, stream>>>(
            rp, static_cast<uint8_t*>(codes), static_cast<uint8_t*>(hdr),
            static_cast<uint8_t*>(hbits), n_blocks);
    } else {
        detail::k_repack_q5k<false><<<grid, 256, 0, stream>>>(
            rp, static_cast<uint8_t*>(codes), static_cast<uint8_t*>(hdr),
            static_cast<uint8_t*>(hbits), n_blocks);
    }
}

inline void launch_q6k(const void* raw, void* codes, void* hdr, void* hbits, void* d_out,
                       size_t n_blocks, hipStream_t stream) {
    if (!n_blocks) return;
    const uint32_t grid = (uint32_t)((n_blocks + 31u) / 32u);
    const auto* rp = static_cast<const uint8_t*>(raw);
    if ((reinterpret_cast<uintptr_t>(rp) & 1u) == 0u &&
        (reinterpret_cast<uintptr_t>(codes) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(hdr) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(hbits) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(d_out) & 1u) == 0u) {
        detail::k_repack_q6k<true><<<grid, 256, 0, stream>>>(
            rp, static_cast<uint8_t*>(codes), static_cast<uint8_t*>(hdr),
            static_cast<uint8_t*>(hbits), static_cast<uint16_t*>(d_out), n_blocks);
    } else {
        detail::k_repack_q6k<false><<<grid, 256, 0, stream>>>(
            rp, static_cast<uint8_t*>(codes), static_cast<uint8_t*>(hdr),
            static_cast<uint8_t*>(hbits), static_cast<uint16_t*>(d_out), n_blocks);
    }
}

inline void launch_q8_0_soa(const void* raw, size_t n_rows, size_t width,
                            int8_t* codes, uint16_t* scales, hipStream_t stream) {
    if (width % 32u != 0u)
        throw std::runtime_error("launch_q8_0_soa: width must be a multiple of 32");
    const size_t n_blocks = n_rows * (width / 32u);
    if (!n_blocks) return;
    const uint32_t grid = (uint32_t)((n_blocks + 31u) / 32u);
    const auto* rp = static_cast<const uint8_t*>(raw);
    if ((reinterpret_cast<uintptr_t>(rp) & 1u) == 0u &&
        (reinterpret_cast<uintptr_t>(codes) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(scales) & 1u) == 0u) {
        detail::k_repack_q8_0_soa<true><<<grid, 256, 0, stream>>>(rp, codes, scales, n_blocks);
    } else {
        detail::k_repack_q8_0_soa<false><<<grid, 256, 0, stream>>>(rp, codes, scales, n_blocks);
    }
}

}  // namespace scoria::kq_repack
