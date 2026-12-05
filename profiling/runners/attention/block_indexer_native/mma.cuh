#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace block_indexer {
__device__ unsigned shared_addr(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ uint64_t matrix_desc(const void *p) {
    return (shared_addr(p) >> 4) | (1ull << 46) | (32ull << 32) | (4ull << 61);
}

__device__ void copy_scales(unsigned tm, const void *src) {
    uint64_t desc = (shared_addr(src) >> 4) | (1ull << 46) | (8ull << 32);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tm), "l"(desc) : "memory");
}

__device__ int scale_index(int i) { return (i & ~127) + (i & 31) * 4 + ((i & 127) >> 5); }

template <int N, int Half>
__device__ void mma_scaled(unsigned tm, uint64_t a, uint64_t b, unsigned sa, unsigned sb) {
    // Packed E2M1, E8M0 block scales, both K major, M128 x N x K64.
    constexpr unsigned descriptor = (1u << 7) | (1u << 10) | ((N / 8) << 17) | (1u << 23) | (8u << 24) |
                                    (Half * 2u << 29) | (Half * 2u << 4);
    asm volatile("{ .reg .pred accumulate; setp.ne.u32 accumulate, %6, 0;"
                 "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                 "[%0], %1, %2, %3, [%4], [%5], accumulate; }" ::"r"(tm),
                 "l"(a + 2 * Half), "l"(b + 2 * Half), "r"(descriptor), "r"(sa), "r"(sb), "r"(Half)
                 : "memory");
}

__device__ unsigned long long timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ unsigned ordered(float score) {
    unsigned bits = __half_as_ushort(__float2half_rn(score * 0.08838834764831845f));
    if (bits == 0x8000)
        bits = 0;
    return bits ^ (bits & 0x8000 ? 0xffff : 0x8000);
}
} // namespace block_indexer
