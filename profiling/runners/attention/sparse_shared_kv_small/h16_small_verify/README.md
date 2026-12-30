# h16_small_verify

`cute_paged_decode` for 16 heads (TP8) and at most 18 rows. One and two requests run a
single-launch warp-MMA kernel (`attention.cu`) with a DSMEM merge inside the cluster:
256 tokens per CTA for 1 request, 128 for 2. Up to 18 rows otherwise run a CuTe TMA ring
(`ring{1,2}.ptx.in`), Q loads overlapping the page-table reads; when twice the rows fit in
the SMs, two CTAs of one cluster share each row. The warp kernel centers the exponent on
the split maximum; the ring clamps exponents to the positive E4M3 range and builds the
numerator and denominator from the same encoded weights.

Entry: `kernel.make_launch(args, page=16)` with Q, physical KV, logical page selection,
block table, per-row request ID, per-row causal position and a preallocated output.
Contiguous E4M3FN Q/KV on CUDA, int32 metadata, BF16 output, 16-token pages, 1-128
selected pages, QK256/V192. Build the closure before graph capture; each in-flight call
needs its own output and closure.

`attention.cu` is built with nvcc on first use (`sparse_shared_kv_small.native_library`,
SM100a + SM103a). The profile rows were measured with a CUDA 13.1 build of it, whose SASS
the same flags reproduce; nvcc 13.0 emits different SASS.

Contains code derived from FlashAttention-4 ([license](LICENSE.FA4)) and FlashMLA
([license](LICENSE.FlashMLA)).
