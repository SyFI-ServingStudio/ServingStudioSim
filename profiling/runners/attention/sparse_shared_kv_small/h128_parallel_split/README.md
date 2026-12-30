# h128_parallel_split

`cute_paged_decode` for 128 heads (DP attention) and at most 18 rows: 16 KV splits for one
request, 8 for two. Two independent warps issue the Q and KV TMA; within a split each head
keeps its own maximum and probabilities are encoded as one E4M3 plane. The main CuTe kernel
(`split{8,16}.ptx.in`) writes BF16 numerators, FP32 denominators and centers; a separate CUDA
kernel (`merge.cu`) merges the splits.

Entry: `kernel.make_launch(args, page=16)` with Q, physical KV, logical page selection,
block table, per-row request ID, per-row causal position and a preallocated output.
Contiguous E4M3FN Q/KV on CUDA, int32 metadata, BF16 output, 16-token pages, 1-128
selected pages, QK256/V192. Build the closure before graph capture; each in-flight call
needs its own output and closure.

`merge.cu` is built with nvcc on first use (`sparse_shared_kv_small.native_library`,
SM100a + SM103a). The profile rows were measured with a CUDA 13.1 build of it, whose SASS
the same flags reproduce; nvcc 13.0 emits different SASS.

Contains code derived from FlashAttention-4 ([license](LICENSE.FA4)).
