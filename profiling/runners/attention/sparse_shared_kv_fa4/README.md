# Sparse shared-KV prefill on Blackwell

The B200 registrar uses this CuTe kernel for 128-head MSA2 prefill. Each 512-thread CTA processes one query row. The launcher binds a contiguous E4M3 query [rows, heads, 256], an E4M3 shared KV cache [physical tokens, 256], int32 selected logical pages, a per-request page table, request IDs, inclusive positions and a BF16 destination [rows, heads, 192]. Each page contains 16 tokens. The first 64 channels participate in QK only. Duplicate pages retain their multiplicity. Padding uses −1 and empty rows return zero.

Call `make_launch((q, kv, blocks, table, req, pos, out), 16)` before CUDA Graph capture. Call the returned function on the current stream after updating tensor contents. Rebuild it when a tensor address or shape changes. Include all three PTX templates when copying the package.

Warp 13 loads each selected 4 KiB KV page through a single tensor map. Warp 12 issues QK and PV. Warps 0–7 alternate 128-token score tiles. Each head advances its softmax anchor when the tile maximum exceeds the anchor by 5.5 natural-log units. The denominator accumulates FP32 weights, and PV consumes unnormalized E4M3 weights. Warps 8–11 apply each affected head’s scale to the existing TMEM O accumulator in three 64-channel panels before the current PV. Masks depend on selection and causal position. Each row makes a single pass over its selected tiles.

The blocking qualification compares BF16 output with a separate FP32 reference, using the attention-weighted absolute V contribution and a conditioned 6% relative L2 gate. Both SM100a and SM103a compile offline via `python -m profiling.runners.attention.sparse_shared_kv_fa4.compile_sm`. The optional `trace=True` argument enables per-warp IKET ranges for separate diagnostic launches. See the registrar’s FINAL.md for B200 measurements, qualification inputs and B300 work files.

The warp roles, TMEM aliasing and instruction sequences draw on FlashAttention-4. The page gathers, causal metadata and shared KV views implement the MSA2 ABI. [Upstream source](https://github.com/Dao-AILab/flash-attention/tree/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute) and [license](LICENSE.FA4)
