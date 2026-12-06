# Sparse shared-KV prefill on Blackwell, persistent cross-row variant with the row epilogue on the softmax warps (route E)

The B200 registrar uses this CuTe kernel for 128-head MSA2 prefill (backend `fa4_paged_prefill`). Same ABI and launcher as `msa2_fa4_softmax`, `msa2_fa4_crossrow` and `msa2_fa4_cooperative_exp`: call `make_launch((q, kv, blocks, table, req, pos, out), 16)` before CUDA Graph capture, then call the returned function on the current stream. When R <= 148 it returns the bundled base kernel (`base1/`), unchanged.

Changes against `msa2_fa4_softmax` (registered as 8e9a164f) (persistent path only; generator `GENERATOR_ring.py.txt`, `make(..., extra=chain(sepi_peel, nsleep(['W_SQK','W_STAT'])))`):

1. The row epilogue (read O and the mass column from TMEM, normalize, bf16 into the SMEM staging buffer, O-free and staged arrives) moves from the correction warpgroup to the two softmax warpgroups. Each softmax group reads 96 of the 192 O columns, right after it has published P for tile 0 of the next row, so PV(tile 0) no longer waits for the correction warps' full epilogue followed by their tile-0 work. The O-free and staged mbarrier counts change from 128 to 256.
2. Tile 0 of each row is peeled out of the softmax loop, so the hot loop keeps a single back-edge.
3. The correction warps' two mbarrier spin loops (S full, tile max) back off with `nanosleep 32`.

Output is bitwise identical to `msa2_fa4_softmax` on every tested shape, including the R <= 148 fallback and H16.

Both SM100a and SM103a compile offline: `python -m profiling.runners.attention.sparse_shared_kv_fa4.compile_sm` (compiles with `--keep-ptx` so ptxas really runs). `trace=True` exists only on the R <= 148 base path; the profiler runner calls `make_launch(args, 16)` without it. This directory is the frozen package `msa2_fa4_ring` (SHA256SUMS digest c3cba280…a9bc), copied file for file except README, READY, SHA256SUMS and evidence/; `ruff.toml` is local. READY and evidence/ live in `m4-explore/x-fa4/routes/e_ring/frozen/msa2_fa4_ring/` of the workspace.

The warp roles, TMEM aliasing and instruction sequences draw on FlashAttention-4. [Upstream source](https://github.com/Dao-AILab/flash-attention/tree/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute) and [license](LICENSE.FA4)
