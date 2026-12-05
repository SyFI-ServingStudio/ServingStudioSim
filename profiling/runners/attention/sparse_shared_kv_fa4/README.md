# Sparse shared-KV prefill on Blackwell, persistent cross-row variant with a cheaper softmax tile (route D)

The B200 registrar uses this CuTe kernel for 128-head MSA2 prefill (backend `fa4_paged_prefill`). Same ABI and launcher as `msa2_fa4_crossrow` and `msa2_fa4_cooperative_exp`: call `make_launch((q, kv, blocks, table, req, pos, out), 16)` before CUDA Graph capture, then call the returned function on the current stream. When R <= 148 it returns the bundled base kernel (`base1/`), unchanged.

Changes against `msa2_fa4_crossrow` (registered as 376133d6) (persistent path only; generator `GENERATOR_softmax.py.txt`, `make(..., extra=ce_id, emu=20)`):

1. exp2 split: 20 of the 32 element pairs per thread use the FMA/ALU exp2 emulation (crossrow: 16), 12 use MUFU.EX2. MUFU per SMSP per tile drops from 512 to 384 cycles.
2. Ring index math uses `and`/`shr` instead of `rem.u32`/`div.u32` by 4. ptxas had emitted a generic u32 divide (I2F, MUFU.RCP, F2I) after the P barrier, ahead of the PV MMAs.
3. The correction warpgroup writes the PV ones column (and its proxy fence) as soon as QK(t) completes (S-full barrier), before it waits for the tile max. Only the scale and mask work remains after softmax publishes the max.

Output is not bitwise identical to crossrow, because of change 1. The max abs diff is 0.0176 (3.5% of max |O|). The FP32 oracle passes everywhere with 0 failures. Changes 2 and 3 alone are bitwise identical.

Both SM100a and SM103a compile offline: `python -m profiling.runners.attention.sparse_shared_kv_fa4.compile_sm`. `trace=True` exists only on the R <= 148 base path; the profiler runner calls `make_launch(args, 16)` without it. This directory is the frozen package `msa2_fa4_softmax` (SHA256SUMS digest 4ac3c79e…ded6ff), copied file for file except README and evidence/; `ruff.toml` is local. READY and evidence/ live in `m4-explore/x-fa4/routes/d_softmax/frozen/msa2_fa4_softmax/` of the workspace.

The warp roles, TMEM aliasing and instruction sequences draw on FlashAttention-4. [Upstream source](https://github.com/Dao-AILab/flash-attention/tree/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute) and [license](LICENSE.FA4)
