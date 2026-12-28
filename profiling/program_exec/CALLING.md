# The kernels of GLM-5.3-Flash: how to call them

Unison's IR says what each kernel computes. This page has the call details it leaves out: import path, argument layout, whether strided input is accepted, what is written in place, how weights are prepared, and where tuning results come from.

- Sources are relative to `vllm/` at 5629b2614, written `file:line`. "Measured" means a comparison in the same image: layer 4 written this way matches the reference engine bit by bit (Slurm 33166, 33261),
  and layer 3 gives the argument shapes and strides of the engine's real calls (33261, `logs/l4/33261.ref3.log`). Anything without a source is marked "unverified".
- The engine's per-token tensors are all [rows, …], decode rows first, then prefill (`models/glm5next/nvidia/sparse_indexer.py:244`).
- Shapes, formulas, constants and order are in the IR: `calls` follow the engine's launch order, `math` is the formula, `note` is what the formula does not say and is easy to get wrong. The IR has no integer dtypes: index tensors (int32, int64) are recorded as fp32.
- In a process of your own, call `vllm.v1.worker.workspace.init_workspace_manager(device)` before decode's top-k (the engine does it in `v1/worker/gpu_worker.py:583`); without it there is no workspace.
- "Tuning": FlashInfer kernels use what the engine tuned at startup (see fused MoE); `@triton.autotune` kernels choose when a process first sees a new shape; the others have no tuning.

## Used by both the KDA and the DSA layers

### mHC (`mhc_fused_post_pre_rms_norm`)
- `vllm.model_executor.kernels.mhc.tilelang.mhc_fused_post_pre_tilelang` (`:980`).
- x [rows, 4096] bf16, residual [rows, 4, 4096] bf16, post [rows, 4, 1] and comb [rows, 4, 4] fp32; returns (residual, post, comb, the normalized sublayer input).
- It does not write its inputs (docstring "Never writes to its inputs"). `…_reuse_residual` writes residual in place; GLM does not use it, and the IR also records the new residual stream as a new tensor.
- fn is converted to fp32; scale and base are fp32 (`models/glm5next/common/model.py:561-572`); the norm weight is bf16. `n_splits=1, tile_n=1` (`:788` in the same file): the kernel chooses by shape and ignores both.
- Strided input: unverified.

### bf16 linear (`torch_linear_vllm`)
- `torch.nn.functional.linear(x, weight)`, no bias. The input may be a part of in_proj's output (f_a, g_a, stride 24896; measured). Weights need no preparation.

### FP8 linear (activation quantization + DeepGEMM)
- **Only the shared experts and the dense FFN run this way.** DSA's fused_qkv_a, q_b, kv_b and o_proj are FP8 in the checkpoint too, but the engine multiplies by the scale on load and gets bf16, so they are bf16 linears as above (in the IR these parameters have dtype bf16 and checkpoint_dtype fp8_e4m3).
- Quantization: `vllm.model_executor.layers.quantization.utils.fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)` (`:766`). Each row must be contiguous (`x.stride(-1) == 1`).
  The scale is int32 [rows, ceil(groups/4)], 4 UE8M0 per int32, stride (1, rows rounded up to a multiple of 4).
- GEMM: `vllm.utils.deep_gemm.fp8_gemm_nt((x, x_scale), (w, w_scale), out)` (`:600`; the engine calls it in `model_executor/kernels/linear/scaled_mm/deep_gemm.py:137`); out is bf16, allocated by the caller.
- Weights: the checkpoint's `weight_scale_inv` is a scale to **multiply** by, and not an integer power of 2. Restore with `w.float() * scale`, then quantize again with `per_block_cast_to_fp8(…, [128, 128], use_ue8m0=True)`
  (import from `vllm.utils.deep_gemm`, `:1099`; the engine calls it in `fp8_utils.py:1096-1154`); `transform_sf_into_required_layout` packs the scale (`:1169`). Concatenate gate‖up and q_a‖kv_a first, then do this (measured, shared experts).

## KDA layers

### Short convolution, with prefill (`gdn_causal_conv_prefill`)
- `vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_fn` (`:513`); the engine calls it in `models/glm5next/common/kda.py:632`.
- x is the transposed [24576, rows], passed straight as a part of in_proj's output, stride (1, 24896) (measured; `validate_data` defaults to False, and even True only requires stride 1 in some dimension).
- The weight is fp32 [24576, 4] (bf16 in the checkpoint; with bf16 about a third of the outputs differ in the last bit, measured). `compute_causal_conv1d_metadata` (`v1/attention/backends/utils.py:1203`) gives `metadata`.
- The output is a new tensor. The state pool is updated in place by `cache_indices`; a sequence with `has_initial_state=False` starts from zeros.

### Short convolution, decode only (`gdn_causal_conv_decode`)
- `causal_conv1d_update` in the same file (`:1120`). x [rows, 24576], stride (24896, 1) (measured); **the result overwrites x**, and the state pool is updated in place. Same weight as with prefill.

### `gather_initial_states` / `scatter_states`
- `vllm.model_executor.layers.mamba.ops.{gather_initial_states:45, scatter_states:73}`.
- `gather(state, indices, has_initial_state)` returns a new dense tensor, zeros in the rows of new requests; `scatter(state, src, indices)` writes state in place. indices are int32 or int64; each slot must be contiguous, the rows need not be.

### Chunk prefill (`flashkda`)
- After `import vllm._flashkda_C`, call `torch.ops._flashkda_C.fwd(q, k, v, g, beta, head_dim**-0.5, out, workspace, A_log, dt_bias, lower_bound, initial_state, final_state, cu_seqlens, None, None)`
  (`models/glm5next/common/kda.py:400-450`). The last two are prefix checkpoints, None when unused.
- q, k, v [1, rows, 64, 128] bf16 **may be strided by row**: the engine passes three parts of the convolution output directly, with the comment "passed without a copy"; dropping the copy changes no bit (measured). The engine calls `.contiguous()` on g, initial_state and cu_seqlens, which are contiguous already, so no extra kernel launches.
- beta is the bf16 logits before the sigmoid; A_log [64] and dt_bias [64, 128] are fp32; the caller allocates out and final_state; the workspace size comes from `torch.ops._flashkda_C.get_workspace_size(rows, heads, sequences)`.
- Whether to copy depends on the engine version: from `b443c1cc4e` (2026-09-14, the first version with FlashKDA) GLM calls `.contiguous()` on each of q, k, v; `602811546b` (2026-10-31) removes it;
  GLM at `3f667d7eb` has no FlashKDA path. The runner tells them apart by `strided_qkv`: rows with this key do not copy, rows without it include three real copies. The deployment option is `kda_qkv_copies`, no copy by default.
- The Triton path is `chunk_kda_with_fused_gate`, which needs a sigmoid over beta first (`:742` in the same file); `kda_prefill_backend` decides which path GLM-5.3-Flash takes in this version.
- The error text in `kda_chunk_prefill_vllm_triton.py:141-149` says otherwise: that a sequence of length 1 is always decode and never reaches prefill. In the engine only a length-1 sequence **with old state** is decode; a new request with a single token counts as prefill, which masks
  the old state in the slot (`v1/attention/backends/gdn_attn.py:376-398`). Unison's `one_token_prompt` agrees with the engine; the error text is wrong.

### Recurrent decode (`kda_recurrent_decode`)
- `vllm.models.glm5next.nvidia.ops.third_party.kda.fused_recurrent_kda` (`kernels.py:148`).
- q, k, v [1, rows, 64, 128] and beta [1, rows, 64] are read by token stride, no copy needed (`:127-130, 177`). `sigmoid_beta=True, compute_gate=True`; the function flattens A_log and dt_bias itself.
- The state pool is updated in place by `ssm_state_indices`; the caller may give out, which must be contiguous (`:81`). `@triton.autotune`.

### Output norm (`gdn_gated_rms_norm`)
- `vllm.third_party.flash_linear_attention.ops.kda.rms_norm_gated(x, g, weight, None, "sigmoid", eps=1e-5)` (`:407`).
- Pass g as [rows, 64, 128]: the function takes the head count from the second-to-last dimension. At width 128, g may be strided by row; a strided x is copied by the function (`:421-427`). Returns a new tensor.

## MoE

### Gate (`gemm_fp32_output`)
- Up to 16 rows: `vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm(x, weight)` (`:340`), both bf16, returns fp32 [rows, 288].
- More rows: `torch.mm(x, weight.T, out_dtype=torch.float32)` (`model_executor/layers/fused_moe/router/gate_linear.py:382`). The logits of the two paths differ by about 1.3e-6 (measured). Weights need no preparation.

### SwiGLU (`clamped_swiglu`)
- `vllm.model_executor.layers.fused_moe.utils.swiglu_limit_func(out, gate_up, 10.0)` (`:819`), on top of `torch.ops._C.silu_and_mul_with_clamp`. The first half is the gate; it writes the caller's out.

### Activation quantization for the routed experts
- `fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=True)` (`:632`), eps 1e-10, scale in fp32. The returned scale has logical shape [rows, 32] and stride (1, rows); its transpose [32, rows] is contiguous,
  exactly what the next kernel wants, so no transpose launches (`model_executor/layers/fused_moe/oracle/fp8.py:806-810`; measured `[32, 4608] stride [4608, 1]`).

### Fused MoE (`flashinfer_trtllm`)
- `flashinfer.fused_moe.trtllm_fp8_block_scale_moe` (called in `model_executor/layers/fused_moe/experts/trtllm_fp8_moe.py:535`). Run `import vllm.model_executor.layers.fused_moe` first, or the imports are circular (measured).
- hidden_states FP8 [rows, 4096], hidden_states_scale fp32 [32, rows], routing_logits fp32 [rows, 288]. Returns a new tensor.
- Expert weights: swap gate‖up to up‖gate (`flashinfer_utils.swap_w13_to_w31`, the scale too), then `_shuffle_deepseek_fp8_moe_weights` (`:470`) arranges them as BlockMajorK,
  shapes [288, 32, 4096, 128] and [288, 16, 4096, 128]. The scale is the checkpoint's own fp32 value with `clamp(min=1e-10)` (`:656-666`), **not** quantized again.
- `routing_method_type=2, weight_layout=2, fp8_quantization_type=1, use_shuffled_weight=True, tune_max_num_tokens=8192`; `gemm1_clamp_limit` is an fp32 tensor with one value per expert (measured).
- Tuning: at startup `model_executor/warmup/kernel_warmup.py:585` runs `flashinfer_autotune`. One GPU uses the cache FlashInfer manages itself (`autotune_v2`); multiple ranks, PP or multiple nodes use
  `flashinfer_autotune_root()/<config hash>/autotune_configs_dp<d>_rank<r>.json` (`flashinfer_autotune_cache.py:40-110`). To reuse the engine's results: `flashinfer.autotune_cache.autotune_v2(mode="replay")`.
  `autotune_v2` attaches to the **whole process** by default, not only to the MoE: without the engine's cache a whole decode layer at 512 rows takes 1891 µs, with it 1461 µs, because two GEMMs of the fused MoE get other kernels (measured).
  Row counts beyond the tuned buckets (such as 4608) fall back to the default tactic (-1), in the engine too.
  The L1 runner uses its own cache (`profiling/runners/autotune_cache.py`) and may pick different GEMMs: a mixed layer at 4608 rows differs by about 2%, with the same values (measured).

### Stream of the shared experts
- Up to 256 rows (`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`) they run on a side stream and launch before the gate (`_forward_impl` in `model_executor/layers/fused_moe/runner/moe_runner.py`; measured at 128 rows);
  with more rows they run on the main stream: gate, shared experts, routed experts (measured).

## DSA layers

### RMSNorm of q and kv
- `vllm.models.common.ops.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps)` (`fused_qk_rmsnorm.py:195`). q [rows, 1536] and kv [rows, 512] are two parts of one output, stride 2048; each row must be contiguous, and so must the weights. Returns two new tensors.

### Absorption (`q_absorb`, `v_up`)
- `torch.bmm(q.transpose(0, 1), W_UK_T, out=…)` and `torch.bmm(x, W_UV, out=out.transpose(0, 1))`; both write straight into the transposed view of [rows, heads, …] (`model_executor/layers/attention/mla_attention.py:1154, 1514`).
- `kv_b_proj` bf16 [heads·512, 512] (per head 256 for the key and 256 for the value; `qk_nope_head_dim` is 256, not 512) is transposed, split by head into W_UK and W_UV, and arranged as W_UK_T [64, 256, 512] and W_UV [64, 512, 256] (`:409-425, 1424-1426`).
- q is quantized to FP8 with the fixed scale 1.0, in `_DecodeConcatQuantFP8` (`:1155-1161`).

### Order of the whole layer (the IR has the same order)
- A mixed batch selects for the prefill rows first, then for the decode rows: scoring, top-k, conversion to int64, expansion and the buffer write launch once for each; the two expansions together cover the batch.
- The latent KV goes into the MLA cache **before** the q absorption, decode and prefill rows in one write.
- When a chunk does not start on a pool boundary, the pool across its start is neither written nor completed (docstring "Assumes pool-aligned chunk starts" in `sparse_indexer.py`); with fewer than 4 prefill rows the whole pool write does not launch.
- A new request with only 1 token is a decode row in DSA and a prefill row in KDA.

### Three small indexer kernels
- `_fused_indexer_k_norm` (`:55`) and `_fused_indexer_weight_scale` (`:63`) in `vllm.models.glm5next.common.attention`, both `torch.compile`, compiled on the first call; they return new tensors. k is a part of a [rows, 160] output, stride 160 (measured).
  - `_fused_indexer_k_norm(x, weight, bias, 128, 1e-6)`: weight and bias are fp32 `torch.nn.Parameter`. With plain tensors inductor generates a loop reduction (`triton_red_*`) where the engine has a persistent one (`triton_per_*`), and the last bit differs (measured).
    Autotuning picks the persistent XBLOCK from 1, 8, 32; the engine's result equals XBLOCK=1. With 8 or 32 at most 0.006% of the elements differ in the last bit, by at most 0.0156 (measured). When the first compilation sees very few rows (2), XBLOCK=1 is the only candidate.
  - `_fused_indexer_weight_scale(weights, q_scale, scale)`: weights [rows, 32], q_scale **[rows, 32, 1]** (one more dimension), scale = 128^-0.5 · 32^-0.5 = 0.015625; all three fp32.
- `head_weights` is `torch.mm(hidden.float(), wp_fp32)`: hidden and the weight are converted to fp32 first, so that bf16 error does not change close rankings (`:298-306, 316-318`).
- `vllm.models.glm5next.nvidia.ops.kpool_compress.fwht128_quant_fp8(q)` (`:110`): view q as contiguous [rows·32, 128] bf16; returns FP8 and an fp32 scale [rows·32, 1].

### The four kpool state kernels (same file)
- cache: uint8 [pages, 32 pools per page, 132] (measured). 132 is only the total bytes per pool; **a page does not interleave pool by pool**: all keys come first (128 bytes of FP8 per pool), then all scales (4 bytes per pool, the same UE8M0 four times).
  The IR's `math.pools_per_page` is the page size used for pricing, not this number. tail: bf16 [blocks, 2, ring, 128], half 0 is the key, half 1 the gate score. ape (position bias) [4, 128] fp32, bf16 in the checkpoint.
- `kpool_compress_and_write_cache` (`:269`): the input is gathered first as [n, 4, 128] (`sparse_indexer.py:97-112`, one row per token, incomplete ones skipped by `write_mask`); it writes the cache in place.
  `(cache, slot_k, slot_score, ape, loc, pool_size=4, head_dim=128, write_mask=…, round_scale=True)`: the key parameter is called `slot_k`; `loc` holds flat int64 indices (-1 in rows that end no pool, blocked by `write_mask`). It copies strided inputs itself (`:310-319`).
- `kpool_seed_tail_cache(tail, key, gate_score, tslot, kpool, head_dim=128)` (`:435`): writes tail in place; the 5th argument is the pool size 4 and is required; tslot is int32; `tail.stride(3)==1`, `stride(2)==128`.
- `kpool_decode_update_and_maybe_write_cache_batched` (`:646`): key and score [requests, 1, 128]; writes tail in place, and the cache too when a pool fills up.
- `expand_pools_and_append_tail(pool_ids, seq_lens, 4)` (`:904`): pool_ids is int64 [rows, 512]; returns int32 [rows, 2051]. In a mixed batch prefill and decode each call it once (measured).

### Prefill scoring and selection
- `vllm._custom_ops.cp_gather_indexer_k_quant_cache(cache, dst_k, dst_scale, block_table, cu_seq_lens)` (`_custom_ops.py:3592`): first copies these requests' pools into one contiguous range, into tensors the caller gives. In the IR it is `dsa.prefill_glue.pool_key_gather`.
- `vllm.utils.deep_gemm.fp8_fp4_mqa_logits((q, q_scale), (k, k_scale), weights, ks, ke, max_seqlen_k)` (`:703`): q FP8 [rows, 32, 128], k [pools, 128], both scales int32 UE8M0,
  converted from fp32 by `mqa_logits_mx_inputs`. Row i sees only [ks[i], ke[i]); the output beyond that is not cleared.
- `torch.ops._C.top_k_per_row_prefill(logits, starts, ends, out, rows, stride0, stride1, k)` (`sparse_indexer.py:445`): writes an int32 out.
- The selected indices **may come in a different order on every run**; rerunning a batch changes the last bit of the attention output, and with the first run's pool_ids put back every bit matches (measured).

### Decode scoring and selection
- `vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits(…, indices=)` (`:807`): reads the paged cache [pages, pools per page, 1, 132] directly; q [rows, 1, 32, 128]; context_lens and block_tables are int32, and block_tables needs stride 1 in its last dimension;
  schedule_metadata comes from `get_paged_mqa_logits_metadata`; the output is `max_model_len // 4` wide.
- `vllm.model_executor.layers.indexer_topk.get_indexer_topk(backend)(logits, lens, next_n, out, k, max_seq_len)` (`:137`). `max_seq_len` counts **tokens** (longest position + 1), not pools. backend defaults to `auto`: cooperative up to 64 rows, persistent above (`:21, 264-285`). The order is not guaranteed here either.

### MLA cache and sparse attention
- The cache is uint8 [pages, 8576, 512], stride [4866048, 512, 1]: pages are not adjacent, so it cannot be viewed as [pages·8576, 512] (measured, on a single one-GPU deployment; whether others have the same page size is unverified). Read it through `.view(torch.float8_e4m3fn)`.
- Cache write: `vllm._custom_ops.concat_and_cache_mla(kv_c, k_pe, cache, slot_mapping, "fp8", scale, skip_scale=True)` (`:3252`), in place; k_pe is a tensor of width 0. The engine writes before the q absorption.
- Index conversion: `vllm.v1.attention.backends.mla.sparse_utils.triton_convert_req_index_to_global_index(…, return_valid_counts=True)` (`:493`); -1 is an empty place; it also returns the valid count of each row.
- `flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla` (called in `v1/attention/backends/mla/flashinfer_mla_sparse.py:660`): query [rows, 1, 64, 512] and the cache must have the same dtype (FP8); block_tables [rows, 1, 2176];
  `sparse_mla_top_k` gets the table width 2176, and `sparse_mla_top_k_lens` the real count of each row; bmm1_scale = 256^-0.5; at most 65535 rows per call; the caller allocates out.
  The engine gives a workspace of 413,138,944 bytes; 128 MiB is enough up to 4608 rows (measured).

### Prefill with short contexts: ordinary attention (`dsa.short_prefill_attention` = AttendAll)
- When every prefill request of the batch has a context ≤ 2048 (index_topk), HiSparse and `sparse_mla_force_mqa` are off, and the step is neither ShardQ nor PCP+DCP (`sparse_mla_attention.py:138, 451`), the engine's prefill rows take `MLACommonBaseImpl.forward_mha` (`mla_attention.py:1068, 3315`); decode rows still take the sparse attention above.
  The indexer still runs to the end (it writes causal indices without scoring). The IR exports `SparseSelected` by default; `--short-prefill-attention attend-all` exports this path, whose kernels have no rows in profile.db yet, hence no predicted time, and no execution adapters.
- `kv_b_proj(latent)` gives [rows, heads, 512], the first 256 the key and the last 256 the value, used as slices without a copy.
- `prefill_backend.run_prefill_new_tokens(q, k, v, return_softmax_lse=<has a prefix>)` (`v1/attention/backends/mla/prefill/flash_attn.py:468`): `flash_attn_varlen_func` underneath, causal, requests delimited by `query_start_loc`.
- With a continued request: `gather_and_maybe_dequant_cache` (`_custom_ops.py:3415`) copies the prefix out of the cache and restores it to bf16 → `kv_b_proj` again → `run_prefill_context_chunk` (`:492`, no mask, returns the LSE) →
  `merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse)` (`v1/attention/ops/merge_attn_states.py:71`). The logsumexp layout is [heads, rows]; the IR records [rows, heads].
  The engine splits a long prefix into several chunks (`chunked_context.chunks`); the IR has only one.
- There is also a masked MHA (longer contexts take `forward_mha` too, `mla_attention.py:1297`), possible only when the KV cache is not quantized (`sparse_mla_attention.py:101`); this deployment's cache is fp8, so it is never taken and the IR does not have it.
- Without a continued request, `output.copy_()` puts the result into the prefill rows of the output buffer.

### Sharding the prefill query by token (ShardQ, `--prefill-query-sharding by-tokens`)
- The split of each step, the size and lifetime of the exchange buffer, and which two objects need `use_shardq` are in the IR's top-level `query_sharding`; the interface of each call (what it returns, where row numbers start, how request ids are reordered) is in its `note`. This section has only what the IR lacks.
- The engine turns it on by default for TP>1 (`attention_config.sparse_mla_shard_q`, `config/attention.py:150`); the IR exports by-heads by default, like an engine with it off. The conditions beside the switch are in `sparse_mla_attention.py:771-780`: FlashInfer supports sparse MLA, no HiSparse, DCP and PCP both 1, cudagraph not FULL.
- Every step decides again (`v1/attention/ops/shardq.py:92-143`): the conditions are the four of `query_sharding.rule`, and the lower bound is the engine argument `sparse_mla_shard_q_min_tokens` (default 1024; `--shard-q-min-tokens` on export). Only requests with more than 1 + num_speculative_tokens rows in this step count:
  the engine treats shorter ones, 1-row continuations included, as decode. When the conditions fail, the whole step is split by head, as with it off; when they hold, the ordinary attention path is not taken.
- Two builders each build the metadata: `sparse_mla_attention.py:297-300, 483-486` (latent cache) and `v1/attention/backends/mla/indexer.py:1000-1012, 1552-1590` (pool cache). The stock engine marks both objects when it builds the attention layer (`mla_attention.py:612-631`).
- Indexer (`models/glm5next/nvidia/sparse_indexer.py:325-483`): the quantized query, the head weights and the position take "all decode rows + this rank's prefill rows" by `x[row_ids]`; only those prefill rows are scored, selected and expanded, and the result goes right after the decode rows in the index buffer.
  The key gather still covers all pools of the requests; the pool write, the latent cache write, q absorption, quantization and v up cover all rows. After the reordering, each row's ks and ke must follow the request it came from.
- `shardq.shard_q` (`:279`): fp8 query [rows, heads/tp, 512] → [this rank's rows, heads, 512]; `shardq.unshard_out` (`:325`): bf16 [this rank's rows, heads, 512] → back to the prefill rows' own places in [rows, heads/tp, 512].
  Both write other ranks' NVLink symmetric memory directly, with a barrier before and one after the write (a kernel each). All ranks must get here in the same order. Without symmetric memory the engine uses an NCCL all-to-all instead, which the IR does not have.
- With decode rows, the decode rows first run the sparse attention by head on their own (heads/tp heads), then all heads run this rank's prefill rows (`sparse_mla_attention.py:177-207, 838-856`); both read the same MLA cache. The decode output is copied to the start of the output buffer at the end, one contiguous memcpy in the engine.
- Each step also has small kernels that build row numbers and other metadata for this path (8 more, about 22 µs, measured); the IR does not have them.

## TP

### all-reduce
- The adapter uses the registered runner directly (`adapters/comm.py`). The engine's call was not checked in this experiment: unverified.

### all-gather of the logits (`logits_all_gather`, `logits_layout_copy`)
- **It is an all-gather, not an all-reduce**: the slot's kind says `all_reduce` at half the size only to borrow that row's price. Execute it by its `math` (`all_gather_columns`); do not use the `nccl` all-reduce of `adapters/comm.py` here.
- Engine: `logits_processor.py:122-133, 180-206` → `cuda_communicator.py:487-524`. Each rank's [rows, 38720] bf16 is gathered by rank into [tp·rows, 38720], then `reshape([tp, rows, 38720]).movedim(0, 1).reshape([rows, 154880])`; with more than 1 row the last reshape makes a copy.
  The vocabulary is padded to a multiple of 64 before the split and cut back to its width after the gather; 154880 is already divisible, so there is no padding.
