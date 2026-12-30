# How to call the kernels of GLM-5.3-Flash

The Unison IR says what to compute. This file has only the calling details it leaves out: import paths, argument layouts, whether
non-contiguous input is accepted, in-place writes, weight preparation, and where tuning results come from.

- Source references are `file:line` relative to `vllm/` at 5629b2614. `measured` means a check in the same image: the layer 4 calls match
  the reference engine bit for bit (Slurm 33166, 33261), and layer 3 uses the argument shapes and strides of real engine calls (33261,
  `logs/l4/33261.ref3.log`). What has no source is marked "not verified".
- Per-token tensors in the engine are [rows, …], decode rows first, then prefill (`models/glm5next/nvidia/sparse_indexer.py:244`).
- Shapes, formulas, constants and order are in the IR: `calls` is in the engine's launch order, `math` is the formula, and `note` says what
  is easy to get wrong beyond it. The IR has no integer dtype: index tensors (int32, int64) are recorded as fp32.
- In a process of your own, call `vllm.v1.worker.workspace.init_workspace_manager(device)` before the decode top-k (the engine does so at
  `v1/worker/gpu_worker.py:583`); otherwise it cannot get its workspace.
- Tuning: FlashInfer kernels use the result of the engine's startup tuning (see "Fused MoE"). `@triton.autotune` kernels choose when the
  process first meets a new shape. The others have no tuning.

## Used by both KDA and DSA layers

### mHC (`mhc_fused_post_pre_rms_norm`)
- `vllm.model_executor.kernels.mhc.tilelang.mhc_fused_post_pre_tilelang` (`:980`).
- x [rows, 4096] bf16, residual [rows, 4, 4096] bf16, post [rows, 4, 1] and comb [rows, 4, 4] fp32. Returns (residual, post, comb,
  normalized sublayer input).
- It does not write its inputs (docstring: "Never writes to its inputs"). The variant that writes residual in place is `…_reuse_residual`;
  GLM does not use it, and the IR also records the new residual stream as a new tensor.
- Convert fn to fp32; scale and base are fp32 (`models/glm5next/common/model.py:561-572`). The norm weight is bf16. `n_splits=1, tile_n=1`
  (same file, `:788`): the kernel chooses by shape and ignores these two values.
- Whether it accepts non-contiguous input: not verified.

### bf16 linear (`torch_linear_vllm`)
- `torch.nn.functional.linear(x, weight)`, no bias. The input may be a slice of the in_proj output (f_a, g_a, stride 24896; measured). The
  weight needs no preparation.

### FP8 linear (activation quantization + DeepGEMM)
- **Only the shared experts and the dense FFN run this way.** DSA's fused_qkv_a, q_b, kv_b and o_proj are also FP8 in the checkpoint, but
  the engine multiplies in the scale at load time and restores them to bf16, so they take the bf16 linear above. In the IR these parameters
  have dtype bf16 and checkpoint_dtype fp8_e4m3.
- Quantize: `vllm.model_executor.layers.quantization.utils.fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)`
  (`:766`). Each row must be contiguous (`x.stride(-1) == 1`). The scale is int32 [rows, ceil(groups/4)], four UE8M0 values per int32,
  stride (1, rows rounded up to a multiple of 4).
- GEMM: `vllm.utils.deep_gemm.fp8_gemm_nt((x, x_scale), (w, w_scale), out)` (`:600`; the engine calls it at
  `model_executor/kernels/linear/scaled_mm/deep_gemm.py:137`). out is bf16, allocated by the caller.
- Weights: the checkpoint's `weight_scale_inv` is the scale to **multiply** by, and it is not an integer power of 2. First restore with
  `w.float() * scale`, then quantize again with `per_block_cast_to_fp8(…, [128, 128], use_ue8m0=True)` (import from `vllm.utils.deep_gemm`,
  `:1099`; the engine calls it at `fp8_utils.py:1096-1154`), and pack the scale with `transform_sf_into_required_layout` (`:1169`).
  Concatenate gate‖up and q_a‖kv_a before this (measured, shared experts).

## KDA layer

### Short convolution with prefill rows (`gdn_causal_conv_prefill`)
- `vllm.model_executor.layers.mamba.ops.causal_conv1d.causal_conv1d_fn` (`:513`); the engine calls it at
  `models/glm5next/common/kda.py:632`.
- x is the transposed [24576, rows]. Pass the slice of the in_proj output directly, stride (1, 24896) (measured). `validate_data` defaults
  to False; even when True it only asks that one dimension has stride 1.
- The weight is fp32 [24576, 4]. The checkpoint has bf16; with bf16 about a third of the outputs differ in the last bit (measured).
  `compute_causal_conv1d_metadata` (`v1/attention/backends/utils.py:1203`) gives `metadata`.
- The output is a new tensor. The state pool is updated in place by `cache_indices`; a sequence with `has_initial_state=False` counts as all
  zeros.

### Short convolution, pure decode (`gdn_causal_conv_decode`)
- `causal_conv1d_update` in the same file (`:1120`). x [rows, 24576], stride (24896, 1) (measured). **It writes the result back into x** and
  updates the state pool in place. Weight as above.

### `gather_initial_states` / `scatter_states`
- `vllm.model_executor.layers.mamba.ops.{gather_initial_states:45, scatter_states:73}`.
- `gather(state, indices, has_initial_state)` returns a new dense tensor, with zeros in the rows of new requests.
  `scatter(state, src, indices)` writes state in place. indices is int32 or int64. Each slot must be contiguous inside; the rows need not
  be.

### Chunk prefill (`flashkda`)
- `import vllm._flashkda_C`, then call
  `torch.ops._flashkda_C.fwd(q, k, v, g, beta, head_dim**-0.5, out, workspace, A_log, dt_bias, lower_bound, initial_state, final_state, cu_seqlens, None, None)`
  (`models/glm5next/common/kda.py:400-450`). The last two are prefix checkpoints; None when unused.
- q, k, v are [1, rows, 64, 128] bf16 and **may be non-contiguous across rows**: the engine passes three slices of the convolution output,
  with the comment "passed without a copy". Without the copies the result is the same bit for bit (measured). The engine calls
  `.contiguous()` on g, initial_state and cu_seqlens; they already are contiguous, so no extra kernel launches.
- beta is the bf16 logits before the sigmoid. A_log [64] and dt_bias [64, 128] are fp32. The caller allocates out and final_state. Get the
  workspace size from `torch.ops._flashkda_C.get_workspace_size(rows, heads, sequences)`.
- Whether q, k, v are copied depends on the engine version. GLM calls `.contiguous()` on each from `b443c1cc4e` (2026-09-14, the first
  version with FlashKDA) until `602811546b` (2026-10-31) removes it; GLM at `3f667d7eb` has no FlashKDA path. The runner tells them apart by
  `strided_qkv`: rows with this key do not copy, rows without it include three real copies. The deployment option is `kda_qkv_copies`; the
  default is no copy.
- The Triton path is `chunk_kda_with_fused_gate`, which needs a separate sigmoid on beta first (same file, `:742`). `kda_prefill_backend`
  decides which path GLM-5.3-Flash takes at this version.
- The error text at `kda_chunk_prefill_vllm_triton.py:141-149` is wrong. It says a sequence of length 1 is always a decode and never reaches
  prefill. In the engine only a length-1 sequence **with previous state** is a decode; a new request with a single token counts as prefill,
  so that the old state in its slot is masked (`v1/attention/backends/gdn_attn.py:376-398`). Unison's `one_token_prompt` matches the engine.

### Recurrent decode (`kda_recurrent_decode`)
- `vllm.models.glm5next.nvidia.ops.third_party.kda.fused_recurrent_kda` (`kernels.py:148`).
- q, k, v [1, rows, 64, 128] and beta [1, rows, 64] are read directly by their token stride, no copy needed (`:127-130, 177`).
  `sigmoid_beta=True, compute_gate=True`; the function flattens A_log and dt_bias itself.
- The state pool is updated in place by `ssm_state_indices`. The caller may give out, which must be contiguous (`:81`). `@triton.autotune`.

### Output norm (`gdn_gated_rms_norm`)
- `vllm.third_party.flash_linear_attention.ops.kda.rms_norm_gated(x, g, weight, None, "sigmoid", eps=1e-5)` (`:407`).
- Pass g as [rows, 64, 128]: the function takes the head count from the second-to-last dimension. At width 128, g may be non-contiguous
  across rows; a non-contiguous x is copied by the function (`:421-427`). Returns a new tensor.

## MoE

### Gate (`gemm_fp32_output`)
- Up to 16 rows: `vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm(x, weight)` (`:340`), both bf16, returns fp32 [rows,
  288].
- More rows: `torch.mm(x, weight.T, out_dtype=torch.float32)` (`model_executor/layers/fused_moe/router/gate_linear.py:382`). The logits of
  the two paths differ by about 1.3e-6 (measured). The weight needs no preparation.

### SwiGLU (`clamped_swiglu`)
- `vllm.model_executor.layers.fused_moe.utils.swiglu_limit_func(out, gate_up, 10.0)` (`:819`), on top of
  `torch.ops._C.silu_and_mul_with_clamp`. The first half is the gate. Writes the caller's out.

### Activation quantization for the routed experts
- `fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=True)` (`:632`), eps 1e-10, scale fp32. The returned scale has logical
  shape [rows, 32] and stride (1, rows). Its transpose [32, rows] is contiguous, which is what the next kernel wants, so no transpose is
  launched (`model_executor/layers/fused_moe/oracle/fp8.py:806-810`; measured `[32, 4608] stride [4608, 1]`).

### Fused MoE (`flashinfer_trtllm`)
- `flashinfer.fused_moe.trtllm_fp8_block_scale_moe` (called at `model_executor/layers/fused_moe/experts/trtllm_fp8_moe.py:535`). First
  `import vllm.model_executor.layers.fused_moe`; otherwise the import is circular (measured).
- hidden_states FP8 [rows, 4096], hidden_states_scale fp32 [32, rows], routing_logits fp32 [rows, 288]. Returns a new tensor.
- Expert weights: swap gate‖up to up‖gate (`flashinfer_utils.swap_w13_to_w31`; swap the scale too), then lay them out as BlockMajorK with
  `_shuffle_deepseek_fp8_moe_weights` (`:470`), giving shapes [288, 32, 4096, 128] and [288, 16, 4096, 128]. The scale is the checkpoint's
  fp32 value with `clamp(min=1e-10)` (`:656-666`); do **not** quantize again.
- `routing_method_type=2, weight_layout=2, fp8_quantization_type=1, use_shuffled_weight=True, tune_max_num_tokens=8192`. `gemm1_clamp_limit`
  is an fp32 tensor with one value per expert (measured).
- Tuning: at startup the engine runs `flashinfer_autotune` (`model_executor/warmup/kernel_warmup.py:585`). A single GPU uses the cache
  FlashInfer manages itself (`autotune_v2`); several ranks, PP or several nodes use
  `flashinfer_autotune_root()/<config hash>/autotune_configs_dp<d>_rank<r>.json` (`flashinfer_autotune_cache.py:40-110`).
  - To reuse the engine's result: `flashinfer.autotune_cache.autotune_v2(mode="replay")`.
  - `autotune_v2` attaches to the **whole process** by default, not only to the MoE. For a whole layer at 512 decode rows, without the
    engine's cache it takes 1891 µs, with it 1461 µs; the difference is that the fused MoE's two GEMMs use other kernels (measured).
  - Above the tuned buckets (for example 4608 rows) it falls back to the default tactic (-1), as the engine does.
  - The L1 runner uses its own cache (`profiling/runners/autotune_cache.py`) and may choose other GEMMs: at 4608 mixed rows the whole layer
    differs by about 2%, with the same values (measured).

### Stream of the shared experts
- Up to 256 rows (`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`) they run on a side stream, launched before the gate (`_forward_impl` in
  `model_executor/layers/fused_moe/runner/moe_runner.py`; measured at 128 rows).
- With more rows they run on the main stream, in the order gate, shared experts, routed experts (measured).

## DSA layer

### RMSNorm of q and kv
- `vllm.models.common.ops.fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps)` (`fused_qk_rmsnorm.py:195`). q [rows, 1536] and kv [rows,
  512] are two slices of one output, stride 2048. Each row must be contiguous, and so must the weights. Returns two new tensors.

### Absorb (`q_absorb`, `v_up`)
- `torch.bmm(q.transpose(0, 1), W_UK_T, out=…)` and `torch.bmm(x, W_UV, out=out.transpose(0, 1))`. Both write directly into a transposed
  view of [rows, heads, …] (`model_executor/layers/attention/mla_attention.py:1154, 1514`).
- `kv_b_proj` is bf16 [heads·512, 512]: 256 key and 256 value rows per head (`qk_nope_head_dim` is 256, not 512). Transpose it, split it by
  head into W_UK and W_UV, and arrange them as W_UK_T [64, 256, 512] and W_UV [64, 512, 256] (`:409-425, 1424-1426`).
- q is quantized to FP8 with the fixed scale 1.0, in `_DecodeConcatQuantFP8` (`:1155-1161`).

### Order within the layer (the IR has the same order)
- A mixed batch selects for the prefill rows first, then for the decode rows. Scoring, top-k, cast to int64, expansion and the buffer write
  each launch once per group; only the two expansions together cover the batch.
- The latent KV is written to the MLA cache **before** the q absorb, decode and prefill rows in one write.
- When a chunk does not start on a pool boundary, the pool that spans the start is neither written nor completed later (docstring of
  `sparse_indexer.py`: "Assumes pool-aligned chunk starts"). With fewer than 4 prefill rows, the whole pool-write part does not launch.
- A new request with a single token counts as a decode row in DSA and as a prefill row in KDA.

### Three small indexer kernels
- `_fused_indexer_k_norm` (`:55`) and `_fused_indexer_weight_scale` (`:63`) in `vllm.models.glm5next.common.attention`. Both are
  `torch.compile` functions, so the first call compiles. They return new tensors. k is a slice of the [rows, 160] output, stride 160
  (measured).
  - `_fused_indexer_k_norm(x, weight, bias, 128, 1e-6)`: weight and bias are fp32 `torch.nn.Parameter`s. With plain tensors inductor
    generates a loop reduction (`triton_red_*`), while the engine has a persistent reduction (`triton_per_*`); the last bits differ
    (measured). Autotuning picks the persistent XBLOCK from 1, 8 and 32. The engine's result is equivalent to XBLOCK=1; when 8 or 32 is
    chosen, at most 0.006% of the elements differ in the last bit, by at most 0.0156 (measured). If the first compilation sees very few rows
    (2), XBLOCK=1 is the only candidate.
  - `_fused_indexer_weight_scale(weights, q_scale, scale)`: weights [rows, 32]; q_scale **[rows, 32, 1]** (one more dimension); scale =
    128^-0.5 · 32^-0.5 = 0.015625. All three are fp32.
- `head_weights` is `torch.mm(hidden.float(), wp_fp32)`: both hidden and the weight are cast to fp32 first, so that bf16 error does not
  change close rankings (`:298-306, 316-318`).
- `vllm.models.glm5next.nvidia.ops.kpool_compress.fwht128_quant_fp8(q)` (`:110`): q must be viewed as a contiguous [rows·32, 128] bf16.
  Returns FP8 and an fp32 scale [rows·32, 1].

### Four kpool state kernels (same file)
- Cache: uint8 [pages, 32 pools per page, 132] (measured). 132 is only the total bytes per pool; **pools are not interleaved within a
  page**. All keys come first (128 FP8 bytes per pool), then all scales (4 bytes per pool, the same UE8M0 repeated four times).
  `math.pools_per_page` in the IR is the page size used for pricing, not this number.
- Tail: bf16 [blocks, 2, ring, 128]; half 0 is the key, half 1 the gate score. ape (position bias) is fp32 [4, 128]; bf16 in the checkpoint.
- `kpool_compress_and_write_cache` (`:269`): takes the gathered [n, 4, 128] (`sparse_indexer.py:97-112`, one row per token; `write_mask`
  skips the incomplete ones) and writes the cache in place. Arguments:
  `(cache, slot_k, slot_score, ape, loc, pool_size=4, head_dim=128, write_mask=…, round_scale=True)`. The key parameter is called `slot_k`.
  `loc` is a flat int64 index; rows that do not end a pool have -1, which `write_mask` blocks. It copies non-contiguous input itself
  (`:310-319`).
- `kpool_seed_tail_cache(tail, key, gate_score, tslot, kpool, head_dim=128)` (`:435`): writes tail in place. The 5th argument is the pool
  size, 4, and is required. tslot is int32. `tail.stride(3)==1`, `stride(2)==128`.
- `kpool_decode_update_and_maybe_write_cache_batched` (`:646`): key and score [requests, 1, 128]. Writes tail in place, and also the cache
  when a pool is full.
- `expand_pools_and_append_tail(pool_ids, seq_lens, 4)` (`:904`): pool_ids int64 [rows, 512], returns int32 [rows, 2051]. In a mixed batch
  prefill and decode each call it once (measured).

### Scoring and selection, prefill
- `vllm._custom_ops.cp_gather_indexer_k_quant_cache(cache, dst_k, dst_scale, block_table, cu_seq_lens)` (`_custom_ops.py:3592`): first
  copies the requests' pools into one contiguous range, in tensors the caller gives. In the IR it is `dsa.prefill_glue.pool_key_gather`.
- `vllm.utils.deep_gemm.fp8_fp4_mqa_logits((q, q_scale), (k, k_scale), weights, ks, ke, max_seqlen_k)` (`:703`): q FP8 [rows, 32, 128], k
  [pools, 128]. Both scales are int32 UE8M0, converted from fp32 by `mqa_logits_mx_inputs`. Row i sees only [ks[i], ke[i]); the output
  beyond that range is not cleared.
- `torch.ops._C.top_k_per_row_prefill(logits, starts, ends, out, rows, stride0, stride1, k)` (`sparse_indexer.py:445`): writes the int32
  out.
- The selected indices **may come in a different order on every run**. Rerunning the same batch then changes the last bits of the attention
  output; with pool_ids replaced by those of the first run, everything matches bit for bit (measured).

### Scoring and selection, decode
- `vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits(…, indices=)` (`:807`): reads the paged cache [pages, pools per page, 1, 132] directly. q
  is [rows, 1, 32, 128]. context_lens and block_tables are int32, and the last dimension of block_tables must have stride 1.
  schedule_metadata comes from `get_paged_mqa_logits_metadata`. The output is `max_model_len // 4` wide.
- `vllm.model_executor.layers.indexer_topk.get_indexer_topk(backend)(logits, lens, next_n, out, k, max_seq_len)` (`:137`). Give
  `max_seq_len` in **tokens** (longest position + 1), not in pools. backend defaults to `auto`: cooperative up to 64 rows, persistent above
  (`:21, 264-285`). The order is not guaranteed here either.

### MLA cache and sparse attention
- The cache is uint8 [pages, 8576, 512], stride [4866048, 512, 1]. Pages are not contiguous with each other, so it cannot be viewed as
  [pages·8576, 512] (measured on one single-GPU deployment only; whether other deployments have the same page size is not verified). Read it
  through `.view(torch.float8_e4m3fn)`.
- Write the cache: `vllm._custom_ops.concat_and_cache_mla(kv_c, k_pe, cache, slot_mapping, "fp8", scale, skip_scale=True)` (`:3252`), in
  place. k_pe is a tensor of width 0. The engine writes before the q absorb.
- Index remap: `vllm.v1.attention.backends.mla.sparse_utils.triton_convert_req_index_to_global_index(…, return_valid_counts=True)` (`:493`).
  -1 marks an empty position; it also returns the valid count per row.
- `flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla` (called at `v1/attention/backends/mla/flashinfer_mla_sparse.py:660`): query
  [rows, 1, 64, 512] and the cache must have the same dtype (FP8). block_tables is [rows, 1, 2176]. `sparse_mla_top_k` is the table width,
  2176; the real count per row goes in `sparse_mla_top_k_lens`. bmm1_scale = 256^-0.5. At most 65535 rows per call. The caller allocates
  out. The engine gives a workspace of 413,138,944 bytes; 128 MiB was enough up to 4608 rows (measured).

### Prefill with short contexts: plain attention (`dsa.short_prefill_attention` = AttendAll)
- The engine sends the prefill rows through `MLACommonBaseImpl.forward_mha` (`mla_attention.py:1068, 3315`) when all of these hold
  (`sparse_mla_attention.py:138, 451`): every prefill request of the batch has a context ≤ 2048 (index_topk), HiSparse and
  `sparse_mla_force_mqa` are off, the step is not a ShardQ step, and it is not PCP+DCP. Decode rows still take the sparse attention above.
  The indexer still runs to the end (it writes causal indices and does no scoring).
- The IR exports `SparseSelected` by default; `--short-prefill-attention attend-all` exports this path. Its kernels have no rows in
  profile.db yet, so no predicted time, and no execution adapter yet.
- `kv_b_proj(latent)` gives [rows, heads, 512]: the first 256 are the key, the last 256 the value. Slice it directly, no copy.
- `prefill_backend.run_prefill_new_tokens(q, k, v, return_softmax_lse=<has earlier context>)`
  (`v1/attention/backends/mla/prefill/flash_attn.py:468`) is `flash_attn_varlen_func` underneath, causal, with `query_start_loc` separating
  the requests.
- When a request continues: `gather_and_maybe_dequant_cache` (`_custom_ops.py:3415`) copies the earlier context out of the cache and
  restores it to bf16 → another `kv_b_proj` → `run_prefill_context_chunk` (`:492`, no mask, returns the LSE) →
  `merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse)` (`v1/attention/ops/merge_attn_states.py:71`). The
  logsumexp layout is [heads, rows]; the IR records [rows, heads]. The engine splits a long earlier context into chunks
  (`chunked_context.chunks`); the IR has only one chunk.
- When no request continues, the result is copied with `output.copy_()` into the prefill rows of the output buffer.
- There is also a masked MHA, which uses `forward_mha` for longer contexts too (`mla_attention.py:1297`). It is possible only with an
  unquantized KV cache (`sparse_mla_attention.py:101`). This deployment's cache is fp8, so it is never reached, and the IR does not have it.

### Prefill queries split by token (ShardQ, `--prefill-query-sharding by-tokens`)
- See the IR's top-level `query_sharding` for how each step is split, the size and lifetime of the exchange buffers, and which two objects
  need `use_shardq`. See each call's `note` for its interface: what it returns, where row numbers start, how request ids are rearranged.
  Only what the IR leaves out is here.
- The engine turns it on by default for TP>1 (`attention_config.sparse_mla_shard_q`, `config/attention.py:150`). The IR exports by-heads by
  default, like an engine with it off. The conditions besides the switch are at `sparse_mla_attention.py:771-780`: FlashInfer supports
  sparse MLA, no HiSparse, DCP and PCP are both 1, cudagraph is not FULL.
- Each step decides again (`v1/attention/ops/shardq.py:92-143`), by the four conditions in `query_sharding.rule`. The minimum is the engine
  parameter `sparse_mla_shard_q_min_tokens` (default 1024; `--shard-q-min-tokens` in the export). Only requests with more than 1 +
  num_speculative_tokens rows in this step count; the engine treats shorter ones, including a 1-row continuation, as decode. If the
  conditions fail, the whole step is split by heads, as when it is off. If they hold, the plain-attention path is not taken.
- Two builders each build the metadata once: `sparse_mla_attention.py:297-300, 483-486` (latent cache) and
  `v1/attention/backends/mla/indexer.py:1000-1012, 1552-1590` (pool cache). The stock engine marks both objects when it builds the attention
  layer (`mla_attention.py:612-631`).
- Indexer (`models/glm5next/nvidia/sparse_indexer.py:325-483`): quantized query, head weights and position are taken with `x[row_ids]`, "all
  decode rows + this rank's prefill rows". Only those prefill rows are scored, selected and expanded, and the result is written right after
  the decode rows of the index buffer. The key gather still covers all pools of the requests. The pool write, latent cache write, q absorb,
  quantization and v up cover all rows. After the rows are rearranged, each row's ks and ke must follow its original request.
- `shardq.shard_q` (`:279`): fp8 query [rows, heads/tp, 512] → [this rank's rows, heads, 512]. `shardq.unshard_out` (`:325`): bf16 [this
  rank's rows, heads, 512] → back to the prefill rows' original places in [rows, heads/tp, 512]. They write directly into the other ranks'
  NVLink symmetric memory, with a barrier before and after the write (one kernel each). All ranks must get here in the same order. Without
  symmetric memory the engine uses an NCCL all-to-all instead, which the IR does not have.
- With decode rows, the decode rows first run the sparse attention by heads (heads/tp heads), then this rank's prefill rows run it with all
  heads (`sparse_mla_attention.py:177-207, 838-856`). Both read the same MLA cache. The decode output is copied back to the start of the
  output buffer at the end, one contiguous memcpy in the engine.
- Each step also launches small kernels that build the row numbers and other metadata for this path (8 more, about 22 µs, measured). The IR
  does not have them.

## TP

### All-reduce
- The adapter uses the registered runner directly (`adapters/comm.py`). The engine's call was not checked in this experiment: not verified.

### All-gather of the logits (`logits_all_gather`, `logits_layout_copy`)
- **It is an all-gather, not an all-reduce.** The slot's kind is `all_reduce` with half the size only because it borrows that row for
  pricing. Execute what `math` says (`all_gather_columns`); do not use the `nccl` all-reduce of `adapters/comm.py` here.
- Engine: `logits_processor.py:122-133, 180-206` → `cuda_communicator.py:487-524`. The [rows, 38720] bf16 of each rank is gathered by rank
  into [tp·rows, 38720], then `reshape([tp, rows, 38720]).movedim(0, 1).reshape([rows, 154880])`. With more than 1 row the last reshape
  makes a copy. The vocabulary is padded to a multiple of 64 before the split and cut back to its original width after the gather; 154880
  already divides evenly, so there is no padding.
