# Kernel lookups outside measured data: inventory and warnings

Audit of 2026-11-28 (branch `pd-cluster-extrap`). It lists every place an L1
cost lookup can answer from something other than a measured `profile.db` row,
and how each one now shows up at run time. Line numbers are for the commit that
added this file.

## Trigger

Run `20261128_6_pd_dpp_mega/runs_ep4fill/agentx/mbt16384_c1024` priced a DP
prefill rank at `num_tokens=16370, group_tokens=65466, min_tokens=16363`
(`mega_moe`, EP4, GLM-5.3-Flash NVFP4) at **1.606 ms**, which is exactly the
8,192-token full-fill row. The measured time is 3.086 ms.

**Root cause:** `cache/linear_3d.rs:152-170`, the masked-corner fallback in
`Cache3DLinear::interpolate_cell`. The arch sets `max_tokens_per_rank = 8192`,
so `cut_at_capacity` (`kernels/mega_moe.rs:321`) ends the token axis at 8192.
That puts the query off the grid with `t ≈ 3` on the token axis, so the corner
weights are -2 for the 4096 corners and +3 for the 8192 corners. The query's
other coordinates are `fill ≈ 0.9997` and `light ≈ 0.99998`. The cell that
brackets them includes the corner `(fill=1, light=0.75)`, which
`infeasible_mask` masks because `cell_split` has no light rank at `s = 1`.
That corner's weight is only about 1e-4, but it is above `f32::EPSILON`, so
`meaningful_drop` fires. The fallback then renormalizes with
`weight.max(0.0)`. That zeroes every negative extrapolation weight and leaves
only the 8192 corners, so the answer is exactly the edge row. Nothing warned,
and the only trace was the `EXTRAPOLATED` bit in the `cost_log` `slot_coverage`
column.

The unit test `kernels::mega_moe::tests::past_the_capacity_cut_the_token_axis_extrapolates`
pins this down on the real grid, mask and cache coordinates. With the old
behavior it fails with "got 1.606 ms" (checked by disabling the fix). With the
fix it passes at 3.08 ms. The smoke run prints 3.0804 ms; measured is 3.086 ms.

## Behavior change (user decision, 2026-11-28)

When a lookup goes past the top of an axis on a cache that would otherwise hold
the edge, `BackendCache::eval` (`cache/backend.rs:134`, `eval_last_segment` at
:148) now **extends the axis's last measured segment linearly**:
`f(hi) + (x-hi)/(hi-prev) * (f(hi)-f(prev))`. Both endpoints are read at the
same (clamped) other coordinates. Per-axis increments add, with no cross term.
A falling last segment adds nothing, so a larger shape never prices below the
edge. Below the first point the edge value is still held. Kinds affected
(`extends_last_segment`, `cache/backend.rs:41`):

| Cache kind | Old off-grid answer | New |
|---|---|---|
| `Cache3DLinear` | Trilinear extension. Held the edge whenever the edge cell had a masked corner (the bug above). Extended down linearly below the grid. | Last-segment extension above the grid. Edge held below the grid. |
| `Cache2DLinear(Clamp)` | Held the edge on both sides. | Last-segment extension above the grid. Edge held below the grid. |

Kernels whose off-grid path changes: `mega_moe`, `flashinfer_attn_rect`,
`fa4_varlen_attention`, `dsa_sparse_index_remap` and `sparse_indexer_logits_decode`
when its `off_grid` returns `Cache` (3D); `moe_align_block_size`,
`sparse_mqa_logits_metadata`, `sparse_mqa_logits_prefill` and
`sparse_mqa_logits_decode_metadata` (2D Clamp). The 3D kernels whose `off_grid`
returns `Bandwidth` (listed below) are unchanged. Their bandwidth path only
falls back to `BackendCache::eval` when the edge reports no bytes.

Unchanged on purpose:
- `Cache1DLinear` already extends the edge segment on both sides.
- `Cache2DLinear(Product | Weighted)` keep their declared physics or fitted
  slopes.
- `Cache1DDirect` scales through the origin above the grid and holds the first
  bucket below it.

Clamping stays below the first point (3D and 2D Clamp) because a straight line
under the smallest measured shape predicts times below the launch floor. The
same applies to a non-token axis. `mega_moe`'s `fill ∈ [0,1]` and
`light ∈ [0,2]` axes span their full physical range, so they can only be left
by rounding; a falling segment, like `dsa_sparse_index_remap`'s
`mean_valid_count`, adds nothing.

Tests:
- `cache::backend::tests::a_masked_3d_edge_cell_extends_its_last_segment`: the
  0.868/1.606 → 3.082 ms case, the two points it uses, and the edge held below
  the grid.
- `cache::backend::tests::a_clamp_2d_cache_extends_above_and_never_falls`.
- `kernels::mega_moe::tests::past_the_capacity_cut_the_token_axis_extrapolates`:
  the real grid, mask and coords of the 16,370-token repro.
- `kernels::engine::tests::{a_clamped_lookup_warns_once_and_counts_every_hit,
  an_extrapolated_lookup_warns_once, an_in_grid_lookup_creates_no_site}`.
- `lookup_warn::tests::*`.

## Warnings (`timing/lookup_warn.rs`)

Every kernel cost query goes through `Kernel::eval` (`kernels/engine.rs:427`).
The hot path adds one byte compare (`leaf.coverage != EMPTY`). A flagged lookup
calls the `#[cold]` `note_lookup` (:444), which shares one `LookupSite` per
(kind, role, GPU, config hash), bumps relaxed atomics and keeps the farthest
coordinate seen per key. The first time a key fires, it logs one `WARN`. The
keys are `(site, axis, below|above)`, `(site, masked_cell)` and
`(site, no_coverage)`. The kind is decided by comparing the answer with the
edge point: `clamp` if they are equal, `extrapolate` otherwise, plus
`masked_cell` and `no_coverage`. The warning gives the backend, the requested
coordinates against the grid range, the answer and the edge value, the two
points a last-segment extension used, the off-grid policy, any bound-like
config fields (`max_tokens_per_rank=8192`, `max_model_len`, ...) and a fix.

At the end of the run, `cmd_run` (`main.rs`) and `timing-predict` log a
`[lookup-summary]` block with one line per key: count, kind, kernel, role,
backend, axis/side, grid edge, farthest requested value and config bounds.
They also always write `<log_dir>/raw/lookup_warnings.json` (schema 1:
`total_lookups`, `entries[]` with the same fields plus `policy` and
`first_warning`). An empty list positively means every lookup stayed on
measured data. `kernel-query` evals also warn, on stderr.

## Inventory

Kind: **C** = clamp to a grid edge or bound, **E** = extrapolate past measured
rows, **S** = substitute a different row, shape or GPU. "Warns" means the
runtime warning above covers it. "Smoke" means it fired in
`logs/20261128_0_lookup_warn_smoke` (GLM-5.3-Flash NVFP4 PD, EP4, prefill
mbt16384, AgentX c256, 2 min).

### A. Generic cache machinery (applies to every kernel using it)

| file:line | What | Kind | Warns | Smoke |
|---|---|---|---|---|
| `cache/linear_3d.rs:152-170` | Masked-corner fallback: convex blend with `weight.max(0)`, then nearest valid corner. Off the grid this held the edge (root cause). Inside the grid it substitutes neighbours. | C/S | yes (`masked_cell`; off-grid now handled before it by `eval_last_segment`) | `masked_cell` for dsa_topk_prefill, dsa_mqa_logits_prefill |
| `cache/linear_3d.rs:122-150` (`interpolate_cell` via `interp.rs:229 locate`, :245 boundary segment) | Trilinear extension off the edge cell | E | yes | replaced by last-segment for off-grid |
| `cache/linear_2d.rs:342-370` (`lookup`) | `Product`: bilinear extension. `Weighted`: edge + fitted top-band slopes. `Clamp`: hold the edge (now last-segment above, hold below via backend.rs). | E/C | yes | — |
| `cache/linear_2d.rs:430-440` | Masked-corner renormalization (interior) | S | yes (`masked_cell`) | dsa_persistent_topk_decode (13,215 hits) |
| `cache/linear_1d.rs:100` (`interpolate`) | Linear extension of the edge segment on **both** sides; below the first point it can approach 0 (then floored at 0) | E | yes | elementwise / rms_norm `num_tokens<32` (31k hits each, 1.03x edge); sigmoid_gated_rms_norm m to 1.05M (2x edge); p2p_intra to 1 GB |
| `cache/direct_1d.rs:154` (`index`) | Above: linear through the origin. Below: first bucket held. | E/C | yes | — |
| `cache/interp.rs:325` (`Metrics4::clamped`) | Negative extrapolated metrics floored at 0 | C | indirectly (the lookup is already flagged off-grid) | — |
| `cache/backend.rs:116` (`eval_at_edge_bandwidth`) | `OffGrid::Bandwidth`: the input's bytes at the nearest grid point's bandwidth; falls back to cache eval if the edge has no bytes | E | yes | — |
| `kernels/engine.rs:538` (`eval_backend`, `OffGrid::Launches`) | Split into sequential launches; each piece goes back through the cache (and may itself be off-grid) | E | yes when the summed answer is flagged | — |
| `kernels/engine.rs` `best_of` | Best-of-N picks the fastest backend; a backend with no coverage never wins | S (by design) | `no_coverage` if all miss | — |

### B. `off_grid` overrides (per kernel)

| file:line | Off-grid answer | Cache |
|---|---|---|
| `kernels/compressed_sparse_mla_decode.rs:152` | Bandwidth | 2D Product |
| `kernels/compressed_sparse_mla_prefill.rs:175` | Launches (64 requests) then Bandwidth | 3D |
| `kernels/compressed_sparse_mla_rope_cast.rs:796` | Bandwidth | 3D |
| `kernels/dsa_compressed_mqa_logits_prefill.rs:162` | Bandwidth | 3D |
| `kernels/dsa_compressed_topk_prefill.rs:70` | Bandwidth | 3D |
| `kernels/dsa_sparse_mla_prefill.rs:169` | Bandwidth | 3D |
| `kernels/kv_compress_store.rs:191` | Bandwidth | 2D Weighted |
| `kernels/packed_kv_cache_gather.rs:163` | Bandwidth | 2D Product |
| `kernels/row_scatter_gather.rs:153` | Bandwidth | 2D Weighted |
| `kernels/sparse_gqa_paged_attention.rs:117` | Clamp context + Launches over rows, or Cache | 2D Product |
| `kernels/sparse_indexer_logits_decode.rs:79` | Launches or Cache | 3D |
| `kernels/sparse_indexer_logits_prefill.rs:54` | Launches (max_queries pieces) or Cache | 2D Product |
| `kernels/sparse_indexer_topk.rs:117` | Launches or Cache | 2D Product |

All of these warn when the result is flagged.

### C. Grid axes cut at a config bound (a larger request goes off-grid → now warns, and extends linearly where the cache kind allows)

| file:line | Kernel(s) | Bound |
|---|---|---|
| `kernels/mega_moe.rs:321` `cut_at_capacity`, :317 `mega_token_points`, :339 | mega_moe | `max_tokens_per_rank`. Set to `RANK_TOKEN_BUDGET = 8192` at `arch/glm53_flash_vllm_fp8_dp_attn_ep_moe.rs:159,404` (parent owns that file; being made configurable on `pd-cluster-ranktok`). Fired in smoke: 280 hits per MoE layer kind, up to 16,377 tokens, now 3.08 ms. |
| `kernels/mega_moe.rs:298` `token_points` → `candidate_compact_lens.rs:36`, `candidate_index_restore.rs:38`, `compress_state_prefill.rs:38`, `engram_gate.rs:45`, `expand_swa_index.rs:35`, `fused_norm_rope_cast.rs:47`, `kv_index_cat.rs:36`, `mega_gate.rs:51`, `paged_kv_cache_store.rs:39`, `rms_norm_mxfp8.rs:39` | 1D token kernels | `max_tokens_per_rank` (Cache1DLinear: already extends linearly) |
| `kernels/all_reduce_fusion.rs:190`, `all_reduce_residual_rms_norm.rs:89` | fused AR+norm | `max_fused_tokens` (above it the arch should use the unfused path; if not, it warns) |
| `kernels/deep_select_topk.rs:62` | deep_select_topk | `max_row_len` cut |
| `kernels/compressed_sparse_mla_prefill.rs:146,149`, `dsa_compressed_mqa_logits_prefill.rs:52,55`, `dsa_sparse_mla_prefill.rs:150`, `dsa_indexer_q_rope_quant_weight_fold.rs:45` | DSA prefill | `max_num_batched_tokens` (query axis), `max_model_len` (context filter) |
| `kernels/dsa_paged_mqa_logits_decode.rs:84`, `dsa_pooled_topk_page_table.rs:84`, `dsa_pooled_logits_page_table.rs:69` | DSA decode | `max_model_len` (mask/filter). Smoke: dsa_pooled_topk_page_table `context_len` below 16 (requested 2), 13,215 hits |
| `kernels/candidate_block_max.rs:48`, `mqa_logits_prefill_chunk.rs:89`, `sparse_mqa_logits_*.rs` | sparse MQA | `max_context_len` |
| `kernels/fa4_varlen_attention.rs:417`, `fa4_varlen_projection.rs:416`, `rel_bias_attention.rs:254` | attention | context axis cut below `top` |
| `kernels/gdn_chunk_delta_rule.rs:96` | GDN prefill | `MAX_TOKENS` mask (masked cells → `masked_cell`) |
| `kernels/sparse_gqa_paged_attention.rs:74`, `paged_attn_batch_prefill.rs:74` | attention | `MAX_ROWS`, `TILE_TAIL` |

### D. Substitutions outside the cache

| file:line | What | Kind | Warns |
|---|---|---|---|
| `worker/gpu_cluster.rs:137,376` `CostSource::ProxyKernel` | Inter-node p2p priced on another GPU's curve (`network.inter_profile_gpu`, e.g. H200 for B200). Explicit config, and labelled in the transfer log `fabric` column. | S | no runtime warning (config-declared; listed for completeness) |
| `worker/gpu_cluster.rs` `CostSource::Analytic` | Constant bandwidth, used only as a test seam or a bridge-free fallback | S | no |
| `arch/*` `.min(max_model_len)` (`glm52_vllm_nvfp4_dsa_moe.rs:2289`, `qwen4_exp_vllm_nvfp4_gdn_qsa_moe.rs:1421`, `deepseek_v41_vllm_dspark.rs:883`, `deepseek_v41_vllm_dp_attn_ep_moe_dspark.rs:716`) | Speculative context advance capped at `max_model_len`. These are model semantics, not a lookup clamp. | — | no |
| `op/attention/dsa_sparse_mla.rs:824`, `glm53_kpool_sparse_mla.rs:342`, `timing/kernels/causal_rows.rs:37` | Causal span capped at top-k. This is kernel semantics. | — | no |

Input-side clamps that would hide an off-grid lookup from the cache: none
found in `op/`, `worklet/` or `arch/`. Every `.min(...)` there is model or
scheduler semantics (top-k caps, chunk budgets, `max_model_len`), not a cap on a
kernel lookup coordinate. The capacity-type bounds all live in the sweep grids
(section C), so the cache sees the real coordinate and the warning covers it.

## Likely affected existing results

Only cases that left a grid **and** landed on a holding path were mispriced
(Cache3DLinear with a masked edge cell, or 2D Clamp, above the grid):
- **mega_moe with per-rank batches above 8,192 tokens.** This hits every
  GLM-5.3-Flash arch built through `glm53_flash_vllm_fp8_dp_attn_ep_moe`
  (fp8 DP-attn EP-MoE and the NVFP4 KDA dflash2 variant) whose prefill or
  colo `max_batch_tokens` exceeds 8,192 per DP rank, e.g. every PD run with
  prefill `mbt16384` (`20261128_6_pd_dpp_mega`, the AgentX k3 PD matrix if it
  used mbt16384 with mega_moe). Those steps priced the MoE at the 8,192 row,
  about 1.9x too cheap.
- `dsa_sparse_index_remap`, `mean_valid_count` just above 2048: the last
  segment is flat, so this stays a clamp (0.268 ms); negligible.
- 2D-Clamp metadata kernels (`moe_align_block_size`, `sparse_mqa_logits_*`)
  above their grids. They did not fire in the smoke; other deployments
  (long-context DSA) may hit them.

Extrapolations that were already linear (Cache1DLinear token kernels,
p2p_intra above 256 MB, sigmoid_gated_rms_norm above m=524,288) were not
clamped. They now warn so the grids can be extended.
