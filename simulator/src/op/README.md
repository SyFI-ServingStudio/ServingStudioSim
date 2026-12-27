# L2 Op — naming kernels into operations

An **op** is a named composition of one or more L1 kernels with `compile` / `eval`
entry points into the [CostTree](../timing/COST_TREE.md). It is the first layer
that gives a cost leaf a *semantic name* (`model.attn.o_proj`) and, for compound
ops, the op-specific math that turns one logical operation into several kernel
calls. L2 is **parallelism-agnostic and sim-state-agnostic**: an op sees per-rank
shapes and returns metrics; it never reads `ParallelConfig` or simulation state.

This is the practical, code-matching reference; the code is the ground truth.
For the layer overview see `doc/detailed_design/L2.md`.

## Two forms of op

| Form | Where it lives | Example |
|---|---|---|
| **Atomic** — `Op<K>`, a generic single-kernel wrapper | **no file**; instantiated at L4 wiring with `Op::new(name, kernel)` | `qkv`, `o_proj`, `gate_up`, `down`, `lm_head`, `rms_norm` |
| **Compound** — hand-written struct, multi-kernel + custom cost math | its own file under `op/<family>/` | `FlashInferAttentionOp` |

Adding an atomic op needs **no code here** — it is one `Op::new` line at the
wiring point (INV-2.5-1). Only a compound op (its input does *not* map 1:1 to a
single `*KernelInput`) gets a file.

## The compile / eval contract

Both forms expose the same pair, and they must mirror each other:

- **`compile(&mut CostTreeBuilder) -> CostNode`** — mint this op's leaf slot(s).
  An atomic op is one `Leaf`; a compound op is a small `Sum`/`Max` of fixed
  leaves. The leaf carries the op's dotted `name` plus the kernel's `kind` /
  one-line `config` (for the shape render).
- **`eval(&Input, &mut Evaluator)`** — push each leaf's `LeafMetrics` in the
  **same child order** `compile` minted slots (INV-2, so the evaluator cursor
  lines up with the slot index). The metric is the kernel's best-of-N `eval`.

The leaf count is **fixed at compile** regardless of request count (INV-1):
a variable per-request fan-out aggregates *into* a fixed slot rather than minting
one slot per request (see attention below).

`eval` captures each leaf's typed input into the `SlotInput` enum **only when the
evaluator is recording** (the closure passed to `Evaluator::push` doesn't run
otherwise). The `K::Input: Into<SlotInput>` bound is the central registry: a
kernel input not listed in `timing::slot_input::log_inputs!` fails to compile here.

## Worked compound op: `FlashInferAttentionOp`

One attention call over a sim batch dispatches to three L1 kernels
(`kv_cache_append`, `flashinfer_attn_prefill`, `flashinfer_attn_decode`):

- **Three fixed leaves** — `kv_cache_append`, `prefill`, and `decode` — minted regardless of how many
  requests the step carries (INV-1).
- **`kv_cache_append` collapses all new tokens** to one `num_tokens` cell:
  prefill/chunked requests contribute `append_len`; each decode request
  contributes one. This matches vLLM's `slot_mapping.size(0)` launch shape and
  keeps cache-write cost out of the FlashInfer compute leaves.
- **`prefill` is an aggregating leaf**: `eval` sums `prefill.eval(prefix_i,
  append_i)` over every `(prefix_len, append_len)` in `prefill_chunk_pairs` into
  that one slot. A prefill/chunked request *is* the prefill kernel's cache cell,
  so it passes through with no conversion.
- **`decode` collapses** all decode requests to one cell `(batch_size = count,
  total_tokens = Σ kv)`.

This **v1 cost model** (per-request prefill sum + decode collapse) is exact when
a step has ≤1 prefill request — the common continuous-batching case — and
over-estimates only when several small-q prefills are batched. The fidelity
measurement behind that claim lives in the workspace-level (out-of-repo)
`agent-trace/attention_cache_fidelity.md`.

## What's in the tree

- **`Op<K>`** — the atomic wrapper, used everywhere; it has no file.
- **`op/attention/`** — `FlashInferAttentionOp` (dense MHA/GQA),
  `DsaIndexerOp` and `DsaSparseMlaAttentionOp` (GLM-5.2's DSA: the sparse
  index selection and the sparse MLA that consumes its top-k).
  `vllm_prefill_chunks` is vLLM's split of the prefill indexer, used by the
  GLM-5.2 / 5.3 vLLM worklet and the GLM-5.3-Flash one:
  `_split_indexer_prefill_chunks` (`vllm/v1/attention/backends/mla/indexer.py`)
  packs requests, and slices one long request by query rows, so that a launch's
  fp32 logits fit `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (512). Logits and top-k
  are priced per launch from measured cells; the keys are gathered once per
  pack. The SGLang worklet runs one launch per request: SGLang splits only past
  a share of the free GPU memory (`sglang/srt/layers/attention/
  mqa_logits_utils.py`, `dsa/dsa_indexer.py`), and its TP4 captures run 2,048
  rows over 458,752 keys unsplit.
  **Not modeled:** `fused_mqa_topk`. These prices are vLLM with
  `VLLM_USE_FUSED_MQA_TOPK=0`. vLLM c5db9bd turns it on by default and would
  use it for long prefill chunks of both models (up to 16,384 rows a call, no
  logits matrix); the GLM-5.2 and GLM-5.3 captures behind the goldens did not
  run it. Modeling it needs a kernel kind over (rows, keys) with top-k 2,048
  and 512, its B200 rows, and one long-context capture with the switch on.
- **`op/gemm/`** — `SingleFp8GemmWithQuantOp`: the activation quantize kernel
  and the FP8 GEMM as one named operation.
- **`op/moe/`** — `MoeDispatchOp` / `MoeCombineOp`, both leaf views over the one
  `sim::simulate_moe_comm` realization that prices all six network stages, plus
  `GroupedFp8GemmWithQuantOp` for the expert FFN.
- **`op/comm/`** — `TpAllReduceRmsNormOp`: a TP sublayer boundary under vLLM's
  `allreduce_rms` pass, the fused FlashInfer call up to its token cap and the
  unfused all-reduce + residual RMSNorm above it (or where vLLM does not fuse).
  `FixedExpertExchange` / `GroupGatherScatter`: the fixed-pattern MNNVL
  exchange's measured rows, as an EP dispatch + combine around the routed
  experts and as a row-parallel group's input all-gather + output
  reduce-scatter; each group leg also offers NCCL one-root
  `nccl_broadcast` / `nccl_reduce` and is billed at the faster kernel (a
  single owner's rows: NCCL from about 1k rows at 8 GPUs and 2-4k at 4).
  Other dense collectives are atomic `Op<K>` over the `all_reduce*` kernels.
- **Stub:** `op/ssm` is still a one-line module header; the compound SSM ops are
  specified in `doc/detailed_design/L2.md`.

## Up / down

- **Below (required):** L1 timing kernels via the `Probe` trait
  (`eval(&Input) -> LeafMetrics`, `kind`, `describe_config`). An op holds its
  kernels as `Arc<K>` and forwards.
- **Above (consumer):** L3 worklets compose ops into model-module-level units,
  calling `compile`/`eval` on each op slot. The worklet never sees an op's
  sub-kernels or its internal normalization (INV-3.5-3).

Authoring: skill `impl-compose-op` — atomic is one `Op::new` line at the wiring
site; compound scaffolds `op/<family>/<name>.rs` (mirror `attention/flashinfer.rs`).
