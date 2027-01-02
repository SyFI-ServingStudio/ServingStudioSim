# `model/work/` — optimal necessary-work labeler

The **independent ground-truth accountant** for ServingStudio Sim's redundancy analysis. Given a
model `config.json` + a `Workload`, it computes the *theoretical minimum* compute
(FLOPs) and memory traffic (bytes) the forward MUST do, plus total/activated parameter
counts. A real run's *achieved* work (the sim's logged `slot_flops` / `slot_bytes`,
summed with the per-slot physical GPU multiplicity) is then measured against this
minimum; `achieved / minimum` is the redundancy factor.

> **Independence is the whole point.** The minimum is derived only from the model
> config + the workload — never from the simulator's kernel tree. An accountant built
> from the sim's own decomposition could never detect the sim doing redundant work.

## Use

```python
from model.work import load_model, Workload

label = load_model("model/config/llama3_8b.json").label(
    Workload.causal_lm(decode=[4096] * 256, sampled=256)
)
label.flops        # {attn_proj, attn_internal, ffn, router, lm_head}
label.bytes        # {weights, kv}
label.params       # {total, activated, breakdown{...}}
label.segments     # per-op [Segment(name, flops, bytes, count, ...)]
label.roofline_ms("H200", "bf16")               # global floor: (compute, memory, bound)
label.segmented_lower_bound_ms("H200", "bf16")  # realistic: Σ per-op max(compute, memory)
label.work_efficiency(achieved_flops)           # F_min / achieved ∈ (0, 1]
```

For fixed-batch per-location attribution, `segments` are stable semantic work
rows, not simulator shapes. Causal GQA emits separate `attn.prefill` and
`attn.decode` rows plus `kv_cache_append`; the latter counts compulsory K/V
cache writes that remain even when adjacent leaves fuse.

`location_maps/<family>.json` maps the semantic rows to the calls of the family's
programs. One file covers every variant of the family (rank counts, precisions,
pipeline stages, draft depths):

```json
{
  "schema_version": 2,
  "mapping_id": "llama3",
  "arch_types": ["llama3_dense", "llama3_dense_tp"],
  "locations": [
    {"calls": ["qkv_proj"], "semantics": ["qkv"]}
  ],
  "no_work": ["activation"]
}
```

- `calls` are slot names without the model's: `<call>` or `<call>.<leaf>`. A location
  with several calls sums their time: they share its rows, or are alternatives.
- The same call may be in several locations. A slot's manifest states which checkpoint
  layers it prices (`slot_origins`), and the slot belongs to the location whose rows are
  in those layers. A row's layers are its stack's (`LayerStack.layers`), so a stack
  should declare them. If pricing folds layers of two stacks into one slot, one location
  holds the rows of both.
- `no_work` lists the calls with zero minimum under the cross-leaf-fusion convention.
  Communication leaves never appear in a map.
- `"optional": true` marks rows that only some deployments of the family have (the
  recurrent index rows of GLM-5.2's `mtp_mode: full_index`).

The analyzer joins the map, the origins and the layers
(`analyzer/rust/src/optimality/call_locations.rs`). A worker stays without attribution,
with the reason in `caveats`, if a call has no location and is not in `no_work`, if a row
has a layer that no call reaches, if a row of the label is not consumed exactly once, or
if not exactly one map of the arch type fits. The mapping never derives minimum work from
simulator shapes. `tests/test_unison_simulation.py` lists the deployments no map covers.

Learned normalization scales are compulsory model weights and therefore remain
in the minimum at their norm locations. Only the intermediate norm/activation
tensor traffic is fusible away; norm and activation compute remain unpinned.

## Mixed precision comes from the checkpoint, not from a flag

A quantized checkpoint declares its own precision. HF FP8 repos keep the master
`dtype` at `bfloat16` and add one `quantization_config` key, so the two configs
for one model differ by exactly that key — `glm52.json` / `glm52_fp8.json`,
`qwen3_235b.json` / `qwen3_235b_fp8.json`. Both sides are verbatim downloads;
`tests/test_model_work.py` asserts they stay one key apart. **Point
`model_config` at the config the run actually served.** A run whose arch says
`fp8: true` while its config says nothing is rejected by `floors.py` — labeling
FP8 weights at two bytes reports a "minimum" larger than the traffic that moved,
which silently drives redundancy below 1 and is undetectable downstream.
The ModelOpt GLM-5.2 NVFP4 config similarly declares routed-expert-only FP4
weights, group size 16, and an FP8 KV cache; the NVFP4 arch type is checked
against that declaration while retaining BF16 as the unconverted fallback.

Precision is then per segment, never global, because a real checkpoint is mixed:

- `quantization_config.modules_to_not_convert` is the authority for weights.
  `MatmulGroup.module` carries each matrix's layer-relative checkpoint path so it
  can be matched. For GLM-5.2 and Qwen3-235B only `mlp.gate` (the router) and
  GLM's `self_attn.indexers_proj` stay at the master dtype.
- The list is an exclusion over the **Linear** modules the quantizer walks, so it
  says nothing about the embedding table — which is never converted. `lm_head`
  *is* listed by both checkpoints and is honored.
- A converted FP8 matrix also reads its FP32 block scale
  (`ceil(n/128)·ceil(k/128)·4` bytes), which is compulsory traffic.
- GLM-5.2 NVFP4 converts only `mlp.experts`: packed E2M1 weights cost half a
  byte each and read one FP8 E4M3 scale per 16 weights. Dense layers, attention,
  router, shared experts, embedding, and head remain BF16.
- A ModelOpt `MIXED_PRECISION` checkpoint (Qwen3.8-27B-NVFP4) instead lists
  every converted Linear per layer under `quantized_layers`, each with its own
  algorithm; anything unlisted stays at the master dtype, as in vLLM's
  `ModelOptMixedPrecisionConfig`. `FP8` is E4M3 with one static FP32 scale per
  tensor, `NVFP4` the E2M1 + per-16 E4M3 scale above. The builder passes its
  layer schedule (every layer of one type must quantize alike; a caller without
  one falls back to the config's own `layer_types`) and vLLM's
  `packed_modules_mapping`, so the checkpoint's shards (`q_proj`, `k_proj`,
  `v_proj`) name the fused matrix the spec carries (`self_attn.qkv_proj`); its
  shards must share one algorithm. Qwen3.8 stores the GDN `in_proj_qkvz` and
  `out_proj` and the attention `qkv_proj`/`o_proj` in FP8, the MLP and
  `lm_head` in NVFP4, and keeps `in_proj_ba`, `conv1d`, the norms and the
  embedding BF16. Its KV cache is FP8 only by the serving flag
  (`--kv-cache-dtype fp8`), which the config does not declare: `floors.py`
  serves it for the arch types in `_FP8_KV_CACHE_ARCHS` (one byte per GQA K/V
  or MLA latent element, FP8 prefill attention math for GQA). The labeler's
  precision check matches a mixed scheme by its headline, lowest-precision
  dtype (FP4 here), so the arch needs no `fp8` flag.
- Ergo's two TP deployments use the target `attention` setting from `params.json`.
  The default `mixed_kv` and older runs without a selector retain BF16 sliding-window
  KV and FP8 global KV. With `paged_fp8`, every target layer stores FP8 K/V and
  runs prefill attention in FP8. This changes the compulsory cache traffic and
  the prefill compute precision. Weight bytes and the draft are unchanged.
- A mechanism can fix its own precision independently of the weights:
  `AttentionSemantic.compute_dtype` pins GLM's DSA index logits to FP8 (the index
  cache is FP8 by construction) and its sparse MLA to BF16 (vLLM's FlashMLA
  kernel), under either checkpoint.

Each `Segment` therefore carries a `compute_dtype`, and both roofline floors
divide segment by segment. Fusing every leaf into one kernel still cannot fuse
across precisions, so even the global fused floor sums `flops_seg / peak_seg`.
On GLM-5.2 FP8 that is not a rounding detail: ~20% of the FLOPs stay on the BF16
tensor cores, and H200's FP8 peak is twice its BF16 peak, so a single global FP8
peak understates the compute floor by a fifth.

```
uv run python -m model.work model/config/llama3_8b.json --decode 256x4096
uv run python -m model.work <config> --prefill 8192@0 --gpu B200 --json
uv run python -m model.work.parameter_counts <config>
```

## Architecture: compose, don't cross-product

Attention mechanism and FFN mechanism vary **independently**, so a model is one
`AttentionSpec` + one `FFNSpec` composed by a thin per-model builder — not one file per
full `(attention × ffn)` combination.

```
core.py            physics: Workload, AttnInteraction, MatmulGroup, Segment, WorkLabel,
                   LayerStack, Model, roofline
attention/base.py  AttentionSpec protocol      ffn/base.py    FFNSpec protocol
attention/gqa.py   MHA / MQA / GQA (+gate)     ffn/dense.py   dense SwiGLU
attention/linear.py  Gated DeltaNet (O(T))     ffn/moe.py     router + routed/shared experts
attention/glm52_dsa.py  GLM MLA/DSA             (future: fine-grained experts)
models/llama3.py     compose(GQA, dense)       models/qwen3_moe.py  compose(GQA, MoE)
models/qwen3_6.py    hybrid [GDN×3, GQA×1] + dense    registry.py  architectures[0] -> builder
attention/glm54_loop_dsa.py  GLM-5.4: one key bank, or cycle-0 keys + own window
models/glm54.py            GLM-5.2 layers over a looped schedule (visits, gates)
models/glm52.py      dense/full-index + sparse/index-share stacks + shared MoE
attention/deepseek_v41.py  DeepSeek-V4.1 window + compressed sparse attention
models/deepseek_v41.py     10 role stacks + MXFP4 MoE + FP32 mHC mixing + engram
attention/dspark.py        DSpark context K/V + non-causal block over the draft window
models/dspark.py           staged DSpark proposer (context / draft / Markov stages)
attention/inkling_rel.py   Inkling relative-position SWA/global attention + K/V short conv
mixers/short_conv.py       sublayer-output short convolutions + their norms (Inkling)
models/inkling.py          local/global x dense/BF16/NVFP4-expert stacks + sink-expert MoE
attention/sliding_window.py  causal sliding-window GQA (exact per-request geometry)
models/mimo_v2.py          GA/SWA x dense/MoE stacks, asymmetric QK/V, SWA sinks, MXFP4 MoE
attention/qsa.py           Qwen4Exp QSA: pooled-indexer top-k sparse GQA
mixers/gated_hc.py         gated low-rank hyper-connection residual streams (Qwen4Exp)
mixers/ngram_embedding.py  hashed n-gram embedding + dilated conv history (Qwen4Exp)
models/qwen4_exp.py        GDN/QSA stacks + n-gram layer + gated HC + NVFP4 MoE + staged MTP
attention/hy41_mla.py      Hy4.1-flash gated MLA: pooled-index, window and DFly block keys
mixers/ihc.py              four gated residual streams, one linear gate each (Hy4.1-flash)
mixers/engram.py           hashed n-gram rows added to those streams (Hy4.1-flash)
models/hy41_flash.py       IndexPool/window stacks + Engram layers + latent NVFP4 MoE
models/dfly.py             staged DFly proposer (fusion, block layers, logit correction)
```

- **New attention (MLA/SWA/SSM)** → one new `attention/*.py`; every FFN combination is free.
- **New FFN (shared experts)** → one new `ffn/*.py`; every attention combination is free.
- **New checkpoint of a known family** → zero code (numbers come from its `config.json`).
- **Unknown `architectures[0]`** → hard error (the "not yet labeled" guard).

### Heterogeneous layer stacks (hybrid attention)

A model is not `one attn × N layers` — it is a list of `LayerStack(attn, ffn, count, tag)`
archetypes. Uniform models (`Model.uniform(...)`) are a single stack; a **hybrid** model
lists one stack per archetype. Qwen3.6-27B is the worked example: its 64 layers are
`[linear, linear, linear, full]` × 16 (`full_attention_interval=4`) → **48 Gated DeltaNet
linear-attention + 16 gated full-attention layers**, each over the same dense SwiGLU MLP.
`label()` folds each stack with its own `count`; the stack `tag` prefixes segment names
(`linear.attn`, `full.attn`, …) so the per-op table stays legible. This is what a
dense-then-MoE schedule (DeepSeek's first-k-dense) would use too.

Two attention mechanisms therefore coexist, and their cost models differ in kind:

- **`GQA`** — quadratic softmax attention. `internal_flops` scales with the causal-triangle
  `pairs`; `kv_bytes` grows with cached tokens. `output_gate=True` adds the Qwen3.5/3.6
  gate matmul on the q side (the elementwise gate multiply itself stays out of the denominator).
- **`GatedDeltaNet`** — linear attention. `internal_flops` is **O(T)** (3 `d_k·d_v` products
  per token per value head, counted off HF's `torch_recurrent_gated_delta_rule`: `kᵀS`, the
  rank-1 delta update, and `qᵀS` → `6·num_v_heads·d_k·d_v` per token), with **no** `(q,k)` pair
  blow-up. `kv_bytes` is a **fixed** recurrent state (`num_v_heads·d_k·d_v` per sequence,
  read+write each step) that does **not** grow with context — so at long context the labeler
  shows the 48 linear layers' state flat while the 16 full layers' KV cache dominates.

GLM-5.2 MLA/DSA uses the optional multi-row attention contract: each full-index
stack emits indexer prefill/decode rows plus sparse-MLA rows and separate BF16
MLA-cache / FP8-index-cache append rows; index-share stacks omit the indexer rows
and index-cache writes while retaining the MLA cache write. Its q_absorb and v_up groups are the per-head W_UK/W_UV views of the
single learned `kv_b_proj` matrix, so the accountant preserves both execution
work and exact parameter totals.

### Pipeline-parallel stages

A PP stage runs the same microbatches as every other stage of its pipeline, through
its own layers only. A stack that declares its checkpoint `layers` (GLM-5.2 and
GLM-5.3-Flash do) lets `Model.pipeline_stage_share(segment, (start, end))` say how
much of a row a stage owns: a stack row by the fraction of the stack's layers in the
stage's range, the `embedding` row on the stage that holds layer 0, and every other
once-per-forward row (final norm, `lm_head`, a final mHC collapse) on the last stage.
A per-layer row that names no stack is refused rather than guessed. `floors.py`
labels the stage's workload with the whole model and keeps that share of each row;
the stage's scope-fused floor is its share of the iteration's binding resource, so
both floors of the stages add up to the whole model's.

The only currency between a spec and `core.py` is
`MatmulGroup(name, n, k, activated_mult, total_count, bucket)`; `core.py` applies
`flops = 2·(matmul_tokens·activated_mult)·n·k` and folds `× num_layers` uniformly.

DeepSeek-V4.1-Flash attends to each layer's 128-token sliding window plus, at
compressed layers, the top-512 entries of a ratio-1 or ratio-2 compressed KV
cache shared from four KV-source layers; index owners score every compressed
entry, while the four candidate-consumer indexers score only the 2048 x 8
positions the layer-20 candidate source keeps. Cache entries use the reference
numerics (window 528 B, compressed 288 B, MXFP4 index keys 68 B). mHC mixing
matrices are FP32 matmuls (`mhc` FLOP bucket); the engram tables are gathered
weights read only at the hashed rows (`engram` bucket and parameter key). The
analyzer sends one summed interaction per phase, so this spec reconstructs a
mean request per phase: exact for a single request, an over-estimate of the
sparse-attention floor when a batch straddles the window/top-k caps. The DSpark
MTP layers and the vision tower are not labeled.

Inkling (`InklingForConditionalGeneration`, text decoder only) mixes 512-key
sliding-window layers with global layers. Every query also adds a learned
relative logit per head and distance (`d_rel x E` table; `E` is the window on
local layers, `rel_extent` on global ones): only distances a query can reach are
necessary, so those FLOPs are `2*H*d_rel*sum_q min(pos_q + 1, E)`. A depthwise
4-tap short convolution runs on K, on V, and on each sublayer output; its
persistent state is the last `W - 1` inputs per stream, so a request reads
`min(prefix, 3)` and writes `min(append, 3)` rows. A local layer's KV cache keeps
only `min(append, 511)` new tokens. The two always-on sink experts are the MoE's
shared expert, and the router scores all 258 experts. The checkpoint's tables
hold 201,024 rows for a 200,058-token vocabulary (`Model.param_vocab`): the padding
counts as parameters only. Text-path parameters reconcile exactly with both
checkpoints' safetensors headers (263,655,199,274 Small, 947,025,564,226 large).
The simulator's model logs per-request decode geometry (`logs_decode_kv_lens`), because the window, the extent and
the short-conv states make the minimum non-linear in context.

GLM-5.4 (`GlmLoopForConditionalGeneration`, text decoder only) is GLM-5.2's layers with
a middle span that runs twice: 26 prelude layers, 28 loop layers x 2 cycles and 24 coda
layers, so 78 layers and 106 visits. `LayerStack.layers` names visits (0..105); a program's
recording must number its layers the same way. The later cycle's stack has
`param_count=0`: its FLOPs and weight reads count, its parameters do not. Its queries
attend the cycle-0 keys at the cycle-0 top-k plus their own last 128 keys, and it runs
no indexer (`attention/glm54_loop_dsa.py`). A KV row is 352 bytes (`nvfp4_ds_mla`).
Cached rows are charged once per request, not once per query as in GLM-5.2's spec.
That and the caps make the work non-linear in context, so the program must log
`decode_kv_lens`. The per-cycle gates are `Model.between_layer_matmuls` rows
(`loop_gate.<cycle>`): a program must run them outside its layers. Parameters and
weight bytes reconcile exactly with the checkpoint's headers (743,377,032,194; the
routed experts' FP32 global scales are left out).

MiMo-V2.6-Flash (`MiMoV2ForCausalLM`, text decoder only) composes generic pieces.
`GQA` takes a `v_head_dim` (QK 192, V 128: a pair costs `2*H*(d_qk + d_v)` FLOPs and
the cache stores `d_qk + d_v` per KV head) and optional per-head softmax sinks, which
add no key and no FLOP, only their learned vector. Its nine global layers (KV4) are
plain `GQA`; its 39 window layers (KV8, 128 keys including the query's own, sinks)
are `SlidingWindowGQA`, which counts `sum_q min(pos_q + 1, W)` pairs, reads
`min(prefix, W - 1)` cached keys and keeps `min(append, W - 1)` new ones. That
window is not linear in summed geometry, so the spec labels only the logged
per-request geometry and refuses a collapsed aggregate; the model must log
`decode_kv_lens`. Layer 0 is a dense SwiGLU, the other 47 the shared MoE (E256 top-8,
sigmoid `noaux_tc` with an FP32 selection bias). The FP8 config's `ignored_layers`
(vLLM's preferred key) keeps every `o_proj` BF16 and `store_dtype: mxfp4` stores the
routed experts as E2M1 plus one E8M0 scale per 32 weights, multiplied by BF16
activations; the router and `lm_head` are BF16 in the checkpoint though unlisted.
Text-path parameters reconcile exactly with the safetensors headers (308,778,780,864).
`location_maps/mimo_v2.json` maps it. Its RMSNorms run only inside the fused all-reduce
leaves (communication), so each learned scale sits at the GEMM its output feeds (input
norm -> `qkv_proj.gemm`, post-attention norm -> dense `gate_up` / MoE `router`, final
norm -> `lm_head`); the sinks join the attention row and the FP32 selection bias the
routed leaf.

Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`, text decoder only) interleaves
36 Gated DeltaNet and 12 QSA layers over a 4-stream gated low-rank hyper-connection
residual (`mixers/gated_hc.py`: per module a rank-320 down/up gate, a stream-injection
projection, and `2·S·hidden` FLOPs per gated stream mean and per injected combine; a
final mixer collapses the streams). QSA (`attention/qsa.py`) scores mean-pooled
groups of 4 indexer keys and attends `min(k, 2048 + k mod 4)` keys per query (the
kpool closed forms); every pass runs its own indexer, the MTP layer's recurrent draft
steps included (the checkpoint has no `index_share_for_mtp_iteration`). Layer 1
adds a hashed n-gram embedding (`mixers/ngram_embedding.py`): its 51.2 G-element
FP8 table counts as parameters and is read only at the `16·tokens` gathered rows
(the deployment keeps it in host memory), and its dilated convolution keeps a 9-row
history per request. Every layer is a 512-expert top-10
MoE with a sigmoid-gated shared expert (NVFP4 experts); the staged MTP layer has
FP8 128-block experts and shares the target's embedding and `lm_head`. Parameters
reconcile exactly with the safetensors header (176,943,899,520 body,
2,607,150,848 MTP). `location_maps/qwen4_exp.json` maps every draft depth;
`draft_tokens = 1` runs no recurrent MTP pass, so its rows are left out.

Hy4.1-flash (`HYV4FlashForConditionalGeneration`, text decoder only) has 12 pooled-index
sparse and 30 window-512 layers, all gated MLA over a 576-wide BF16 latent
(`attention/hy41_mla.py`). The index pools every 4 tokens' keys; a query at context `k`
scores the `(k - 1) // 4` groups before its own and attends `min(k, 2045 + (k - 1) mod 4)`
keys: the top 511 of them and its own group, which takes one of the 512 slots as MSA2's
page does. The residual is four streams (`mixers/ihc.py`): per sublayer one FP32 gate
matmul and `2·S·hidden` FLOPs for each weighted sum and each post; the head that collapses
them runs at the sampled positions. Layers 1, 11, 21 and 31 first add an Engram
(`mixers/engram.py`), 16 rows of 96 per token from a table of the layer's own size. The
512 routed experts (top-16, NVFP4) work on a 1536-wide latent between two BF16
projections (`MoE.routed_hidden`), beside one BF16 shared expert. Every layer needs exact
per-request geometry. Parameters reconcile with the safetensors headers
(218,938,402,893 body, 852,112,039 DFly). `location_maps/hy41_flash.json` maps it. All
residual rows are one location: the launch that prepares a sublayer also finishes the one
before it, which may be in a layer of another stack.

MiniMax-M4 (`MiniMaxM4ForCausalLM`, from the released definition; no checkpoint) is
one first dense layer, three more dense layers and 64 MoE layers, all on MSA2
(`attention/msa2.py`: one shared FP8 K/V vector, top-128 pages of 16 tokens with
the current page forced in, NVFP4 indexer over 4:1 pooled keys), with its dense
DSpark proposer (`models/dspark.py` `dense_stacks`) as staged stacks. MSA2 work is
not linear in the KV total, so every M4 model logs per-request decode KV lengths; a
speculative deployment run at `draft_tokens: 0` is labelled as a plain causal LM. The
pooling row is split by phase (`index_pool.prefill` / `.decode`). Under
`moe_path: mega_moe` the routed leaf also runs the shared expert, so `floors.py`
takes the shared rows' work from that leaf's R5 too (`_MEGA_MOE_SHARED_ARCHS`) instead
of counting it twice. Maps cover `nvfp4_shared_expert: best`: `minimax_m4.json` for the
TP, DP and owner attention layouts and the PP stages,
`minimax_m4_separate_prologue.json` for `attention_prologue: separate`, whose indexer
pools and stores its own keys, and `minimax_m4_cp_prefill.json` for context-parallel
prefill, whose attention and indexer run both phases in one call. The fused prologue
location carries the QK norms, the KV append and the whole pooled index-key path.
Where the simulator charges the faster of two leaves per step (the fused prefill
and decode indexers, the fused-shared MegaMoE launch under `best`), the rows sit at
the unfused leaf and the alternative is in `no_work`, so the per-kernel view of a step
that ran the other one shows the work beside it; worker and pool totals are
unaffected. A `best` step that runs the separate shared GEMMs prices its routed
leaf without the shared expert, so that step's floors omit the shared expert's work
(a lower bound, never a double count).

## Modality-agnostic workload

`Workload` is **not** a fixed causal-LM struct. The weight/FFN/param side needs only the
universal `matmul_tokens` (T) and `head_positions` (T_out); all attention-specific
geometry lives in a list of normalized `AttnInteraction(num_query, num_key,
num_cached_key, mask)`. `mask` picks causal-triangle vs full-rectangle pair counts;
`num_cached_key` picks KV-read vs fused-zero. Text decoders use `Workload.causal_lm(...)`;
vision encoders / cross-attention are future constructors — the `label()` signature never
changes.

`attention_step_count` normally equals `len(attn)`. Analyzer inputs may collapse many
GQA interactions into one geometry-preserving aggregate; the explicit count retains the
original recurrent-state transactions required by linear-attention models without
materializing every decode step.

## Two time floors

`label(wl)` also decomposes the forward into `segments` — one kernel-like unit per
matmul + one fused attention unit per layer + embedding + lm_head — each with its own
FLOPs and bytes, hence its own arithmetic intensity and its own bound. Two roofline
readings fall out:

- **global floor** (`roofline_ms`) — `max(ΣFLOPs / peak, Σbytes / bandwidth)`. Assumes
  the whole forward is one fused kernel where all compute and all memory overlap. The
  loosest lower bound.
- **segmented lower bound** (`segmented_lower_bound_ms`) —
  `Σ_seg max(FLOPs_seg / peak, bytes_seg / bandwidth)`. Separate kernels run
  sequentially and cannot overlap each other, so this is tighter (≥ global) and more
  realistic. Still a valid lower bound — each segment counts only necessary work.

The gap between them is the compute a memory-bound global view hides (e.g. decode
attention is KV-bandwidth-bound, but the QKV/FFN GEMMs still add their compute time on
top). Ceiling throughput is reported from the segmented bound.

For a mapped CostTree, the per-location segmented floor is recomputed after
semantic rows are assigned: each location first sums its minimum FLOPs/bytes and
then applies its own `max(FLOPs/peak, bytes/bandwidth)`. Llama's mapping is
one-to-one for non-zero semantic rows, so this reconciles exactly with the
semantic segmented lower bound.

## Routed experts are the run's

A routed-expert matmul row keeps its top-k FLOPs in `label()` but no weight
bytes, and carries `Segment.routed`. Which experts a step reads is the
router's choice, a run fact the config cannot supply, so there is no uniform
balls-in-bins estimate. `floors.py` sends routed rows with zero work; the
Optimality analyzer takes that work from the simulator's routed MoE leaves
(kinds whose DOC declares `routed_experts`), each keeping its own R5 as
necessary work. Location maps still name the routed rows.

## The four pinned conventions (what defines `F_min`)

1. **Causal prefill uses the exact triangle** `pairs = q·(k − (q−1)/2)`, not the full
   rectangle `q·k`.
2. **`lm_head` counts only sampled positions** (`head_positions`), not every token — so a
   run that projects all prefill tokens through the head shows up as redundancy.
3. **`router` is a real matmul** → counted in `activated_params` and `router` FLOPs.
4. **`norm / rope / softmax / activation` compute and fusible intermediate traffic are
   OUT of the denominator.** Learned norm scales and persistent KV-cache writes are
   weights/state that cannot be fused away, so their bytes remain in the denominator.
   Keeping optional elementwise math out keeps `F_min` exact and oracle-checkable.

## Speculative execution

For speculative GLM-5.2, R6/R7 are conditioned on the **executed algorithmic
workload**. Rejected draft/verify candidates remain necessary work. Acceptance
changes subsequent rounds, contexts, and batches; it does not remove queries
from a round that already ran. This is not a useful-output-only autoregressive
baseline.

The speculative cost logger preserves raw prefill `(prefix, query)` and decode
`(final_context, query)` geometry plus draft depth and the context limit.
`speculative.py` reconstructs causal target verification, the first MTP pass
with one sampled endpoint per request, and every later MTP endpoint separately.
Sparse top-k saturation is applied per interaction, before aggregation. Geometry
histograms preserve multiplicity without expanding whole-run request lists.
The ordinary scalar affine shortcut is not applied to these staged workloads.

`location_maps/glm52.json` covers both index modes and every draft depth.
Weights follow the accountant's existing read-once lower-bound convention;
serial dependence alone does not prove that a shared weight must leave cache
and be fetched again. Kernel timing and CostTree approximations never determine
the necessary FLOP formulas.

### DFlash2 proposer

`glm53_vllm_nvfp4_dsa_moe_dflash2` verifies with the same GLM-5.2 NVFP4 target
rows, but its proposer is a separate checkpoint (`model/config/glm53_dflash2.json`,
a verbatim copy of `incoai/GLM-5.3-DFlash2`'s config) that drafts a whole block in
one pass, so there is no recurrence. `floors.py` attaches it to the target model
by arch type (`models/dflash2.py`; the checkpoint's own MTP layer is not run),
and `speculative.py` builds three stages from the same geometry:

- `dflash2_context`, over every target row `C`: `fc` (six target layers'
  hidden states, `6·hidden -> hidden`), `hidden_norm`, the K/V halves of each
  draft layer's `qkv_proj`, and the compulsory draft-cache writes
  (`C · layers · 2 · kv_heads · head_dim` bytes at the served FP8 cache dtype).
- `dflash2_draft`, over `R · (k + 1)` query rows: six Qwen3 layers with their
  two grouped-convolution coefficient projections and base kernels, and a
  non-causal block attending its context plus itself inside the symmetric
  sliding window (`attention/dflash2.py`: per request
  `Σ_{t<q} min(context + q, W + t)` pairs, `min(context, W - 1)` cached keys
  read; the block's own K/V are not persistent). The attention row is pinned
  to FP8 because the engine attends the FP8 cache with an FP8 query.
- `dflash2_select`, over the `R · k` drafted positions: the shared target
  `lm_head` (FLOPs only; its weights are read once by the target row), the
  rank-256 `hidden_projection`, `2 · top_k² · rank` edge-scoring FLOPs, and
  the codebook rows gathered (anchor plus `k − 1` positions' candidates for
  predecessors, `k` positions' for successors, each capped at the vocabulary).

The draft's embedding (the target's table) and its convolution, norm, RoPE,
top-k and selector-walk math carry no row, by the same conventions as above.
Every scheduled request drafts, prefilling or verifying. The simulator prices
no separate draft final norm, so `location_maps/glm52.json` maps
that learned scale to the selector's `lm_head` location it feeds.

### DSpark proposer

DeepSeek-V4.1-Flash-1017 ships its proposer in the target checkpoint (`mtp.{0,1,2}`),
so `models/deepseek_v41.py` always builds it as staged stacks (`models/dspark.py`)
that run, and count, only when a workload carries the DSpark stages; a
non-speculative label is unchanged. Sources: the reference `inference/model.py`
(`DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`, `forward_spec`) and the
safetensors headers (14,225,356,770 draft parameters: every `mtp.*` tensor less the
never-run `confidence_head` and the image-only `bias_vl`). With `k = draft_tokens`
(vLLM requires the config's `dspark_block_size`, SGLang runs the block it is asked for;
verify width `k + 1`), `speculative.py` builds:

- `dspark_context`, over every target row `C`: `main_proj` (FP8, the
  `dspark_target_layer_ids` layers' hc-mean hidden states, `3·hidden -> hidden`),
  `main_norm`, and per draft layer its `wkv`/`kv_norm` plus the surviving
  window-cache appends (`min(rows, window)` per request, 528 B each).
- `dspark_draft`, over `R · k` block rows (anchor first, then noise tokens): three
  sliding-window DeepSeek-V4.1 layers (target attention projections, FP32 mHC
  mixing, a 128-expert top-3 MXFP4 MoE with one FP8 shared expert), the block
  attending `min(window, context)` cached entries plus its own `k` keys
  non-causally (`k · (min(W, context) + k)` pairs per request; the block keys are
  not cached), the final `norm`, and the target `lm_head` over every block row
  (FLOPs only).
- `dspark_markov`, `k` sequential steps of `R` rows: a gathered rank-256
  `markov_head.embed` row and the BF16 `markov_head.head` (`2·rank·vocab` FLOPs per
  drafted position, head read once).

The draft's embedding (the target's table), hc expand/collapse, the logit-bias add
and greedy argmax carry no row. Every scheduled request drafts.

The label counts more than an engine may run, so R7 can fall below 1 in such a step:

- an engine with bounded encoder-window replay runs layers 20-39 and the context pass on
  the last 128 rows of each request's prompt chunk; the label counts every row there.
- SGLang drafts in decode steps only; the label also counts a draft for each request of a
  prefill step.

### DFly proposer

Hy4.1-flash's checkpoint carries it (`model.dfly_layers.*`, `models/dfly.py`; source:
SGLang's `HYV4FlashDFly`). It runs at the start of the verify forward, so only for the
`R` requests that verify. With `k = draft_tokens`, one stage `dfly_draft` holds:

- `dfly_fusion`, over `R` rows: `eh_proj` (`2·hidden -> hidden`) of the anchor's embedding
  and the target's last hidden state.
- `dfly_draft`, over `R · k` rows: five gated-MLA + SwiGLU layers and the target's
  `lm_head` (FLOPs only). Every row attends the keys the target's index selected for the
  last committed token, plus the block up to itself. It reads the target's own cache and
  writes nothing that outlives the forward.
- `dfly_correction`, `k` serial steps of `R` rows: a SwiGLU on the hidden state and the
  previous draft's embedding, then rank 128 to a full-vocabulary bias. Weights are read
  once.

A step without a verify keeps these rows at zero work, so one location map fits every
step. The `confidence_head` never runs and is not counted.

Request-side admission/completion telemetry separately records completed rounds,
emitted outputs, resident KV, and pending work. Conservation uses those facts,
not an average acceptance-rate estimate, including at a mid-iteration stop.
Historical logs without these new observations remain explicitly unsupported.

## Parameter counts

`MatmulGroup` carries both `activated_mult` (per-token instances, `top_k` for experts) and
`total_count` (all instances, `num_experts`). "Activated" has more than one defensible
convention, so `params["activated"]` exposes **all** of them rather than picking one:

- `activated["layers"]` = `Σ activated_mult·n·k · num_layers` plus declared norm
  weights — the per-token transformer parameters (attn + ffn/experts + router + norm).
- `activated["with_embed_head"]` = the above **+ embedding + lm_head** — the "A-XXB" figure
  most model cards quote (e.g. Qwen3-235B-**A22B**: layers ≈ 20.9 B, with-embed-head ≈ 22.2 B).
- `total` = `Σ total_count·n·k · num_layers` + declared norm weights + embedding + lm_head (respecting
  `tie_word_embeddings`) — the model's headline size (e.g. 235 B).

## Two validation gates

- **Golden** — hand-computed FLOP buckets + `total`/`activated` params for a reference
  model, asserted in `tests/test_model_work.py`. (Llama3-8B: total 8.030 B, activated
  6.979 B; Qwen3-235B-A22B MoE: total ≈ 235 B, activated ≈ 22 B; Qwen3.6-27B hybrid:
  total 26.896 B over 48 GDN + 16 gated-full layers, dense so activated == total;
  Qwen3.8-27B-NVFP4 shares that text model and its count.)
- **Oracle** — cross-check against the sim's *unsharded* per-op `slot_flops`:
  for a sharded, non-replicated matmul, `Σ achieved == labeler F_min` bucket (ratio ≈ 1).

## Adding a model

Derive the matmul inventory + attention/KV math from the **model's true architecture**
(HF modeling code / paper — route through `top-split-model-into-kernels`), *not* by copying
the simulator's model program. Add/compose the specs, register the `architectures[0]` string, add a
golden. The `impl-add-model-work-label` skill formalizes this.
