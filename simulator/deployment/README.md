# Deployment — config → a runnable Flow

The deployment layer is the assembly glue: it deserializes a **structured run
config** and builds the concrete L6b `Flow` the sim driver ticks. The
`deployment` tag is the top-level switch that fixes, in one choice, the
orchestrator (1:1), the pool topology, and each pool's contract class (which model
and worker types are legal). It composes the lower layers; it contains no cost or
scheduling logic of its own.

This is the practical, code-matching reference; the code is the ground truth.
For the layer overview see `doc/detailed_design/L6.md`.

## The `Deployment` trait + dispatch

```rust
pub trait Deployment {
    const NAME: &'static str;     // serde `deployment` tag + list-params key, e.g. "unified"
    type Config;                  // the deserialized per-deployment config
    fn build(cfg, bridge, store) -> anyhow::Result<Box<dyn Flow>>;
}
```

`build_flow(&RunConfig, bridge, store)` is the single dispatch point that routes
the deserialized config to its deployment's `build`:

| `deployment` tag | status |
|---|---|
| `unified` | **wired** — `UnifiedDeployment::build` |
| `pd` | **wired** — `PdDeployment::build` for the supported prefill/decode pairings |
| `afd` | **wired** — `AfdDeployment::build` for Qwen3 attention/FFN disaggregation |
| `pp` | **wired** — `PpDeployment::build` for the pipeline (`*_pp`) arch tags + `pipeline_chunked_prefill` (chunked prefill + decode): one `stage` pool whose workers are the stages of `replicas` pipelines |

## The config shape (`config.rs`)

`RunConfig` is a serde enum tagged on `deployment`. Each per-deployment config
embeds the run-global specs and fixes which **pool roles** exist:

```jsonc
{ "deployment": "unified",
  "workload": { trace_files, arrival_mode,
                duration_ms, run_to_end, request_rate, max_concurrency },
  "io":       { log_dir, log_level, quiet, force_cache_build },
  "pools":    { "main": { placement, groups: [ { gpu, replicas, arch, worker } ] } } }
```

- A per-deployment `pools` map names the **roles** and binds each to a
  contract-class-typed `PoolSpec<Arch, Worker>` — unified's `main` is
  `PoolSpec<IterArchSel, IterWorkerSel>`, so an iter-wise arch can only pair an
  iter-wise worker (the type parameters enforce the contract).
- `model_config` and the model dims live **inside the arch tag**, not at the
  root; only `workload` / `io` are run-global.
- These types carry **no `#[serde(default)]` for valued params**: the launcher
  expands sweeps, fills defaults, and writes one fully-concrete config per run, so
  the Rust binary only ever reads a complete config. `#[derive(ParamStruct)]`
  emits the flat fields for the launcher's `list-params` schema.

### Worker limits

Set `worker.max_batch_tokens` for the token budget of a step and
`worker.max_num_seqs` for the number of running requests per attention DP
rank, including in-flight pipeline microbatches. The latter is optional unless
the model sizes its buffers or captured graphs by request count. The workload's
`max_concurrency` independently limits the number of outstanding requests or
sessions, including those waiting for admission.

When reading a group, deployment passes the worker limits to models that need
them for graph selection, workspace or KV capacity. Remove the old arch fields
from simulation presets. Use `worker.max_batch_tokens` for `max_num_batched_tokens`,
`rank_token_budget` and `max_batch_tokens`, and `worker.max_num_seqs` for
`max_requests` and `max_num_seqs`. Standalone `timing-predict` has no worker,
so its model build inputs keep their existing names.

## The build cascade (`UnifiedDeployment`)

`build` reads a `UnifiedConfig` and runs the lower layers in order:

1. Take the single homogeneous group of the `main` pool (heterogeneous `groups`
   is parse-only).
2. Check the pairing: `ensure_worker` accepts only the worker recipes the arch
   tag supports (`Barebone`, `HpUnified`, `ChunkedPrefill`). An arch with a
   draft (`draft_tokens`) requires the `Speculative` worker with the same draft
   depth. PD worker tags belong to the `pd` deployment, and pipeline tags to
   `pp` or to a `pd` prefill pool.
3. Build a `WorkerConfig` (`attn_kv_bytes` from the worker tag's
   `attn_gpu_memory_gb`, plus hot-path logging controls from `io`).
4. Build the L4 model from the arch tag, under the pool's backend overrides:
   `programs::iterwise` returns an `Arc<dyn IterwiseUnifiedModel>`,
   `programs::speculative` an `Arc<dyn SpeculativeUnifiedModel>`
   (`simulator/arch_selector/programs.rs`). The model config JSON is loaded there,
   with any `num_layers` truncation applied before the program
   is recorded. From tag to model: `doc/detailed_design/L4.md`.
5. `assemble_flow` wraps the model in a `UnifiedWorkerFactory` (threading
   `gpu_name` + `model.gpus_per_replica()` for the GPU inventory) and a
   `SimpleDpFlow`, erased to `Box<dyn Flow>`.

The model is picked at run time, so a worker makes one virtual call per iteration
to price its batch. Worker recipes are concrete types.

GLM-5.2 pairs with the existing `hp_unified` recipe. Its attention is TP1 local,
so the L4 model reports one attention-DP group per EP rank; `KvCacheStore` creates
one independent sticky KV partition for each group and `UnifiedIterExecution`
emits one matching `ArchGroupInput`. The worker shell, admission and selection
policy, request lifecycle, event ownership, and `SimpleDpFlow` remain the same as
for the existing multi-partition DP-attention/MoE families.

## The build cascade (`PdDeployment`)

`pd` has two fixed pool roles, `prefill` and `decode`, each with one homogeneous
group in the current implementation. The prefill pool must use the `pd_prefill`
worker and the decode pool must use `pd_decode`; both pools must point at the
same model config so the request/KV semantics line up across the handoff. Wired
arch pairings are:

- `llama3_dense_tp -> llama3_dense_tp`
- `llama3_dense_tp -> llama3_dp_attn_tp_ffn`
- `ergo_vllm_mxfp4_tp_attn_ep_moe -> ergo_vllm_mxfp4_tp_attn_ep_moe`

Each side builds its own model (so TP/layout may differ), then
`assemble_pd_flow` builds a `PdFlow` with one `UnifiedWorkerFactory` per pool.

A pipeline prefill pool (a `*_pp` arch with `pipeline_chunked_prefill`) pairs
with a `speculative` decode pool of the same model config and GPU, and becomes a
`PpPdFlow`.

The KV handoff is priced by one `p2p_inter` curve over infiniband for every
prefill/decode pair (`build_transfer_cost`); PP stage hand-offs use one
`p2p_intra` NVLink curve. `PdFlow::new` and `PpFlow::new` take
`impl Into<ClusterNetwork>`, so a deployment opts into fabric-aware pricing by
passing `ClusterNetwork::profiled(name, gpu_name, inter_fabric, inter_gpu, bridge)` (or
`ClusterNetwork::by_domain(intra, inter)`) instead of a bare `CostSource`: each
pair then takes the NVLink curve when both comm groups sit in one NVLink domain
and the inter curve otherwise. `.with_nics_per_domain(n)` caps inter-domain links
per side, and `.with_placement(NvlPlacement::Explicit(..))` replaces the default
packed GPU→domain placement (see `worker/gpu_cluster.rs`).

A `pd` deployment with a pipeline prefill pool configures this through
`network` (`NetworkSpec`): `inter_fabric`, `nics_per_domain`, `nvl_domains`
(explicit GPU→domain list, prefill GPUs first) and `inter_profile_gpu`. That
names the GPU whose measured `p2p_inter` rows price the inter-domain link: an
explicit proxy for a GPU type with no inter-node measurement (B200 nodes
priced on the H200 rows, the same one 400G CX-7 NIC per GPU); its transfer
rows log `fabric = <inter_fabric>@<gpu>`. `pd_transfer` routes a pull or
write-back whose stage slices cross NVLink domains: `rail-balanced` (default)
sends stage `i`'s slice over the NIC of the decode replica's rank
`(owner + i) mod D` (its rail peers: the decode worker's other ranks in the
owner's domain) and adds an NVLink hop to the owner rank (rows tagged `rail` /
`rail-nvlink` in `gpu_cluster.parquet`); `owner` sends every slice over the
owner rank's NIC. It applies with one NIC per GPU (no `nics_per_domain`);
same-domain transfers are unchanged.

## The build cascade (`AfdDeployment`)

`afd` has an attention pool and an FFN pool. The wired arch pairs are
`qwen3_attn_tp -> qwen3_ffn_moe` (BF16) and `qwen3_attn_tp -> qwen3_fp8_ffn_moe`
(native FP8); both pool model specs must select the same precision. The attention
pool uses `disagg_attn` and the FFN pool uses `disagg_ffn`.

The deployment validates the shared model config, builds each pool's
layer-wise L4 model (`programs::attention_side`, `programs::ffn_side`) under its own
backend overrides, builds the profiled
attention↔FFN transfer cost once, and assembles an `AfdFlow`. Attention replicas
are independent sticky request/KV shards. FFN replicas receive complete
section tasks from the AFD pool controller; L6 owns the cross-pool layer barrier
and routing.

## Up / down

- **Above (consumer):** the L7 sim driver calls `build_flow` to get the `Flow`,
  and reads `workload` / `io` off the `RunConfig` to drive the run.
- **Below (assembled):** the L4 models `arch_selector/programs.rs` builds, L5 worker
  recipes and `WorkerConfig`, and the matching L6 flow/pool controllers.
