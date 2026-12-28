---
name: dev-calculate-kv-cache-capacity
description: "Use when the user asks for KV cache size, attention-state size, bytes per token, max cached tokens, max concurrent requests, or KV capacity of a model or deployment. For a model ServingStudio Sim already has an arch for, read the numbers from the simulator (`launcher <preset> --kv-report`, a run's `raw/kv_cache.json`, `simulator cost-trees`' `kv_cache`) instead of calculating by hand. For a model without an arch, derive its cache part by part (per-token, sliding-window, per-request) from config/public sources and vLLM's allocator, in the `KvCacheLayout` form its arch will declare, and show every step."
---

# Dev Calculate KV Cache Capacity

First check whether the model has a ServingStudio Sim arch (an arch `type` in
`uv run python -m launcher list-params`, a file in `simulator/src/arch/`). That
decides the route.

## Existing arch: read the simulator, do not calculate

The answer has two halves, and each comes from a different block of the config:

- **arch**: the layout (each part's growth, bytes per entry, padding, copies,
  prefix reuse; the engine block and fixed bytes), the GPUs one KV partition
  spans (`attention_shards`), and `max_model_len`;
- **worker**: the KV budget (`attn_gpu_memory_gb`), `kv_overhead: vllm|none`,
  prefix caching and its resume points, the tokens in flight
  (`kv_max_in_flight_tokens`, or 2 × `max_batch_tokens`), and any units the
  worker sets aside (PD decode).

| Question | Read it from |
| --- | --- |
| Max concurrency / KV tokens of a deployment | `uv run python -m launcher <preset> --kv-report` (`--kv-report-json` for the machine form). No profile.db, GPU or run. |
| Intrinsic size, per-GPU size and amplification (replication across TP ranks, engine overhead) | the same `--kv-report`: the per-request table's `one copy` / `amplified` columns and the replication line; in JSON `result.one_copy_bytes_at_max_model_len` / `bytes_at_max_model_len` / `per_gpu_bytes_at_max_model_len`, `replication_at_max_model_len`, `amplification_at_max_model_len`, per part `request_parts[].one_copy_bytes` / `bytes` / `per_gpu_bytes`, and per entry `layout.parts[].one_copy_bytes_per_entry` / `bytes_per_entry` / `per_gpu_bytes_per_entry` with `placement`, and how each part is stored in `layout.parts[].precision.label`. Read these three sizes as given rather than dividing by `attention_shards`. `layout.parts` lists everything the model holds; a part whose `overhead.stored_in` is `own_pool` (a draft's own pool) or `preallocated_slots` (DeepInfer's state slots, in `engine.fixed_device_bytes`) is outside the per-request charge and the capacity. |
| A what-if (budget, context, overhead mode, chunk size) | the same, with `--override`, e.g. `pools.main.groups.0.worker.attn_gpu_memory_gb=100`, `pools.main.groups.0.arch.max_model_len=131072`, `pools.main.groups.0.worker.kv_overhead=none` |
| What a finished run used | `<log_dir>/raw/kv_cache.json` (fields: `simulator/src/log/README.md`) |
| The arch's layout alone | `simulator cost-trees <blocks.json>` (a JSON list of `{gpu, arch}`): each build's `kv_cache {attention_shards, layout}`. Each part gives one entry's `one_copy_bytes_per_entry`, `per_gpu_bytes_per_entry` and `bytes_per_entry` (over the partition); read them as given. |

Quote the printed numbers and the per-part split ("One request at max_model_len
N in vLLM's estimate, per GPU"); do not re-derive them. The report prints the concurrency under both
`kv_overhead` modes, so the engine's tax is the gap between the two.

When a printed number disagrees with a vLLM log ("Maximum concurrency for N
tokens per request", "GPU KV cache size"), the arch's `kv_cache_layout` is wrong
or missing a part: fix it with `impl-compose-arch` instead of correcting the
answer by hand.

## New model: derive the layout

The derivation is the arch's future `kv_cache_layout`, so write it in that
form. Show every step with substituted values. Mind the cache dtype, which is
often not the weight dtype.

1. **Budget.** Prefer vLLM's logged "Available KV cache memory" from a capture.
   Without one, use the per-GPU HBM (`operate-gpu-spec`) times
   `gpu_memory_utilization`, minus the weights (mind their dtype), activations
   and CUDA graphs. Say which reserves you assumed. An engine that shards sparse
   MLA queries by token (vLLM `sparse_mla_shard_q`, TP > 1) also holds its
   exchange buffers: the IR's `query_sharding.exchange_buffers` gives their
   shapes, and a logged budget already excludes them.
2. **Parts.** Classify each tensor that persists between decode steps into one
   part, listing its layers and its bytes per entry **stored once** (the whole
   model, every head once):
   - per token: GQA K/V (`num_kv_heads` heads), MLA latent plus RoPE key, a DSA
     indexer key or a compressed cache (one entry per `tokens_per_entry` tokens);
   - sliding window: SWA layers, a short-convolution window;
   - per request: GDN/KDA/Mamba recurrent and conv state, ring buffers.

   Then give each part its placement on the TP group, as the arch's
   `RankPlacement { shards, replicas }` would: split across ranks (KV heads,
   recurrent-state heads), or held whole on each rank (MLA latent, DSA indexer,
   a single-head cache). GQA splits its heads over `min(num_kv_heads, tp)`
   ranks and repeats each on `tp / num_kv_heads` ranks past that, so TP above
   the head count stores the heads more than once. One GPU holds
   `one copy × replicas / (shards × replicas)` of the part; the partition holds
   `one copy × replicas`.
3. **vLLM's overhead on top.** Add page padding (hybrid models unify page
   sizes), the block size, and extra state copies (one more per speculative
   block). With prefix caching on, `mamba_cache_mode: align` adds one more
   copy (the previous step's state) to vLLM's max-concurrency estimate only: a
   running request holds `1 + num_speculative_blocks` and frees that block the
   step after crossing a block boundary. Count the null block as well.
4. **One request at `max_model_len` L, and capacity.** Charge each part by its
   growth:
   - per token: L rounded up to whole blocks;
   - sliding window: `min(L, W − 1 + in-flight)`, where in-flight is
     2 × `max_num_batched_tokens` under async scheduling;
   - per request: bytes × copies.

   vLLM's "Maximum concurrency for L tokens per request" is the budget over this
   one-request charge (with the align copy); the requests it actually runs at
   once are bounded by the held charge (without it). Its "GPU KV cache size: N
   tokens" is a token pool only when every part grows per token.
5. **Hand off.** Implement the parts as the arch's `kv_cache_layout`
   (`impl-compose-arch`), pin it against the capture's logged concurrency, and
   check `launcher <preset> --kv-report` reproduces this derivation. From then
   on, the model takes the first route.

## Evidence rules

- Use `top-explore-models` first when the model repo/config is not resolved.
- Treat `config.json`, the README/model card, official blog, technical report,
  paper and release notes as primary evidence. For what vLLM allocates, read the
  model's vLLM implementation and its attention backend's cache spec.
- Use `dev-lookup-transformers-model` when public sources do not prove the
  persistent tensors or when code contradicts them.
- Do not guess for MLA, DSA, GDN, quantized, compressed or custom caches. If a
  shape is unresolved, report the field and the source that would settle it.

## Report back

- Existing arch: the command you ran, the printed report (or its relevant
  lines), and which arch and worker values drove the result.
- New model:
  - the budget and its reserve assumptions;
  - each part with its formula, substituted values and source;
  - vLLM's overhead terms;
  - the one-request charge and the resulting concurrency or token capacity;
  - caveats (sharding, mixed layer types, sliding windows, quantization
    metadata, speculative decoding, unresolved shapes).
